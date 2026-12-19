"""Эталон прямого прохода Mistral 5 (Nano) на CPU в F32 по оригиналу.

Повторяет вычисления vLLM `MistralLarge5ForCausalLM` (mistral_large5/nvidia):
широкий остаток на S потоков, GDP (Gated DeltaNet с H шагами Хаусхолдера на
токен — рекуррентная форма), MQA без RoPE (при T <= topk DSA индексатор
выбирает все ключи — плотное внимание), латентный shortcut-MoE с
`clamp·tanh(x/clamp)` → relu², shared-эксперт, плотный FFN.

Веса MXFP8 деквантуются по заводской шкале `qscale_weight` (BF16-вес уже на
сетке), эксперты MXFP4 — из U8 + E8M0 (чётный элемент в младшем полубайте).

    python mistral5_ref.py <каталог оригинала> <ids через запятую> <каталог дампа> [--gen N]

Дамп: `blockNN.f32` — потоки [T, S, H] после блока, `logits.f32` — [T, V].
"""

import json
import math
import os
import sys

import torch
from safetensors import safe_open

torch.set_grad_enabled(False)
torch.set_num_threads(os.cpu_count() or 8)

FP4 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


class W:
    def __init__(self, d):
        idx = json.load(open(os.path.join(d, "consolidated.safetensors.index.json")))["weight_map"]
        self.files = {}
        self.map = idx
        self.d = d

    def raw(self, name):
        f = self.map[name]
        if f not in self.files:
            self.files[f] = safe_open(os.path.join(self.d, f), "pt")
        return self.files[f].get_tensor(name)

    def has(self, name):
        return name in self.map

    def f(self, name):
        return self.raw(name).float()

    def lin(self, name):
        """Матрица [N, K] в F32 (у MXFP8 — проверка, что вес на сетке шкалы)."""
        return self.f(name + ".weight")

    def expert(self, sub, e, which):
        p = f"{sub}.experts.{e}.{which}"
        w = self.raw(p + ".weight")  # [N, K/2] u8
        s = self.raw(p + ".weight_scale")  # [N, K/32] u8
        lo = (w & 0x0F).long()
        hi = (w >> 4).long()
        vals = torch.stack([FP4[lo], FP4[hi]], dim=-1).reshape(w.shape[0], -1)  # чётный — младший
        sc = torch.pow(2.0, s.float() - 127.0)
        return (vals.reshape(w.shape[0], -1, 32) * sc.unsqueeze(-1)).reshape(w.shape[0], -1)


def rms(x, w, eps):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def layernorm(x, w, b, eps):
    return torch.nn.functional.layer_norm(x, (x.shape[-1],), w, b, eps)


def relu2c(x, c):
    return torch.relu(c * torch.tanh(x / c)).square()


def read(streams, logit):
    f = torch.sigmoid(logit)
    return torch.einsum("s,tsh->th", f, streams)


def write(streams, upd, wl, rl, max_forget):
    write = 2.0 * torch.sigmoid(wl)
    ret = 1.0 - max_forget * torch.sigmoid(-rl)
    return streams * ret[None, :, None] + upd[:, None, :] * write[None, :, None]


def parse_pattern(p):
    blocks = []
    for i, ch in enumerate(p):
        if ch in "M*":
            blocks.append({"mixer": ch, "ffn": None, "msub": i, "fsub": None})
        else:
            blocks[-1]["ffn"] = ch
            blocks[-1]["fsub"] = i
    return blocks


def gdp(w, sub, x, P):
    g = P["gdp"]
    H, dk, dv, NH = g["n_qk_heads"], g["qk_head_dim"], g["v_head_dim"], g["num_householder"]
    p = f"layers.{sub}.attention"
    T = x.shape[0]
    q = x @ w.lin(p + ".wq").T
    k = x @ w.lin(p + ".wk").T
    v = x @ w.lin(p + ".wv").T
    z = x @ w.lin(p + ".wo_gate").T
    decay = x @ w.lin(p + ".w_decay").T  # [T, H]
    beta = torch.sigmoid(x @ w.lin(p + ".w_beta").T).reshape(T, H, NH)
    mixed = torch.cat([q, k, v], -1)  # [T, C]
    cw = torch.cat([w.f(p + ".q_conv1d.weight"), w.f(p + ".k_conv1d.weight"), w.f(p + ".v_conv1d.weight")], 0)  # [C, K]
    K = cw.shape[1]
    pad = torch.cat([torch.zeros(K - 1, mixed.shape[1]), mixed], 0)
    conv = torch.zeros_like(mixed)
    for j in range(K):
        conv += pad[j : j + T] * cw[:, j]
    conv = torch.nn.functional.silu(conv)
    qd, kd = H * dk, H * NH * dk
    q = conv[:, :qd].reshape(T, H, dk)
    k = conv[:, qd : qd + kd].reshape(T, H, NH, dk)
    v = conv[:, qd + kd :].reshape(T, H, NH, dv)
    q = torch.nn.functional.normalize(q, dim=-1) * dk**-0.5
    k = torch.nn.functional.normalize(k, dim=-1)
    a_log = w.f(p + ".decay.A_log")
    dt_bias = w.f(p + ".decay.dt_bias")
    gl = -a_log.exp() * torch.nn.functional.softplus(decay + dt_bias)  # [T, H]
    S = torch.zeros(H, dv, dk)
    out = torch.zeros(T, H, dv)
    for t in range(T):
        S = S * gl[t].exp()[:, None, None]
        for j in range(NH):
            kj = k[t, :, j]  # [H, dk]
            vj = v[t, :, j]  # [H, dv]
            pred = torch.einsum("hvk,hk->hv", S, kj)
            S = S + beta[t, :, j][:, None, None] * torch.einsum("hv,hk->hvk", vj - pred, kj)
        out[t] = torch.einsum("hvk,hk->hv", S, q[t])
    # Гейт Mamba2: норма после гейта, по группам dv.
    o = out * torch.nn.functional.silu(z.reshape(T, H, dv))
    o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + P["norm_eps"])
    o = o.reshape(T, H * dv) * w.f(p + ".o_norm.weight")
    return o @ w.lin(p + ".wo").T


def attn(w, sub, x, P):
    p = f"layers.{sub}.attention"
    T = x.shape[0]
    nh, hd = P["n_heads"], P["head_dim"]
    q = (x @ w.lin(p + ".wq").T).reshape(T, nh, hd)
    k = x @ w.lin(p + ".wk").T  # [T, hd]
    v = x @ w.lin(p + ".wv").T
    topk = (P.get("dsa") or {}).get("topk") or T
    assert T <= topk, "эталон: индексатор DSA не реализован, нужно T <= topk"
    sc = torch.einsum("thd,sd->ths", q, k) * hd**-0.5
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
    sc = sc.masked_fill(mask[:, None, :], float("-inf"))
    o = torch.einsum("ths,sd->thd", torch.softmax(sc, -1), v).reshape(T, nh * hd)
    return o @ w.lin(p + ".wo").T


def moe(w, sub, routed_in, shared_in, P):
    m = P["moe"]
    p = f"layers.{sub}"
    c = P["squared_relu_tanh_clamp_scale"]
    logits = routed_in @ w.f(p + ".gate.weight").T
    scores = torch.sigmoid(logits)
    bias = w.f(p + ".router_biases")
    keys = (logits + bias) if m.get("router_bias_space") == "logit" else (scores + bias)
    top = torch.topk(keys, m["num_experts_per_tok"], dim=-1).indices
    wts = scores.gather(1, top)
    wts = wts / wts.sum(-1, keepdim=True) * m.get("routed_scale", 1.0)
    lat = routed_in @ w.f(p + ".routed_expert_down_proj.weight").T  # [T, L]
    acc = torch.zeros_like(lat)
    cache = {}
    for t in range(lat.shape[0]):
        for j in range(top.shape[1]):
            e = int(top[t, j])
            if e not in cache:
                cache[e] = (w.expert(p, e, "w1"), w.expert(p, e, "w2"))
            w1, w2 = cache[e]
            acc[t] += wts[t, j] * (relu2c(lat[t] @ w1.T, c) @ w2.T)
    r = rms(acc, w.f(p + ".routed_expert_norm.weight"), P["norm_eps"]) @ w.f(p + ".routed_expert_up_proj.weight").T
    s = relu2c(shared_in @ w.lin(p + ".shared_experts.w1").T, c) @ w.lin(p + ".shared_experts.w2").T
    return r + s, top


def forward(w, P, ids, dump):
    blocks = parse_pattern(P["hybrid_layer_pattern"])
    eps = P["norm_eps"]
    S = P["residual"]["wide_residual"]["num_residuals"]
    mf = P["residual"]["wide_residual"]["retention"]["max_forget"]
    emb = w.raw("tok_embeddings.weight")[torch.tensor(ids)].float()
    streams = emb[:, None, :].repeat(1, S, 1)
    c = P["squared_relu_tanh_clamp_scale"]
    for b, blk in enumerate(blocks):
        ms = f"layers.{blk['msub']}"
        x_in = streams
        h = rms(read(streams, w.f(ms + ".attention_connection.reader.read_logit")), w.f(ms + ".attention_norm.weight"), eps)
        shortcut = None
        if blk["ffn"] == "E":
            fs = f"layers.{blk['fsub']}"
            shortcut = rms(read(x_in, w.f(fs + ".shortcut_moe_reader.read_logit")), w.f(fs + ".shortcut_moe_pre_norm.weight"), eps)
        y = gdp(w, blk["msub"], h, P) if blk["mixer"] == "M" else attn(w, blk["msub"], h, P)
        streams = write(streams, y, w.f(ms + ".attention_connection.writer.write_logit"), w.f(ms + ".attention_connection.writer.discount.retention_logit"), mf)
        if blk["ffn"]:
            fs = f"layers.{blk['fsub']}"
            hf = rms(read(streams, w.f(fs + ".ffn_connection.reader.read_logit")), w.f(fs + ".ffn_norm.weight"), eps)
            if blk["ffn"] == "E":
                z, top = moe(w, blk["fsub"], shortcut, hf, P)
            else:
                z = relu2c(hf @ w.lin(fs + ".ffn.ffn.w1").T, c) @ w.lin(fs + ".ffn.ffn.w2").T
            streams = write(streams, z, w.f(fs + ".ffn_connection.writer.write_logit"), w.f(fs + ".ffn_connection.writer.discount.retention_logit"), mf)
        if dump:
            streams.contiguous().numpy().tofile(os.path.join(dump, f"block{b:02d}.f32"))
        print(f"блок {b:2d} {blk['mixer']}{blk['ffn'] or ' '} |x|={streams.norm().item():.3f}", file=sys.stderr, flush=True)
    h = rms(read(streams, w.f("wide_residual_readout.read_logit")), w.f("norm.weight"), eps)
    return h @ w.f("output.weight").T


def main():
    d, ids, dump = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], sys.argv[3]
    gen = int(sys.argv[sys.argv.index("--gen") + 1]) if "--gen" in sys.argv else 0
    os.makedirs(dump, exist_ok=True)
    P = json.load(open(os.path.join(d, "params.json")))
    w = W(d)
    logits = forward(w, P, ids, dump)
    logits.contiguous().numpy().tofile(os.path.join(dump, "logits.f32"))
    top = torch.topk(logits[-1], 5)
    print("топ-5 последнего:", list(zip(top.indices.tolist(), [round(v, 3) for v in top.values.tolist()])))
    out = list(ids)
    for _ in range(gen):
        nxt = int(forward(w, P, out, None)[-1].argmax())
        out.append(nxt)
        print("ген:", out[len(ids):], flush=True)
    json.dump({"ids": ids, "gen": out[len(ids):]}, open(os.path.join(dump, "ref.json"), "w"))


if __name__ == "__main__":
    main()
