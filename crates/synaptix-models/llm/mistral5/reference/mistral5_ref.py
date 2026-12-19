"""Эталон прямого прохода Mistral 5 (Nano) на CPU в F32 по оригиналу.

Повторяет вычисления vLLM `MistralLarge5ForCausalLM` (mistral_large5/nvidia):
широкий остаток на S потоков, GDP (Gated DeltaNet с H шагами Хаусхолдера на
токен — рекуррентная форма), MQA без RoPE (при T <= topk DSA индексатор
выбирает все ключи — плотное внимание), латентный shortcut-MoE с
`clamp·tanh(x/clamp)` → relu², shared-эксперт, плотный FFN.

Веса MXFP8 деквантуются по заводской шкале `qscale_weight` (BF16-вес уже на
сетке), эксперты MXFP4 — из U8 + E8M0 (чётный элемент в младшем полубайте).

    python mistral5_ref.py <каталог оригинала> <ids через запятую> <каталог дампа> [--gen N] [--mxfp8] [--mxfp8-act]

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

MXFP8 = "--mxfp8" in sys.argv
# `--topk N` — свой порог top-k индексатора DSA (сверка разреженного пути).
TOPK = int(sys.argv[sys.argv.index("--topk") + 1]) if "--topk" in sys.argv else None
# `--blocks N` — только первые N блоков (быстрая сверка начала).
STOP = int(sys.argv[sys.argv.index("--blocks") + 1]) if "--blocks" in sys.argv else None
# Вход MXFP8-проекций тоже в MXFP8 (динамически, блок 32, шкала 2^⌈log2(amax/448)⌉) — как vLLM.
MXFP8_ACT = "--mxfp8-act" in sys.argv


def q_act(x):
    t, k = x.shape
    xb = x.reshape(t, k // 32, 32)
    amax = xb.abs().amax(-1, keepdim=True).clamp_min(1e-30)
    s = torch.pow(2.0, torch.ceil(torch.log2(amax / 448.0)))
    return ((xb / s).clamp(-448, 448).to(torch.float8_e4m3fn).float() * s).reshape(t, k)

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

    def mm(self, x, name):
        """`x @ Wᵀ`; с `--mxfp8-act` вход MXFP8-проекции квантуется."""
        if MXFP8_ACT and self.has(name + ".qscale_weight"):
            x = q_act(x)
        return x @ self.lin(name).T

    def lin(self, name):
        """Матрица [N, K] в F32. С `--mxfp8` вес с заводской шкалой
        `qscale_weight` округляется в e4m3 по ней (как vLLM при загрузке)."""
        w = self.f(name + ".weight")
        if MXFP8 and self.has(name + ".qscale_weight"):
            s = self.f(name + ".qscale_weight")
            n, k = w.shape
            q = (w.view(n, k // 32, 32) / s.unsqueeze(-1)).to(torch.float8_e4m3fn).float()
            w = (q * s.unsqueeze(-1)).view(n, k)
        return w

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
    q = w.mm(x, p + ".wq")
    k = w.mm(x, p + ".wk")
    v = w.mm(x, p + ".wv")
    z = w.mm(x, p + ".wo_gate")
    decay = w.mm(x, p + ".w_decay")  # [T, H]
    beta = torch.sigmoid(w.mm(x, p + ".w_beta")).reshape(T, H, NH)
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
    return w.mm(o, p + ".wo")


def attn(w, sub, x, P):
    p = f"layers.{sub}.attention"
    T = x.shape[0]
    nh, hd = P["n_heads"], P["head_dim"]
    q = (w.mm(x, p + ".wq")).reshape(T, nh, hd)
    k = w.mm(x, p + ".wk")  # [T, hd]
    v = w.mm(x, p + ".wv")
    if DUMP_DIR:
        for n_, t_ in [("h", x), ("q", q), ("k", k), ("v", v)]:
            t_.contiguous().numpy().tofile(os.path.join(DUMP_DIR, f"{sub:02d}_attn_{n_}.f32"))
    dsa = P.get("dsa") or {}
    topk = TOPK or dsa.get("topk") or T
    sc = torch.einsum("thd,sd->ths", q, k) * hd**-0.5
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
    if T > topk and w.has(p + ".indexer.wk.weight"):
        # Индексатор DSA: score = Σ_h w_h·relu(q_h·k_s), внимание — по top-k.
        i = p + ".indexer"
        eps = dsa.get("norm_eps", 1e-6)
        nh_i, hd_i = dsa["n_heads"], dsa["head_dim"]
        qn = layernorm(x, w.f(i + ".q_input_norm.weight"), w.f(i + ".q_input_norm.bias"), eps)
        qi = w.mm(qn, i + ".wq_b").reshape(T, nh_i, hd_i)
        ki = layernorm(x @ w.f(i + ".wk.weight").T, w.f(i + ".k_norm.weight"), w.f(i + ".k_norm.bias"), eps)
        wi = (x @ w.f(i + ".weights_proj.weight").T) * (hd_i**-0.5 * nh_i**-0.5)
        score = torch.einsum("th,ths->ts", wi, torch.relu(torch.einsum("thc,sc->ths", qi, ki)))
        score = score.masked_fill(mask, float("-inf"))
        keep = torch.zeros(T, T, dtype=torch.bool)
        for t in range(T):
            n = min(topk, t + 1)
            keep[t, torch.topk(score[t, : t + 1], n).indices] = True
        mask = mask | ~keep
    sc = sc.masked_fill(mask[:, None, :], float("-inf"))
    o = torch.einsum("ths,sd->thd", torch.softmax(sc, -1), v).reshape(T, nh * hd)
    if DUMP_DIR:
        o.contiguous().numpy().tofile(os.path.join(DUMP_DIR, f"{sub:02d}_attn_o.f32"))
    return w.mm(o, p + ".wo")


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
    s = w.mm(relu2c(w.mm(shared_in, p + ".shared_experts.w1"), c), p + ".shared_experts.w2")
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
        if STOP is not None and b >= STOP:
            break
        ms = f"layers.{blk['msub']}"
        x_in = streams
        h = rms(read(streams, w.f(ms + ".attention_connection.reader.read_logit")), w.f(ms + ".attention_norm.weight"), eps)
        shortcut = None
        # Shortcut-MoE: веса MoE и порт FFN — при подслое смесителя (подслой E пуст).
        fsub = blk["msub"] if blk["ffn"] == "E" else blk["fsub"]
        if blk["ffn"] == "E":
            fs = f"layers.{fsub}"
            shortcut = rms(read(x_in, w.f(fs + ".shortcut_moe_reader.read_logit")), w.f(fs + ".shortcut_moe_pre_norm.weight"), eps)
        y = gdp(w, blk["msub"], h, P) if blk["mixer"] == "M" else attn(w, blk["msub"], h, P)
        if dump:
            y.contiguous().numpy().tofile(os.path.join(dump, f"b{b:02d}_mixer.f32"))
        streams = write(streams, y, w.f(ms + ".attention_connection.writer.write_logit"), w.f(ms + ".attention_connection.writer.discount.retention_logit"), mf)
        if blk["ffn"]:
            fs = f"layers.{fsub}"
            hf = rms(read(streams, w.f(fs + ".ffn_connection.reader.read_logit")), w.f(fs + ".ffn_norm.weight"), eps)
            if blk["ffn"] == "E":
                z, top = moe(w, fsub, shortcut, hf, P)
            else:
                a1 = w.mm(hf, fs + ".ffn.ffn.w1")
                z = w.mm(relu2c(a1, c), fs + ".ffn.ffn.w2")
                if dump:
                    hf.contiguous().numpy().tofile(os.path.join(dump, f"b{b:02d}_ffn_in.f32"))
                    a1.contiguous().numpy().tofile(os.path.join(dump, f"b{b:02d}_ffn_w1.f32"))
                    z.contiguous().numpy().tofile(os.path.join(dump, f"b{b:02d}_ffn.f32"))
            streams = write(streams, z, w.f(fs + ".ffn_connection.writer.write_logit"), w.f(fs + ".ffn_connection.writer.discount.retention_logit"), mf)
        if dump:
            streams.contiguous().numpy().tofile(os.path.join(dump, f"block{b:02d}.f32"))
        print(f"блок {b:2d} {blk['mixer']}{blk['ffn'] or ' '} |x|={streams.norm().item():.3f}", file=sys.stderr, flush=True)
    h = rms(read(streams, w.f("wide_residual_readout.read_logit")), w.f("norm.weight"), eps)
    return h @ w.f("output.weight").T


DUMP_DIR = None


def main():
    global DUMP_DIR
    d, ids, dump = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], sys.argv[3]
    DUMP_DIR = dump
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
