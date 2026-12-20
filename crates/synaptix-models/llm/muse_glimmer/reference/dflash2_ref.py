"""Эталон одного шага драфтера DFlash-2 Muse Glimmer 1.5 (по SGLang
`models/dflash.py`: DFlashDecoderLayer, DFlashGroupedConv, CandidateSelector)
и сверка с дампом движка (`SYN_DFLASH_DUMP=<каталог>`: ctx.f32 — склейка
tap-слоёв target'а до fc, meta.json, cand.f32 — hidden позиций черновика,
out.json — кандидаты и путь селектора).

    python3 -I dflash2_ref.py <NVFP4-пакет> <драфтер-каталог> <каталог дампа>

Драфтер — NVFP4-assistant (деквант кодов) или BF16-assistant; веса target'а
(эмбеддинг, голова) — из NVFP4-пакета.
"""
import json
import sys

import numpy as np
import torch
from safetensors import safe_open

tgt_dir, drf_dir, dump = sys.argv[1], sys.argv[2], sys.argv[3]
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


class W:
    def __init__(self, d):
        try:
            idx = json.load(open(f"{d}/model.safetensors.index.json"))["weight_map"]
        except FileNotFoundError:
            idx = None
        self.files = {}
        self.idx = idx
        self.d = d
        if idx is None:
            self.one = safe_open(f"{d}/model.safetensors", framework="pt")

    def has(self, k):
        return (k in self.idx) if self.idx is not None else (k in self.one.keys())

    def raw(self, k):
        if self.idx is None:
            return self.one.get_tensor(k)
        f = self.idx[k]
        if f not in self.files:
            self.files[f] = safe_open(f"{self.d}/{f}", framework="pt")
        return self.files[f].get_tensor(k)

    def get(self, base):
        """Вес `base` (без `.weight`) в F32: NVFP4 — деквант."""
        if self.has(f"{base}.weight_scale_2"):
            p = self.raw(f"{base}.weight")
            n, half = p.shape
            w = torch.stack([E2M1[(p & 15).long()], E2M1[(p >> 4).long()]], dim=-1).reshape(n, half * 2)
            sc = self.raw(f"{base}.weight_scale").float().repeat_interleave(16, dim=1)
            return w * sc * self.raw(f"{base}.weight_scale_2").float().reshape(())
        return self.raw(f"{base}.weight").float()

    def t(self, k):
        return self.raw(k).float()


tw, dw = W(tgt_dir), W(drf_dir)
cfg = json.load(open(f"{drf_dir}/config.json"))
dc = cfg["dflash_config"]
H, NH, NKV, HD = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
BS, TAPS, GS = dc["block_size"], dc["conv_kernel_size"], dc["conv_group_size"]
G = H // GS
EPS = cfg["rms_norm_eps"]
THETA = cfg["rope_parameters"]["rope_theta"]
meta = json.load(open(f"{dump}/meta.json"))
m, ctx_pos, anchor = meta["m"], meta["ctx_pos"], meta["anchor"]
assert meta["cache_len"] == 0, "эталон — для первого шага (весь контекст в ctx)"

taps = torch.from_numpy(np.fromfile(f"{dump}/ctx.f32", dtype=np.float32).reshape(m, -1))


def rms(x, w=None):
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
    return y * w if w is not None else y


def rope(x, pos):
    # x [T, heads, HD], половинная раскладка (rotate_half).
    inv = 1.0 / (THETA ** (torch.arange(0, HD, 2, dtype=torch.float64) / HD))
    f = torch.outer(torch.tensor(pos, dtype=torch.float64), inv).float()
    cos, sin = torch.cos(f)[:, None, :], torch.sin(f)[:, None, :]
    x1, x2 = x[..., : HD // 2], x[..., HD // 2 :]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def conv(x, delta, base):
    # x [BS, H], delta [BS, TAPS, G], base [TAPS, H]
    blocks = x.unflatten(-1, (G, GS))
    coef = base.view(1, TAPS, G, GS) + delta.unsqueeze(-1)
    out = coef[:, 0] * blocks
    pos = torch.arange(x.shape[0]) % BS
    for tap in range(1, TAPS):
        sh = torch.nn.functional.pad(blocks[:-tap], (0, 0, 0, 0, tap, 0))
        sh = torch.where((pos >= tap).view(-1, 1, 1), sh, torch.zeros_like(sh))
        out = out + coef[:, tap] * sh
    return out.flatten(-2)


with torch.no_grad():
    ctx = rms(taps @ dw.get("fc").T, dw.t("hidden_norm.weight"))
    emb_w = tw.get("model.language_model.embed_tokens")
    ids = [anchor] + [dc["mask_token_id"]] * (BS - 1)
    x = emb_w[ids]
    del emb_w
    ctx_p = list(range(ctx_pos, ctx_pos + m))
    blk_p = list(range(ctx_pos + m, ctx_pos + m + BS))
    for li in range(cfg["num_hidden_layers"]):
        p = f"layers.{li}"
        h = rms(x, dw.t(f"{p}.input_layernorm.weight"))
        co = (h @ dw.get(f"{p}.attention_conv.kernel_projection").T).reshape(BS, 2, TAPS, G)
        base = dw.t(f"{p}.attention_conv.base_kernel")
        hc = conv(h, co[:, 0], base[0])
        qn, kn = dw.t(f"{p}.self_attn.q_norm.weight"), dw.t(f"{p}.self_attn.k_norm.weight")
        wq, wk, wv, wo = (dw.get(f"{p}.self_attn.{n}") for n in ("q_proj", "k_proj", "v_proj", "o_proj"))
        q = rope(rms((hc @ wq.T).view(BS, NH, HD), qn), blk_p)
        kb = rope(rms((hc @ wk.T).view(BS, NKV, HD), kn), blk_p)
        vb = (hc @ wv.T).view(BS, NKV, HD)
        kc = rope(rms((ctx @ wk.T).view(m, NKV, HD), kn), ctx_p)
        vc = (ctx @ wv.T).view(m, NKV, HD)
        k = torch.cat([kc, kb]).repeat_interleave(NH // NKV, dim=1)
        v = torch.cat([vc, vb]).repeat_interleave(NH // NKV, dim=1)
        att = torch.softmax(torch.einsum("qhd,khd->hqk", q, k) / HD**0.5, dim=-1)
        a = torch.einsum("hqk,khd->qhd", att, v).reshape(BS, NH * HD) @ wo.T
        a = conv(a, co[:, 1], base[1])
        x = x + a
        h2 = rms(x, dw.t(f"{p}.post_attention_layernorm.weight"))
        co = (h2 @ dw.get(f"{p}.mlp_conv.kernel_projection").T).reshape(BS, 2, TAPS, G)
        base = dw.t(f"{p}.mlp_conv.base_kernel")
        h2 = conv(h2, co[:, 0], base[0])
        mo = (torch.nn.functional.silu(h2 @ dw.get(f"{p}.mlp.gate_proj").T) * (h2 @ dw.get(f"{p}.mlp.up_proj").T)) @ dw.get(f"{p}.mlp.down_proj").T
        x = x + conv(mo, co[:, 1], base[1])
    hid = rms(x, dw.t("norm.weight"))[1:]

    ours = torch.from_numpy(np.fromfile(f"{dump}/cand.f32", dtype=np.float32).reshape(BS - 1, H))
    cos = torch.nn.functional.cosine_similarity(ours, hid, dim=-1)
    print(f"hidden позиций черновика: косинус по позициям {[round(c, 4) for c in cos.tolist()]}")

    lm = tw.get("lm_head")
    logits = hid @ lm.T
    del lm
    K = dc["selector_top_k"]
    vals, cid = logits.topk(K, dim=-1)
    pred, succ = dw.t("candidate_selector.predecessor_codebook"), dw.t("candidate_selector.successor_codebook")
    hp = hid @ dw.get("candidate_selector.hidden_projection").T
    path, prev = [], anchor
    for e in range(BS - 1):
        sc = vals[e] + ((pred[prev] * hp[e])[None, :] * succ[cid[e]]).sum(-1)
        prev = int(cid[e][sc.argmax()])
        path.append(prev)
    out = json.load(open(f"{dump}/out.json"))
    print(f"путь эталона: {path}")
    print(f"путь движка:  {out['path']}")
    print(f"argmax эталона: {logits.argmax(-1).tolist()}")
    same = sum(a == b for a, b in zip(path, out["path"]))
    print(f"совпало позиций пути: {same}/{BS - 1}")
