"""Эталон башни зрения Mistral 5 (Pixtral + слияние 2×2 + адаптер) на CPU в F32.

Повторяет vLLM `PixtralForConditionalGeneration._process_image_input`:
`VisionTransformer` (свёртка патча, `ln_pre`, слои с двумерным RoPE в
комплексной форме — соседние пары измерений), `pre_mm_projector_norm`,
`PatchMerger` (блок 2×2, порядок признаков как `F.unfold`) и
`VisionLanguageAdapter` (`w_out(gelu(w_in(x)))`, gelu по флагу
`projector_gelu_tanh_approximate`).

    python mistral5_vision_ref.py <каталог оригинала> <каталог дампа> [--bf16]

Из дампа `mistral5_vision` берутся `pixels.f32` и `meta.json`; признаки
эталона сравниваются с `feats.f32`.
"""

import json
import os
import sys

import torch
import torch.nn.functional as F
from safetensors import safe_open

torch.set_grad_enabled(False)
torch.set_num_threads(os.cpu_count() or 8)

# `--bf16` — счёт в BF16, как башня у vLLM (оценка собственной ошибки BF16).
DT = torch.bfloat16 if "--bf16" in sys.argv else torch.float32

src, dump = sys.argv[1], sys.argv[2]
params = json.load(open(os.path.join(src, "params.json")))
ve = params["vision_encoder"]
meta = json.load(open(os.path.join(dump, "meta.json")))
h_px, w_px = meta["h"], meta["w"]

index = json.load(open(os.path.join(src, "consolidated.safetensors.index.json")))["weight_map"]
handles = {}


def W(name):
    f = index[name]
    if f not in handles:
        handles[f] = safe_open(os.path.join(src, f), "pt")
    t = handles[f].get_tensor(name)
    return t.to(DT)


def rms(x, w, eps=1e-5):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(DT) * w


D = ve["hidden_size"]
NH = ve["num_attention_heads"]
HD = D // NH
P = ve["patch_size"]
M = ve["spatial_merge_size"]

pix = torch.frombuffer(bytearray(open(os.path.join(dump, "pixels.f32"), "rb").read()), dtype=torch.float32).reshape(3, h_px, w_px).to(DT)
gh, gw = h_px // P, w_px // P
x = F.conv2d(pix[None], W("vision_encoder.patch_conv.weight"), stride=P)[0]  # [D, gh, gw]
x = x.flatten(1).T  # [N, D], патчи по строкам
x = rms(x, W("vision_encoder.ln_pre.weight"))

# RoPE 2D: freqs по dim, строки — freqs[::2], столбцы — freqs[1::2].
freqs = 1.0 / (ve["rope_theta"] ** (torch.arange(0, HD, 2).float() / HD))
rr = torch.arange(gh).float()
cc = torch.arange(gw).float()
fh = torch.outer(rr, freqs[::2])
fw = torch.outer(cc, freqs[1::2])
f2 = torch.cat([fh[:, None, :].repeat(1, gw, 1), fw[None, :, :].repeat(gh, 1, 1)], -1).reshape(gh * gw, HD // 2)
cis = torch.polar(torch.ones_like(f2), f2)  # [N, HD/2]


def rope(t):  # [N, NH, HD]
    tc = torch.view_as_complex(t.float().reshape(*t.shape[:-1], -1, 2))
    return torch.view_as_real(tc * cis[:, None, :]).flatten(2).to(DT)


N = gh * gw
for l in range(ve["num_hidden_layers"]):
    p = f"vision_encoder.transformer.layers.{l}"
    hn = rms(x, W(f"{p}.attention_norm.weight"))
    q = (hn @ W(f"{p}.attention.wq.weight").T).reshape(N, NH, HD)
    k = (hn @ W(f"{p}.attention.wk.weight").T).reshape(N, NH, HD)
    v = (hn @ W(f"{p}.attention.wv.weight").T).reshape(N, NH, HD)
    q, k = rope(q), rope(k)
    o = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1))  # [NH, N, HD]
    o = o.transpose(0, 1).reshape(N, D)
    x = x + o @ W(f"{p}.attention.wo.weight").T
    hn = rms(x, W(f"{p}.ffn_norm.weight"))
    a = F.silu(hn @ W(f"{p}.feed_forward.w1.weight").T) * (hn @ W(f"{p}.feed_forward.w3.weight").T)
    x = x + a @ W(f"{p}.feed_forward.w2.weight").T
    if l % 10 == 9:
        print(f"слой {l + 1}: |x| {x.norm(dim=-1).mean():.3f}", flush=True)

if ve.get("add_pre_mm_projector_layer_norm"):
    x = rms(x, W("pre_mm_projector_norm.weight"))
if ve.get("mm_projector_id") == "patch_merge":
    g = x.T.reshape(D, gh, gw)[None]
    g = F.unfold(g, kernel_size=M, stride=M)[0].T  # [N/M², D·M²]
    x = g @ W("patch_merger.merging_layer.weight").T
a = x @ W("vision_language_adapter.w_in.weight").T
a = F.gelu(a, approximate="tanh" if ve.get("projector_gelu_tanh_approximate") else "none")
ref = a @ W("vision_language_adapter.w_out.weight").T

ours = torch.frombuffer(bytearray(open(os.path.join(dump, "feats.f32"), "rb").read()), dtype=torch.float32).reshape(ref.shape)
ref = ref.float()
rel = (ours - ref).norm() / ref.norm()
cos = F.cosine_similarity(ours, ref, dim=-1)
bad = (cos < 0.9).nonzero().flatten().tolist()
if bad:
    print("строки с косинусом < 0,9:", bad[:20], "нормы эталона", [round(float(ref[i].norm()), 1) for i in bad[:5]], "средняя", round(float(ref.norm(dim=-1).mean()), 1))
torch.save(ref, os.path.join(dump, "ref_bf16.pt" if DT == torch.bfloat16 else "ref_f32.pt"))
print(f"признаки {tuple(ref.shape)}: отн. ошибка {rel:.4%}, косинус строк мин {cos.min():.5f} сред {cos.mean():.5f}")
