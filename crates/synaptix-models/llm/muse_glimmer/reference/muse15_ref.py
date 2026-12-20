"""Эталон логитов Muse Glimmer 1.5 на заводских кодах NVFP4.

`MUSE_REF_ACTQ`: `none` (по умолчанию) — активации BF16; `mlp` — входы MLP
квантуются NVFP4 с шкалой на токен (рецепт завода, QAT); `all` — входы всех
линейных слоёв и головы, с общей шкалой на кусок (как в движке: максимум → 64).

transformers `MuseGlimmerTextModel` (тот же текстовый блок, что у 1.0) с
весами, деквантованными из ModelOpt NVFP4-пакета: W = e2m1 · e4m3 · scale_2
(в F32, затем BF16). Активации — BF16 без кванта (как у W4A16; у MLP пакета
W4A4 — отсюда небольшое расхождение с движком). Пишет файл в формате
`synaptix_llm_common::logit_eval` (log-softmax F16 по позициям) — сравнение:
`decoder_kl <бандл> <текст> --ref <файл> [токенов]`.

    python3 -I muse15_ref.py <NVFP4-каталог> <текст.txt> <выход.bin> [токенов]
"""
import json
import struct
import sys
import time

import torch
from safetensors import safe_open
from transformers import AutoTokenizer
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextModel

src, text_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
limit = int(sys.argv[4]) if len(sys.argv) > 4 else 128
torch.set_num_threads(max(1, torch.get_num_threads()))

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


FP4_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def e4m3(x):
    return x.to(torch.float8_e4m3fn).to(torch.float32)


def e2m1(x):
    a = x.abs()
    idx = torch.bucketize(a, (FP4_GRID[1:] + FP4_GRID[:-1]) / 2, right=False)
    # Ровно посередине — к чётному коду (RTNE): bucketize(right=False) берёт нижний.
    q = FP4_GRID[idx]
    return torch.sign(x) * q


def fake_nvfp4(x, per_token):
    """Квант активации NVFP4 (блок 16, e4m3-шкала) и обратно, F32."""
    shp = x.shape
    xf = x.float().reshape(-1, shp[-1])
    if per_token:
        g = 2688.0 / xf.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    else:
        g = 64.0 / xf.abs().amax().clamp(min=1e-12)
    xs = xf * g
    b = xs.reshape(xs.shape[0], -1, 16)
    sc = e4m3((b.abs().amax(dim=2, keepdim=True) / 6.0).clamp(max=448.0))
    q = torch.where(sc > 0, e2m1(b / sc.clamp(min=1e-30)) * sc, torch.zeros_like(b))
    return (q.reshape(xf.shape) / g).reshape(shp).to(x.dtype)


ACTQ = __import__("os").environ.get("MUSE_REF_ACTQ", "none")


def dequant(packed, scale, s2):
    n, half = packed.shape
    lo = E2M1[(packed & 15).long()]
    hi = E2M1[(packed >> 4).long()]
    w = torch.stack([lo, hi], dim=-1).reshape(n, half * 2)
    sc = scale.to(torch.float32).repeat_interleave(16, dim=1)
    return (w * sc * s2.to(torch.float32).reshape(())).to(torch.bfloat16)


cfg_all = json.load(open(f"{src}/config.json"))
tc = cfg_all["text_config"]
cfg = MuseGlimmerTextConfig(**tc)
cfg._attn_implementation = "sdpa"
with torch.device("meta"):
    model = MuseGlimmerTextModel(cfg)
idx = json.load(open(f"{src}/model.safetensors.index.json"))["weight_map"]
files = sorted(set(idx.values()))
handles = {f: safe_open(f"{src}/{f}", framework="pt") for f in files}


def get(name):
    return handles[idx[name]].get_tensor(name)


t0 = time.time()
state = {}
lm_head = None
for name in model.state_dict().keys():
    key = f"model.language_model.{name}"
    base = key[: -len(".weight")] if key.endswith(".weight") else None
    if base and f"{base}.weight_scale_2" in idx:
        state[name] = dequant(get(key), get(f"{base}.weight_scale"), get(f"{base}.weight_scale_2"))
    else:
        state[name] = get(key).to(torch.bfloat16)
lm_head = dequant(get("lm_head.weight"), get("lm_head.weight_scale"), get("lm_head.weight_scale_2"))
model.load_state_dict(state, assign=True)
# Непостоянные буферы (inv_freq RoPE) остались на meta — пересоздать на CPU.
for mname, mod in list(model.named_modules()):
    if type(mod).__name__.endswith("RotaryEmbedding"):
        parent = model.get_submodule(mname.rsplit(".", 1)[0]) if "." in mname else model
        setattr(parent, mname.rsplit(".", 1)[-1], type(mod)(cfg))
model = model.to(torch.bfloat16).eval()
del state
if ACTQ != "none":
    for mname, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        if ACTQ == "mlp" and ".mlp." not in mname:
            continue
        per_token = ACTQ == "mlp"
        mod.register_forward_pre_hook(lambda m, a, pt=per_token: (fake_nvfp4(a[0], pt),))
    print(f"квант активаций: {ACTQ}", file=sys.stderr)
print(f"веса {time.time() - t0:.0f} с", file=sys.stderr)

tok = AutoTokenizer.from_pretrained(src)
ids = tok(open(text_path, encoding="utf-8").read(), add_special_tokens=True)["input_ids"][:limit]
print(f"токенов {len(ids)}", file=sys.stderr)
t0 = time.time()
with torch.no_grad():
    h = model(input_ids=torch.tensor([ids])).last_hidden_state[0]
    hh = fake_nvfp4(h, False) if ACTQ == "all" else h
    logits = (hh.float() @ lm_head.float().T)
    T = tc["final_logit_softcapping"]
    logits = T * torch.tanh(logits * tc["output_multiplier"] / T)
    lp = torch.log_softmax(logits, dim=-1)
print(f"прогон {time.time() - t0:.0f} с", file=sys.stderr)
with open(out_path, "wb") as f:
    f.write(struct.pack("<QQ", len(ids), lp.shape[1]))
    f.write(struct.pack(f"<{len(ids)}I", *ids))
    f.write(lp.to(torch.float16).numpy().tobytes())
nll = -sum(lp[i, ids[i + 1]].item() for i in range(len(ids) - 1)) / (len(ids) - 1)
print(f"эталон {len(ids)} позиций → {out_path}; перплексия {torch.exp(torch.tensor(nll)).item():.4f}")
