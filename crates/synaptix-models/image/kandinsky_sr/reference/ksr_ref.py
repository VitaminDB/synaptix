"""Эталон Kandinsky ImageSR 2.0 на CPU в F32 для сверки порта.

    python ksr_ref.py <HF-каталог> <путь к kandinsky_image_sr> <dump.safetensors> <вход.png> [множитель]

Читает выгрузку `ksr_dump` (pixels, lq, v, out, t) и считает то же оригинальным
кодом: бикубику torch по входу, VAE-энкодер по нашим pixels, DiT по нашему lq,
декодер по lq − t·v эталона. Каждая стадия берёт вход порта, поэтому
расхождения не накапливаются.
"""

import json
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file

root, pkg, dump_p, img_p = sys.argv[1:5]
factor = int(sys.argv[5]) if len(sys.argv) > 5 else 4
sys.path.insert(0, pkg)
from kandinsky_image_sr.baked_transformer import KandinskyImageSRBakedTransformer3DModel  # noqa: E402
from diffusers import AutoencoderKL  # noqa: E402

torch.set_grad_enabled(False)
d = load_file(dump_p)
t = float(d["t"][0])


def cmp(name, a, b):
    a, b = a.double().flatten(), b.double().flatten()
    cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
    print(f"{name:8s} cos {cos:.8f}  max|Δ| {(a - b).abs().max().item():.3e}  mean|Δ| {(a - b).abs().mean().item():.3e}")


# 1. Бикубика по входу.
img = Image.open(img_p).convert("RGB")
x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)[None]
tile = d["pixels"].shape[-1]
lq_tile = tile // factor
x = x[:, :, :lq_tile, :lq_tile]
if factor != 1:
    x = F.interpolate(x, size=(tile, tile), mode="bicubic", align_corners=False)
cmp("pixels", d["pixels"], x.clamp(0, 1))

# 2. VAE-энкодер.
vae = AutoencoderKL.from_pretrained(f"{root}/vae", torch_dtype=torch.float32)
lq = vae.encode(d["pixels"] * 2 - 1).latent_dist.mode() * vae.config.scaling_factor
cmp("lq", d["lq"], lq)

# 3. DiT в F32 (веса BF16 → F32; модуляция — запечённые таблицы).
cfg = json.load(open(f"{root}/transformer/config.json"))
cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
model = KandinskyImageSRBakedTransformer3DModel(**cfg)
sd = load_file(f"{root}/transformer/diffusion_pytorch_model.safetensors")
for blk in model.visual_transformer_blocks:
    blk.visual_modulation_table = torch.zeros(len(cfg["baked_timesteps"]), 6 * cfg["model_dim"])
missing, unexpected = model.load_state_dict({k: v.float() for k, v in sd.items()}, strict=False)
print("missing", missing, "unexpected", unexpected)
model = model.float().eval()
ti = torch.tensor([model.baked_timesteps.index(min(model.baked_timesteps, key=lambda b: abs(b - t)))])
hs = d["lq"].permute(0, 2, 3, 1).unsqueeze(1)
time_embed = model.time_embed_table.index_select(0, ti)
ve = model.visual_embeddings(hs)
shape = ve.shape[:-1]
pos = (torch.arange(1), torch.arange(shape[2]), torch.arange(shape[3]))
rope = model.visual_rope_embeddings(shape, pos, (1.0, 1.0, 1.0))
from diffusers.models.transformers.transformer_kandinsky import fractal_flatten, fractal_unflatten  # noqa: E402

ve, rope = fractal_flatten(ve, rope, shape, block_mask=False)
for i, blk in enumerate(model.visual_transformer_blocks):
    ve = blk(ve, time_embed, rope, None, ti)
    if i % 10 == 9:
        print(f"  блок {i + 1}", flush=True)
ve = fractal_unflatten(ve, shape, block_mask=False)
out = model.out_layer(ve, None, time_embed)
v = out.squeeze(1).permute(0, 3, 1, 2)
cmp("v", d["v"], v)

# 4. Декодер по lq − t·v эталона.
z = d["lq"] - t * v
dec = vae.decode(z / vae.config.scaling_factor).sample
dec = (dec.clamp(-1, 1) + 1) * 0.5
cmp("out", d["out"], dec)
print(f"PSNR out: {(10 * torch.log10(1 / ((d['out'] - dec) ** 2).mean())).item():.2f} дБ")
