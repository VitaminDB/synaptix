"""Эталон зрения Muse Glimmer 1.5: препроцессинг transformers и башня с
проектором на BF16-весах, сверка с дампом `examples/muse_vision_dump.rs`.

Установленный transformers знает только 1.0, а у 1.5 таблица позиций
читается сеткой `ij` (`use_ij_pos_encoding`): обёртка над функцией
интерполяции возвращает ей исходный порядок (h, w), как в vLLM/HF-PR 1.5.

    python3 -I muse15_vision_ref.py <BF16-каталог> <картинка> <каталог дампа>
"""
import json
import sys

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from transformers import AutoProcessor
import transformers.models.muse_glimmer.modeling_muse_glimmer as mm

src, image, dump = sys.argv[1], sys.argv[2], sys.argv[3]
cfg_all = json.load(open(f"{src}/config.json"))
IJ = cfg_all["vision_config"].get("use_ij_pos_encoding", False) and not __import__("os").environ.get("MUSE_REF_XY")

orig = mm.get_vision_interpolation_indices_and_weights


def ij_interp(grid_thw, *a, **k):
    # Модель 1.0 зовёт с grid_thw[:, [0, 2, 1]]; для 1.5 — исходный порядок.
    return orig(grid_thw[:, [0, 2, 1]] if IJ else grid_thw, *a, **k)


mm.get_vision_interpolation_indices_and_weights = ij_interp

config = mm.MuseGlimmerConfig(**cfg_all)
with torch.device("meta"):
    model = mm.MuseGlimmerForConditionalGeneration(config)
idx = json.load(open(f"{src}/model.safetensors.index.json"))["weight_map"]
want = {k: v for k, v in idx.items() if k.startswith("model.vision") or k.startswith("model.perception")}
handles = {}
state = {}
for k, f in want.items():
    if f not in handles:
        handles[f] = safe_open(f"{src}/{f}", framework="pt")
    state[k] = handles[f].get_tensor(k)
missing = model.load_state_dict(state, strict=False, assign=True)
dev = "cpu"
DT = torch.float32 if __import__("os").environ.get("MUSE_REF_F32") else torch.bfloat16
vt = model.model.vision_tower
for mname, mod in list(vt.named_modules()):
    if type(mod).__name__.endswith("RotaryEmbedding"):
        parent = vt.get_submodule(mname.rsplit(".", 1)[0]) if "." in mname else vt
        setattr(parent, mname.rsplit(".", 1)[-1], type(mod)(config.vision_config))
parts = [model.model.vision_tower, model.model.vision_adapter, model.model.vision_projection]
if hasattr(model.model, "perception_emb_norm"):
    parts.append(model.model.perception_emb_norm)
for p in parts:
    p.to(dev, DT)

meta = json.load(open(f"{dump}/meta.json"))
try:
    proc = AutoProcessor.from_pretrained(src)
    out = proc.image_processor(images=[Image.open(image).convert("RGB")], return_tensors="pt")
    pv, grid = out["pixel_values"], out["image_grid_thw"]
except Exception as e:  # нет torchvision — башня на наших патчах
    print(f"препроцессинг эталона недоступен ({type(e).__name__}): башня на наших патчах", file=sys.stderr)
    grid = torch.tensor([[meta["t"], meta["h"], meta["w"]]])
    pv = torch.from_numpy(np.fromfile(f"{dump}/pixels.f32", dtype=np.float32).reshape(int(grid.prod()), -1))
with torch.no_grad():
    t = model.model.vision_tower(pixel_values=pv.to(dev, DT), grid_thw=grid.to(dev)).last_hidden_state
    f = model.model.vision_projection(model.model.vision_adapter(t))
    if hasattr(model.model, "perception_emb_norm"):
        f = model.model.perception_emb_norm(f)
f = f.float().cpu().numpy()
f.astype(np.float32).tofile(f"{dump}/ref_feats_{'f32' if DT == torch.float32 else 'bf16'}{'_xy' if not IJ else ''}.f32")

print(f"эталон: сетка {grid.tolist()[0]}, признаки {f.shape}; наша сетка {[meta['t'], meta['h'], meta['w']]}, {meta['feats']}")
ours_px = np.fromfile(f"{dump}/pixels.f32", dtype=np.float32)
ref_px = pv.float().numpy().reshape(-1)
if ours_px.size == ref_px.size:
    print(f"пиксели: max|Δ| {np.abs(ours_px - ref_px).max():.4f}, сред. {np.abs(ours_px - ref_px).mean():.5f}")
else:
    print(f"пиксели: размеры {ours_px.size} / {ref_px.size}")
ours = np.fromfile(f"{dump}/feats.f32", dtype=np.float32).reshape(f.shape)
cos = (ours * f).sum() / np.sqrt((ours * ours).sum() * (f * f).sum())
rel = np.linalg.norm(ours - f) / np.linalg.norm(f)
print(f"признаки: косинус {cos:.5f}, отн. ошибка {rel:.4f}")
