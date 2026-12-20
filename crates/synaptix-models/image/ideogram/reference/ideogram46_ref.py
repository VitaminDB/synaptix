"""Эталон Ideogram 4.6 dev на CPU по исходникам `ideogram-oss/ideogram4.6`.

Код модели берётся из клона репозитория (`IDEOGRAM_SRC` — путь к его `src`,
`git clone https://github.com/ideogram-oss/ideogram4.6`); пакет `ideogram4`
подключается без `__init__` (тот тянет bitsandbytes, cv2 и сеть). Запуск —
`python3 -P` (не `-I`: einops и PIL стоят в пользовательском site).

    python3 -P ideogram46_ref.py text <модель> <промпт> <edit 0|1> <выход.safetensors>
        признаки 13 слоёв Qwen3-VL [L, 53248] (F32) и id токенов
    python3 -P ideogram46_ref.py dit <модель> <входы.safetensors> <выход.safetensors> [шагов]
        входы: text [Lt,53248], noise [Lo,128], refs [Lr,512] (необяз.),
        grids [n,2] (необяз.), size [2] = (w, h); выход: v0 — скорость
        первого шага, latent — латент после `шагов` (по умолчанию все 12)
    python3 -P ideogram46_ref.py vae <модель> <картинка.png> <выход.safetensors>
        токены референса [N,512] и сетка (gh, gw); стороны кратны 32
    python3 -P ideogram46_ref.py decode <модель> <латент.safetensors> <выход.png>
        латент [1, gh, gw, 128] → картинка
"""
import json
import os
import sys
import types

import torch
from safetensors.torch import load_file, save_file

SRC = os.environ.get("IDEOGRAM_SRC")
if not SRC:
    sys.exit("IDEOGRAM_SRC: путь к src клона ideogram4.6")
pkg = types.ModuleType("ideogram4")
pkg.__path__ = [os.path.join(SRC, "ideogram4")]
sys.modules["ideogram4"] = pkg

from ideogram4.constants import (  # noqa: E402
    IMAGE_POSITION_OFFSET,
    QWEN3_VL_ACTIVATION_LAYERS,
)
from ideogram4.latent_norm import get_latent_norm  # noqa: E402
from ideogram4.modeling_ideogram4_6 import Ideogram4_6Config, Ideogram4_6Transformer  # noqa: E402
from ideogram4.scheduler import get_schedule_for_resolution, make_step_intervals  # noqa: E402

DT = torch.bfloat16
torch.set_num_threads(os.cpu_count() or 8)


def shards(d):
    idx = os.path.join(d, "diffusion_pytorch_model.safetensors.index.json")
    if os.path.exists(idx):
        files = sorted(set(json.load(open(idx))["weight_map"].values()))
        sd = {}
        for f in files:
            sd.update(load_file(os.path.join(d, f)))
        return sd
    return load_file(os.path.join(d, "diffusion_pytorch_model.safetensors"))


def cmd_text(model, prompt, edit, out):
    from transformers import AutoTokenizer, Qwen3VLModel
    from transformers.masking_utils import create_causal_mask

    tok = AutoTokenizer.from_pretrained(os.path.join(model, "tokenizer"))
    text = f"<|im_start|>user\n{prompt}<|im_end|>\n"
    if not edit:
        text += "<|im_start|>assistant\n"
    ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
    te = Qwen3VLModel.from_pretrained(os.path.join(model, "text_encoder"), dtype=DT, use_kernels=False).eval()
    lm = te.language_model
    with torch.no_grad():
        emb = lm.embed_tokens(ids)
        L = ids.shape[1]
        pos = torch.arange(L)[None]
        pos4 = pos[None].expand(4, 1, L)
        mask = create_causal_mask(
            config=lm.config, inputs_embeds=emb, attention_mask=torch.ones(1, L, dtype=torch.long),
            cache=None, position_ids=pos4[0],
        )
        pe = lm.rotary_emb(emb, pos4[1:])
        caps = {}
        h = emb
        for i, layer in enumerate(lm.layers):
            h = layer(h, attention_mask=mask, position_ids=pos4[0], position_embeddings=pe)
            if i in QWEN3_VL_ACTIVATION_LAYERS:
                caps[i] = h
        st = torch.stack([caps[i] for i in QWEN3_VL_ACTIVATION_LAYERS], 0)  # [13,1,L,H]
        feats = st.permute(1, 2, 3, 0).reshape(1, L, -1)[0].float()
    save_file({"features": feats.contiguous(), "ids": ids[0].to(torch.int64)}, out)
    print(f"text: {L} токенов → {tuple(feats.shape)}")


def ref_positions(grids, start):
    blocks, nxt = [], 0
    for gh, gw in grids:
        off = nxt + 1
        h = torch.arange(gh).view(-1, 1).expand(gh, gw).reshape(-1)
        w = torch.arange(gw).view(1, -1).expand(gh, gw).reshape(-1)
        blocks.append(torch.stack([torch.zeros_like(h), h, w], 1) + off)
        nxt = off + max(gh, gw)
    p = torch.cat(blocks, 0)
    return p - int(p.min()) + start


def build_transformer(model):
    cfg = Ideogram4_6Config()
    m = Ideogram4_6Transformer(cfg)
    inv = m.rotary_emb.inv_freq.clone()
    sd = shards(os.path.join(model, "transformer"))
    conv = {}
    qkv = {}
    for k, v in sd.items():
        for part in ("to_q", "to_k", "to_v"):
            suf = f".attention.{part}.weight"
            if k.endswith(suf):
                qkv.setdefault(k[: -len(suf)], {})[part] = v
                break
        else:
            if k.endswith(".attention.to_out.0.weight"):
                conv[k[: -len(".to_out.0.weight")] + ".o.weight"] = v
            else:
                conv[k] = v
    for base, p in qkv.items():
        conv[base + ".attention.qkv.weight"] = torch.cat([p["to_q"], p["to_k"], p["to_v"]], 0)
    m.load_state_dict(conv)
    m = m.to(DT).eval()
    m.rotary_emb.inv_freq = inv
    return m


def cmd_dit(model, inp, out, steps=None):
    d = load_file(inp)
    text = d["text"].float()
    noise = d["noise"].float()
    w, h = [int(x) for x in d["size"].tolist()]
    refs = d.get("refs")
    grids = [tuple(int(x) for x in g) for g in d["grids"].tolist()] if "grids" in d else []
    lt, lo = text.shape[0], noise.shape[0]
    lr = 0 if refs is None else refs.shape[0]
    gh, gw = h // 16, w // 16
    assert gh * gw == lo
    L = lt + lr + lo
    pos = torch.zeros(L, 3, dtype=torch.long)
    tp = torch.arange(lt)
    pos[:lt] = torch.stack([tp, tp, tp], 1)
    if lr:
        pos[lt:lt + lr] = ref_positions(grids, lt)
    hh = torch.arange(gh).view(-1, 1).expand(gh, gw).reshape(-1)
    ww = torch.arange(gw).view(1, -1).expand(gh, gw).reshape(-1)
    pos[lt + lr:] = torch.stack([torch.zeros_like(hh), hh, ww], 1) + IMAGE_POSITION_OFFSET
    ind = torch.full((1, L), 2, dtype=torch.long)
    ind[0, :lt] = 3
    ind[0, lt:lt + lr] = 5
    llm = torch.zeros(1, L, text.shape[1])
    llm[0, :lt] = text
    ref_lat = torch.zeros(1, L, 512)
    if lr:
        ref_lat[0, lt:lt + lr] = refs.float()
    seg = torch.ones(1, L, dtype=torch.long)

    m = build_transformer(model)
    sched = get_schedule_for_resolution((h, w), known_mean=1.25, std=2.25, alpha=0.25)
    n = 12
    iv = make_step_intervals(n)
    z = noise[None].clone()
    pad = torch.zeros(1, lt + lr, 128)
    res = {}
    todo = n if steps is None else steps
    with torch.no_grad():
        for k, i in enumerate(range(n - 1, n - 1 - todo, -1)):
            t = float(sched(iv[i + 1].unsqueeze(0)).item())
            s = float(sched(iv[i].unsqueeze(0)).item())
            o = m(llm_features=llm, x=torch.cat([pad, z], 1), ref_latents=ref_lat, t=torch.tensor([t]),
                  position_ids=pos[None], segment_ids=seg, indicator=ind)
            v = o[:, lt + lr:]
            if k == 0:
                res["v0"] = v[0].contiguous()
            z = z + v * (s - t)
            print(f"шаг {k + 1}/{todo}: t={t:.6f} s={s:.6f}", flush=True)
    res["latent"] = z.reshape(1, gh, gw, 128).contiguous()
    save_file(res, out)


def load_ae(model):
    from ideogram4.autoencoder import AutoEncoder, AutoEncoderParams, convert_diffusers_state_dict

    ae = AutoEncoder(AutoEncoderParams())
    ae.load_state_dict(convert_diffusers_state_dict(load_file(os.path.join(model, "vae", "diffusion_pytorch_model.safetensors"))))
    return ae.float().eval()


def cmd_vae(model, png, out):
    from PIL import Image

    ae = load_ae(model)
    img = Image.open(png).convert("RGB")
    W, H = img.size
    assert W % 32 == 0 and H % 32 == 0, "стороны должны быть кратны 32"
    x = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8).view(H, W, 3).permute(2, 0, 1)[None].float() / 127.5 - 1
    shift, scale = get_latent_norm()
    with torch.no_grad():
        z = ae.encoder(x)[:, :32]
        p = 2
        sh = shift.view(p, p, 32).permute(2, 0, 1)
        sc = scale.view(p, p, 32).permute(2, 0, 1)
        lh, lw = z.shape[2:]
        z = (z - sh.repeat(1, lh // p, lw // p)) / sc.repeat(1, lh // p, lw // p)
        gh, gw = lh // 4, lw // 4
        tok = z.view(1, 32, gh, 4, gw, 4).permute(0, 2, 4, 3, 5, 1).reshape(gh * gw, 512)
    save_file({"tokens": tok.contiguous(), "grid": torch.tensor([gh, gw], dtype=torch.int64)}, out)
    print(f"vae: {W}×{H} → {tuple(tok.shape)}")


def cmd_decode(model, lat, png):
    from PIL import Image

    ae = load_ae(model)
    z = load_file(lat)["latent"].float()
    _, gh, gw, k = z.shape
    shift, scale = get_latent_norm()
    with torch.no_grad():
        z = z.reshape(1, gh * gw, k) * scale + shift
        z = z.view(1, gh, gw, 2, 2, 32).permute(0, 5, 1, 3, 2, 4).contiguous().view(1, 32, gh * 2, gw * 2)
        img = ae.decoder(z).float().clamp(-1, 1)
    arr = ((img + 1) * 127.5).round().to(torch.uint8)[0].permute(1, 2, 0).numpy()
    Image.fromarray(arr).save(png)
    print(f"decode → {png}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    if a[0] == "text":
        cmd_text(a[1], a[2], a[3] == "1", a[4])
    elif a[0] == "dit":
        cmd_dit(a[1], a[2], a[3], int(a[4]) if len(a) > 4 else None)
    elif a[0] == "vae":
        cmd_vae(a[1], a[2], a[3])
    elif a[0] == "decode":
        cmd_decode(a[1], a[2], a[3])
    else:
        sys.exit(__doc__)
