"""Эталон Kandinsky 6.0 Video SR (diffusers, BF16 на карте) с выгрузкой стадий.

    python vsr_ref.py <HF-каталог> <кадры/*.png> <out.safetensors> [масштаб=2] [зерно=1137]

Пишет: video (вход [-1,1]), enc (латент LQ), lq0 (латент первой плитки после
увеличителя), x_in{i}/t{i}/v{i} (вход, время и выход DiT на шаге i), x{i} (латент
после шага i), dec0 (декод первой плитки), out (итог [-1,1] до округления).
"""
import glob
import sys

import torch
from PIL import Image
from safetensors.torch import save_file

from diffusers import Kandinsky6SRPipeline
import diffusers.models.autoencoders.autoencoder_kandinsky6_sr as _vae_mod

# torch на sm_120 выбирает для больших conv3d BF16 алгоритм с буфером ~24 ГБ;
# собственная нарезка модуля по времени (с переносом края ядра) даёт тот же результат.
_vae_mod.CONV_CHUNK_ELEMENTS = 300_000_000

root, frames_glob, out_p = sys.argv[1:4]
scale = float(sys.argv[4]) if len(sys.argv) > 4 else 2.0
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 1137
frames = [Image.open(p).convert("RGB") for p in sorted(glob.glob(frames_glob))]

pipe = Kandinsky6SRPipeline.from_pretrained(root, torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()
d = {}
calls = {"t": 0, "s": 0, "dec": 0, "up": 0}

enc0 = pipe.encode_video
def enc(v):
    d["video"] = v.float().cpu()
    z = enc0(v)
    d["enc"] = z.float().cpu()
    return z
pipe.encode_video = enc

up0 = pipe.latent_upscaler.forward
def up(lat, scale, return_dict=True):
    r = up0(lat, scale=scale, return_dict=return_dict)
    if calls["up"] == 0:
        d["lq_in0"] = lat.float().cpu()
        d["lq0"] = (r[0] if not return_dict else r.sample).float().cpu()
    calls["up"] += 1
    return r
pipe.latent_upscaler.forward = up

tf0 = pipe.transformer.forward
def tf(hidden_states, timestep, return_dict=True):
    r = tf0(hidden_states=hidden_states, timestep=timestep, return_dict=return_dict)
    i = calls["t"]
    if i < 2:
        d[f"x_in{i}"] = hidden_states.float().cpu()
        d[f"t{i}"] = timestep.float().cpu()
        d[f"v{i}"] = (r[0] if not return_dict else r.sample).float().cpu()
    calls["t"] += 1
    return r
pipe.transformer.forward = tf

st0 = pipe.scheduler.step
def st(model_output, timestep, sample, return_dict=True):
    r = st0(model_output, timestep, sample, return_dict=return_dict)
    i = calls["s"]
    if i < 2:
        d[f"x{i}"] = (r[0] if not return_dict else r.prev_sample).float().cpu()
    calls["s"] += 1
    return r
pipe.scheduler.step = st

dec0 = pipe.decode_latents
def dec(z):
    r = dec0(z)
    if calls["dec"] == 0:
        d["dec0"] = r.float().cpu()
    calls["dec"] += 1
    return r
pipe.decode_latents = dec

torch.cuda.synchronize()
import time
t0 = time.time()
out = pipe(video=frames, resolution_scale=scale, num_inference_steps=2,
           generator=torch.Generator("cuda").manual_seed(seed), output_type="pt")
torch.cuda.synchronize()
print(f"оригинал: {time.time() - t0:.2f} с, плиток {calls['dec']}")
d["out"] = out.frames.float().cpu() if hasattr(out, "frames") else out[0].float().cpu()
save_file({k: v.contiguous() for k, v in d.items()}, out_p)
print({k: tuple(v.shape) for k, v in d.items()})
