"""Эталон Unlimited-SVG (baidu/Unlimited-SVG) на CPU для сверки порта.

python -I usvg_ref.py MODEL_DIR IMAGE OUT.safetensors [N_TOKENS] [DTYPE]

Повторяет README модели: альфа → белый фон, ImageOps.pad до 2048×2048 (BICUBIC,
серый 127), затем `infer(base_size=2048, image_size=2048, crop_mode=False)` —
но без `.cuda()`: входы собираются здесь так же, как в `infer`, а генерация
жадная. Выгружает промежуточные точки (картинка, SAM, CLIP, проектор, вход
LLM, логиты префилла) и `N_TOKENS` жадных токенов.
"""
import math
import sys

import torch
from PIL import Image, ImageOps
from safetensors.torch import save_file
from transformers import AutoModel, AutoTokenizer

model_dir, image_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
n_tokens = int(sys.argv[4]) if len(sys.argv) > 4 else 32
dtype = {"f32": torch.float32, "bf16": torch.bfloat16}[sys.argv[5] if len(sys.argv) > 5 else "f32"]
torch.manual_seed(0)
# Эталон на CPU: код модели зовёт .cuda() напрямую.
torch.Tensor.cuda = lambda self, *a, **k: self
torch.set_num_threads(max(1, torch.get_num_threads()))


def flatten_alpha(image):
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


with Image.open(image_path) as im:
    padded = ImageOps.pad(flatten_alpha(ImageOps.exif_transpose(im)), (2048, 2048),
                          method=Image.Resampling.BICUBIC, color=(127, 127, 127))
padded = padded.convert("RGB")
# infer(): ImageOps.pad до image_size с цветом int(0.5·255) = 127 — на 2048 холсте это копия.
padded = ImageOps.pad(padded, (2048, 2048), color=(127, 127, 127))

tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
# В safetensors модели нет метаданных — как в README, state_dict отдаётся явно.
from pathlib import Path
from safetensors.torch import load_file
state = load_file(str(next(Path(model_dir).glob("model*.safetensors"))))
model = AutoModel.from_pretrained(model_dir, trust_remote_code=True, use_safetensors=True,
                                  torch_dtype=dtype, attn_implementation="eager",
                                  low_cpu_mem_usage=False, state_dict=state).eval()
del state
model = model.to(dtype)

x = torch.frombuffer(bytearray(padded.tobytes()), dtype=torch.uint8).view(2048, 2048, 3)
pix = (x.permute(2, 0, 1).float() / 255.0 - 0.5) / 0.5
pix = pix.unsqueeze(0).to(dtype)

image_token_id = 128815
nq = math.ceil((2048 // 16) / 4)
ids = [0] + ([image_token_id] * nq + [image_token_id]) * nq + [image_token_id]
mask = [False] + [True] * (len(ids) - 1)
tail = tok.encode(" SVG:", add_special_tokens=False)
ids += tail
mask += [False] * len(tail)
input_ids = torch.tensor([ids])
seq_mask = torch.tensor([mask])

dump = {"pixels": pix[0].float(), "input_ids": input_ids[0].to(torch.int32)}
m = model.model
hooks = []


def keep(name):
    def h(_mod, _inp, out):
        if name not in dump:
            o = out[0] if isinstance(out, tuple) else out
            dump[name] = o.detach().float().contiguous()
    return h


hooks.append(m.sam_model.patch_embed.register_forward_hook(keep("sam.patch")))
for i in (0, 2, 11):
    hooks.append(m.sam_model.blocks[i].register_forward_hook(keep(f"sam.block{i}")))
hooks.append(m.sam_model.neck.register_forward_hook(keep("sam.neck")))
hooks.append(m.sam_model.register_forward_hook(keep("sam.out")))
hooks.append(m.vision_model.register_forward_hook(keep("clip.out")))
hooks.append(m.projector.register_forward_hook(keep("proj.out")))


def layer0_pre(_mod, args, kwargs):
    hs = kwargs.get("hidden_states", args[0] if args else None)
    if "llm.embeds" not in dump:
        dump["llm.embeds"] = hs[0].detach().float().contiguous()


hooks.append(m.layers[0].register_forward_pre_hook(layer0_pre, with_kwargs=True))
hooks.append(m.layers[0].register_forward_hook(keep("llm.layer0")))
hooks.append(m.layers[1].register_forward_hook(keep("llm.layer1")))
hooks.append(m.layers[11].register_forward_hook(keep("llm.layer11")))

images = [(torch.zeros((1, 3, 2048, 2048), dtype=dtype), pix)]
crop = torch.tensor([[1, 1]], dtype=torch.long)
with torch.no_grad():
    out = model(input_ids=input_ids, images=images, images_seq_mask=seq_mask,
                images_spatial_crop=crop, use_cache=True, return_dict=True)
    logits = out.logits[0, -1].float()
    dump["llm.logits_last"] = logits.contiguous()
    for h in hooks:
        h.remove()
    past = out.past_key_values
    gen = []
    nxt = int(logits.argmax())
    for step in range(n_tokens):
        gen.append(nxt)
        if nxt == 1:
            break
        pos = torch.tensor([[input_ids.shape[1] + step]])
        o = model(input_ids=torch.tensor([[nxt]]), images=images, images_seq_mask=seq_mask,
                  images_spatial_crop=crop, past_key_values=past, position_ids=pos,
                  use_cache=True, return_dict=True)
        past = o.past_key_values
        nxt = int(o.logits[0, -1].float().argmax())
dump["gen"] = torch.tensor(gen, dtype=torch.int32)
save_file({k: v.contiguous() for k, v in dump.items()}, out_path)
print("tokens:", gen)
print(tok.decode(gen))
for k, v in dump.items():
    print(k, tuple(v.shape))
