# VOVR (VCLab-PolyU, выпуск «Fast») → каталог для syn-pack. Нужен только torch (CPU).
#   python -I convert.py RELEASE_DIR CONFIG.json DINOV2.pth OUT_DIR
# RELEASE_DIR — dit_g02_2k_ema.pt, tae_bi_ema.pt, lrdec_4k_ema.pt; CONFIG — configs/release/dit_g02_2k.json;
# DINOV2 — dinov2_vitb14_pretrain.pth (facebookresearch, Apache-2.0).
# Затем: syn-pack OUT_DIR -o vovr-fast.syn --id vovr-fast --arch vovr --purpose vfx
#
# Что меняется в весах: LoRA вливается в базовые матрицы; модель одношаговая (t = 1), поэтому
# временная ветка сворачивается в готовые модуляции блоков; DINOv2 — только нужные блоки, позиции
# пересчитаны на сетку 32×32. Раскладка — «каналы последними»: входы и выходы перестановок
# (pixel shuffle, свёртка кадра в каналы) переставлены в самих весах.
import json, os, sys
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

rel, cfg_path, dino_path, out = sys.argv[1:5]
cfg = json.load(open(cfg_path))
DIM, DEPTH, RANK = cfg['dim'], cfg['depth'], cfg['lora_rank']
HALF = torch.bfloat16


def load(p):
    return torch.load(p, map_location='cpu', weights_only=True, mmap=True)


def save(d, comp, conf):
    p = os.path.join(out, comp)
    os.makedirs(p, exist_ok=True)
    save_file({k: v.contiguous().clone() for k, v in d.items()}, os.path.join(p, 'model.safetensors'))
    json.dump(conf, open(os.path.join(p, 'config.json'), 'w'), ensure_ascii=False, indent=1)
    print(comp, len(d), 'тензоров', sum(v.numel() * v.element_size() for v in d.values()) // 2**20, 'МБ')


# ------------------------------------------------------------------ DiT
def dit():
    sd = load(os.path.join(rel, 'dit_g02_2k_ema.pt'))['ema']
    used = set()

    def g(k):
        used.add(k)
        return sd[k].float()

    def lin(k):  # W + B·A (alpha = rank)
        w = g(k + '.weight')
        if k + '.lora_down.weight' in sd:
            w = w + g(k + '.lora_up.weight') @ g(k + '.lora_down.weight')
        return w

    t = cfg['gan_t']
    half = cfg['freq_dim'] // 2
    a = t * torch.pow(torch.tensor(10000., dtype=torch.float64), -torch.arange(half, dtype=torch.float64) / half)
    s = torch.cat([a.cos(), a.sin()]).float()
    e = g('time_embedding.2.weight') @ F.silu(g('time_embedding.0.weight') @ s + g('time_embedding.0.bias')) + g('time_embedding.2.bias')
    e0 = (g('time_projection.1.weight') @ F.silu(e) + g('time_projection.1.bias')).view(6, DIM)
    d = {}
    # вход патча: (c, ph, pw) → (ph, pw, c)
    pe = g('patch_embedding.weight')
    d['patch.weight'] = pe[:, :, 0].permute(0, 2, 3, 1).reshape(DIM, -1).to(HALF)
    d['patch.bias'] = g('patch_embedding.bias').to(HALF)
    for i, n in enumerate(['norm_in', 'fc1', None, 'fc2', 'norm_out']):
        if n:
            for x in ('weight', 'bias'):
                d[f'context.{n}.{x}'] = g(f'img_emb.proj.{i}.{x}').to(torch.float32 if 'norm' in n else HALF)
    for b in range(DEPTH):
        p, q = f'blocks.{b}', f'blocks.{b}'
        for at in ('self_attn', 'cross_attn'):
            for n in 'qkvo':
                d[f'{q}.{at}.{n}.weight'] = lin(f'{p}.{at}.{n}').to(HALF)
                d[f'{q}.{at}.{n}.bias'] = g(f'{p}.{at}.{n}.bias').to(HALF)
            for n in ('norm_q', 'norm_k'):
                d[f'{q}.{at}.{n}.weight'] = g(f'{p}.{at}.{n}.weight')
        d[f'{q}.norm3.weight'], d[f'{q}.norm3.bias'] = g(f'{p}.norm3.weight'), g(f'{p}.norm3.bias')
        for n, m in (('0', 'fc1'), ('2', 'fc2')):
            d[f'{q}.ffn.{m}.weight'] = lin(f'{p}.ffn.{n}').to(HALF)
            d[f'{q}.ffn.{m}.bias'] = g(f'{p}.ffn.{n}.bias').to(HALF)
        d[f'{q}.modulation'] = g(f'{p}.modulation')[0] + e0
    d['head.modulation'] = g('head.modulation')[0] + e[None]
    d['head.weight'], d['head.bias'] = g('head.head.weight').to(HALF), g('head.head.bias').to(HALF)
    left = set(sd) - used
    assert not left, sorted(left)[:20]
    save(d, 'transformer', {'dim': DIM, 'depth': DEPTH, 'num_heads': cfg['num_heads'], 'z_dim': 16, 'gan_t': t,
                            'chunk_attn_sizes': cfg['chunk_attn_sizes'], 'resolution': cfg['resolution'],
                            'latents_mean': cfg['latents_mean'], 'latents_std': cfg['latents_std']})


# ------------------------------------------------------------------ DINOv2-B
def dino():
    sd = load(dino_path)
    n = cfg['dino_layer'] + 1
    d = {'cls_token': sd['cls_token'].reshape(1, 768)}
    pos = sd['pos_embed'].float()
    grid = 16 * (cfg['resolution'] // 256)
    pp = F.interpolate(pos[:, 1:].reshape(1, 37, 37, 768).permute(0, 3, 1, 2), size=(grid, grid), mode='bicubic', antialias=True)
    d['pos_cls'] = pos[0, :1]
    d['pos_patch'] = pp.permute(0, 2, 3, 1).reshape(-1, 768)
    d['patch.weight'] = sd['patch_embed.proj.weight'].permute(0, 2, 3, 1).reshape(768, -1)  # (ph, pw, c)
    d['patch.bias'] = sd['patch_embed.proj.bias']
    for b in range(n):
        for k, v in sd.items():
            if k.startswith(f'blocks.{b}.'):
                d[k] = v
    save({k: v.float() for k, v in d.items()}, 'dino', {'depth': n, 'num_heads': 12, 'grid': grid, 'patch': 14})


# ------------------------------------------------------------------ TAE-bi: энкодер и LR-декодер
def shuffle_rows(w):  # выход pixel shuffle: (c, i, j) → (i, j, c)
    return w.reshape(-1, 2, 2, *w.shape[1:]).permute(1, 2, 0, *range(3, w.dim() + 2)).reshape(w.shape)


def tae():
    sd = load(os.path.join(rel, 'tae_bi_ema.pt'))
    assert sd['arch'] == {'enc_lookahead': 'stage2', 'dec_lookahead': 'stage2', 'super_decoder': True}, sd['arch']
    sd = {k: v.float() for k, v in sd['ema'].items()}
    d = {k[8:]: v for k, v in sd.items() if k.startswith('encoder.')}
    d['latent_mean'], d['latent_std'] = sd['latent_mean'], sd['latent_std']
    save(d, 'encoder', {'lookahead': 'stage2'})

    ck = load(os.path.join(rel, 'lrdec_4k_ema.pt'))
    assert ck['arch'] == {'dec_lookahead': 'stage2'}, ck['arch']
    sd = {k: v.float() for k, v in ck['ema'].items()}
    d = {k[8:]: v for k, v in sd.items() if k.startswith('decoder.')}
    # свёртка с подмешанным LR: conv(x) + cond(fold(lr)) = одна свёртка по [x, fold(lr)];
    # порядок каналов fold: (c, ft, fh, fw) → (ft, fh, fw, c)
    for i, (ft, fs) in {0: (4, 8), 4: (4, 8), 11: (4, 4), 18: (2, 2), 22: (1, 1)}.items():
        c = sd[f'cond.{i}.weight']
        c = c.reshape(c.shape[0], 3, ft, fs, fs, *c.shape[2:]).permute(0, 2, 3, 4, 1, 5, 6).reshape(c.shape)
        w = torch.cat([d[f'{i}.weight'], c], 1)
        b = d.get(f'{i}.bias')
        if i in (4, 11, 18):
            w, b = shuffle_rows(w), shuffle_rows(b)
        if i == 22:
            w, b = F.pad(w, (0, 0, 0, 0, 0, 0, 0, 5)), F.pad(b, (0, 5))  # выход RGB → 8 каналов: кратность свёртки
        d[f'{i}.weight'] = w
        if b is not None:
            d[f'{i}.bias'] = b
    for k in list(d):  # поканальные 7×7: [C, 1, K, K] → [K·K, C]
        if k.endswith('.conv.0.weight'):
            d[k] = d[k].reshape(d[k].shape[0], -1).t()
    d['latent_mean'], d['latent_std'] = sd['latent_mean'], sd['latent_std']
    save(d, 'decoder', {'lookahead': 'stage2'})


os.makedirs(out, exist_ok=True)
what = sys.argv[5:] or ['tae', 'dino', 'dit']
for w in what:
    {'dit': dit, 'dino': dino, 'tae': tae}[w]()
json.dump({'arch': 'vovr', 'variant': 'fast', 'source': 'https://huggingface.co/VCLab-PolyU/VOVR', 'license': 'MIT'},
          open(os.path.join(out, 'config.json'), 'w'), indent=1)
