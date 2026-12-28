# Эталон VOVR для examples/vovr_check: оригинальный код на коротком клипе одной плиткой.
#   python vovr_ref.py REPO RELEASE_DIR ВИДЕО OUT.safetensors [кадров=21] [старт=0] [кроп LR=256] [масштаб=2]
# REPO — github.com/PolyU-VCLab/VOVR; окружение — torch (хватает CPU), av. Всё в F32.
import json, os, sys, types
os.environ['TORCHDYNAMO_DISABLE'] = '1'
import numpy as np, torch, torch.nn.functional as F, av
from safetensors.torch import save_file

repo, rel, video, out = sys.argv[1:5]
N, START, CROP, SCALE = [int(v) for v in (sys.argv[5:] + ['21', '0', '256', '2'][len(sys.argv) - 5:])]
sys.path.insert(0, repo)
from types import SimpleNamespace


def stub(name, **kw):  # timm/torchvision/diffusers нужны ради мелочей — без них
    m = types.ModuleType(name)
    m.__dict__.update(kw)
    sys.modules[name] = m


def resample(pos, size):
    p = pos[:, 1:].float()
    g = int(p.shape[1] ** .5)
    p = F.interpolate(p.reshape(1, g, g, -1).permute(0, 3, 1, 2), size=size, mode='bicubic', antialias=True)
    return torch.cat([pos[:, :1], p.permute(0, 2, 3, 1).flatten(1, 2)], 1)


stub('timm'), stub('timm.layers'), stub('timm.layers.pos_embed', resample_abs_pos_embed=resample)
stub('timm.data', IMAGENET_DEFAULT_MEAN=(.485, .456, .406), IMAGENET_DEFAULT_STD=(.229, .224, .225))
view = lambda v: torch.tensor(v).view(-1, 1, 1)
stub('torchvision'), stub('torchvision.transforms', Normalize=lambda m, s: lambda x: (x - view(m)) / view(s))
stub('diffusers'), stub('diffusers.models')
stub('diffusers.configuration_utils', ConfigMixin=type('ConfigMixin', (), {}), register_to_config=lambda f: f)
stub('diffusers.models.modeling_utils', ModelMixin=torch.nn.Module)
import models.wan_vsr_dit as W
W.attention = lambda q, k, v: F.scaled_dot_product_attention(*(t.transpose(1, 2).float() for t in (q, k, v))).transpose(1, 2).contiguous()
import test_vsr_dit as T
torch.cuda.synchronize = lambda *a: None
stage = os.environ.get('VOVR_STAGES', 'all')  # tae — без DiT: декодер получает латент LR
if stage == 'tae':
    class NoDit(torch.nn.Module):
        def __init__(self, **kw): super().__init__()
        def load_state_dict(self, *a, **kw): pass
    T.WanVSRModel, T.inject_lora_into_wanmodel = NoDit, lambda *a, **kw: None
    load0 = torch.load
    T.torch.load = lambda p, **kw: {'ema': None} if 'dit_' in str(p) else load0(p, **kw)

args = SimpleNamespace(**json.load(open(os.path.join(repo, 'configs/release/dit_g02_2k.json'))))
opt = SimpleNamespace(checkpoint=f'{rel}/dit_g02_2k_ema.pt', encoder='tae', decoder='lrdec', tae_checkpoint=f'{rel}/tae_bi_ema.pt',
                      lrdec_checkpoint=f'{rel}/lrdec_4k_ema.pt', dit_dtype='bf16', cfg_scale=None)
r = T.Runner(args, opt, torch.device('cpu'))
fr = []
with av.open(video) as c:
    for i, f in enumerate(c.decode(video=0)):
        if i >= START: fr.append(f.to_ndarray(format='rgb24'))
        if len(fr) == N: break
h, w = fr[0].shape[:2]
y, x = (h - CROP) // 2, (w - CROP) // 2
lq = torch.from_numpy(np.stack(fr)[:, y:y + CROP, x:x + CROP].copy())
S = CROP * SCALE
d = {'lq': lq.float()}
with torch.no_grad():
    v = lq.permute(0, 3, 1, 2).float() / 127.5 - 1
    clip = F.interpolate(v, size=(S, S), mode='bilinear', align_corners=False)
    d['canvas'] = (clip * .5 + .5).permute(0, 2, 3, 1)
    clip = clip.transpose(0, 1)[None]
    z = r.enc_vae.encode(clip).float()
    d['z_lq_raw'] = z[0].permute(1, 2, 3, 0)
    zn = r.lnorm.norm(z)
    d['z_lq'] = zn[0].permute(1, 2, 3, 0)
    n = zn.shape[2]
    torch.manual_seed(0)
    noise = torch.randn(1, 16, n, S // 8, S // 8, device='cpu')
    d['noise'] = noise[0].permute(1, 2, 3, 0)
    idx = [0 if k == 0 else 4 * k - 3 for k in range(n)]
    ft = T.dino_frame_features(clip[:, :, idx], r.dino, args.dino_layer, args.resolution)
    d['dino'] = ft[0]
    conds = torch.stack([ft[:, lo:e].mean(1) for _, e, lo in T.chunk_attention_ranges(n, args.chunk_attn_sizes)], 1)
    d['conds'] = conds[0]
    if stage == 'tae':
        zs = zn
    else:
        r.opt.dit_dtype = 'fp32'
        zs = r.gan_latent_tile(zn, noise, conds, T.Timer())
        d['u'] = ((noise - zs) / args.gan_t)[0].permute(1, 2, 3, 0)
    zr = r.lnorm.denorm(zs)
    d['z_sr'] = zr[0].permute(1, 2, 3, 0)
    sr = r.dec_vae.decode(zr, clip)
    d['sr'] = (sr[0] * .5 + .5).clamp(0, 1).permute(1, 2, 3, 0)
save_file({k: v.float().contiguous().cpu() for k, v in d.items()}, out)
print({k: tuple(v.shape) for k, v in d.items()})
