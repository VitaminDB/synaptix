//! Латентный увеличитель Kandinsky 6 SR (`Kandinsky6SRLatentUpscalerBank`):
//! латент плитки `[1, 64, T, h, w]` → `[1, 64, T, s·h, s·w]`, s = 2 или 4.
//! Свёртки 3×3×3 с повтором краёв по времени и нулями по пространству, нормы —
//! по каналам с модуляцией от входного латента (`norm(x)·conv_y(zq) + conv_b(zq)`).
//! ×4 — основная цепочка (pre → ×2 → mid → ×2 → post), ×2 — своя ветка
//! (`mid_input_proj` → `x2_branch`). `mid_output_head` при выводе не нужен.

use synaptix_core::{dtype::DType, error::Result, tensor::Tensor};
use synaptix_ops::conv::conv3d::conv3d;

type Get<'a> = dyn Fn(&str) -> Result<Tensor> + 'a;

struct Conv {
    w: Tensor,
    b: Tensor,
    /// Повтор краёв по времени (ядро 3).
    replicate_t: bool,
}

impl Conv {
    fn load(g: &Get<'_>, name: &str) -> Result<Self> {
        let w = g(&format!("{name}.weight"))?;
        let replicate_t = w.dims()[2] == 3;
        Ok(Self { w, b: g(&format!("{name}.bias"))?, replicate_t })
    }

    fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        let (kt, kh) = (self.w.dims()[2], self.w.dims()[3]);
        let xp = if self.replicate_t {
            let t = x.dims()[2];
            Tensor::cat(&[&x.narrow(2, 0, 1)?.contiguous()?, x, &x.narrow(2, t - 1, 1)?.contiguous()?], 2)?
        } else {
            x.clone()
        };
        let _ = kt;
        conv3d(&xp, &self.w, Some(&self.b), (1, 1, 1), (0, kh / 2, kh / 2), (1, 1, 1))
    }
}

struct Rms {
    gamma: Tensor,
    scale: f32,
}

impl Rms {
    fn load(g: &Get<'_>, name: &str) -> Result<Self> {
        let gamma = g(&format!("{name}.gamma"))?;
        let c = gamma.dims()[0];
        Ok(Self { gamma: gamma.reshape(vec![1, c, 1, 1, 1])?, scale: (c as f32).sqrt() })
    }

    fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        let xf = x.to_dtype(DType::F32)?;
        let n = xf.sqr()?.sum_keepdim(1)?.sqrt()?.clamp(1e-12, f32::MAX)?;
        xf.broadcast_div(&n)?.to_dtype(x.dtype())?.affine(self.scale, 0.0)?.broadcast_mul(&self.gamma)
    }
}

struct ModNorm {
    norm: Rms,
    conv_y: Conv,
    conv_b: Conv,
}

impl ModNorm {
    fn load(g: &Get<'_>, name: &str) -> Result<Self> {
        Ok(Self {
            norm: Rms::load(g, &format!("{name}.norm"))?,
            conv_y: Conv::load(g, &format!("{name}.conv_y"))?,
            conv_b: Conv::load(g, &format!("{name}.conv_b"))?,
        })
    }

    /// `silu(fwd(x, zq))` — слитым ядром `chan_rms_mod` на карте.
    fn fwd_silu(&self, x: &Tensor, zq: &Tensor) -> Result<Tensor> {
        if x.device().is_cuda() && matches!(x.dtype(), DType::BF16 | DType::F16) && std::env::var("SYN_VSR_FUSED").as_deref() != Ok("0") {
            let (y, b) = (self.conv_y.fwd(zq)?, self.conv_b.fwd(zq)?);
            match x.chan_rms_mod(&self.norm.gamma, self.norm.scale, Some((&y, &b)), None, true) {
                Ok(t) => return Ok(t),
                Err(synaptix_core::error::SynaptixError::Unsupported(_)) => {}
                Err(e) => return Err(e),
            }
        }
        self.fwd(x, zq)?.silu()
    }

    /// `zq` растягивается «ближайшим» до `x` по пространству (время совпадает);
    /// 1×1-свёртки считаются до растяжения.
    fn fwd(&self, x: &Tensor, zq: &Tensor) -> Result<Tensor> {
        let f = x.dims()[3] / zq.dims()[3];
        let fit = |z: Tensor| -> Result<Tensor> { if f == 1 { Ok(z) } else { z.repeat_interleave(3, f)?.repeat_interleave(4, f) } };
        let y = fit(self.conv_y.fwd(zq)?)?;
        let b = fit(self.conv_b.fwd(zq)?)?;
        self.norm.fwd(x)?.mul(&y)?.add(&b)
    }
}

struct Block {
    norm1: ModNorm,
    conv1: Conv,
    norm2: ModNorm,
    conv2: Conv,
    shortcut: Option<Conv>,
}

impl Block {
    fn load(g: &Get<'_>, names: &[String], name: &str) -> Result<Self> {
        Ok(Self {
            norm1: ModNorm::load(g, &format!("{name}.norm1"))?,
            conv1: Conv::load(g, &format!("{name}.conv1"))?,
            norm2: ModNorm::load(g, &format!("{name}.norm2"))?,
            conv2: Conv::load(g, &format!("{name}.conv2"))?,
            shortcut: if names.iter().any(|n| n.starts_with(&format!("{name}.shortcut."))) { Some(Conv::load(g, &format!("{name}.shortcut"))?) } else { None },
        })
    }

    fn fwd(&self, x: &Tensor, zq: &Tensor) -> Result<Tensor> {
        let r = self.conv1.fwd(&self.norm1.fwd_silu(x, zq)?)?;
        let r = self.conv2.fwd(&self.norm2.fwd_silu(&r, zq)?)?;
        let s = match &self.shortcut {
            Some(c) => c.fwd(x)?,
            None => x.clone(),
        };
        s.add(&r)
    }
}

/// `nearest ×2 → x + spatial_conv(x) → linear`.
struct Up {
    spatial: Conv,
    linear: Conv,
}

impl Up {
    fn load(g: &Get<'_>, name: &str) -> Result<Self> {
        Ok(Self { spatial: Conv::load(g, &format!("{name}.spatial_conv"))?, linear: Conv::load(g, &format!("{name}.linear"))? })
    }

    fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        let h = x.repeat_interleave(3, 2)?.repeat_interleave(4, 2)?;
        self.linear.fwd(&h.add(&self.spatial.fwd(&h)?)?)
    }
}

struct Head {
    norm: ModNorm,
    conv: Conv,
}

impl Head {
    fn fwd(&self, x: &Tensor, zq: &Tensor) -> Result<Tensor> {
        self.conv.fwd(&self.norm.fwd_silu(x, zq)?)
    }
}

fn blocks(g: &Get<'_>, names: &[String], prefix: &str) -> Result<Vec<Block>> {
    let n = (0..).take_while(|i| names.iter().any(|s| s.starts_with(&format!("{prefix}.{i}.")))).count();
    (0..n).map(|i| Block::load(g, names, &format!("{prefix}.{i}"))).collect()
}

enum Path {
    X4 { input: Conv, pre: Vec<Block>, up1: Up, mid: Vec<Block>, up2: Up, post: Vec<Block>, head: Head },
    X2 { input: Conv, adapter: Vec<Block>, fin_spatial: Conv, fin_linear: Conv, mid: Vec<Block>, up: Up, post: Vec<Block>, head: Head },
}

pub struct LatentUpscaler {
    pub scale: usize,
    path: Path,
}

impl LatentUpscaler {
    /// `index` — номер модели в банке (`_models.{index}`), `scale` — её масштаб.
    pub fn load(g: &Get<'_>, names: &[String], index: usize, scale: usize) -> Result<Self> {
        let p = format!("_models.{index}");
        let head = |name: &str| -> Result<Head> { Ok(Head { norm: ModNorm::load(g, &format!("{name}.norm"))?, conv: Conv::load(g, &format!("{name}.conv"))? }) };
        let path = if scale == 2 {
            let b = format!("{p}.x2_branch");
            Path::X2 {
                input: Conv::load(g, &format!("{p}.mid_input_proj.0"))?,
                adapter: blocks(g, names, &format!("{b}.adapter"))?,
                fin_spatial: Conv::load(g, &format!("{b}.finisher.spatial_conv"))?,
                fin_linear: Conv::load(g, &format!("{b}.finisher.linear"))?,
                mid: blocks(g, names, &format!("{b}.mid_blocks"))?,
                up: Up::load(g, &format!("{b}.upsample"))?,
                post: blocks(g, names, &format!("{b}.blocks"))?,
                head: head(&format!("{b}.output_proj"))?,
            }
        } else {
            Path::X4 {
                input: Conv::load(g, &format!("{p}.input_proj.0"))?,
                pre: blocks(g, names, &format!("{p}.pre_blocks"))?,
                up1: Up::load(g, &format!("{p}.upsample_1"))?,
                mid: blocks(g, names, &format!("{p}.mid_blocks"))?,
                up2: Up::load(g, &format!("{p}.upsample_2"))?,
                post: blocks(g, names, &format!("{p}.post_blocks"))?,
                head: head(&format!("{p}.output_proj"))?,
            }
        };
        Ok(Self { scale, path })
    }

    pub fn forward(&self, z: &Tensor) -> Result<Tensor> {
        let run = |bs: &[Block], mut h: Tensor| -> Result<Tensor> {
            for b in bs {
                h = b.fwd(&h, z)?;
            }
            Ok(h)
        };
        match &self.path {
            Path::X4 { input, pre, up1, mid, up2, post, head } => {
                let h = run(pre, input.fwd(z)?)?;
                let h = run(mid, up1.fwd(&h)?)?;
                let h = run(post, up2.fwd(&h)?)?;
                head.fwd(&h, z)
            }
            Path::X2 { input, adapter, fin_spatial, fin_linear, mid, up, post, head } => {
                let h = run(adapter, input.fwd(z)?)?;
                let h = fin_linear.fwd(&h.add(&fin_spatial.fwd(&h)?)?)?;
                let h = run(mid, h)?;
                let h = run(post, up.fwd(&h)?)?;
                head.fwd(&h, z)
            }
        }
    }
}
