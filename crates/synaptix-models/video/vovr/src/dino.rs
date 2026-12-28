//! DINOv2-B/14 — признаки содержания плитки для перекрёстного внимания DiT:
//! вход 448×448, выход блока 8 (без последней нормы), 1024 токена по 768.

use synaptix_core::{device::Device, dtype::DType, error::Result, tensor::Tensor};
use synaptix_nn::{linear::Linear, module::Module};

type Get<'a> = dyn Fn(&str, DType) -> Result<Tensor> + 'a;

pub const DIM: usize = 768;
const HEADS: usize = 12;
const EPS: f32 = 1e-6;
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

struct Block {
    qkv: Linear,
    proj: Linear,
    fc1: Linear,
    fc2: Linear,
    /// Нормы как (вес − 1, сдвиг) — форма слитого ядра AdaLN.
    n1: (Tensor, Tensor),
    n2: (Tensor, Tensor),
    ls1: Tensor,
    ls2: Tensor,
}

pub struct Dino {
    patch: Linear,
    prefix: Tensor,
    pos: Tensor,
    blocks: Vec<Block>,
    mean: Tensor,
    inv_std: Tensor,
    pub grid: usize,
    side: usize,
}

fn lin(g: &Get<'_>, n: &str, dt: DType) -> Result<Linear> {
    Linear::new(g(&format!("{n}.weight"), dt)?, Some(g(&format!("{n}.bias"), dt)?))
}

/// Обученная LayerNorm в виде (вес − 1, сдвиг) для [`Tensor::dit_mod`].
pub(crate) fn norm(g: &Get<'_>, n: &str) -> Result<(Tensor, Tensor)> {
    Ok((g(&format!("{n}.weight"), DType::F32)?.add_scalar(-1.0)?, g(&format!("{n}.bias"), DType::F32)?))
}

impl Dino {
    pub fn load(g: &Get<'_>, depth: usize, grid: usize, dt: DType, dev: Device) -> Result<Self> {
        let blocks = (0..depth)
            .map(|i| {
                let p = |s: &str| format!("blocks.{i}.{s}");
                Ok(Block {
                    qkv: lin(g, &p("attn.qkv"), dt)?,
                    proj: lin(g, &p("attn.proj"), dt)?,
                    fc1: lin(g, &p("mlp.fc1"), dt)?,
                    fc2: lin(g, &p("mlp.fc2"), dt)?,
                    n1: norm(g, &p("norm1"))?,
                    n2: norm(g, &p("norm2"))?,
                    ls1: g(&p("ls1.gamma"), DType::F32)?,
                    ls2: g(&p("ls2.gamma"), DType::F32)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let v3 = |v: Vec<f32>| Tensor::from_vec(v, vec![1, 1, 3], dev);
        Ok(Self {
            patch: lin(g, "patch", dt)?,
            prefix: g("cls_token", DType::F32)?.add(&g("pos_cls", DType::F32)?)?.reshape(vec![1, 1, DIM])?,
            pos: g("pos_patch", DType::F32)?.reshape(vec![1, grid * grid, DIM])?,
            blocks,
            mean: v3(MEAN.to_vec())?,
            inv_std: v3(STD.iter().map(|s| 1.0 / s).collect())?,
            grid,
            side: grid * 14,
        })
    }

    pub fn side(&self) -> usize {
        self.side
    }

    /// Картинка `[side, side, 3]` F32 (уже нормированная) → патчи `[1, grid², 588]`.
    fn patches(&self, x: &Tensor) -> Result<Tensor> {
        let g = self.grid;
        x.reshape(vec![g, 14, g, 42])?.permute(vec![0, 2, 1, 3])?.contiguous()?.reshape(vec![1, g * g, 588])
    }

    /// `x` в [0, 1] → среднее и разброс ImageNet (до уменьшения, как у авторов).
    pub fn normalize(&self, x: &Tensor) -> Result<Tensor> {
        x.broadcast_sub(&self.mean)?.broadcast_mul(&self.inv_std)
    }

    /// Плитки `[side, side, 3]` → `[B, grid², 768]` BF16.
    pub fn forward(&self, tiles: &[Tensor]) -> Result<Tensor> {
        let dt = self.patch.weight().dtype();
        let b = tiles.len();
        let v = tiles.iter().map(|t| self.patches(t)).collect::<Result<Vec<_>>>()?;
        let x = Tensor::cat(&v.iter().collect::<Vec<_>>(), 0)?.contiguous()?.to_dtype(dt)?;
        let x = self.patch.forward(&x)?.to_dtype(DType::F32)?.broadcast_add(&self.pos)?;
        let pre: Vec<&Tensor> = vec![&self.prefix; b];
        let mut x = Tensor::cat(&[&Tensor::cat(&pre, 0)?, &x], 1)?.contiguous()?.to_dtype(dt)?;
        let s = x.dims()[1];
        let hd = DIM / HEADS;
        let one = |t: (Option<Tensor>, Option<Tensor>)| t.0.or(t.1).ok_or(synaptix_core::error::SynaptixError::Unsupported("dit_mod"));
        for bl in &self.blocks {
            let n = one(x.dit_mod(None, None, None, Some(&bl.n1.0), Some(&bl.n1.1), EPS, false, true)?)?;
            let qkv = bl.qkv.forward(&n)?;
            let part = |i: usize| qkv.narrow(2, i * DIM, DIM)?.contiguous()?.reshape(vec![b, s, HEADS, hd]);
            let a = part(0)?.flash_attention_bshd(&part(1)?, &part(2)?, 1.0 / (hd as f32).sqrt(), false)?;
            let a = bl.proj.forward(&a.reshape(vec![b, s, DIM])?)?;
            let (y, n) = x.dit_mod(Some(&a), Some(&bl.ls1), None, Some(&bl.n2.0), Some(&bl.n2.1), EPS, true, true)?;
            let (y, n) = (one((y, None))?, one((n, None))?);
            let f = bl.fc2.forward(&bl.fc1.forward(&n)?.gelu_exact()?)?;
            x = one(y.dit_mod(Some(&f), Some(&bl.ls2), None, None, None, EPS, true, false)?)?;
        }
        x.narrow(1, 1, s - 1)?.contiguous()
    }
}
