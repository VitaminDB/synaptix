//! DeepEncoder (DeepSeek-OCR) — порт `deepencoder.py` в режиме Unlimited-SVG:
//! один глобальный вид 2048×2048, без нарезки на кропы.
//!
//! 1. SAM ViT-B (`sam_model`): патчи 16×16 → сетка 128×128, абсолютная
//!    позиция (64×64 из чекпоинта, бикубика с антиалиасингом до 128×128),
//!    12 блоков — оконное внимание 14×14 (с нулевым дополнением сетки до
//!    140×140) и глобальное на слоях 2, 5, 8, 11; во ВСЕХ слоях к оценкам
//!    прибавляется разложенная относительная позиция `rel_h + rel_w`
//!    (таблицы глобальных слоёв линейно растянуты 127 → 255). Шея: 1×1 →
//!    LN2d → 3×3 → LN2d, затем две свёртки 3×3 stride 2: 256 → 512 → 1024,
//!    сетка 32×32.
//! 2. CLIP-L (`vision_model`): вместо своих патчей берёт выход SAM
//!    (1024 канала, 32×32), cls + позиция (16×16 → 32×32 той же бикубикой),
//!    pre-LN, 24 слоя с quick_gelu.
//! 3. Признак токена — `[CLIP без cls | SAM]` (2048) → линейный проектор
//!    в 1280. Строки сетки разделяются `image_newline`, в конце —
//!    `view_seperator`: 32·33 + 1 = 1057 эмбеддингов.

use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;
use synaptix_ops::attention::softmax::scaled_dot::scaled_dot_attention;
use synaptix_ops::attention::softmax_dim;
use synaptix_ops::norm::layer_norm;

use crate::config::enc;
use crate::UsvgError;

/// Доступ к весам энкодера (имена — как в HF-чекпоинте).
pub trait EncoderWeights {
    fn get(&self, key: &str, device: Device, dtype: DType) -> Result<Tensor, UsvgError>;
}

type CoreResult<T> = Result<T, synaptix_core::error::SynaptixError>;

#[track_caller]
fn fwd<T>(r: CoreResult<T>) -> Result<T, UsvgError> {
    let at = std::panic::Location::caller();
    r.map_err(|e| UsvgError::Forward(format!("{e} (encoder.rs:{})", at.line())))
}

fn ld<T>(r: CoreResult<T>) -> Result<T, UsvgError> {
    r.map_err(|e| UsvgError::Load(e.to_string()))
}

/// Линейный слой: вес хранится транспонированным `[in, out]`.
struct Lin {
    wt: Tensor,
    bias: Option<Tensor>,
}

impl Lin {
    fn load(w: &dyn EncoderWeights, key: &str, device: Device, dtype: DType) -> Result<Self, UsvgError> {
        let raw = w.get(&format!("{key}.weight"), device, dtype)?;
        let wt = ld(raw.transpose(0, 1).and_then(|t| t.contiguous()))?;
        let bias = Some(w.get(&format!("{key}.bias"), device, dtype)?);
        Ok(Self { wt, bias })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor, UsvgError> {
        let y = fwd(x.matmul(&self.wt))?;
        match &self.bias {
            Some(b) => fwd(y.broadcast_add(b)),
            None => Ok(y),
        }
    }
}

struct Norm {
    weight: Tensor,
    bias: Tensor,
    eps: f32,
}

impl Norm {
    fn load(w: &dyn EncoderWeights, key: &str, eps: f32, device: Device, dtype: DType) -> Result<Self, UsvgError> {
        Ok(Self {
            weight: w.get(&format!("{key}.weight"), device, dtype)?,
            bias: w.get(&format!("{key}.bias"), device, dtype)?,
            eps,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor, UsvgError> {
        fwd(layer_norm(x, Some(&self.weight), Some(&self.bias), self.eps))
    }

    /// LayerNorm2d по каналам `[1, C, H, W]`.
    fn forward_2d(&self, x: &Tensor) -> Result<Tensor, UsvgError> {
        let (c, h, w) = (x.dims()[1], x.dims()[2], x.dims()[3]);
        let t = fwd(x.reshape(vec![c, h * w]).and_then(|t| t.transpose(0, 1)).and_then(|t| t.contiguous()))?;
        let t = self.forward(&t)?;
        fwd(t.transpose(0, 1).and_then(|t| t.contiguous()).and_then(|t| t.reshape(vec![1, c, h, w])))
    }
}

fn conv(x: &Tensor, w: &Tensor, b: Option<&Tensor>, stride: usize, pad: usize) -> Result<Tensor, UsvgError> {
    if x.device().is_cuda() {
        if let Ok(y) = x.conv2d(w, b, (stride, stride), (pad, pad)) {
            return Ok(y);
        }
    }
    fwd(synaptix_ops::conv::conv2d::conv2d(x, w, b, (stride, stride), (pad, pad), (1, 1)))
}

// ─────────────────────────── Интерполяции позиций ───────────────────────────

fn aa_bicubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

fn aa_weights(in_size: usize, out_size: usize) -> Vec<(usize, Vec<f64>)> {
    let scale = in_size as f64 / out_size as f64;
    let fs = scale.max(1.0);
    let support = 2.0 * fs;
    (0..out_size)
        .map(|i| {
            let center = (i as f64 + 0.5) * scale;
            let xmin = ((center - support + 0.5) as i64).max(0) as usize;
            let xmax = (((center + support + 0.5) as i64).min(in_size as i64) as usize).max(xmin + 1);
            let mut w: Vec<f64> = (xmin..xmax).map(|j| aa_bicubic((j as f64 + 0.5 - center) / fs)).collect();
            let s: f64 = w.iter().sum();
            if s != 0.0 {
                w.iter_mut().for_each(|v| *v /= s);
            }
            (xmin, w)
        })
        .collect()
}

/// `F.interpolate(mode="bicubic", antialias=True, align_corners=False)` для
/// `[C, H, W]` → `[C, nh, nw]`.
pub fn resize_bicubic_aa(chw: &[f32], c: usize, h: usize, w: usize, nh: usize, nw: usize) -> Vec<f32> {
    if (nh, nw) == (h, w) {
        return chw.to_vec();
    }
    let ww = aa_weights(w, nw);
    let mut tmp = vec![0f32; c * h * nw];
    for ci in 0..c {
        for y in 0..h {
            let row = &chw[(ci * h + y) * w..(ci * h + y + 1) * w];
            for (x, (x0, ws)) in ww.iter().enumerate() {
                let acc: f64 = ws.iter().enumerate().map(|(k, wk)| wk * row[x0 + k] as f64).sum();
                tmp[(ci * h + y) * nw + x] = acc as f32;
            }
        }
    }
    let wh = aa_weights(h, nh);
    let mut out = vec![0f32; c * nh * nw];
    for ci in 0..c {
        for (y, (y0, ws)) in wh.iter().enumerate() {
            for x in 0..nw {
                let acc: f64 = ws.iter().enumerate().map(|(k, wk)| wk * tmp[(ci * h + y0 + k) * nw + x] as f64).sum();
                out[(ci * nh + y) * nw + x] = acc as f32;
            }
        }
    }
    out
}

/// `F.interpolate(mode="linear", align_corners=False)` по строкам таблицы
/// `[len, d]` → `[out_len, d]` (счёт в f32, как у torch на CPU).
pub fn resize_linear_rows(t: &[f32], len: usize, d: usize, out_len: usize) -> Vec<f32> {
    if len == out_len {
        return t.to_vec();
    }
    let scale = len as f32 / out_len as f32;
    let mut out = vec![0f32; out_len * d];
    for i in 0..out_len {
        let src = (scale * (i as f32 + 0.5) - 0.5).max(0.0);
        let i0 = src as usize;
        let i1 = (i0 + 1).min(len - 1);
        let l1 = src - i0 as f32;
        let l0 = 1.0 - l1;
        for j in 0..d {
            out[i * d + j] = l0 * t[i0 * d + j] + l1 * t[i1 * d + j];
        }
    }
    out
}

/// `get_rel_pos(s, s, rel_pos)`: таблица `[s(q), s(k), d]`.
fn rel_table(rel: &[f32], len: usize, d: usize, s: usize) -> Vec<f32> {
    let full = 2 * s - 1;
    let r = resize_linear_rows(rel, len, d, full);
    let mut out = vec![0f32; s * s * d];
    for q in 0..s {
        for k in 0..s {
            let idx = q + s - 1 - k;
            out[(q * s + k) * d..(q * s + k + 1) * d].copy_from_slice(&r[idx * d..(idx + 1) * d]);
        }
    }
    out
}

// ─────────────────────────────────── SAM ───────────────────────────────────

struct SamBlock {
    norm1: Norm,
    qkv: Lin,
    proj: Lin,
    norm2: Norm,
    lin1: Lin,
    lin2: Lin,
    /// `0` — глобальный слой, иначе сторона окна.
    window: usize,
    /// `Rh^T`, `Rw^T`: `[s, d, s]` — для пакетного умножения по строкам/столбцам.
    rh_t: Tensor,
    rw_t: Tensor,
}

/// `SYN_USVG_FUSED_RELPOS=0` — внимание SAM матрицами оценок (прежний путь).
fn fused_relpos_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("SYN_USVG_FUSED_RELPOS").as_deref() != Ok("0"))
}

/// Сколько байт оценок `[G, chunk, n]` в f32 держать за раз.
const SCORE_BUDGET: usize = 1 << 28;

impl SamBlock {
    /// Внимание с разложенной относительной позицией: `x` — `[B·s·s, C]`.
    fn attention(&self, x: &Tensor, b: usize, s: usize) -> Result<Tensor, UsvgError> {
        let (nh, c) = (enc::SAM_HEADS, enc::SAM_DIM);
        let hd = c / nh;
        let n = s * s;
        let g = b * nh;
        let qkv = self.qkv.forward(x)?;
        let qkv = fwd(qkv.reshape(vec![b, n, 3, nh, hd]))?;
        let take = |i: usize| -> Result<Tensor, UsvgError> {
            let t = fwd(qkv.narrow(2, i, 1).and_then(|t| t.contiguous()))?;
            let t = fwd(t.reshape(vec![b, n, nh, hd]).and_then(|t| t.permute(vec![0, 2, 1, 3])).and_then(|t| t.contiguous()))?;
            fwd(t.reshape(vec![g, n, hd]))
        };
        let (q_c, k_c, v_c) = (take(0)?, take(1)?, take(2)?);
        // Слитое ядро (BF16 на карте): матрица оценок не строится.
        let fused = x.dtype() == DType::BF16 && x.device().is_cuda() && hd == 64 && fused_relpos_on();
        let q = fwd(q_c.to_dtype(DType::F32))?;

        // rel_h[g, h, w, kh] = Σ_c q[g, h, w, c] · Rh[h, kh, c]
        let rq = fwd(q.reshape(vec![g, s, s, hd]))?;
        let rel_h = fwd(
            rq.permute(vec![1, 0, 2, 3])
                .and_then(|t| t.contiguous())
                .and_then(|t| t.reshape(vec![s, g * s, hd]))
                .and_then(|t| t.matmul(&self.rh_t))
                .and_then(|t| t.reshape(vec![s, g, s, s]))
                .and_then(|t| t.permute(vec![1, 0, 2, 3]))
                .and_then(|t| t.contiguous())
                .and_then(|t| t.reshape(vec![g, n, s, 1])),
        )?;
        // rel_w[g, h, w, kw] = Σ_c q[g, h, w, c] · Rw[w, kw, c]
        let rel_w = fwd(
            rq.permute(vec![2, 0, 1, 3])
                .and_then(|t| t.contiguous())
                .and_then(|t| t.reshape(vec![s, g * s, hd]))
                .and_then(|t| t.matmul(&self.rw_t))
                .and_then(|t| t.reshape(vec![s, g, s, s]))
                .and_then(|t| t.permute(vec![1, 2, 0, 3]))
                .and_then(|t| t.contiguous())
                .and_then(|t| t.reshape(vec![g, n, 1, s])),
        )?;

        let scale = 1.0 / (hd as f32).sqrt();
        if fused {
            let rh = fwd(rel_h.reshape(vec![g, n, s]))?;
            let rw = fwd(rel_w.reshape(vec![g, n, s]))?;
            let o = fwd(q_c.attention_relpos(&k_c, &v_c, &rh, &rw, scale))?;
            let o = fwd(
                o.reshape(vec![b, nh, n, hd])
                    .and_then(|t| t.permute(vec![0, 2, 1, 3]))
                    .and_then(|t| t.contiguous())
                    .and_then(|t| t.reshape(vec![b * n, c])),
            )?;
            return self.proj.forward(&o);
        }
        let k = fwd(k_c.to_dtype(DType::F32))?;
        let v = fwd(v_c.to_dtype(DType::F32))?;
        let kt = fwd(k.transpose(1, 2).and_then(|t| t.contiguous()))?;
        let chunk = (SCORE_BUDGET / (g * n * 4)).clamp(1, n);
        let mut parts = Vec::with_capacity(n.div_ceil(chunk));
        let mut off = 0;
        while off < n {
            let len = chunk.min(n - off);
            let qc = fwd(q.narrow(1, off, len).and_then(|t| t.contiguous()))?;
            let rh = fwd(rel_h.narrow(1, off, len).and_then(|t| t.contiguous()))?;
            let rw = fwd(rel_w.narrow(1, off, len).and_then(|t| t.contiguous()))?;
            let sc = fwd(
                qc.matmul(&kt)
                    .and_then(|t| t.mul_scalar(scale))
                    .and_then(|t| t.reshape(vec![g, len, s, s]))
                    .and_then(|t| t.broadcast_add(&rh))
                    .and_then(|t| t.broadcast_add(&rw))
                    .and_then(|t| t.reshape(vec![g, len, n])),
            )?;
            let p = fwd(softmax_dim(&sc, 2))?;
            drop(sc);
            parts.push(fwd(p.matmul(&v))?);
            off += len;
        }
        let refs: Vec<&Tensor> = parts.iter().collect();
        let o = fwd(Tensor::cat(&refs, 1))?;
        let o = fwd(
            o.to_dtype(x.dtype())
                .and_then(|t| t.reshape(vec![b, nh, n, hd]))
                .and_then(|t| t.permute(vec![0, 2, 1, 3]))
                .and_then(|t| t.contiguous())
                .and_then(|t| t.reshape(vec![b * n, c])),
        )?;
        self.proj.forward(&o)
    }

    fn forward(&self, x: &Tensor, side: usize) -> Result<Tensor, UsvgError> {
        let c = enc::SAM_DIM;
        let h = self.norm1.forward(x)?;
        let a = if self.window == 0 {
            self.attention(&h, 1, side)?
        } else {
            let ws = self.window;
            let nw = side.div_ceil(ws);
            let ps = nw * ws;
            let grid = fwd(h.reshape(vec![side, side, c]))?;
            let grid = if ps > side {
                let dev = grid.device();
                let zw = fwd(Tensor::zeros(vec![side, ps - side, c], grid.dtype(), dev))?;
                let g1 = fwd(Tensor::cat(&[&grid, &zw], 1))?;
                let zh = fwd(Tensor::zeros(vec![ps - side, ps, c], grid.dtype(), dev))?;
                fwd(Tensor::cat(&[&g1, &zh], 0))?
            } else {
                grid
            };
            let win = fwd(
                grid.reshape(vec![nw, ws, nw, ws, c])
                    .and_then(|t| t.permute(vec![0, 2, 1, 3, 4]))
                    .and_then(|t| t.contiguous())
                    .and_then(|t| t.reshape(vec![nw * nw * ws * ws, c])),
            )?;
            let a = self.attention(&win, nw * nw, ws)?;
            fwd(
                a.reshape(vec![nw, nw, ws, ws, c])
                    .and_then(|t| t.permute(vec![0, 2, 1, 3, 4]))
                    .and_then(|t| t.contiguous())
                    .and_then(|t| t.reshape(vec![ps, ps, c]))
                    .and_then(|t| t.narrow(0, 0, side))
                    .and_then(|t| t.narrow(1, 0, side))
                    .and_then(|t| t.contiguous())
                    .and_then(|t| t.reshape(vec![side * side, c])),
            )?
        };
        let x = fwd(x.add(&a))?;
        let h = self.norm2.forward(&x)?;
        let h = self.lin1.forward(&h)?;
        let h = fwd(h.gelu_exact())?;
        let h = self.lin2.forward(&h)?;
        fwd(x.add(&h))
    }
}

struct Sam {
    patch_w: Tensor,
    patch_b: Tensor,
    pos: Tensor,
    blocks: Vec<SamBlock>,
    neck0: Tensor,
    neck1: Norm,
    neck2: Tensor,
    neck3: Norm,
    net2: Tensor,
    net3: Tensor,
}

const SAM: &str = "model.sam_model";
const CLIP: &str = "model.vision_model";

fn host_f32(w: &dyn EncoderWeights, key: &str) -> Result<(Vec<f32>, Vec<usize>), UsvgError> {
    let t = w.get(key, Device::Cpu, DType::F32)?;
    let dims = t.dims().to_vec();
    Ok((ld(t.flatten_all().and_then(|t| t.to_vec1::<f32>()))?, dims))
}

fn upload(v: Vec<f32>, shape: Vec<usize>, device: Device, dtype: DType) -> Result<Tensor, UsvgError> {
    ld(Tensor::from_vec(v, shape, device).and_then(|t| t.to_dtype(dtype)))
}

impl Sam {
    fn load(w: &dyn EncoderWeights, device: Device, dtype: DType) -> Result<Self, UsvgError> {
        let side = enc::IMAGE_SIZE / enc::SAM_PATCH;
        let c = enc::SAM_DIM;
        let hd = c / enc::SAM_HEADS;
        // pos_embed [1, 64, 64, C] → бикубика до [side, side, C].
        let (pos, dims) = host_f32(w, &format!("{SAM}.pos_embed"))?;
        let src = dims[1];
        let mut chw = vec![0f32; c * src * src];
        for i in 0..src * src {
            for ch in 0..c {
                chw[ch * src * src + i] = pos[i * c + ch];
            }
        }
        let r = resize_bicubic_aa(&chw, c, src, src, side, side);
        let mut hwc = vec![0f32; side * side * c];
        for i in 0..side * side {
            for ch in 0..c {
                hwc[i * c + ch] = r[ch * side * side + i];
            }
        }
        // Эталон приводит интерполированную позицию к dtype весов.
        let pos = upload(hwc, vec![side * side, c], device, dtype)?;

        let mut blocks = Vec::with_capacity(enc::SAM_LAYERS);
        for i in 0..enc::SAM_LAYERS {
            let p = format!("{SAM}.blocks.{i}");
            let window = if enc::SAM_GLOBAL.contains(&i) { 0 } else { enc::SAM_WINDOW };
            let s = if window == 0 { side } else { window };
            let table = |name: &str| -> Result<Tensor, UsvgError> {
                let (rel, dims) = host_f32(w, &format!("{p}.attn.{name}"))?;
                // Таблица в dtype весов, как в эталоне (интерполяция — в f32).
                let rel = upload(rel, dims.clone(), Device::Cpu, dtype)?;
                let rel = ld(rel.to_dtype(DType::F32).and_then(|t| t.flatten_all()).and_then(|t| t.to_vec1::<f32>()))?;
                let t = rel_table(&rel, dims[0], hd, s);
                let t = upload(t, vec![s, s, hd], Device::Cpu, dtype)?;
                // [s, s(k), d] → [s, d, s(k)], счёт оценок — в f32.
                ld(t.to_dtype(DType::F32)
                    .and_then(|t| t.transpose(1, 2))
                    .and_then(|t| t.contiguous())
                    .and_then(|t| t.to_device(device)))
            };
            blocks.push(SamBlock {
                norm1: Norm::load(w, &format!("{p}.norm1"), enc::SAM_EPS, device, dtype)?,
                qkv: Lin::load(w, &format!("{p}.attn.qkv"), device, dtype)?,
                proj: Lin::load(w, &format!("{p}.attn.proj"), device, dtype)?,
                norm2: Norm::load(w, &format!("{p}.norm2"), enc::SAM_EPS, device, dtype)?,
                lin1: Lin::load(w, &format!("{p}.mlp.lin1"), device, dtype)?,
                lin2: Lin::load(w, &format!("{p}.mlp.lin2"), device, dtype)?,
                window,
                rh_t: table("rel_pos_h")?,
                rw_t: table("rel_pos_w")?,
            });
        }
        Ok(Self {
            patch_w: w.get(&format!("{SAM}.patch_embed.proj.weight"), device, dtype)?,
            patch_b: w.get(&format!("{SAM}.patch_embed.proj.bias"), device, dtype)?,
            pos,
            blocks,
            neck0: w.get(&format!("{SAM}.neck.0.weight"), device, dtype)?,
            neck1: Norm::load(w, &format!("{SAM}.neck.1"), 1e-6, device, dtype)?,
            neck2: w.get(&format!("{SAM}.neck.2.weight"), device, dtype)?,
            neck3: Norm::load(w, &format!("{SAM}.neck.3"), 1e-6, device, dtype)?,
            net2: w.get(&format!("{SAM}.net_2.weight"), device, dtype)?,
            net3: w.get(&format!("{SAM}.net_3.weight"), device, dtype)?,
        })
    }

    /// `[1, 3, 2048, 2048]` → `[1, 1024, 32, 32]`.
    fn forward(&self, pix: &Tensor, taps: &mut Vec<(String, Tensor)>) -> Result<Tensor, UsvgError> {
        let c = enc::SAM_DIM;
        let x = conv(pix, &self.patch_w, Some(&self.patch_b), enc::SAM_PATCH, 0)?;
        let side = x.dims()[2];
        let mut x = fwd(x.reshape(vec![c, side * side]).and_then(|t| t.transpose(0, 1)).and_then(|t| t.contiguous()))?;
        taps.push(("sam.patch".into(), x.clone()));
        x = fwd(x.add(&self.pos))?;
        for (i, b) in self.blocks.iter().enumerate() {
            x = b.forward(&x, side)?;
            if matches!(i, 0 | 2 | 11) {
                taps.push((format!("sam.block{i}"), x.clone()));
            }
        }
        let x = fwd(x.transpose(0, 1).and_then(|t| t.contiguous()).and_then(|t| t.reshape(vec![1, c, side, side])))?;
        let x = conv(&x, &self.neck0, None, 1, 0)?;
        let x = self.neck1.forward_2d(&x)?;
        let x = conv(&x, &self.neck2, None, 1, 1)?;
        let x = self.neck3.forward_2d(&x)?;
        taps.push(("sam.neck".into(), x.clone()));
        let x = conv(&x, &self.net2, None, 2, 1)?;
        conv(&x, &self.net3, None, 2, 1)
    }
}

// ─────────────────────────────────── CLIP ──────────────────────────────────

struct ClipBlock {
    ln1: Norm,
    qkv: Lin,
    out: Lin,
    ln2: Norm,
    fc1: Lin,
    fc2: Lin,
}

impl ClipBlock {
    fn forward(&self, x: &Tensor) -> Result<Tensor, UsvgError> {
        let (nh, d) = (enc::CLIP_HEADS, enc::CLIP_DIM);
        let hd = d / nh;
        let n = x.dims()[0];
        let h = self.ln1.forward(x)?;
        let qkv = self.qkv.forward(&h)?;
        let qkv = fwd(qkv.reshape(vec![n, 3, nh, hd]))?;
        let take = |i: usize| -> Result<Tensor, UsvgError> {
            fwd(qkv
                .narrow(1, i, 1)
                .and_then(|t| t.contiguous())
                .and_then(|t| t.reshape(vec![n, nh, hd]))
                .and_then(|t| t.permute(vec![1, 0, 2]))
                .and_then(|t| t.contiguous()))
        };
        let (q, k, v) = (take(0)?, take(1)?, take(2)?);
        let a = fwd(scaled_dot_attention(&q, &k, &v, 1.0 / (hd as f32).sqrt(), None))?;
        let a = fwd(a.permute(vec![1, 0, 2]).and_then(|t| t.contiguous()).and_then(|t| t.reshape(vec![n, d])))?;
        let x = fwd(x.add(&self.out.forward(&a)?))?;
        let h = self.ln2.forward(&x)?;
        let h = self.fc1.forward(&h)?;
        let h = fwd(synaptix_ops::activation::quick_gelu(&h))?;
        fwd(x.add(&self.fc2.forward(&h)?))
    }
}

struct Clip {
    cls: Tensor,
    pos: Tensor,
    pre: Norm,
    blocks: Vec<ClipBlock>,
}

impl Clip {
    fn load(w: &dyn EncoderWeights, device: Device, dtype: DType) -> Result<Self, UsvgError> {
        let d = enc::CLIP_DIM;
        let g = enc::GRID;
        let (pos, dims) = host_f32(w, &format!("{CLIP}.embeddings.position_embedding.weight"))?;
        let src = ((dims[0] - 1) as f64).sqrt() as usize;
        let mut chw = vec![0f32; d * src * src];
        for i in 0..src * src {
            for c in 0..d {
                chw[c * src * src + i] = pos[(i + 1) * d + c];
            }
        }
        let r = resize_bicubic_aa(&chw, d, src, src, g, g);
        let mut full = Vec::with_capacity((g * g + 1) * d);
        full.extend_from_slice(&pos[..d]);
        for i in 0..g * g {
            for c in 0..d {
                full.push(r[c * g * g + i]);
            }
        }
        let pos = upload(full, vec![g * g + 1, d], device, dtype)?;
        let mut blocks = Vec::with_capacity(enc::CLIP_LAYERS);
        for i in 0..enc::CLIP_LAYERS {
            let p = format!("{CLIP}.transformer.layers.{i}");
            blocks.push(ClipBlock {
                ln1: Norm::load(w, &format!("{p}.layer_norm1"), enc::CLIP_EPS, device, dtype)?,
                qkv: Lin::load(w, &format!("{p}.self_attn.qkv_proj"), device, dtype)?,
                out: Lin::load(w, &format!("{p}.self_attn.out_proj"), device, dtype)?,
                ln2: Norm::load(w, &format!("{p}.layer_norm2"), enc::CLIP_EPS, device, dtype)?,
                fc1: Lin::load(w, &format!("{p}.mlp.fc1"), device, dtype)?,
                fc2: Lin::load(w, &format!("{p}.mlp.fc2"), device, dtype)?,
            });
        }
        let cls = ld(w.get(&format!("{CLIP}.embeddings.class_embedding"), device, dtype)?.reshape(vec![1, d]))?;
        Ok(Self { cls, pos, pre: Norm::load(w, &format!("{CLIP}.pre_layrnorm"), enc::CLIP_EPS, device, dtype)?, blocks })
    }

    /// Патчи `[n, 1024]` (выход SAM) → `[n + 1, 1024]`.
    fn forward(&self, patches: &Tensor) -> Result<Tensor, UsvgError> {
        let x = fwd(Tensor::cat(&[&self.cls, patches], 0))?;
        let x = fwd(x.add(&self.pos))?;
        let mut x = self.pre.forward(&x)?;
        for b in &self.blocks {
            x = b.forward(&x)?;
        }
        Ok(x)
    }
}

// ───────────────────────────────── DeepEncoder ─────────────────────────────

pub struct DeepEncoder {
    sam: Sam,
    clip: Clip,
    projector: Lin,
    newline: Tensor,
    separator: Tensor,
    pub device: Device,
    pub dtype: DType,
}

impl DeepEncoder {
    pub fn load(w: &dyn EncoderWeights, device: Device, dtype: DType) -> Result<Self, UsvgError> {
        let n = |k: &str| -> Result<Tensor, UsvgError> { ld(w.get(k, device, dtype)?.reshape(vec![1, 1280])) };
        Ok(Self {
            sam: Sam::load(w, device, dtype)?,
            clip: Clip::load(w, device, dtype)?,
            projector: Lin::load(w, "model.projector.layers", device, dtype)?,
            newline: n("model.image_newline")?,
            separator: n("model.view_seperator")?,
            device,
            dtype,
        })
    }

    /// Число эмбеддингов картинки: строки сетки с разделителем и `view_seperator`.
    pub fn token_count() -> usize {
        enc::GRID * (enc::GRID + 1) + 1
    }

    /// `[3, 2048, 2048]` (нормированная) → `[1057, 1280]` в dtype энкодера.
    pub fn encode(&self, pixels: &[f32]) -> Result<Tensor, UsvgError> {
        let mut taps = Vec::new();
        self.encode_tapped(pixels, &mut taps)
    }

    /// Как [`Self::encode`], с промежуточными точками для сверки.
    pub fn encode_tapped(&self, pixels: &[f32], taps: &mut Vec<(String, Tensor)>) -> Result<Tensor, UsvgError> {
        let s = enc::IMAGE_SIZE;
        if pixels.len() != 3 * s * s {
            return Err(UsvgError::Forward(format!("картинка: {} значений, ждали 3×{s}×{s}", pixels.len())));
        }
        let pix = fwd(Tensor::from_vec(pixels.to_vec(), vec![1, 3, s, s], self.device).and_then(|t| t.to_dtype(self.dtype)))?;
        let sam = self.sam.forward(&pix, taps)?;
        taps.push(("sam.out".into(), sam.clone()));
        let (c, g) = (sam.dims()[1], sam.dims()[2]);
        let patches = fwd(sam.reshape(vec![c, g * g]).and_then(|t| t.transpose(0, 1)).and_then(|t| t.contiguous()))?;
        let clip = self.clip.forward(&patches)?;
        taps.push(("clip.out".into(), clip.clone()));
        let clip_tok = fwd(clip.narrow(0, 1, g * g).and_then(|t| t.contiguous()))?;
        let feats = fwd(Tensor::cat(&[&clip_tok, &patches], 1))?;
        let proj = self.projector.forward(&feats)?;
        taps.push(("proj.out".into(), proj.clone()));
        let mut rows: Vec<Tensor> = Vec::with_capacity(2 * g + 1);
        for r in 0..g {
            rows.push(fwd(proj.narrow(0, r * g, g).and_then(|t| t.contiguous()))?);
            rows.push(self.newline.clone());
        }
        rows.push(self.separator.clone());
        let refs: Vec<&Tensor> = rows.iter().collect();
        fwd(Tensor::cat(&refs, 0).and_then(|t| t.contiguous()))
    }
}
