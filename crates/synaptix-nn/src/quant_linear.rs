use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::error::{Result, SynaptixError};
use synaptix_core::tensor::quant::QuantWeight;
use synaptix_core::tensor::Tensor;

use crate::linear::Linear;
use crate::module::Module;

pub enum QuantLinear {
    Dense(Linear),
    Quant { w: QuantWeight, bias: Option<Tensor> },
}

const F16_TARGET: f32 = 64.0;

fn prescale_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("SYNAPTIX_NO_ACT_PRESCALE").as_deref(), Ok("1")))
}

fn nvfp4_weight_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| matches!(std::env::var("SYNAPTIX_NVFP4_WO").as_deref(), Ok("1")))
}

fn quant_matmul(x: &Tensor, w: &QuantWeight) -> Result<Tensor> {
    quant_matmul_target(x, w, F16_TARGET)
}

/// `target` — к какому максимуму приводится вход перед GEMM в F16. Выход
/// такого GEMM тоже F16: `|y| ≤ target·‖w_row‖₁`, и при огромных активациях
/// (остаточный поток Qwen-Image ~10⁹) цель 64 даёт inf на выходе.
fn quant_matmul_target(x: &Tensor, w: &QuantWeight, target: f32) -> Result<Tensor> {
    let in_dt = x.dtype();
    if in_dt == DType::F16 {
        return x.linear_quant(w);
    }
    // Q8Row (CPU): активации квантуются в int8 блоками по 32 со своей шкалой внутри ядра,
    // выход — в типе входа (F32/BF16). Предмасштаб и F16-круг (abs/max/умножения, приведения
    // туда-обратно и F16-округление выхода) не нужны и стоили дороже самого GEMM.
    if w.dtype() == DType::Q8Row && x.device().is_cpu() {
        return x.linear_quant(w);
    }
    // MXFP8 с BF16-активацией: квант и GEMM нативные, выход BF16. Пред-
    // масштаб не нужен — E8M0-шкалы блоков (2^±127) не насыщаются, в отличие
    // от e4m3-шкал NVFP4, а BF16-выход не переполняется.
    if in_dt == DType::BF16 && matches!(w.dtype(), DType::MXFP8 | DType::MXFP6) {
        if let Ok(y) = x.linear_quant(w) {
            return Ok(y);
        }
    }
    let native = in_dt == DType::BF16 && w.dtype() == DType::NVFP4 && !nvfp4_weight_only();
    if !prescale_enabled() {
        if native {
            return x.linear_quant(w);
        }
        return x.to_dtype(DType::F16)?.linear_quant(w)?.to_dtype(in_dt);
    }
    // NVFP4 с BF16: предмасштаб одним проходом (amax) прямо в квант и
    // prequant-GEMM — бит-в-бит с цепочкой ниже, без abs/max/broadcast_mul по x.
    if native && x.rank() >= 1 {
        let k = *x.dims().last().unwrap_or(&0);
        if let Ok((p, sc, scale)) = x.nvfp4_prescale_quant(target) {
            let m = x.numel() / k.max(1);
            if let Ok(y) = p.linear_quant_prequant(&sc, w, m, in_dt) {
                let mut dims = x.dims().to_vec();
                *dims.last_mut().unwrap() = w.n();
                return y.reshape(dims)?.broadcast_mul(&scale);
            }
        }
    }
    // max|x| в два этапа: по строкам (быстрое ядро reduce_rows), затем по
    // столбцу максимумов — одна общая редукция по всему тензору шла через
    // generic-путь и на больших активациях стоила больше самих квант-GEMM.
    let scale = match x
        .abs()
        .and_then(|t| if t.rank() >= 2 { t.max_keepdim(t.rank() - 1) } else { Ok(t) })
        .and_then(|t| t.max_all())
        .and_then(|t| t.to_dtype(DType::F32))
        .and_then(|t| t.mul_scalar(1.0 / target))
        .and_then(|t| t.add_scalar(f32::MIN_POSITIVE))
        .and_then(|t| t.reshape(vec![1]))
    {
        Ok(s) => s,
        Err(_) => return x.to_dtype(DType::F16)?.linear_quant(w)?.to_dtype(in_dt),
    };
    let inv = scale.recip()?.to_dtype(in_dt)?;
    let scale = scale.to_dtype(in_dt)?;
    let xs = x.broadcast_mul(&inv)?;
    let y = if native {
        xs.linear_quant(w)?
    } else {
        xs.to_dtype(DType::F16)?.linear_quant(w)?.to_dtype(in_dt)?
    };
    y.broadcast_mul(&scale)
}

impl QuantLinear {
    /// Несколько проекций одного входа (q/k/v, gate/up): вход квантуется один
    /// раз и идёт в prequant-GEMM каждой — бит-в-бит с отдельными `forward`
    /// (у них одинаковый вход → одинаковые шкала и квант). Иначе — по одной.
    pub fn forward_many(x: &Tensor, ls: &[&QuantLinear]) -> Result<Vec<Tensor>> {
        let dt = ls.iter().map(|l| l.quant_dtype()).collect::<Vec<_>>();
        let same = dt.first().copied().flatten().filter(|d| dt.iter().all(|x| *x == Some(*d)));
        let k = *x.dims().last().unwrap_or(&0);
        if let (Some(q), DType::BF16, true) = (same, x.dtype(), ls.len() > 1 && k > 0) {
            let m = x.numel() / k;
            let shared = match q {
                DType::NVFP4 if prescale_enabled() && !nvfp4_weight_only() => {
                    x.nvfp4_prescale_quant(F16_TARGET).ok().map(|(p, s, sc)| (p, s, Some(sc)))
                }
                DType::MXFP8 | DType::MXFP6 if m > 4 => x.mxfp8_quantize_act().ok().map(|(p, s)| (p, s, None)),
                _ => None,
            };
            if let Some((p, s, scale)) = shared {
                let mut out = Vec::with_capacity(ls.len());
                for l in ls {
                    let QuantLinear::Quant { w, bias } = l else { unreachable!() };
                    let mut dims = x.dims().to_vec();
                    *dims.last_mut().unwrap() = w.n();
                    let mut y = p.linear_quant_prequant(&s, w, m, DType::BF16)?.reshape(dims)?;
                    if let Some(sc) = &scale {
                        y = y.broadcast_mul(sc)?;
                    }
                    if let Some(b) = bias {
                        y = y.broadcast_add(b)?;
                    }
                    out.push(y);
                }
                return Ok(out);
            }
        }
        ls.iter().map(|l| l.forward(x)).collect()
    }

    pub fn build(
        weight: Tensor,
        bias: Option<Tensor>,
        quant_dtype: DType,
        compute: DType,
    ) -> Result<Self> {
        let dims = weight.dims();
        if dims.len() != 2 {
            return Err(SynaptixError::Unsupported("QuantLinear: weight must be 2D"));
        }
        let (n, k) = (dims[0], dims[1]);
        let bias_c = match bias {
            Some(b) => Some(b.to_dtype(compute)?),
            None => None,
        };
        let _ = (n, k);
        let quant = synaptix_core::prof::span("load.quantize", || weight.quantize_weight(quant_dtype))?;
        match quant {
            Some(w) => Ok(QuantLinear::Quant { w, bias: bias_c }),
            None => {
                let w = if weight.dtype() == compute {
                    weight
                } else {
                    weight.to_dtype(compute)?
                };
                Ok(QuantLinear::Dense(Linear::new(w, bias_c)?))
            }
        }
    }

    pub fn dense(weight: Tensor, bias: Option<Tensor>) -> Result<Self> {
        Ok(QuantLinear::Dense(Linear::new(weight, bias)?))
    }

    /// Как `forward`, но вход квант-GEMM с F16-выходом (MXFP8; NVFP4 на не-BF16
    /// входе) приводится к максимуму `target`, а не 64: у моделей с огромными
    /// активациями выход иначе переполняет F16. Плотный слой и нативный
    /// NVFP4 на BF16 (выход BF16) считаются как обычно.
    pub fn forward_target(&self, x: &Tensor, target: f32) -> Result<Tensor> {
        match self {
            QuantLinear::Dense(l) => l.forward(x),
            QuantLinear::Quant { w, bias } => {
                let y = quant_matmul_target(x, w, target)?;
                match bias {
                    Some(b) => synaptix_core::prof::span("qlinear.bias", || y.broadcast_add(b)),
                    None => Ok(y),
                }
            }
        }
    }

    pub fn is_quant(&self) -> bool {
        matches!(self, QuantLinear::Quant { .. })
    }

    pub fn forward_add(&self, x: &Tensor, residual: &Tensor) -> Result<Tensor> {
        match self {
            QuantLinear::Dense(l) => l.forward_add(x, residual),
            QuantLinear::Quant { w, bias } => {
                let y = quant_matmul(x, w)?;
                let y = match bias {
                    Some(b) => y.broadcast_add(b)?,
                    None => y,
                };
                y.add(residual)
            }
        }
    }

    pub fn to_device(&self, dev: Device) -> Result<Self> {
        match self {
            QuantLinear::Dense(l) => {
                let w = l.weight().to_device(dev)?;
                let b = l.bias().map(|t| t.to_device(dev)).transpose()?;
                Ok(QuantLinear::Dense(Linear::new(w, b)?))
            }
            QuantLinear::Quant { w, bias } => Ok(QuantLinear::Quant {
                w: w.to_device(dev)?,
                bias: bias.as_ref().map(|t| t.to_device(dev)).transpose()?,
            }),
        }
    }
}

impl QuantLinear {
    pub fn is_nvfp4(&self) -> bool {
        matches!(self, QuantLinear::Quant { w, .. } if w.dtype() == DType::NVFP4)
    }
    pub fn is_mxfp8(&self) -> bool {
        matches!(self, QuantLinear::Quant { w, .. } if w.dtype() == DType::MXFP8)
    }
    pub fn takes_mxfp8_act(&self) -> bool {
        matches!(self, QuantLinear::Quant { w, .. } if matches!(w.dtype(), DType::MXFP8 | DType::MXFP6))
    }
    pub fn quant_dtype(&self) -> Option<DType> {
        match self {
            QuantLinear::Quant { w, .. } => Some(w.dtype()),
            QuantLinear::Dense(_) => None,
        }
    }
    pub fn forward_prequant(
        &self,
        packed: &Tensor,
        scales: &Tensor,
        m: usize,
        out_dt: DType,
    ) -> Result<Tensor> {
        match self {
            QuantLinear::Quant { w, bias } => {
                let gemm_dt = if matches!(out_dt, DType::F16 | DType::BF16) {
                    out_dt
                } else {
                    DType::F16
                };
                let y = packed.linear_quant_prequant(scales, w, m, gemm_dt)?;
                let y = if y.dtype() == out_dt { y } else { y.to_dtype(out_dt)? };
                match bias {
                    Some(b) => y.broadcast_add(b),
                    None => Ok(y),
                }
            }
            QuantLinear::Dense(_) => Err(SynaptixError::Unsupported("forward_prequant: Dense")),
        }
    }
}

impl Module for QuantLinear {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            QuantLinear::Dense(l) => l.forward(x),
            QuantLinear::Quant { w, bias } => {
                // Q8Row на CPU: смещение — в эпилоге GEMM, без отдельного прохода по выходу.
                if w.dtype() == DType::Q8Row && x.device().is_cpu() {
                    return x.linear_quant_bias(w, bias.as_ref());
                }
                let y = quant_matmul(x, w)?;
                match bias {
                    Some(b) => synaptix_core::prof::span("qlinear.bias", || y.broadcast_add(b)),
                    None => Ok(y),
                }
            }
        }
    }
}
