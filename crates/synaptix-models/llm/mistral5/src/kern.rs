//! Обёртки над ядрами `mistral5.cu` (и общими `hy4_rms`): тензоры → адреса.

use synaptix_core::backend::{registry, Ink2Launch};
use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;
use synaptix_llm_common::ModelError;

pub type R<T> = Result<T, ModelError>;

pub fn fe(e: impl std::fmt::Display) -> ModelError {
    ModelError::Forward(format!("mistral5: {e}"))
}

pub fn addr(t: &Tensor) -> R<u64> {
    if !t.is_contiguous() {
        return Err(fe("тензор не contiguous"));
    }
    t.device_address().ok_or_else(|| fe("тензор не на карте"))
}

fn launch(dev: Device, name: &str, a: &Ink2Launch, grid: (u32, u32, u32), block: u32) -> R<()> {
    registry::backend_for(dev).map_err(fe)?.hy4_launch(dev, name, a, grid, block).map_err(fe)
}

pub fn empty(shape: Vec<usize>, dt: DType, dev: Device) -> R<Tensor> {
    Tensor::empty_uninit(shape, dt, dev).map_err(fe)
}

pub fn zeros(shape: Vec<usize>, dt: DType, dev: Device) -> R<Tensor> {
    Tensor::zeros(shape, dt, dev).map_err(fe)
}

/// Код типа для ядер: 0 F32, 1 BF16, 2 F16.
pub fn kind(dt: DType) -> R<u32> {
    match dt {
        DType::F32 => Ok(0),
        DType::BF16 => Ok(1),
        DType::F16 => Ok(2),
        o => Err(fe(format!("тип {o:?} ядрам не годится"))),
    }
}

pub fn contig(t: &Tensor) -> R<Tensor> {
    if t.is_contiguous() { Ok(t.clone()) } else { t.contiguous().map_err(fe) }
}

pub fn to(t: &Tensor, dt: DType) -> R<Tensor> {
    let t = contig(t)?;
    if t.dtype() == dt { Ok(t) } else { contig(&t.to_dtype(dt).map_err(fe)?) }
}

/// RMS-норма строк `[T, H]` с весом F32 → `out_dt`.
pub fn rms(x: &Tensor, w: Option<&Tensor>, eps: f32, out_dt: DType) -> R<Tensor> {
    let x = contig(x)?;
    let h = *x.dims().last().expect("ранг ≥ 1");
    let t = x.numel() / h;
    let out = empty(x.dims().to_vec(), out_dt, x.device())?;
    let mut a = Ink2Launch::default();
    a.a[0] = addr(&x)?;
    a.a[1] = match w { Some(w) => addr(w)?, None => 0 };
    a.a[2] = addr(&out)?;
    a.u[0] = t as u32;
    a.u[1] = h as u32;
    a.u[3] = kind(x.dtype())?;
    a.u[4] = kind(out_dt)?;
    a.f[0] = eps;
    launch(x.device(), "hy4_rms", &a, (t as u32, 1, 1), 256)?;
    Ok(out)
}

/// Потоки `[T, S, H]` F32 из строк эмбеддинга `[T, H]` F32.
pub fn wide_init(e: &Tensor, s: usize) -> R<Tensor> {
    let (t, h) = (e.dims()[0], e.dims()[1]);
    let x = empty(vec![t, s, h], DType::F32, e.device())?;
    let mut a = Ink2Launch::default();
    a.a[0] = addr(e)?;
    a.a[1] = addr(&x)?;
    a.u[0] = t as u32;
    a.u[1] = h as u32;
    a.u[2] = s as u32;
    launch(e.device(), "mistral5_wide_init", &a, (t as u32, h.div_ceil(256) as u32, 1), 256)?;
    Ok(x)
}

/// Чтение потоков: `Σ f_s·x_s`, затем RMSNorm с весом (`norm = None` — без нормы).
pub fn wide_read(x: &Tensor, factors: &Tensor, norm: Option<&Tensor>, eps: f32, out_dt: DType) -> R<Tensor> {
    let (t, s, h) = (x.dims()[0], x.dims()[1], x.dims()[2]);
    let out = empty(vec![t, h], out_dt, x.device())?;
    let mut a = Ink2Launch::default();
    a.a[0] = addr(x)?;
    a.a[1] = addr(&out)?;
    a.a[2] = match norm { Some(w) => addr(w)?, None => 0 };
    a.a[3] = addr(factors)?;
    a.f[0] = eps;
    a.u[0] = t as u32;
    a.u[1] = h as u32;
    a.u[2] = s as u32;
    a.u[3] = kind(out_dt)?;
    if h > 4 * 1024 {
        return Err(fe(format!("wide_read: H = {h} > 4096")));
    }
    launch(x.device(), "mistral5_wide_read", &a, (t as u32, 1, 1), 1024)?;
    Ok(out)
}

/// Запись в потоки на месте: `x_s = x_s·ret_s + (u + u2)·wr_s` (`coef` = `[wr; ret]`).
pub fn wide_write(x: &Tensor, u: &Tensor, u2: Option<&Tensor>, coef: &Tensor) -> R<()> {
    let (t, s, h) = (x.dims()[0], x.dims()[1], x.dims()[2]);
    let u = contig(u)?;
    let u2 = u2.map(contig).transpose()?;
    let mut a = Ink2Launch::default();
    a.a[0] = addr(x)?;
    a.a[1] = addr(&u)?;
    a.a[2] = match &u2 { Some(v) => addr(v)?, None => 0 };
    a.a[3] = addr(coef)?;
    a.u[0] = t as u32;
    a.u[1] = h as u32;
    a.u[2] = s as u32;
    a.u[3] = kind(u.dtype())?;
    a.u[4] = match &u2 { Some(v) => kind(v.dtype())?, None => 0 };
    launch(x.device(), "mistral5_wide_write", &a, (t as u32, h.div_ceil(256) as u32, 1), 256)
}

/// Причинная свёртка с состоянием и SiLU: `[T, C]` → `[T, C]` F32.
/// `per_token` — куда писать окно свёртки после каждого токена `[T, K-1, C]`.
pub fn conv_silu(x: &Tensor, w: &Tensor, state: &Tensor, k: usize, per_token: Option<&Tensor>) -> R<Tensor> {
    let x = contig(x)?;
    let (t, c) = (x.dims()[0], x.dims()[1]);
    let out = empty(vec![t, c], DType::F32, x.device())?;
    let mut a = Ink2Launch::default();
    a.a[0] = addr(&x)?;
    a.a[1] = addr(w)?;
    a.a[2] = addr(state)?;
    a.a[3] = addr(&out)?;
    if let Some(p) = per_token {
        a.a[4] = addr(p)?;
    }
    a.u[0] = t as u32;
    a.u[1] = c as u32;
    a.u[2] = k as u32;
    a.u[3] = kind(x.dtype())?;
    launch(x.device(), "mistral5_conv_silu", &a, (c.div_ceil(128) as u32, 1, 1), 128)?;
    Ok(out)
}

/// Скан GDP: свёрнутые q|k|v `[T, C]`, логиты затухания и β `[T, H + H·NH]` →
/// выход `[T, H, 64]` F32; состояние `[H, 128, 64]` обновляется. `per_token` —
/// куда писать состояние после каждого токена `[T, H, 128, 64]` (откат спекуляции).
#[allow(clippy::too_many_arguments)]
pub fn gdp_scan(conv: &Tensor, db: &Tensor, a_log: &Tensor, dt_bias: &Tensor, state: &Tensor, heads: usize, nh: usize, per_token: Option<&Tensor>) -> R<Tensor> {
    let t = conv.dims()[0];
    let db = to(db, DType::F32)?;
    let out = empty(vec![t, heads, 64], DType::F32, conv.device())?;
    let mut a = Ink2Launch::default();
    a.a[0] = addr(conv)?;
    a.a[1] = addr(&db)?;
    a.a[2] = addr(a_log)?;
    a.a[3] = addr(dt_bias)?;
    a.a[4] = addr(state)?;
    a.a[5] = addr(&out)?;
    if let Some(p) = per_token {
        a.a[6] = addr(p)?;
    }
    a.u[0] = t as u32;
    a.u[1] = heads as u32;
    a.u[2] = nh as u32;
    launch(conv.device(), "mistral5_gdp_scan", &a, (heads as u32, 1, 1), 64)?;
    Ok(out)
}

/// Чанковый скан GDP для длинного куска: `NH` отражений шага — подшаги общего
/// Gated DeltaNet (`gated_delta_rule_prefill`, чанк 64), см. `mistral5_gdp_expand`.
/// Вход и выход — как у [`gdp_scan`]; состояние `[H, 128, 64]` обновляется.
#[allow(clippy::too_many_arguments)]
pub fn gdp_scan_chunked(conv: &Tensor, db: &Tensor, a_log: &Tensor, dt_bias: &Tensor, state: &mut Tensor, heads: usize, nh: usize) -> R<Tensor> {
    const CS: usize = 64;
    let t = conv.dims()[0];
    let dev = conv.device();
    let db = contig(&to(db, DType::F32)?)?;
    let tp = (t * nh).div_ceil(CS) * CS;
    let q = empty(vec![heads, tp, 128], DType::F32, dev)?;
    let k = empty(vec![heads, tp, 128], DType::F32, dev)?;
    let v = empty(vec![heads, tp, 64], DType::F32, dev)?;
    let g = empty(vec![heads, tp], DType::F32, dev)?;
    let beta = empty(vec![heads, tp], DType::F32, dev)?;
    let mut a = Ink2Launch::default();
    a.a[0] = addr(conv)?;
    a.a[1] = addr(&db)?;
    a.a[2] = addr(a_log)?;
    a.a[3] = addr(dt_bias)?;
    a.a[4] = addr(&q)?;
    a.a[5] = addr(&k)?;
    a.a[6] = addr(&v)?;
    a.a[7] = addr(&g)?;
    a.a[8] = addr(&beta)?;
    a.u[0] = t as u32;
    a.u[1] = heads as u32;
    a.u[2] = nh as u32;
    a.u[3] = tp as u32;
    launch(dev, "mistral5_gdp_expand", &a, (tp as u32, heads as u32, 1), 128)?;
    let o = q.gated_delta_rule_prefill(&k, &v, &g, &beta, state, 1.0 / (128f32).sqrt(), CS).map_err(fe)?;
    let out = empty(vec![t, heads, 64], DType::F32, dev)?;
    let mut a = Ink2Launch::default();
    a.a[0] = addr(&o)?;
    a.a[1] = addr(&out)?;
    a.u[0] = t as u32;
    a.u[1] = heads as u32;
    a.u[2] = nh as u32;
    a.u[3] = tp as u32;
    launch(dev, "mistral5_gdp_gather", &a, (t as u32, heads as u32, 1), 64)?;
    Ok(out)
}

/// `o·silu(z)` и RMS-норма по группам `g` с весом → `out_dt`.
pub fn gate_norm(o: &Tensor, z: &Tensor, w: &Tensor, heads: usize, g: usize, eps: f32, out_dt: DType) -> R<Tensor> {
    let t = o.dims()[0];
    let z = contig(z)?;
    let out = empty(vec![t, heads * g], out_dt, o.device())?;
    let mut a = Ink2Launch::default();
    a.a[0] = addr(o)?;
    a.a[1] = addr(&z)?;
    a.a[2] = addr(w)?;
    a.a[3] = addr(&out)?;
    a.f[0] = eps;
    a.u[0] = t as u32;
    a.u[1] = heads as u32;
    a.u[2] = g as u32;
    a.u[3] = kind(z.dtype())?;
    a.u[4] = kind(out_dt)?;
    launch(o.device(), "mistral5_gate_norm", &a, (t as u32, heads as u32, 1), g.next_multiple_of(32) as u32)?;
    Ok(out)
}

/// Строки `[T, D]` в кэш `[CAP, D]` по позициям `pos` (I32 `[T]`).
pub fn cache_put(src: &Tensor, cache: &Tensor, pos: &Tensor) -> R<()> {
    let src = to(src, cache.dtype())?;
    let (t, d) = (src.dims()[0], src.numel() / src.dims()[0]);
    let mut a = Ink2Launch::default();
    a.a[0] = addr(&src)?;
    a.a[1] = addr(cache)?;
    a.a[2] = addr(pos)?;
    a.u[0] = t as u32;
    a.u[1] = d as u32;
    a.u[3] = cache.dtype().bytes_for_numel(1) as u32;
    launch(src.device(), "mistral5_cache_put", &a, (t as u32, 1, 1), 256)
}

/// `relu(L·tanh(x/L))²` → `out_dt`.
pub fn relu2c(x: &Tensor, lim: f32, out_dt: DType) -> R<Tensor> {
    let x = contig(x)?;
    let n = x.numel();
    let out = empty(x.dims().to_vec(), out_dt, x.device())?;
    let mut a = Ink2Launch::default();
    a.a[0] = addr(&x)?;
    a.a[1] = addr(&out)?;
    a.f[0] = lim;
    a.u[0] = n as u32;
    a.u[1] = (n as u64 >> 32) as u32;
    a.u[3] = kind(x.dtype())?;
    a.u[4] = kind(out_dt)?;
    let blocks = n.div_ceil(256).min(4096) as u32;
    launch(x.device(), "mistral5_relu2c", &a, (blocks.max(1), 1, 1), 256)?;
    Ok(out)
}

/// LayerNorm строк `[T, D]` с весом и смещением F32 → `out_dt`.
pub fn layernorm(x: &Tensor, w: &Tensor, b: &Tensor, eps: f32, out_dt: DType) -> R<Tensor> {
    let x = contig(x)?;
    let d = *x.dims().last().expect("ранг ≥ 1");
    let t = x.numel() / d;
    let out = empty(vec![t, d], out_dt, x.device())?;
    let mut a = Ink2Launch::default();
    a.a[0] = addr(&x)?;
    a.a[1] = addr(w)?;
    a.a[2] = addr(b)?;
    a.a[3] = addr(&out)?;
    a.f[0] = eps;
    a.u[0] = t as u32;
    a.u[1] = d as u32;
    a.u[3] = kind(x.dtype())?;
    a.u[4] = kind(out_dt)?;
    launch(x.device(), "mistral5_layernorm", &a, (t as u32, 1, 1), 256)?;
    Ok(out)
}

/// Оценки индексатора `[T, S]` F32 (столбцы `s > pos` не пишутся).
pub fn idx_score(q: &Tensor, w: &Tensor, kcache: &Tensor, pos: &Tensor, s: usize) -> R<Tensor> {
    let (t, nh, c) = (q.dims()[0], q.dims()[1], q.dims()[2]);
    if nh > 8 || c > 128 || c % 4 != 0 {
        return Err(fe(format!("индексатор: {nh} голов × {c} — ядро рассчитано на ≤ 8 × 128")));
    }
    let out = zeros(vec![t, s], DType::F32, q.device())?;
    let mut a = Ink2Launch::default();
    a.a[0] = addr(q)?;
    a.a[1] = addr(w)?;
    a.a[2] = addr(kcache)?;
    a.a[3] = addr(&out)?;
    a.a[4] = addr(pos)?;
    a.u[0] = t as u32;
    a.u[1] = nh as u32;
    a.u[2] = c as u32;
    a.u[3] = s as u32;
    launch(q.device(), "mistral5_idx_score", &a, (t as u32, s.div_ceil(256) as u32, 1), 256)?;
    Ok(out)
}

/// Разреженное MQA: `q` `[T, NH, 256]` BF16 по позициям `idx` `[T, K]` U32.
pub fn sparse_attn(q: &Tensor, k: &Tensor, v: &Tensor, idx: &Tensor, scale: f32) -> R<Tensor> {
    let (t, nh, d) = (q.dims()[0], q.dims()[1], q.dims()[2]);
    if d != 256 || q.dtype() != DType::BF16 || k.dtype() != DType::BF16 {
        return Err(fe("разреженное внимание: ждём BF16 и головы 256"));
    }
    let kk = idx.dims()[1];
    let out = empty(vec![t, nh, d], DType::BF16, q.device())?;
    let mut a = Ink2Launch::default();
    a.a[0] = addr(q)?;
    a.a[1] = addr(k)?;
    a.a[2] = addr(v)?;
    a.a[3] = addr(idx)?;
    a.a[4] = addr(&out)?;
    a.f[0] = scale;
    a.u[0] = t as u32;
    a.u[1] = nh as u32;
    a.u[2] = kk as u32;
    launch(q.device(), "mistral5_sparse_attn", &a, (t as u32, nh as u32, 1), 256)?;
    Ok(out)
}
