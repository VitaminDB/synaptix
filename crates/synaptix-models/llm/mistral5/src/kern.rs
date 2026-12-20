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

#[allow(clippy::too_many_arguments)]
pub fn wide_read2(
    x: &Tensor,
    fac1: &Tensor,
    norm1: Option<&Tensor>,
    fac2: &Tensor,
    norm2: Option<&Tensor>,
    eps: f32,
    out_dt: DType,
) -> R<(Tensor, Tensor)> {
    let (t, s, h) = (x.dims()[0], x.dims()[1], x.dims()[2]);
    let out1 = empty(vec![t, h], out_dt, x.device())?;
    let out2 = empty(vec![t, h], out_dt, x.device())?;
    let mut a = Ink2Launch::default();
    a.a[0] = addr(x)?;
    a.a[1] = addr(&out1)?;
    a.a[2] = match norm1 { Some(w) => addr(w)?, None => 0 };
    a.a[3] = addr(fac1)?;
    a.a[4] = addr(&out2)?;
    a.a[5] = match norm2 { Some(w) => addr(w)?, None => 0 };
    a.a[6] = addr(fac2)?;
    a.f[0] = eps;
    a.u[0] = t as u32;
    a.u[1] = h as u32;
    a.u[2] = s as u32;
    a.u[3] = kind(out_dt)?;
    a.u[4] = kind(out_dt)?;
    launch(x.device(), "mistral5_wide_read2", &a, (t as u32, 1, 1), 1024)?;
    Ok((out1, out2))
}

#[allow(clippy::too_many_arguments)]
fn wide_write_read_args(
    x: &Tensor,
    u: &Tensor,
    u2: Option<&Tensor>,
    coef: &Tensor,
    fac1: &Tensor,
    norm1: Option<&Tensor>,
    eps: f32,
    out_dt: DType,
) -> R<(Ink2Launch, Tensor, usize)> {
    let (t, s, h) = (x.dims()[0], x.dims()[1], x.dims()[2]);
    let u = contig(u)?;
    let u2 = u2.map(contig).transpose()?;
    let out1 = empty(vec![t, h], out_dt, x.device())?;
    let mut a = Ink2Launch::default();
    a.a[0] = addr(x)?;
    a.a[1] = addr(&u)?;
    a.a[2] = match &u2 { Some(v) => addr(v)?, None => 0 };
    a.a[3] = addr(coef)?;
    a.a[4] = addr(&out1)?;
    a.a[5] = match norm1 { Some(w) => addr(w)?, None => 0 };
    a.a[6] = addr(fac1)?;
    a.f[0] = eps;
    a.u[0] = t as u32;
    a.u[1] = h as u32;
    a.u[2] = s as u32;
    a.u[3] = kind(u.dtype())?;
    a.u[4] = match &u2 { Some(v) => kind(v.dtype())?, None => 0 };
    a.u[5] = kind(out_dt)?;
    Ok((a, out1, t))
}

#[allow(clippy::too_many_arguments)]
pub fn wide_write_read(
    x: &Tensor,
    u: &Tensor,
    u2: Option<&Tensor>,
    coef: &Tensor,
    fac: &Tensor,
    norm: Option<&Tensor>,
    eps: f32,
    out_dt: DType,
) -> R<Tensor> {
    let (a, out, t) = wide_write_read_args(x, u, u2, coef, fac, norm, eps, out_dt)?;
    launch(x.device(), "mistral5_wide_write_read", &a, (t as u32, 1, 1), 1024)?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn wide_write_read2(
    x: &Tensor,
    u: &Tensor,
    u2: Option<&Tensor>,
    coef: &Tensor,
    fac1: &Tensor,
    norm1: Option<&Tensor>,
    fac2: &Tensor,
    norm2: Option<&Tensor>,
    eps: f32,
    out_dt: DType,
) -> R<(Tensor, Tensor)> {
    let (mut a, out1, t) = wide_write_read_args(x, u, u2, coef, fac1, norm1, eps, out_dt)?;
    let out2 = empty(vec![t, x.dims()[2]], out_dt, x.device())?;
    a.a[7] = addr(&out2)?;
    a.a[8] = match norm2 { Some(w) => addr(w)?, None => 0 };
    a.a[9] = addr(fac2)?;
    a.u[6] = kind(out_dt)?;
    launch(x.device(), "mistral5_wide_write_read2", &a, (t as u32, 1, 1), 1024)?;
    Ok((out1, out2))
}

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

pub fn conv_silu_strided(x: &Tensor, c: usize, w: &Tensor, state: &Tensor, k: usize, per_token: Option<&Tensor>) -> R<Tensor> {
    let x = contig(x)?;
    let (t, stride) = (x.dims()[0], x.dims()[1]);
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
    a.u[4] = stride as u32;
    launch(x.device(), "mistral5_conv_silu", &a, (c.div_ceil(128) as u32, 1, 1), 128)?;
    Ok(out)
}

pub fn conv_silu(x: &Tensor, w: &Tensor, state: &Tensor, k: usize, per_token: Option<&Tensor>) -> R<Tensor> {
    conv_silu_strided(x, x.dims()[1], w, state, k, per_token)
}

#[allow(clippy::too_many_arguments)]
pub fn gdp_scan_strided(
    conv: &Tensor,
    db: &Tensor,
    db_off: usize,
    a_log: &Tensor,
    dt_bias: &Tensor,
    state: &Tensor,
    heads: usize,
    nh: usize,
    per_token: Option<&Tensor>,
) -> R<Tensor> {
    let t = conv.dims()[0];
    let db = contig(db)?;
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
    a.u[4] = db.dims()[1] as u32;
    a.u[5] = db_off as u32;
    a.u[6] = kind(db.dtype())?;
    launch(conv.device(), "mistral5_gdp_scan", &a, (heads as u32, 1, 1), 64)?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn gdp_scan(conv: &Tensor, db: &Tensor, a_log: &Tensor, dt_bias: &Tensor, state: &Tensor, heads: usize, nh: usize, per_token: Option<&Tensor>) -> R<Tensor> {
    gdp_scan_strided(conv, db, 0, a_log, dt_bias, state, heads, nh, per_token)
}

#[allow(clippy::too_many_arguments)]
pub fn gdp_scan_gate_norm(
    conv: &Tensor,
    qkvz: &Tensor,
    z_off: usize,
    db: &Tensor,
    a_log: &Tensor,
    dt_bias: &Tensor,
    state: &Tensor,
    o_norm: &Tensor,
    heads: usize,
    nh: usize,
    eps: f32,
    out_dt: DType,
) -> R<Tensor> {
    let qkvz = contig(qkvz)?;
    let db = contig(db)?;
    let out = empty(vec![1, heads * 64], out_dt, conv.device())?;
    let mut a = Ink2Launch::default();
    a.a[0] = addr(conv)?;
    a.a[1] = addr(&qkvz)?;
    a.a[2] = addr(a_log)?;
    a.a[3] = addr(dt_bias)?;
    a.a[4] = addr(state)?;
    a.a[5] = addr(o_norm)?;
    a.a[6] = addr(&out)?;
    a.a[7] = addr(&db)?;
    a.f[0] = eps;
    a.u[1] = heads as u32;
    a.u[2] = nh as u32;
    a.u[3] = kind(qkvz.dtype())?;
    a.u[4] = z_off as u32;
    a.u[6] = kind(out_dt)?;
    a.u[7] = kind(db.dtype())?;
    launch(conv.device(), "mistral5_gdp_scan_gate_norm", &a, (heads as u32, 1, 1), 64)?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn gdp_scan_chunked_strided(
    conv: &Tensor,
    db: &Tensor,
    db_off: usize,
    a_log: &Tensor,
    dt_bias: &Tensor,
    state: &mut Tensor,
    heads: usize,
    nh: usize,
) -> R<Tensor> {
    const CS: usize = 64;
    let t = conv.dims()[0];
    let dev = conv.device();
    let db = contig(db)?;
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
    a.u[4] = db.dims()[1] as u32;
    a.u[5] = db_off as u32;
    a.u[6] = kind(db.dtype())?;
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

#[allow(clippy::too_many_arguments)]
pub fn gdp_scan_chunked(conv: &Tensor, db: &Tensor, a_log: &Tensor, dt_bias: &Tensor, state: &mut Tensor, heads: usize, nh: usize) -> R<Tensor> {
    gdp_scan_chunked_strided(conv, db, 0, a_log, dt_bias, state, heads, nh)
}

#[allow(clippy::too_many_arguments)]
pub fn gate_norm_strided(o: &Tensor, z: &Tensor, z_off: usize, w: &Tensor, heads: usize, g: usize, eps: f32, out_dt: DType) -> R<Tensor> {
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
    a.u[5] = z.dims()[1] as u32;
    a.u[6] = z_off as u32;
    launch(o.device(), "mistral5_gate_norm", &a, (t as u32, heads as u32, 1), g.next_multiple_of(32) as u32)?;
    Ok(out)
}

pub fn gate_norm(o: &Tensor, z: &Tensor, w: &Tensor, heads: usize, g: usize, eps: f32, out_dt: DType) -> R<Tensor> {
    gate_norm_strided(o, z, 0, w, heads, g, eps, out_dt)
}

pub fn moe_reduce_norm(rows: &Tensor, w: &Tensor, lat_norm: &Tensor, t: usize, k: usize, eps: f32, out_dt: DType) -> R<Tensor> {
    let rows = contig(rows)?;
    let w = contig(w)?;
    let h = *rows.dims().last().expect("ранг ≥ 1");
    let out = empty(vec![t, h], out_dt, rows.device())?;
    let mut a = Ink2Launch::default();
    a.a[0] = addr(&rows)?;
    a.a[1] = addr(&w)?;
    a.a[2] = addr(lat_norm)?;
    a.a[3] = addr(&out)?;
    a.f[0] = eps;
    a.u[0] = t as u32;
    a.u[1] = h as u32;
    a.u[2] = k as u32;
    a.u[3] = kind(rows.dtype())?;
    a.u[4] = kind(out_dt)?;
    launch(rows.device(), "mistral5_moe_reduce_norm", &a, (t as u32, 1, 1), 256)?;
    Ok(out)
}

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

pub fn cache_put_kv(k_src: &Tensor, k_cache: &Tensor, v_src: &Tensor, v_cache: &Tensor, pos: &Tensor, ik: Option<(&Tensor, &Tensor)>) -> R<()> {
    let k_src = to(k_src, k_cache.dtype())?;
    let v_src = to(v_src, v_cache.dtype())?;
    let (t, d) = (k_src.dims()[0], k_src.numel() / k_src.dims()[0]);
    let mut a = Ink2Launch::default();
    a.a[0] = addr(&k_src)?;
    a.a[1] = addr(k_cache)?;
    a.a[2] = addr(&v_src)?;
    a.a[3] = addr(v_cache)?;
    a.a[4] = addr(pos)?;
    a.u[0] = t as u32;
    a.u[1] = d as u32;
    if let Some((is, ic)) = ik {
        let di = is.numel() / t;
        a.a[5] = addr(is)?;
        a.a[6] = addr(ic)?;
        a.u[2] = di as u32;
    }
    launch(k_src.device(), "mistral5_cache_put_kv", &a, (t as u32, 1, 1), 256)
}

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

pub fn idx_score_into(q: &Tensor, w: &Tensor, kcache: &Tensor, pos: &Tensor, out: &Tensor, s: usize) -> R<()> {
    let (t, nh, c) = (q.dims()[0], q.dims()[1], q.dims()[2]);
    if nh > 8 || c > 128 || c % 4 != 0 {
        return Err(fe(format!("индексатор: {nh} голов × {c} — ядро рассчитано на ≤ 8 × 128")));
    }
    let mut a = Ink2Launch::default();
    a.a[0] = addr(q)?;
    a.a[1] = addr(w)?;
    a.a[2] = addr(kcache)?;
    a.a[3] = addr(out)?;
    a.a[4] = addr(pos)?;
    a.u[0] = t as u32;
    a.u[1] = nh as u32;
    a.u[2] = c as u32;
    a.u[3] = s as u32;
    launch(q.device(), "mistral5_idx_score", &a, (t as u32, s.div_ceil(256) as u32, 1), 256)
}

pub fn idx_score(q: &Tensor, w: &Tensor, kcache: &Tensor, pos: &Tensor, s: usize) -> R<Tensor> {
    let t = q.dims()[0];
    let out = empty(vec![t, s], DType::F32, q.device())?;
    idx_score_into(q, w, kcache, pos, &out, s)?;
    Ok(out)
}

pub fn mqa_decode(q: &Tensor, k: &Tensor, v: &Tensor, pos: &Tensor, nh: usize, scale: f32) -> R<Tensor> {
    if q.dtype() != DType::BF16 || k.dtype() != DType::BF16 {
        return Err(fe("mqa_decode: ждём BF16"));
    }
    let out = empty(vec![1, nh * 256], DType::BF16, q.device())?;
    let mut a = Ink2Launch::default();
    a.a[0] = addr(q)?;
    a.a[1] = addr(k)?;
    a.a[2] = addr(v)?;
    a.a[3] = addr(pos)?;
    a.a[4] = addr(&out)?;
    a.f[0] = scale;
    a.u[1] = nh as u32;
    launch(q.device(), "mistral5_mqa_decode", &a, (nh as u32, 1, 1), 256)?;
    Ok(out)
}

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
