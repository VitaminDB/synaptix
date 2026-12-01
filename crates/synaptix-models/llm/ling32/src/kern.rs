//! Обёртки над CUDA-ядрами Ling-3.2-Air (`hy4.cu` / `ling32_*`).

use synaptix_core::backend::Ink2Launch;
use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;
use synaptix_llm_common::ModelError;

pub type R<T> = Result<T, ModelError>;

fn fe(e: impl std::fmt::Display) -> ModelError {
    ModelError::Forward(e.to_string())
}

fn addr(t: &Tensor) -> R<u64> {
    t.cuda_region().map(|(a, _)| a).map_err(fe)
}

fn launch(dev: Device, name: &str, a: &Ink2Launch, grid: (u32, u32, u32), block: u32) -> R<()> {
    synaptix_core::backend::registry::backend_for(dev)
        .map_err(fe)?
        .hy4_launch(dev, name, a, grid, block)
        .map_err(fe)
}

pub fn empty(shape: Vec<usize>, dt: DType, dev: Device) -> R<Tensor> {
    Tensor::empty_uninit(shape, dt, dev).map_err(fe)
}

pub fn zeros(shape: Vec<usize>, dt: DType, dev: Device) -> R<Tensor> {
    Tensor::zeros(shape, dt, dev).map_err(fe)
}

pub fn to(t: &Tensor, dt: DType) -> R<Tensor> {
    if t.dtype() == dt {
        Ok(t.clone())
    } else {
        t.to_dtype(dt).map_err(fe)
    }
}

pub fn contig(t: &Tensor) -> R<Tensor> {
    if t.is_contiguous() {
        Ok(t.clone())
    } else {
        t.contiguous().map_err(fe)
    }
}

/// Graph-safe gather строк из таблицы `[V, H]` (BF16/F16) по `ids [T]` (U32) без D2H.
pub fn gather_u16(table: &Tensor, ids: &Tensor) -> R<Tensor> {
    let v = table.dims()[0];
    let h = table.dims()[1];
    let t = ids.dims()[0];
    let dev = table.device();
    let out = empty(vec![t, h], table.dtype(), dev)?;
    let mut a = Ink2Launch::default();
    a.a[0] = addr(table)?;
    a.a[1] = addr(ids)?;
    a.a[2] = addr(&out)?;
    a.u[0] = t as u32;
    a.u[1] = h as u32;
    a.u[2] = v as u32;
    launch(dev, "gpt_oss_gather_u16", &a, (t as u32, (h as u32).div_ceil(256), 1), 256)?;
    Ok(out)
}

/// GPU scatter-add: `acc[tok_ids[n], :] += vals[n, :]` (F32).
pub fn scatter_add(acc: &Tensor, vals: &Tensor, tok_ids: &Tensor) -> R<()> {
    let n = vals.dims()[0];
    let h = vals.dims()[1];
    let dev = acc.device();
    let mut a = Ink2Launch::default();
    a.a[0] = addr(acc)?;
    a.a[1] = addr(vals)?;
    a.a[2] = addr(tok_ids)?;
    a.u[0] = n as u32;
    a.u[1] = h as u32;
    launch(dev, "gpt_oss_scatter_add", &a, (n as u32, (h as u32).div_ceil(256), 1), 256)
}

/// Слитый GPU scatter-add для BF16 без F32-буферов: `acc[tok_ids[n], :] += dn[n, :] * w[n]`.
pub fn scatter_add_bf16_w(acc: &Tensor, dn: &Tensor, w: &Tensor, tok_ids: &Tensor) -> R<()> {
    let n = dn.dims()[0];
    let h = dn.dims()[1];
    let dev = acc.device();
    let mut a = Ink2Launch::default();
    a.a[0] = addr(acc)?;
    a.a[1] = addr(dn)?;
    a.a[2] = addr(w)?;
    a.a[3] = addr(tok_ids)?;
    a.u[0] = n as u32;
    a.u[1] = h as u32;
    launch(dev, "ling32_scatter_add_bf16_w", &a, (n as u32, (h as u32).div_ceil(256), 1), 256)
}

/// Causal depthwise Conv1D (K=4, без bias) + SiLU, обновляет `state [C, 3]` in-place.
pub fn conv1d_silu(x: &Tensor, w: &Tensor, state: &Tensor) -> R<Tensor> {
    let t = x.dims()[0];
    let c = x.dims()[1];
    let dev = x.device();
    let out = empty(vec![t, c], DType::BF16, dev)?;
    let mut a = Ink2Launch::default();
    a.a[0] = addr(x)?;
    a.a[1] = addr(w)?;
    a.a[2] = addr(state)?;
    a.a[3] = addr(&out)?;
    a.u[0] = t as u32;
    a.u[1] = c as u32;
    let cg = (c as u32).div_ceil(256);
    if t <= 1 {
        launch(dev, "ling32_conv1d_silu", &a, (cg, 1, 1), 256)?;
    } else {
        launch(dev, "ling32_conv1d_silu_prefill", &a, (cg, (t as u32).div_ceil(32), 1), 256)?;
        let mut s = Ink2Launch::default();
        s.a[0] = addr(x)?;
        s.a[1] = addr(state)?;
        s.u[0] = t as u32;
        s.u[1] = c as u32;
        launch(dev, "ling32_conv1d_state_put", &s, (cg, 1, 1), 256)?;
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn kda_step(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g_in: &Tensor,
    beta_in: &Tensor,
    a_log: &Tensor,
    dt_bias: &Tensor,
    state: &Tensor,
    lower_bound: f32,
    q_scale: f32,
) -> R<Tensor> {
    let t = q.dims()[0];
    let h = q.dims()[1];
    let dev = q.device();
    let out = empty(vec![t, h, 128], DType::BF16, dev)?;
    if t >= 32 {
        const SUB: usize = 4096;
        if t > SUB {
            let mut parts = Vec::with_capacity(t.div_ceil(SUB));
            let mut off = 0usize;
            while off < t {
                let len = (t - off).min(SUB);
                let qs = q.narrow(0, off, len).map_err(fe)?.contiguous().map_err(fe)?;
                let ks = k.narrow(0, off, len).map_err(fe)?.contiguous().map_err(fe)?;
                let vs = v.narrow(0, off, len).map_err(fe)?.contiguous().map_err(fe)?;
                let gs = g_in.narrow(0, off, len).map_err(fe)?.contiguous().map_err(fe)?;
                let bs = beta_in.narrow(0, off, len).map_err(fe)?.contiguous().map_err(fe)?;
                parts.push(kda_step(&qs, &ks, &vs, &gs, &bs, a_log, dt_bias, state, lower_bound, q_scale)?);
                off += len;
            }
            let refs: Vec<&Tensor> = parts.iter().collect();
            return Tensor::cat(&refs, 0).map_err(fe);
        }
        let n_chunks = t.div_ceil(32);
        let qn = empty(vec![h, t, 128], DType::F32, dev)?;
        let kn = empty(vec![h, t, 128], DType::F32, dev)?;
        let gc = empty(vec![h, t, 128], DType::F32, dev)?;
        let bt = empty(vec![h, t], DType::F32, dev)?;
        let mut p = Ink2Launch::default();
        p.a[0] = addr(q)?;
        p.a[1] = addr(k)?;
        p.a[2] = addr(g_in)?;
        p.a[3] = addr(beta_in)?;
        p.a[4] = addr(a_log)?;
        p.a[5] = addr(dt_bias)?;
        p.a[6] = addr(&qn)?;
        p.a[7] = addr(&kn)?;
        p.a[8] = addr(&gc)?;
        p.a[9] = addr(&bt)?;
        p.u[0] = t as u32;
        p.u[1] = h as u32;
        p.f[0] = lower_bound;
        p.f[1] = q_scale;
        launch(dev, "ling32_kda_chunk_prep", &p, (n_chunks as u32, h as u32, 1), 128)?;

        let w_buf = empty(vec![h, t, 128], DType::BF16, dev)?;
        let u_buf = empty(vec![h, t, 128], DType::BF16, dev)?;
        let qd_buf = empty(vec![h, t, 128], DType::BF16, dev)?;
        let ke_buf = empty(vec![h, t, 128], DType::BF16, dev)?;
        let qk_buf = empty(vec![h, n_chunks, 32, 32], DType::BF16, dev)?;
        let ge_buf = empty(vec![h, n_chunks, 128], DType::F32, dev)?;
        let mut w = Ink2Launch::default();
        w.a[0] = addr(&qn)?;
        w.a[1] = addr(&kn)?;
        w.a[2] = addr(&gc)?;
        w.a[3] = addr(&bt)?;
        w.a[4] = addr(v)?;
        w.a[5] = addr(&w_buf)?;
        w.a[6] = addr(&u_buf)?;
        w.a[7] = addr(&qd_buf)?;
        w.a[8] = addr(&ke_buf)?;
        w.a[9] = addr(&qk_buf)?;
        w.a[10] = addr(&ge_buf)?;
        w.u[0] = t as u32;
        w.u[1] = h as u32;
        w.u[2] = n_chunks as u32;
        launch(dev, "ling32_kda_chunk_wy", &w, (n_chunks as u32, h as u32, 1), 128)?;
        drop(qn);
        drop(kn);
        drop(gc);
        drop(bt);

        let mut s = Ink2Launch::default();
        s.a[0] = addr(&w_buf)?;
        s.a[1] = addr(&u_buf)?;
        s.a[2] = addr(&qd_buf)?;
        s.a[3] = addr(&ke_buf)?;
        s.a[4] = addr(&qk_buf)?;
        s.a[5] = addr(&ge_buf)?;
        s.a[6] = addr(state)?;
        s.a[7] = addr(&out)?;
        s.u[0] = t as u32;
        s.u[1] = h as u32;
        s.u[2] = n_chunks as u32;
        launch(dev, "ling32_kda_chunk_state", &s, (4, h as u32, 1), 128)?;
        return Ok(out);
    }
    let mut a = Ink2Launch::default();
    a.a[0] = addr(q)?;
    a.a[1] = addr(k)?;
    a.a[2] = addr(v)?;
    a.a[3] = addr(g_in)?;
    a.a[4] = addr(beta_in)?;
    a.a[5] = addr(a_log)?;
    a.a[6] = addr(dt_bias)?;
    a.a[7] = addr(state)?;
    a.a[8] = addr(&out)?;
    a.u[0] = t as u32;
    a.u[1] = h as u32;
    a.f[0] = lower_bound;
    a.f[1] = q_scale;
    launch(dev, "ling32_kda_step", &a, (4, h as u32, 1), 32)?;
    Ok(out)
}

/// `FusedRMSNormGated(o, g, w, eps, activation='sigmoid')`: `[T, H, 128]` BF16.
pub fn rmsnorm_gated_sigmoid(o: &Tensor, g: &Tensor, w: &Tensor, eps: f32) -> R<Tensor> {
    let t = o.dims()[0];
    let h = o.dims()[1];
    let dev = o.device();
    let out = empty(vec![t, h, 128], DType::BF16, dev)?;
    let mut a = Ink2Launch::default();
    a.a[0] = addr(o)?;
    a.a[1] = addr(g)?;
    a.a[2] = addr(w)?;
    a.a[3] = addr(&out)?;
    a.u[0] = t as u32;
    a.u[1] = h as u32;
    a.f[0] = eps;
    launch(dev, "ling32_rmsnorm_gated_sigmoid", &a, (t as u32, h as u32, 1), 128)?;
    Ok(out)
}

/// In-place pair-interleaved RoPE (rope_dim=64) на срезе `[col_off .. col_off + 64]` тензора `[T, H, stride]` BF16.
pub fn mla_rope_interleave(
    x: &Tensor,
    cos_table: &Tensor,
    sin_table: &Tensor,
    pos: &Tensor,
    t: usize,
    h: usize,
    stride: usize,
    col_off: usize,
) -> R<()> {
    let dev = x.device();
    let mut a = Ink2Launch::default();
    a.a[0] = addr(x)?;
    a.a[1] = addr(cos_table)?;
    a.a[2] = addr(sin_table)?;
    a.a[3] = addr(pos)?;
    a.u[0] = t as u32;
    a.u[1] = h as u32;
    a.u[2] = stride as u32;
    a.u[3] = col_off as u32;
    launch(dev, "ling32_mla_rope_interleave", &a, (t as u32, (h as u32).div_ceil(8), 1), 256)
}

/// In-place pair-interleaved 3D M-RoPE (video_rope layout) по `pos3 [3, T]` i32.
#[allow(clippy::too_many_arguments)]
pub fn mla_mrope_interleave(
    x: &Tensor,
    cos_table: &Tensor,
    sin_table: &Tensor,
    pos3: &Tensor,
    t: usize,
    h: usize,
    stride: usize,
    col_off: usize,
    hw_dim: usize,
) -> R<()> {
    let dev = x.device();
    let mut a = Ink2Launch::default();
    a.a[0] = addr(x)?;
    a.a[1] = addr(cos_table)?;
    a.a[2] = addr(sin_table)?;
    a.a[3] = addr(pos3)?;
    a.u[0] = t as u32;
    a.u[1] = h as u32;
    a.u[2] = stride as u32;
    a.u[3] = col_off as u32;
    a.u[4] = hw_dim as u32;
    launch(dev, "ling32_mla_mrope_interleave", &a, (t as u32, (h as u32).div_ceil(8), 1), 256)
}

/// Вставка строк эмбеддингов медиа: `dst[dst_idx[n], :] = src[n, :]` (BF16).
pub fn splice_rows_bf16(dst: &Tensor, src: &Tensor, dst_idx: &Tensor) -> R<()> {
    let n = src.dims()[0];
    if n == 0 {
        return Ok(());
    }
    let h = dst.dims()[1];
    let dev = dst.device();
    let mut a = Ink2Launch::default();
    a.a[0] = addr(dst)?;
    a.a[1] = addr(src)?;
    a.a[2] = addr(dst_idx)?;
    a.u[0] = n as u32;
    a.u[1] = h as u32;
    launch(dev, "ling32_splice_rows_bf16", &a, (n as u32, (h as u32).div_ceil(256), 1), 256)
}

/// Запись `[c_kv_norm (512) || k_rot (64)]` в сжатый KV-кэш `[CAP, 576]` BF16.
pub fn mla_kv_put(c_kv_norm: &Tensor, compressed_kv: &Tensor, kv_cache: &Tensor, pos: &Tensor) -> R<()> {
    let t = c_kv_norm.dims()[0];
    let cap = kv_cache.dims()[0];
    let dev = c_kv_norm.device();
    let mut a = Ink2Launch::default();
    a.a[0] = addr(c_kv_norm)?;
    a.a[1] = addr(compressed_kv)?;
    a.a[2] = addr(kv_cache)?;
    a.a[3] = addr(pos)?;
    a.u[0] = t as u32;
    a.u[1] = cap as u32;
    launch(dev, "ling32_mla_kv_put", &a, (t as u32, 1, 1), 256)
}

#[allow(clippy::too_many_arguments)]
pub fn mla_prefill(
    q_raw: &Tensor,
    w_uk: &Tensor,
    w_uv: &Tensor,
    kv_cache: &Tensor,
    pos: &Tensor,
    kv_total: usize,
    nh: usize,
    scale: f32,
) -> R<Tensor> {
    let t = q_raw.dims()[0];
    let cap = kv_cache.dims()[0];
    let dev = q_raw.device();
    let out = empty(vec![t, nh, 128], DType::BF16, dev)?;
    let w_uk_2d = w_uk.reshape(vec![nh * 128, 512]).map_err(fe)?;
    let w_uv_2d = w_uv.reshape(vec![nh * 128, 512]).map_err(fe)?;

    const KV_TILE: usize = 4096;
    let total = kv_total.min(cap);
    let n_tiles = total.div_ceil(KV_TILE).max(1);
    let (o_acc, m_acc, l_acc) = if n_tiles > 1 {
        (
            Some(empty(vec![t, nh, 128], DType::F32, dev)?),
            Some(empty(vec![t, nh], DType::F32, dev)?),
            Some(empty(vec![t, nh], DType::F32, dev)?),
        )
    } else {
        (None, None, None)
    };
    let o_acc_ptr = match &o_acc { Some(x) => addr(x)?, None => addr(&out)? };
    let m_acc_ptr = match &m_acc { Some(x) => addr(x)?, None => addr(&out)? };
    let l_acc_ptr = match &l_acc { Some(x) => addr(x)?, None => addr(&out)? };

    let mut jb = 0usize;
    let mut tile_idx = 0usize;
    while jb < total {
        let len = (total - jb).min(KV_TILE);
        let c_kv = kv_cache
            .narrow(0, jb, len)
            .map_err(fe)?
            .narrow(1, 0, 512)
            .map_err(fe)?
            .contiguous()
            .map_err(fe)?;
        let k_nope = c_kv.linear(&w_uk_2d).map_err(fe)?;
        let v = c_kv.linear(&w_uv_2d).map_err(fe)?;
        let mut a = Ink2Launch::default();
        a.a[0] = addr(q_raw)?;
        a.a[1] = addr(&k_nope)?;
        a.a[2] = addr(&v)?;
        a.a[3] = addr(kv_cache)?;
        a.a[4] = addr(pos)?;
        a.a[5] = o_acc_ptr;
        a.a[6] = m_acc_ptr;
        a.a[7] = l_acc_ptr;
        a.a[8] = addr(&out)?;
        a.u[0] = t as u32;
        a.u[1] = nh as u32;
        a.u[2] = len as u32;
        a.u[3] = cap as u32;
        a.u[4] = jb as u32;
        a.u[5] = u32::from(tile_idx == 0);
        a.u[6] = u32::from(tile_idx + 1 == n_tiles);
        a.f[0] = scale;
        launch(dev, "ling32_mla_prefill", &a, ((t as u32).div_ceil(64), nh as u32, 1), 128)?;
        jb += len;
        tile_idx += 1;
    }
    Ok(out)
}

/// Split-K Absorbed MLA декод (`T = 1`, CUDA-Graph safe).
#[allow(clippy::too_many_arguments)]
pub fn mla_decode_splitk(
    q_abs: &Tensor,
    q_raw: &Tensor,
    kv_cache: &Tensor,
    pos: &Tensor,
    part_m: &Tensor,
    part_l: &Tensor,
    part_o: &Tensor,
    nh: usize,
    scale: f32,
) -> R<Tensor> {
    let cap = kv_cache.dims()[0];
    let splits = part_m.dims()[1];
    let dev = q_abs.device();
    let out = empty(vec![1, nh, 512], DType::BF16, dev)?;

    let mut a = Ink2Launch::default();
    a.a[0] = addr(q_abs)?;
    a.a[1] = addr(q_raw)?;
    a.a[2] = addr(kv_cache)?;
    a.a[3] = addr(pos)?;
    a.a[4] = addr(part_m)?;
    a.a[5] = addr(part_l)?;
    a.a[6] = addr(part_o)?;
    a.u[0] = splits as u32;
    a.u[1] = nh as u32;
    a.u[2] = cap as u32;
    a.f[0] = scale;
    launch(dev, "ling32_mla_splitk", &a, (splits as u32, (nh as u32).div_ceil(32), 1), 256)?;

    let mut r = Ink2Launch::default();
    r.a[0] = addr(part_m)?;
    r.a[1] = addr(part_l)?;
    r.a[2] = addr(part_o)?;
    r.a[3] = addr(&out)?;
    r.u[0] = splits as u32;
    launch(dev, "ling32_mla_reduce", &r, (nh as u32, 1, 1), 128)?;
    Ok(out)
}

/// In-place head-wise sigmoid gate: `x [T, NH, 128] *= sigmoid(gate [T, NH])`.
pub fn mla_head_gate(x: &Tensor, gate: &Tensor) -> R<()> {
    let t = x.dims()[0];
    let nh = x.dims()[1];
    let dev = x.device();
    let mut a = Ink2Launch::default();
    a.a[0] = addr(x)?;
    a.a[1] = addr(gate)?;
    a.u[0] = t as u32;
    a.u[1] = nh as u32;
    launch(dev, "ling32_mla_head_gate", &a, (t as u32, nh as u32, 1), 128)
}

/// Батчевый BMM для Absorbed MLA (малые T / декод): `x [T, NH, in_stride]` × `w [NH, N, K]^T` → `[T, NH, N]` BF16.
#[allow(clippy::too_many_arguments)]
pub fn mla_bmm_bf16(
    x: &Tensor,
    w: &Tensor,
    t: usize,
    nh: usize,
    n: usize,
    k: usize,
    in_stride: usize,
) -> R<Tensor> {
    let dev = x.device();
    let out = empty(vec![t, nh, n], DType::BF16, dev)?;
    let mut a = Ink2Launch::default();
    a.a[0] = addr(x)?;
    a.a[1] = addr(w)?;
    a.a[2] = addr(&out)?;
    a.u[0] = t as u32;
    a.u[1] = nh as u32;
    a.u[2] = n as u32;
    a.u[3] = k as u32;
    a.u[4] = in_stride as u32;
    launch(dev, "ling32_mla_bmm_bf16", &a, (nh as u32, (n as u32).div_ceil(4), t as u32), 128)?;
    Ok(out)
}

/// Групповой роутер Ling-3.2: sigmoid + expert_bias + top-2/группа → top-4 группы → top-8 экспертов.
pub fn router_group_topk(
    logits: &Tensor,
    expert_bias: &Tensor,
    n_group: usize,
    topk_group: usize,
    k: usize,
    routed_scale: f32,
) -> R<(Tensor, Tensor)> {
    let t = logits.dims()[0];
    let e = logits.dims()[1];
    let dev = logits.device();
    let idx = empty(vec![t * k], DType::U32, dev)?;
    let w = empty(vec![t * k], DType::F32, dev)?;
    let mut a = Ink2Launch::default();
    a.a[0] = addr(logits)?;
    a.a[1] = addr(expert_bias)?;
    a.a[2] = addr(&idx)?;
    a.a[3] = addr(&w)?;
    a.u[0] = t as u32;
    a.u[1] = e as u32;
    a.u[2] = n_group as u32;
    a.u[3] = topk_group as u32;
    a.u[4] = k as u32;
    a.f[0] = routed_scale;
    launch(dev, "ling32_router_group_topk", &a, (t as u32, 1, 1), 256)?;
    Ok((idx, w))
}

/// SwiGLU с опциональным по-экспертным `alpha` и ограничением `limit` (`0.0` = без ограничения).
pub fn swiglu_alpha_limit(
    gu: &Tensor,
    alpha: Option<&Tensor>,
    idx: Option<&Tensor>,
    limit: f32,
) -> R<Tensor> {
    let pairs = gu.dims()[0];
    let inter = gu.dims()[1] / 2;
    let dt = gu.dtype();
    let is_bf16 = match dt {
        DType::F16 => 0u32,
        DType::BF16 => 1u32,
        o => return Err(ModelError::Forward(format!("swiglu_alpha_limit: ожидался F16/BF16, получено {o:?}"))),
    };
    let dev = gu.device();
    let out = empty(vec![pairs, inter], dt, dev)?;
    let mut a = Ink2Launch::default();
    a.a[0] = addr(gu)?;
    a.a[1] = match alpha { Some(t) => addr(t)?, None => 0 };
    a.a[2] = match idx { Some(t) => addr(t)?, None => 0 };
    a.a[3] = addr(&out)?;
    a.u[0] = pairs as u32;
    a.u[1] = inter as u32;
    a.u[2] = is_bf16;
    a.f[0] = limit;
    launch(dev, "ling32_swiglu_alpha_limit", &a, (pairs as u32, (inter as u32).div_ceil(256), 1), 256)?;
    Ok(out)
}

pub fn swiglu_pair_limit(g: &Tensor, u: &Tensor, limit: f32) -> R<Tensor> {
    let pairs = g.dims()[0];
    let inter = g.dims()[1];
    let dev = g.device();
    let out = empty(vec![pairs, inter], DType::BF16, dev)?;
    let mut a = Ink2Launch::default();
    a.a[0] = addr(g)?;
    a.a[1] = addr(u)?;
    a.a[2] = addr(&out)?;
    a.u[0] = pairs as u32;
    a.u[1] = inter as u32;
    a.f[0] = limit;
    launch(dev, "ling32_swiglu_pair_limit", &a, (pairs as u32, (inter as u32).div_ceil(256), 1), 256)?;
    Ok(out)
}

/// Взвешенная сумма `dn [T*K, H]` (F16 или BF16) × `w[p] * alpha_dn[idx[p]]` → `[T, H]` BF16.
pub fn weighted_sum_alpha(
    dn: &Tensor,
    alpha_dn: &Tensor,
    idx: &Tensor,
    w: &Tensor,
    t: usize,
    k: usize,
) -> R<Tensor> {
    let h = dn.dims()[1];
    let is_bf16 = match dn.dtype() {
        DType::F16 => 0u32,
        DType::BF16 => 1u32,
        o => return Err(ModelError::Forward(format!("weighted_sum_alpha: ожидался F16/BF16, получено {o:?}"))),
    };
    let dev = dn.device();
    let out = empty(vec![t, h], DType::BF16, dev)?;
    let mut a = Ink2Launch::default();
    a.a[0] = addr(dn)?;
    a.a[1] = addr(alpha_dn)?;
    a.a[2] = addr(idx)?;
    a.a[3] = addr(w)?;
    a.a[4] = addr(&out)?;
    a.u[0] = t as u32;
    a.u[1] = k as u32;
    a.u[2] = h as u32;
    a.u[3] = is_bf16;
    launch(dev, "ling32_weighted_sum_alpha", &a, (t as u32, (h as u32).div_ceil(256), 1), 256)?;
    Ok(out)
}
