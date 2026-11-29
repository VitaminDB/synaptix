//! Обёртки над CUDA-ядрами GPT-OSS (в `hy4.cu`) и базовые операции на тензорах.

use synaptix_core::backend::{registry, Ink2Launch};
use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;
use synaptix_llm_common::ModelError;

pub type R<T> = Result<T, ModelError>;

pub fn fe(e: impl std::fmt::Display) -> ModelError {
    ModelError::Forward(e.to_string())
}

pub fn addr(t: &Tensor) -> R<u64> {
    if !t.is_contiguous() {
        return Err(ModelError::Forward("gpt_oss: тензор не contiguous".into()));
    }
    t.device_address().ok_or_else(|| ModelError::Forward("gpt_oss: тензор не на карте".into()))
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

pub fn contig(t: &Tensor) -> R<Tensor> {
    if t.is_contiguous() { Ok(t.clone()) } else { t.contiguous().map_err(fe) }
}

pub fn to(t: &Tensor, dt: DType) -> R<Tensor> {
    let t = contig(t)?;
    if t.dtype() == dt { Ok(t) } else { contig(&t.to_dtype(dt).map_err(fe)?) }
}

/// Записать K `[T, NKV, D]` и V `[T, NKV, D]` (BF16) в кэш `[CAP, NKV, D]` по позициям `pos [T]` (I32).
pub fn kv_put(k: &Tensor, v: &Tensor, k_cache: &Tensor, v_cache: &Tensor, pos: &Tensor) -> R<()> {
    let t = k.dims()[0];
    let d_total = k.numel() / t;
    let cap = k_cache.dims()[0];
    let dev = k.device();
    let mut a = Ink2Launch::default();
    a.a[0] = addr(k)?;
    a.a[1] = addr(v)?;
    a.a[2] = addr(k_cache)?;
    a.a[3] = addr(v_cache)?;
    a.a[4] = addr(pos)?;
    a.u[0] = t as u32;
    a.u[1] = d_total as u32;
    a.u[2] = cap as u32;
    launch(dev, "gpt_oss_kv_put", &a, (t as u32, 1, 1), 256)
}

/// GQA внимание (`head_dim = 64`) с online-softmax, окном (`window == 0` — full) и синками `sinks [NH]` (F32).
/// Для префилла (`t > 4` и `nh / nkv <= 8`) использует `gpt_oss_gqa_prefill` (тайлинг K/V в shared memory, в 8× меньше трафика).
pub fn gqa_attn(
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    sinks: &Tensor,
    pos: &Tensor,
    nh: usize,
    nkv: usize,
    window: usize,
    scale: f32,
) -> R<Tensor> {
    let t = q.dims()[0];
    let cap = k_cache.dims()[0];
    let dev = q.device();
    let out = empty(vec![t, nh, 64], DType::BF16, dev)?;
    let mut a = Ink2Launch::default();
    a.a[0] = addr(q)?;
    a.a[1] = addr(k_cache)?;
    a.a[2] = addr(v_cache)?;
    a.a[3] = addr(sinks)?;
    a.a[4] = addr(pos)?;
    a.a[5] = addr(&out)?;
    a.u[0] = t as u32;
    a.u[1] = nh as u32;
    a.u[2] = nkv as u32;
    a.u[3] = cap as u32;
    a.u[4] = window as u32;
    a.f[0] = scale;
    if t > 4 {
        let bx = (t as u32).div_ceil(64);
        launch(dev, "gpt_oss_gqa_prefill", &a, (bx, nh as u32, 1), 128)?;
    } else {
        launch(dev, "gpt_oss_gqa_attn", &a, (t as u32, nh as u32, 1), 128)?;
    }
    Ok(out)
}

/// Split-K GQA FlashDecoding для `T=1` full-attention (`window == 0`, `nh / nkv <= 8`).
/// 8 Q-голов делят 1 KV-голову в shared memory (в 8× меньше трафика) + `S` сплитов по KV.
/// Пригодно для захвата в CUDA-граф (без D2H и без аллокаций скратча).
pub fn gqa_decode_splitk(
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    sinks: &Tensor,
    pos: &Tensor,
    part_m: &Tensor,
    part_l: &Tensor,
    part_o: &Tensor,
    nh: usize,
    nkv: usize,
    scale: f32,
) -> R<Tensor> {
    let cap = k_cache.dims()[0];
    let splits = part_m.dims()[1];
    let dev = q.device();
    let out = empty(vec![1, nh, 64], DType::BF16, dev)?;

    let mut a = Ink2Launch::default();
    a.a[0] = addr(q)?;
    a.a[1] = addr(k_cache)?;
    a.a[2] = addr(v_cache)?;
    a.a[3] = addr(pos)?;
    a.a[4] = addr(part_m)?;
    a.a[5] = addr(part_l)?;
    a.a[6] = addr(part_o)?;
    a.u[0] = splits as u32;
    a.u[1] = nh as u32;
    a.u[2] = nkv as u32;
    a.u[3] = cap as u32;
    a.f[0] = scale;
    launch(dev, "gpt_oss_gqa_splitk", &a, (splits as u32, nkv as u32, 1), 256)?;

    let mut r = Ink2Launch::default();
    r.a[0] = addr(part_m)?;
    r.a[1] = addr(part_l)?;
    r.a[2] = addr(part_o)?;
    r.a[3] = addr(sinks)?;
    r.a[4] = addr(&out)?;
    r.u[0] = splits as u32;
    launch(dev, "gpt_oss_gqa_reduce", &r, (nh as u32, 1, 1), 32)?;
    Ok(out)
}

/// In-place NeoX RoPE на `x [T, H, 64]` (BF16) по GPU-позициям `pos [T]` (I32).
pub fn rope_pos(x: &Tensor, cos_table: &Tensor, sin_table: &Tensor, pos: &Tensor) -> R<()> {
    let t = x.dims()[0];
    let h = x.dims()[1];
    let dev = x.device();
    let mut a = Ink2Launch::default();
    a.a[0] = addr(x)?;
    a.a[1] = addr(cos_table)?;
    a.a[2] = addr(sin_table)?;
    a.a[3] = addr(pos)?;
    a.u[0] = t as u32;
    a.u[1] = h as u32;
    let by = (h as u32).div_ceil(8);
    launch(dev, "gpt_oss_rope_pos", &a, (t as u32, by, 1), 256)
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
    let by = (h as u32).div_ceil(256);
    launch(dev, "gpt_oss_scatter_add", &a, (n as u32, by, 1), 256)
}

/// Graph-safe gather строк из таблицы `[V, H]` (BF16 или F16) по `ids [T]` (U32) без D2H.
pub fn gather_u16(table: &Tensor, ids: &Tensor) -> R<Tensor> {
    let v = table.dims()[0];
    let h = table.dims()[1];
    let t = ids.dims()[0];
    let dt = table.dtype();
    let dev = table.device();
    let out = empty(vec![t, h], dt, dev)?;
    let mut a = Ink2Launch::default();
    a.a[0] = addr(table)?;
    a.a[1] = addr(ids)?;
    a.a[2] = addr(&out)?;
    a.u[0] = t as u32;
    a.u[1] = h as u32;
    a.u[2] = v as u32;
    let by = (h as u32).div_ceil(256);
    launch(dev, "gpt_oss_gather_u16", &a, (t as u32, by, 1), 256)?;
    Ok(out)
}

/// Роутер: `logits [T, E]` (F32) + `bias [E]` (F32) → `(idx [T*K] U32, weights [T*K] F32)`.
pub fn router_topk(logits: &Tensor, bias: &Tensor, k: usize) -> R<(Tensor, Tensor)> {
    let t = logits.dims()[0];
    let e = logits.dims()[1];
    let dev = logits.device();
    let idx = empty(vec![t * k], DType::U32, dev)?;
    let w = empty(vec![t * k], DType::F32, dev)?;
    let mut a = Ink2Launch::default();
    a.a[0] = addr(logits)?;
    a.a[1] = addr(bias)?;
    a.a[2] = addr(&idx)?;
    a.a[3] = addr(&w)?;
    a.u[0] = t as u32;
    a.u[1] = e as u32;
    a.u[2] = k as u32;
    launch(dev, "gpt_oss_router_topk", &a, (t as u32, 1, 1), 128)?;
    Ok((idx, w))
}

/// Смещение эксперта + SwiGLU-OAI: `gu [pairs, 2*I]` (F16 или BF16) + `bias [E, 2*I]` (BF16) → `[pairs, I]` (того же типа).
pub fn bias_swiglu_oai(gu: &Tensor, bias: &Tensor, idx: &Tensor, alpha: f32, limit: f32) -> R<Tensor> {
    let pairs = gu.dims()[0];
    let inter = gu.dims()[1] / 2;
    let dt = gu.dtype();
    let bf16 = match dt {
        DType::F16 => 0u32,
        DType::BF16 => 1u32,
        o => return Err(ModelError::Forward(format!("gpt_oss: swiglu dtype {o:?}"))),
    };
    let dev = gu.device();
    let out = empty(vec![pairs, inter], dt, dev)?;
    let mut a = Ink2Launch::default();
    a.a[0] = addr(gu)?;
    a.a[1] = addr(bias)?;
    a.a[2] = addr(idx)?;
    a.a[3] = addr(&out)?;
    a.u[0] = pairs as u32;
    a.u[1] = inter as u32;
    a.u[2] = bf16;
    a.f[0] = alpha;
    a.f[1] = limit;
    let bx = (inter as u32).div_ceil(256);
    launch(dev, "gpt_oss_bias_swiglu_oai", &a, (pairs as u32, bx, 1), 256)?;
    Ok(out)
}

/// `down_bias` + взвешенная сумма по K экспертам: `dn [T*K, H]` → `out [T, H]` (BF16).
pub fn down_bias_weighted_sum(dn: &Tensor, bias: &Tensor, idx: &Tensor, weights: &Tensor, t: usize, k: usize) -> R<Tensor> {
    let h = dn.dims()[1];
    let bf16 = match dn.dtype() {
        DType::F16 => 0u32,
        DType::BF16 => 1u32,
        o => return Err(ModelError::Forward(format!("gpt_oss: down_sum dtype {o:?}"))),
    };
    let dev = dn.device();
    let out = empty(vec![t, h], DType::BF16, dev)?;
    let mut a = Ink2Launch::default();
    a.a[0] = addr(dn)?;
    a.a[1] = addr(bias)?;
    a.a[2] = addr(idx)?;
    a.a[3] = addr(weights)?;
    a.a[4] = addr(&out)?;
    a.u[0] = t as u32;
    a.u[1] = h as u32;
    a.u[2] = k as u32;
    a.u[3] = bf16;
    let bx = (h as u32).div_ceil(256);
    launch(dev, "gpt_oss_down_bias_weighted_sum", &a, (t as u32, bx, 1), 256)?;
    Ok(out)
}
