pub mod attn;
pub mod registry;
pub mod train;

use crate::device::Device;
use crate::dtype::DType;
use crate::error::{Result, SynaptixError};
use crate::stream::Stream;
use crate::tensor::layout::Layout;
use crate::tensor::quant::QuantWeight;
use crate::tensor::storage::Storage;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum UnaryOp {
    /// Копия значения без арифметики. Нужна там, где важны сами байты:
    /// `x * 1 + 0` превращает `-0.0` в `+0.0`, поэтому strided-копия через
    /// affine молча меняла веса.
    Identity,
    Neg,
    Abs,
    Sqrt,
    Sqr,
    Recip,
    Exp,
    Log,
    Sin,
    Cos,
    Silu,
    GeluTanh,
    GeluExact,
    Tanh,
    Clamp(f32, f32),
    Powf(f32),
    Affine(f32, f32),
    Erf,
    Sigmoid,
    Relu,
    Relu2,
    LeakyRelu(f32),
    Sign,
    StepGtZero,
    Round,
    Floor,
    Ceil,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Max,
    Min,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReduceOp {
    Sum,
    Mean,
    Max,
    ArgMax,
}


/// Выход нормы в слитом хвосте слоя декода.
pub enum DecNormOut<'a> {
    Bf16(&'a mut Storage),
    Nvfp4 { packed: &'a mut Storage, scales: &'a mut Storage },
    Nvfp4Prescale { packed: &'a mut Storage, scales: &'a mut Storage, row_scale: &'a mut Storage, target: f32 },
    Mxfp8 { packed: &'a mut Storage, scales: &'a mut Storage },
}

/// Норма от общего `hidden`: вес и куда писать.
pub struct DecNormSpec<'a> {
    pub weight: &'a Storage,
    pub out: DecNormOut<'a>,
}

/// top-k роутера MoE в хвосте запуска geglu: логиты f32 `[e]` (уже
/// посчитанные), `pes` f32 `[e]`, выходы `idx` U32 `[k]`, `w` F32 `[k]`,
/// `acc` F32 `[h]` (обнуляется под сумму экспертов).
pub struct DecTopk<'a> {
    pub logits: &'a Storage,
    pub pes: Option<&'a Storage>,
    pub idx: &'a mut Storage,
    pub w: &'a mut Storage,
    pub acc: &'a mut Storage,
    pub e: usize,
    pub k: usize,
    pub h: usize,
}

/// Эпилог индексного GEMV экспертов.
/// Аргументы ядер кэша экспертов на карте (раскладка как `ZcArgs` в
/// `moe_zc_stage.cu`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ZcLaunch {
    pub idx: u64,
    pub tab_gu: u64,
    pub tab_dn: u64,
    pub host_gu: u64,
    pub host_dn: u64,
    pub owner: u64,
    pub used: u64,
    pub clock: u64,
    pub stats: u64,
    pub eff_gu: u64,
    pub eff_dn: u64,
    pub cp_src_gu: u64,
    pub cp_src_dn: u64,
    pub cp_dst: u64,
    pub slot_base: u64,
    pub slot_bytes: u64,
    pub gu_bytes: u64,
    pub dn_bytes: u64,
    pub pairs: u32,
    pub experts: u32,
    pub slots: u32,
    pub _pad: u32,
    /// Маршрутизация на карте: при `router_w != 0` перед кэшем считаются
    /// логиты роутера (f32 `[E, H]` × f16 `x [rows, H]`), top-k → `idx`,
    /// softmax по top-k → `wts` (f32 `[rows·k]`). `logits` — скретч `[rows, E]`.
    pub router_w: u64,
    pub x: u64,
    pub logits: u64,
    pub wts: u64,
    pub rows: u32,
    pub k: u32,
    pub h: u32,
    pub _pad2: u32,
    /// Двухблобные форматы (NVFP4, MXFP8): слот `[gu_p | gu_s | dn_p | dn_s]`,
    /// `gu_bytes`/`dn_bytes` — packed, `gu_s_bytes`/`dn_s_bytes` — масштабы.
    /// `host_*_s` — I64 `[E]` адресов масштабов в закреплённой RAM; `eff_*_s` —
    /// выход `[pairs]` адресов масштабов по парам (пишется при `eff_gu_s != 0`);
    /// `cp_src_*_s` — скретч `[pairs]` источников копии масштабов. У одноблобных
    /// форматов всё нулевое — путь прежний.
    pub host_gu_s: u64,
    pub host_dn_s: u64,
    pub eff_gu_s: u64,
    pub eff_dn_s: u64,
    pub cp_src_gu_s: u64,
    pub cp_src_dn_s: u64,
    pub gu_s_bytes: u64,
    pub dn_s_bytes: u64,
    /// Sigmoid-роутер (`_pad & 4 != 0`): поправка выбора f32 `[E]` (0 — нет) и
    /// масштаб нормированных весов (`routed_scale`).
    pub select_bias: u64,
    pub routed_scale: f32,
    pub _pad3: u32,
}

// Раскладка обязана совпадать с `ZcArgs` (`moe_zc_stage.cu`).
const _: () = assert!(std::mem::size_of::<ZcLaunch>() == 288);

/// Аргументы ядер Inkling-2 (`inkling2.cu`, структура `Ink2Args`): адреса на
/// устройстве, числа и размеры — смысл полей у каждого ядра свой.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Ink2Launch {
    pub a: [u64; 12],
    pub f: [f32; 4],
    pub u: [u32; 16],
}

/// Аргументы слитого gated-residual Qwen4Exp (раскладка как `HcArgs` в
/// `qwen4_decode.cu`); все указатели — адреса на устройстве.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct HcLaunch {
    pub x: u64,
    pub norm_w: u64,
    pub down_w: u64,
    pub down_s: u64,
    /// 0 — без block_inject.
    pub inj_w: u64,
    pub up_w: u64,
    pub up_s: u64,
    pub mix: u64,
    pub norms: u64,
    pub inj_out: u64,
    pub mixed: u64,
    pub rows: u32,
    pub hc: u32,
    pub h: u32,
    pub r: u32,
    pub eps: f32,
    pub _pad: f32,
}

/// Аргументы слитого shared-эксперта MoE (раскладка как `SeArgs` в
/// `qwen4_decode.cu`); указатели — адреса на устройстве.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SeLaunch {
    pub x: u64,
    pub gate_w: u64,
    pub gate_s: u64,
    pub up_w: u64,
    pub up_s: u64,
    pub down_w: u64,
    pub down_s: u64,
    pub router: u64,
    pub h: u64,
    pub sg: u64,
    pub out: u64,
    pub rows: u32,
    pub hidden: u32,
    pub inter: u32,
    pub _pad: u32,
}

pub enum DecIndexedOut<'a> {
    /// `out[p, N]` в `dtype` (F16|BF16).
    Rows { out: &'a mut Storage, dtype: DType },
    /// `acc[N] += wts[p] · y_p` (f32; `wts` — F32[pairs]).
    Accumulate { acc: &'a mut Storage, wts: &'a Storage },
}

thread_local! {
    static PARAM_UPLOAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub fn with_param_upload<R>(f: impl FnOnce() -> R) -> R {
    let prev = PARAM_UPLOAD.with(|c| c.replace(true));
    let r = f();
    PARAM_UPLOAD.with(|c| c.set(prev));
    r
}

pub fn param_upload_active() -> bool {
    PARAM_UPLOAD.with(|c| c.get())
}

/// Конкатенация по байтам: все хранилища — CPU. Общая реализация для
/// умолчания `Backend::cat` и запасного пути бэкендов устройств.
pub fn cat_cpu_bytes(srcs: &[(&Storage, &Layout)], dim: usize, dst: (&mut Storage, &Layout)) -> Result<()> {
    let Some(first) = srcs.first() else {
        return Err(SynaptixError::Unsupported("cat: empty list"));
    };
    let elem_bytes = first.1.dtype().size_in_bits() / 8;
    let out_dims = dst.1.dims();
    let outer: usize = out_dims[..dim].iter().product();
    let inner: usize = out_dims[dim + 1..].iter().product();
    let out_slice = out_dims[dim] * inner * elem_bytes;
    let out = dst.0.as_cpu_mut().ok_or(SynaptixError::Unsupported("cat: dst не на CPU"))?;
    let out = out.as_bytes_mut();
    for o in 0..outer {
        let mut written = 0usize;
        for (st, lo) in srcs {
            if !lo.is_contiguous() {
                return Err(SynaptixError::NonContiguous);
            }
            let src = st.as_cpu().ok_or(SynaptixError::Unsupported("cat: вход не на CPU"))?.as_bytes();
            let chunk = lo.dims()[dim] * inner * elem_bytes;
            let s0 = o * chunk + lo.offset() * elem_bytes;
            let d0 = o * out_slice + written;
            out[d0..d0 + chunk].copy_from_slice(&src[s0..s0 + chunk]);
            written += chunk;
        }
    }
    Ok(())
}

pub trait Backend: Send + Sync + 'static {
    fn device_kind(&self) -> Device;

    fn alloc_zeros(&self, n_bytes: usize, device: Device) -> Result<Storage>;

    fn alloc_uninit(&self, n_bytes: usize, device: Device) -> Result<Storage> {
        self.alloc_zeros(n_bytes, device)
    }

    fn upload(&self, _bytes: &[u8], _device: Device) -> Result<Storage> {
        Err(SynaptixError::Unsupported("upload не поддержан этим backend"))
    }

    /// Граница графа: исполнить записанные, но ещё не исполненные операции
    /// (NPU копит операции в граф до чтения результата). Модель ставит её
    /// между повторяющимися блоками, чтобы каждый блок был одним и тем же
    /// графом, а не куском длинной записи, разрезанной в случайных местах.
    fn flush(&self) -> Result<()> {
        Ok(())
    }

    fn download(&self, _src: &Storage) -> Result<Vec<u8>> {
        Err(SynaptixError::Unsupported("download не поддержан этим backend"))
    }

    fn copy(
        &self,
        src: (&Storage, &Layout),
        dst: (&mut Storage, &Layout),
        stream: &Stream,
    ) -> Result<()>;

    fn cast(
        &self,
        src: (&Storage, &Layout),
        dst: (&mut Storage, &Layout),
        stream: &Stream,
    ) -> Result<()>;

    fn unary(
        &self,
        op: UnaryOp,
        src: (&Storage, &Layout),
        dst: (&mut Storage, &Layout),
        stream: &Stream,
    ) -> Result<()>;

    fn binary(
        &self,
        op: BinaryOp,
        a: (&Storage, &Layout),
        b: (&Storage, &Layout),
        dst: (&mut Storage, &Layout),
        stream: &Stream,
    ) -> Result<()>;

    fn matmul(
        &self,
        lhs: (&Storage, &Layout),
        rhs: (&Storage, &Layout),
        dst: (&mut Storage, &Layout),
        stream: &Stream,
    ) -> Result<()>;

    /// Конкатенация контигуальных входов по оси `dim` в контигуальный `dst`
    /// (формы входов совпадают во всех осях, кроме `dim`). По умолчанию —
    /// копирование байтов для CPU-хранилищ; бэкенд устройства переопределяет
    /// (NPU — узлом графа). CUDA идёт своим путём в `Tensor::cat`.
    fn cat(
        &self,
        srcs: &[(&Storage, &Layout)],
        dim: usize,
        dst: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        cat_cpu_bytes(srcs, dim, dst)
    }

    /// Квантованный Linear (hardware tensor-core): `out[M,N] = x[M,K] @ w[N,K]ᵀ`,
    /// где `w` — `QuantWeight` (NVFP4/MXFP8) со своими scale-тензорами. Активация
    /// `x` квантуется на лету. Default — `Unsupported` (CPU и прочие бэкенды),
    /// переопределяет CUDA.
    fn linear_quant(
        &self,
        _x: (&Storage, &Layout),
        _w: &QuantWeight,
        _out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported(
            "linear_quant не поддержан этим backend",
        ))
    }

    /// Как [`Self::linear_quant`], плюс `bias` `[N]` (тип выхода), прибавленный в эпилоге
    /// GEMM — без отдельного прохода по выходу. Default — `Unsupported` (вызывающий
    /// складывает отдельно).
    fn linear_quant_bias(
        &self,
        _x: (&Storage, &Layout),
        _w: &QuantWeight,
        _bias: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("linear_quant_bias не поддержан этим backend"))
    }

    fn linear_quant_swiglu(
        &self,
        _x: (&Storage, &Layout),
        _w_gate: &QuantWeight,
        _w_up: &QuantWeight,
        _out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("linear_quant_swiglu unsupported"))
    }

    /// Исполняет ли backend квант-формат `dtype` нативно — тензорными ядрами
    /// на устройстве `device` (NVFP4/MXFP8 — block-scale MMA Blackwell).
    /// `false` — веса в этом формате считаются обходом «деквант → плотный
    /// GEMM»: пред-квантованные пары активаций, перемешанные копии NVFP4 и
    /// таблицы экспертов не нужны и не строятся. Default `false`.
    fn quant_native(&self, _dtype: DType, _device: Device) -> bool {
        false
    }

    /// Квантование плотного веса `w[N,K]` (F16) в NVFP4: возвращает `(packed,
    /// scales)` storages (E2M1 4-бит + E4M3 block scale, tile-major layout) для
    /// последующего `linear_quant`. One-time на загрузке. Default `Unsupported`.
    fn quantize_nvfp4(
        &self,
        _w: (&Storage, &Layout),
        _n: usize,
        _k: usize,
        _stream: &Stream,
    ) -> Result<(Storage, Storage)> {
        Err(SynaptixError::Unsupported(
            "quantize_nvfp4 не поддержан этим backend",
        ))
    }

    /// MXFP8 (Blackwell block-scale FP8): F16-вес `[n,k]` → e4m3 packed `[n,k]` +
    /// natural E8M0 scales `[n,k/32]`. Default — `Unsupported`.
    fn quantize_mxfp8(
        &self,
        _w: (&Storage, &Layout),
        _n: usize,
        _k: usize,
        _stream: &Stream,
    ) -> Result<(Storage, Storage)> {
        Err(SynaptixError::Unsupported(
            "quantize_mxfp8 не поддержан этим backend",
        ))
    }

    fn quantize_mxfp6(
        &self,
        _w: (&Storage, &Layout),
        _n: usize,
        _k: usize,
        _stream: &Stream,
    ) -> Result<(Storage, Storage)> {
        Err(SynaptixError::Unsupported(
            "quantize_mxfp6 не поддержан этим backend",
        ))
    }

    /// SQ (`DType::Sq { bits }`): вес `[n,k]` F16 или BF16 → один блоб
    /// супер-блоков (`synaptix_core::quant::sq`), бит в бит с CPU-эталоном
    /// `quantize_matrix`. Default — `Unsupported`.
    fn quantize_sq(
        &self,
        _w: (&Storage, &Layout),
        _bits: u8,
        _n: usize,
        _k: usize,
        _stream: &Stream,
    ) -> Result<Storage> {
        Err(SynaptixError::Unsupported("quantize_sq не поддержан этим backend"))
    }

    /// Кодировщик одноблобного формата семейства ggml на устройстве (пока
    /// `GgmlType::Iq3S128`): вес `[n,k]` F16/BF16 → блоб, `imp` — важность
    /// столбцов (длина `k`). Default — `Unsupported`.
    fn quantize_ggml(
        &self,
        _w: (&Storage, &Layout),
        _ty: crate::quant::ggml::GgmlType,
        _imp: Option<&[f32]>,
        _n: usize,
        _k: usize,
        _stream: &Stream,
    ) -> Result<Storage> {
        Err(SynaptixError::Unsupported("quantize_ggml не поддержан этим backend"))
    }

    /// Кодировщик NVFP4 участка строк с выбором масштабов и поколоночной
    /// компенсацией ошибки (см. [`Nvfp4EncodeArgs`]): вес `[n, width]` F32.
    /// Возвращает полубайты `[n, width/2]` и коды масштабов `[n, width/16]`
    /// на хосте и деквант `[n, width]` F32 на устройстве. Default — `Unsupported`.
    fn nvfp4_encode_rows(&self, _w: (&Storage, &Layout), _a: &Nvfp4EncodeArgs<'_>, _stream: &Stream) -> Result<(Vec<u8>, Vec<u8>, Storage)> {
        Err(SynaptixError::Unsupported("nvfp4_encode_rows не поддержан этим backend"))
    }

    /// NVFP4 GEMV с плотной f16-активацией (W4A16) по перемешанной копии:
    /// `out[m, n] f16 = W[n, k] · x[m, k]`, `m ≤ 4`, вес читается один раз.
    /// Адреса — на устройстве. Default — `Unsupported`.
    #[allow(clippy::too_many_arguments)]
    fn nvfp4_gemv_a16(&self, _device: crate::device::Device, _w: u64, _s: u64, _x: u64, _out: u64, _n: usize, _k: usize, _m: usize) -> Result<()> {
        Err(SynaptixError::Unsupported("nvfp4_gemv_a16 не поддержан этим backend"))
    }

    /// Слитый shared-эксперт MoE на декоде (два ядра, см. `SeLaunch`).
    fn moe_shared_fused(&self, _device: crate::device::Device, _a: &SeLaunch) -> Result<()> {
        Err(SynaptixError::Unsupported("moe_shared_fused не поддержан этим backend"))
    }

    /// Ядро Inkling-2 `kernel` из `inkling2.cu` с сеткой `grid` и блоком `block`.
    /// Default — `Unsupported`.
    fn inkling2_launch(&self, _device: crate::device::Device, _kernel: &str, _a: &Ink2Launch, _grid: (u32, u32, u32), _block: u32) -> Result<()> {
        Err(SynaptixError::Unsupported("inkling2_launch не поддержан этим backend"))
    }

    /// Ядра Hy4-flash (`hy4.cu`) по имени; аргументы — та же [`Ink2Launch`].
    fn hy4_launch(&self, _device: crate::device::Device, _kernel: &str, _a: &Ink2Launch, _grid: (u32, u32, u32), _block: u32) -> Result<()> {
        Err(SynaptixError::Unsupported("hy4_launch не поддержан этим backend"))
    }

    /// Слитый gated-residual Qwen4Exp на декоде (два ядра, см. `HcLaunch`).
    fn qwen4_hc_fused(&self, _device: crate::device::Device, _a: &HcLaunch) -> Result<()> {
        Err(SynaptixError::Unsupported("qwen4_hc_fused не поддержан этим backend"))
    }

    /// Кэш экспертов zero-copy-декода на карте (`moe_zc_stage.cu`): ядро
    /// «часов» по выбору шага и копия промахов RAM → слот. Все поля — адреса
    /// на устройстве. Default — `Unsupported`.
    fn moe_zc_lru(&self, _device: crate::device::Device, _a: &ZcLaunch) -> Result<()> {
        Err(SynaptixError::Unsupported("moe_zc_lru не поддержан этим backend"))
    }

    /// Деквант NVFP4 движка (линейный packed `[n, k/2]` + тайл-мажорные
    /// E4M3-шкалы) в `out` `[n, k]` F16/BF16 — путь перекодировки в другой
    /// формат. Default — `Unsupported`.
    fn nvfp4_dequant(
        &self,
        _packed: &Storage,
        _scales: &Storage,
        _out: (&mut Storage, &Layout),
        _n: usize,
        _k: usize,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("nvfp4_dequant не поддержан этим backend"))
    }

    /// Плотный Linear: `out[M,N] = x[M,K] @ w[N,K]ᵀ`, где `w` — обычный тензор в
    /// натуральном [out, in] layout (как веса `nn::Linear`). Backend МОЖЕТ
    /// реализовать быстрый специализированный путь (например CUDA GEMV для M=1
    /// decode — без транспонирования веса и без dense-GEMM). Default —
    /// `Unsupported`, тогда `Tensor::linear` падает в `matmul(wᵀ)`.
    fn linear(
        &self,
        _x: (&Storage, &Layout),
        _w: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("linear не поддержан этим backend"))
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_epilogue(
        &self,
        _x: (&Storage, &Layout),
        _w: (&Storage, &Layout),
        _bias: Option<(&Storage, &Layout)>,
        _residual: Option<(&Storage, &Layout)>,
        _out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported(
            "linear_epilogue не поддержан этим backend",
        ))
    }

    /// Fused RMSNorm по last dim: `out = x / sqrt(mean(x²)+eps) * w` (если
    /// `qwen_gain` — gain = `w + 1`). `x[.., H]`, `w[H]`. Один kernel-launch на
    /// строку с F32-аккумулятором. Default `Unsupported` → `Tensor::rms_norm_fused`
    /// падает в decomposed путь (`synaptix-ops`).
    fn rms_norm(
        &self,
        _x: (&Storage, &Layout),
        _w: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _eps: f32,
        _qwen_gain: bool,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("rms_norm не поддержан этим backend"))
    }

    /// Квантует активацию `x` (F16 [m,k]) в NVFP4 packed + scales — отдельно от
    /// GEMV. Позволяет квантовать общий `h` 1× и переиспользовать во всех проекциях
    /// (`linear_quant_prequant`). `packed_out` [m,k/2] u8, `scales_out` u8.
    #[allow(clippy::too_many_arguments)]
    fn nvfp4_quantize_act(
        &self,
        _x: (&Storage, &Layout),
        _packed_out: (&mut Storage, &Layout),
        _scales_out: (&mut Storage, &Layout),
        _m: usize,
        _k: usize,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("nvfp4_quantize_act не поддержан этим backend"))
    }

    fn silu_mul_quant_nvfp4(
        &self,
        _x: (&Storage, &Layout),
        _packed_out: (&mut Storage, &Layout),
        _scales_out: (&mut Storage, &Layout),
        _m: usize,
        _k: usize,
        _inv_pre: f32,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("silu_mul_quant_nvfp4 не поддержан этим backend"))
    }

    /// Как [`Self::silu_mul_quant_nvfp4`], но активация — `gelu_tanh` (эксперты Gemma-4).
    fn gelu_tanh_mul_quant_nvfp4(
        &self,
        _x: (&Storage, &Layout),
        _packed_out: (&mut Storage, &Layout),
        _scales_out: (&mut Storage, &Layout),
        _m: usize,
        _k: usize,
        _inv_pre: f32,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("gelu_tanh_mul_quant_nvfp4 не поддержан этим backend"))
    }

    /// Fused ternary elementwise: kind 0 = gated-residual `out=x+b*c` (формы
    /// равны), 1 = то же с `c`-строкой `[D]`, 2 = adaLN-мод `out=x*(1+b)+c`
    /// (`b`/`c` строки `[D]`). Раунды повторяют decomposed → бит-в-бит.
    /// Default `Unsupported` (вызывающий падает на decomposed-цепочку).
    fn ternary_fused(
        &self,
        _kind: u8,
        _x: (&Storage, &Layout),
        _b: (&Storage, &Layout),
        _c: (&Storage, &Layout),
        _dst: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("ternary_fused не поддержан этим backend"))
    }

    /// Блочное нормированное преобразование Уолша–Адамара (Sylvester FWHT) по
    /// последней оси `K` (кратно `block_size`, степень двойки ≤ 2048).
    /// При `signs = Some(s)` (`[K]` F32, ±1):
    /// - `inverse == false`: `out = H * (s * x)` (прямой поворот перед `W_f`)
    /// - `inverse == true`:  `out = s * (H * x)` (обратный поворот после `embed`)
    fn hadamard_block(
        &self,
        _x: (&Storage, &Layout),
        _signs: Option<(&Storage, &Layout)>,
        _dst: (&mut Storage, &Layout),
        _block_size: usize,
        _inverse: bool,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("hadamard_block не поддержан этим backend"))
    }

    /// Fused «adaLN-модуляция + NVFP4-квант» (эпилог нормы):
    /// `y = rms(x)·(1+scale)+shift` (бит-в-бит с decomposed-цепочкой) и
    /// `(packed, scales) = nvfp4_quant(f16(y))` одним launch. `x/scale/shift/y`
    /// `[m,k]` F16|BF16 (scale/shift по-токенные). Default `Unsupported`.
    #[allow(clippy::too_many_arguments)]
    fn rms_mod_quant_nvfp4(
        &self,
        _x: (&Storage, &Layout),
        _scale: (&Storage, &Layout),
        _shift: (&Storage, &Layout),
        _y: (&mut Storage, &Layout),
        _packed_out: &mut Storage,
        _scales_out: &mut Storage,
        _m: usize,
        _k: usize,
        _eps: f32,
        // 0 = rms+модуляция (LTX), 1 = LN+модуляция (FLUX), 2 = rms·w (LLM),
        // 3 = rms·(1+w) (gemma-стиль).
        _kind: u8,
        _mod_div: usize,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("rms_mod_quant_nvfp4 не поддержан этим backend"))
    }

    /// Сегментная модуляция + квант (MiniMax-H3): `scale/shift` — таблица
    /// строк `[table_rows, k]`, `ridx` — i32 `[m]` (строка таблицы токена);
    /// норма-выход не пишется. NVFP4 (`mxfp8 = false`): `packed` `[m·k/2]`,
    /// tiled-scales; MXFP8: `packed` `[m·k]`, natural-scales `[m·k/32]`.
    #[allow(clippy::too_many_arguments)]
    fn rms_segmod_quant(
        &self,
        _x: (&Storage, &Layout),
        _scale: (&Storage, &Layout),
        _shift: (&Storage, &Layout),
        _ridx: (&Storage, &Layout),
        _packed_out: &mut Storage,
        _scales_out: &mut Storage,
        _m: usize,
        _k: usize,
        _table_rows: usize,
        _eps: f32,
        _mxfp8: bool,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("rms_segmod_quant не поддержан этим backend"))
    }

    /// `out[m, d] = x + round(y · g[ridx[row]])` (gated residual с сегментной
    /// модуляцией) одним запуском.
    #[allow(clippy::too_many_arguments)]
    fn gate_residual_seg(
        &self,
        _x: (&Storage, &Layout),
        _y: (&Storage, &Layout),
        _g: (&Storage, &Layout),
        _ridx: (&Storage, &Layout),
        _out: &mut Storage,
        _m: usize,
        _d: usize,
        _table_rows: usize,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("gate_residual_seg не поддержан этим backend"))
    }

    /// qk-норма головы (вес F32) + RoPE split-partial (таблицы F32
    /// `[table_rows, rot_dim/2]`) или парами (`interleaved`, таблицы
    /// `[table_rows, rot_dim]`), позиция `pos_off + row/heads`, вход и выход
    /// F16|BF16 `[rows, d]`.
    #[allow(clippy::too_many_arguments)]
    fn qk_norm_rope(
        &self,
        _x: (&Storage, &Layout),
        _w: (&Storage, &Layout),
        _cos: (&Storage, &Layout),
        _sin: (&Storage, &Layout),
        _table_rows: usize,
        _out: &mut Storage,
        _rows: usize,
        _heads: usize,
        _d: usize,
        _rot_dim: usize,
        _pos_off: usize,
        _eps: f32,
        _interleaved: bool,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("qk_norm_rope не поддержан этим backend"))
    }

    /// `silu(gate)·up` → MXFP8 из `x [m, 2f]` = `[gate | up]`: e4m3 `[m·f]`,
    /// natural E8M0 `[m·f/32]`.
    fn silu_mul_quant_mxfp8(
        &self,
        _x: (&Storage, &Layout),
        _packed_out: &mut Storage,
        _scales_out: &mut Storage,
        _m: usize,
        _f: usize,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("silu_mul_quant_mxfp8 не поддержан этим backend"))
    }

    #[allow(clippy::too_many_arguments)]
    fn rms_w_scale_quant_mxfp8(
        &self,
        _x: (&Storage, &Layout),
        _w: (&Storage, &Layout),
        _scale: (&Storage, &Layout),
        _packed_out: &mut Storage,
        _scales_out: &mut Storage,
        _m: usize,
        _d: usize,
        _eps: f32,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("rms_w_scale_quant_mxfp8 unsupported"))
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn rms_gate_res_rms_mod_quant_mxfp8(
        &self,
        _x: (&Storage, &Layout),
        _o: (&Storage, &Layout),
        _w_o: (&Storage, &Layout),
        _gate_raw: (&Storage, &Layout),
        _x_out: &mut Storage,
        _next: Option<((&Storage, &Layout), (&Storage, &Layout), &mut Storage, &mut Storage)>,
        _m: usize,
        _d: usize,
        _eps: f32,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("rms_gate_res_rms_mod_quant_mxfp8 unsupported"))
    }

    #[allow(clippy::too_many_arguments)]
    fn qkv_qk_norm_rope_inplace(
        &self,
        _qkv: (&mut Storage, &Layout),
        _norm_q: (&Storage, &Layout),
        _norm_k: (&Storage, &Layout),
        _cos: (&Storage, &Layout),
        _sin: (&Storage, &Layout),
        _s: usize,
        _h: usize,
        _d: usize,
        _eps: f32,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("qkv_qk_norm_rope_inplace unsupported"))
    }

    /// Предмасштаб + NVFP4-квант активации `x [m, k]` (F16|BF16): шкала
    /// `max|x|/target + MIN_POSITIVE` (скаляр dtype входа → `scale_out`),
    /// квант `round(x/шкала)` (бит-в-бит с abs→max→recip→broadcast_mul→квант).
    #[allow(clippy::too_many_arguments)]
    fn nvfp4_prescale_quant(
        &self,
        _x: (&Storage, &Layout),
        _packed_out: &mut Storage,
        _scales_out: &mut Storage,
        _scale_out: &mut Storage,
        _m: usize,
        _k: usize,
        _target: f32,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("nvfp4_prescale_quant не поддержан этим backend"))
    }

    #[allow(clippy::too_many_arguments)]
    fn silu_mul_nvfp4_prescale_quant(
        &self,
        _gate: (&Storage, &Layout),
        _up: (&Storage, &Layout),
        _packed_out: &mut Storage,
        _scales_out: &mut Storage,
        _scale_out: &mut Storage,
        _m: usize,
        _k: usize,
        _target: f32,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("silu_mul_nvfp4_prescale_quant не поддержан этим backend"))
    }

    /// LayerNorm без γ/β по последней оси (F16|BF16), бит-в-бит с разложенной
    /// F32-цепочкой.
    fn layer_norm_plain(&self, _x: (&Storage, &Layout), _out: &mut Storage, _rows: usize, _n: usize, _eps: f32, _stream: &Stream) -> Result<()> {
        Err(SynaptixError::Unsupported("layer_norm_plain не поддержан этим backend"))
    }

    /// MXFP8-вариант [`Self::rms_mod_quant_nvfp4`]: тот же контракт нормы
    /// (kind 0..3), эпилог = mxfp8-квант (бит-в-бит с mxfp8-квантом активации).
    /// `packed_out` u8 `[m·k]`, `scales_out` natural u8 `[m·k/32]`.
    #[allow(clippy::too_many_arguments)]
    fn rms_mod_quant_mxfp8(
        &self,
        _x: (&Storage, &Layout),
        _scale: (&Storage, &Layout),
        _shift: (&Storage, &Layout),
        _y: (&mut Storage, &Layout),
        _packed_out: &mut Storage,
        _scales_out: &mut Storage,
        _m: usize,
        _k: usize,
        _eps: f32,
        _kind: u8,
        _mod_div: usize,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("rms_mod_quant_mxfp8 не поддержан этим backend"))
    }

    /// Квантует активацию `x` (F16 [m,k]) в MXFP8 packed + natural scales —
    /// для шаринга между проекциями (`linear_quant_prequant` c MXFP8-весом).
    /// `packed_out` u8 [m,k], `scales_out` u8 [m,k/32].
    #[allow(clippy::too_many_arguments)]
    fn mxfp8_quantize_act(
        &self,
        _x: (&Storage, &Layout),
        _packed_out: (&mut Storage, &Layout),
        _scales_out: (&mut Storage, &Layout),
        _m: usize,
        _k: usize,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("mxfp8_quantize_act не поддержан этим backend"))
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_quant_prequant(
        &self,
        _packed_x: &Storage,
        _scales_x: &Storage,
        _w: &QuantWeight,
        _out: (&mut Storage, &Layout),
        _m: usize,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("linear_quant_prequant не поддержан этим backend"))
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_quant_prequant_scaled(
        &self,
        packed_x: &Storage,
        scales_x: &Storage,
        row_scale: Option<&Storage>,
        w: &QuantWeight,
        out: (&mut Storage, &Layout),
        m: usize,
        stream: &Stream,
    ) -> Result<()> {
        if row_scale.is_some() {
            return Err(SynaptixError::Unsupported("linear_quant_prequant_scaled не поддержан этим backend"));
        }
        self.linear_quant_prequant(packed_x, scales_x, w, out, m, stream)
    }

    /// Fused residual+RMSNorm (out-of-place): `hidden_out = x + residual;
    /// y = RMSNorm(hidden_out) * weight`. Заменяет 2 launch'а (add + rms_norm) на
    /// 1 и один memory-pass по hidden. `x`, `residual` `[batch, hidden]`, `weight`
    /// `[hidden]`; `hidden_out`, `y` `[batch, hidden]`. `qwen_gain` → weight=(1+w).
    /// Default `Unsupported` → `Tensor::rms_norm_residual_fused` падает в decomposed.
    #[allow(clippy::too_many_arguments)]
    fn rms_norm_residual(
        &self,
        _x: (&Storage, &Layout),
        _residual: (&Storage, &Layout),
        _w: (&Storage, &Layout),
        _hidden_out: (&mut Storage, &Layout),
        _y: (&mut Storage, &Layout),
        _eps: f32,
        _qwen_gain: bool,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("rms_norm_residual не поддержан этим backend"))
    }

    /// Операция обучения ([`train::TrainOp`]): входы и выходы — списками,
    /// раскладка описана у варианта. Default `Unsupported` — обучение только
    /// на CUDA.
    fn train_op(
        &self,
        _op: train::TrainOp,
        _inputs: &[(&Storage, &Layout)],
        _outputs: &mut [(&mut Storage, &Layout)],
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("train_op не поддержан этим backend"))
    }

    /// Fused pointwise `out = silu(gate) * up`. Один kernel-launch вместо двух
    /// (silu unary → mul binary), 3 trip'а памяти вместо 4. Все три тензора
    /// одинакового dtype/shape, contiguous. Default `Unsupported` →
    /// `Tensor::silu_and_mul` падает в decomposed путь.
    fn silu_and_mul(
        &self,
        _gate: (&Storage, &Layout),
        _up: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("silu_and_mul не поддержан этим backend"))
    }

    /// Fused LayerNorm по last dim: `out = ((x - mean)/sqrt(var+eps)) * w [+ bias]`.
    /// `x[.., H]`, `w[H]`, `bias` опциональный `[H]`. Один kernel-launch на строку с
    /// F32-аккумулятором (вместо ~12 decomposed-ops). Default `Unsupported` →
    /// `Tensor::layer_norm_fused` падает в decomposed путь (`synaptix-ops`).
    fn layer_norm(
        &self,
        _x: (&Storage, &Layout),
        _w: (&Storage, &Layout),
        _bias: Option<(&Storage, &Layout)>,
        _out: (&mut Storage, &Layout),
        _eps: f32,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("layer_norm не поддержан этим backend"))
    }

    /// Fused Split (GPT-NeoX) RoPE: `x[.., S, D]`, `cos`/`sin` — F32 `[S, D/2]`
    /// (как из `RopeCache::select_*`). Ротация в F32, выход типа `x`. Один
    /// kernel-launch вместо ~12 decomposed-ops. Default `Unsupported`.
    fn rope_split(
        &self,
        _x: (&Storage, &Layout),
        _cos: (&Storage, &Layout),
        _sin: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("rope_split не поддержан этим backend"))
    }

    /// Partial Split RoPE: вращает первые `rot_dim` из `D`, остальные измерения
    /// проходят без изменений. `x[.., S, D]`, `cos`/`sin` — F32 `[S, rot_dim/2]`.
    /// Позиция строки = `row % S`, что даёт broadcast по головам при layout
    /// `[H, S, D]`. Default `Unsupported`.
    fn rope_split_partial(
        &self,
        _x: (&Storage, &Layout),
        _cos: (&Storage, &Layout),
        _sin: (&Storage, &Layout),
        _rot_dim: usize,
        _out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("rope_split_partial не поддержан этим backend"))
    }

    /// Interleaved (adjacent-pair / FLUX use_real_unbind_dim=-1) RoPE одним ядром.
    /// `x`/`out` [B,S,H,D]; `cos`/`sin` — F32 ПОЛНАЯ таблица [S,D]. `h` = число
    /// голов (позиция = (row/h)%S). Заменяет ~10 decomposed-ops. Default Unsupported.
    fn rope_interleaved(
        &self,
        _x: (&Storage, &Layout),
        _cos: (&Storage, &Layout),
        _sin: (&Storage, &Layout),
        _h: usize,
        _out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("rope_interleaved не поддержан этим backend"))
    }

    /// Fused scaled-dot-product attention: `out = softmax(scale·Q·Kᵀ [+causal])·V`.
    /// `q` [B,NH,Tq,D], `k`/`v` [B,NKV,Tkv,D] (GQA — `nh % nkv == 0`, ядро само
    /// расширяет KV), `out` [B,NH,Tq,D]. F32-аккумулятор, online-softmax. Подходит
    /// и для decode (Tq=1) и для causal prefill. Default `Unsupported`.
    fn flash_attention(
        &self,
        _q: (&Storage, &Layout),
        _k: (&Storage, &Layout),
        _v: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _scale: f32,
        _causal: bool,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("flash_attention не поддержан этим backend"))
    }

    /// Групповой RMS: `x`/`out` `[rows, groups·group]`, `w` `[groups·group]`,
    /// нормировка по каждой группе отдельно (gated-residual потоки Qwen4Exp).
    #[allow(clippy::too_many_arguments)]
    fn group_rms(
        &self,
        _x: (&Storage, &Layout),
        _w: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _rows: usize,
        _groups: usize,
        _group: usize,
        _eps: f32,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("group_rms не поддержан этим backend"))
    }

    /// `out[r, i] = mean_c sigmoid(up[r, c·H + i]) · normed[r, c·H + i]`.
    #[allow(clippy::too_many_arguments)]
    fn hc_mix(
        &self,
        _up: (&Storage, &Layout),
        _normed: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _rows: usize,
        _hc: usize,
        _h: usize,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("hc_mix не поддержан этим backend"))
    }

    /// `out[r, c·H + i] = hyper[r, c·H + i] + block[r, i] · w[r, c]`.
    #[allow(clippy::too_many_arguments)]
    fn hc_inject(
        &self,
        _hyper: (&Storage, &Layout),
        _block: (&Storage, &Layout),
        _w: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _rows: usize,
        _hc: usize,
        _h: usize,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("hc_inject не поддержан этим backend"))
    }

    /// `out = act(x · scale)`: act 0 — silu, 1 — sigmoid, 2 — 2·sigmoid.
    fn scale_act(
        &self,
        _x: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _n: usize,
        _scale: f32,
        _act: u32,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("scale_act не поддержан этим backend"))
    }

    /// `out[t, i] = Σ_j w[t·k + j] · parts[t·k + j, i]` — сборка выходов
    /// экспертов MoE с весами роутера (`w` — F32).
    #[allow(clippy::too_many_arguments)]
    fn weighted_rows_sum(
        &self,
        _parts: (&Storage, &Layout),
        _w: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _t: usize,
        _k: usize,
        _h: usize,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("weighted_rows_sum не поддержан этим backend"))
    }

    /// Внимание с разложенной относительной позицией (SAM/ViTDet) без
    /// матрицы оценок: `q, k, v, out` — `[g, n, 64]`, `rel_h, rel_w` — F32
    /// `[g, n, s]`, ключи сеткой `s×s`. Default Unsupported.
    #[allow(clippy::too_many_arguments)]
    /// Одна широкая голова `d = 512`: q/k/v/out BF16 `[b, n, 512]` подряд с нуля.
    #[allow(clippy::too_many_arguments)]
    fn attention_wide(&self, _q: (&Storage, &Layout), _k: (&Storage, &Layout), _v: (&Storage, &Layout), _out: &mut Storage, _bn: (usize, usize), _scale: f32, _stream: &Stream) -> Result<()> {
        Err(SynaptixError::Unsupported("attention_wide не поддержан этим backend"))
    }

    /// NABLA: выбор блоков ключей по карте `p` F32 `[h, nb, nb]` → список I32
    /// `[h, nb, nb]` и число I32 `[h, nb]`; `grid`/`win` — сетка блоков и
    /// полуширины окна STA.
    #[allow(clippy::too_many_arguments)]
    fn nabla_select(&self, _p: (&Storage, &Layout), _list: &mut Storage, _count: &mut Storage, _h: usize, _nb: usize, _grid: (usize, usize, usize), _win: (usize, usize, usize), _thr: f32, _stream: &Stream) -> Result<()> {
        Err(SynaptixError::Unsupported("nabla_select не поддержан этим backend"))
    }

    /// Разреженное по блокам внимание: q/k/v/out BF16 `[nb·64, h·64]`.
    #[allow(clippy::too_many_arguments)]
    fn attention_nabla(&self, _q: (&Storage, &Layout), _k: (&Storage, &Layout), _v: (&Storage, &Layout), _list: (&Storage, &Layout), _count: (&Storage, &Layout), _out: &mut Storage, _h: usize, _nb: usize, _scale: f32, _stream: &Stream) -> Result<()> {
        Err(SynaptixError::Unsupported("attention_nabla не поддержан этим backend"))
    }

    /// Канальная RMS-норма видео-VAE `[C, T, H, W]` (+ модуляция малым латентом
    /// `y/b [C, Tz, Hz, Wz]` по таблице кадров `tmap` I32 `[T]`, + SiLU).
    #[allow(clippy::too_many_arguments)]
    fn chan_rms_mod(&self, _x: (&Storage, &Layout), _gamma: (&Storage, &Layout), _y: Option<(&Storage, &Layout)>, _b: Option<(&Storage, &Layout)>, _tmap: Option<(&Storage, &Layout)>, _out: &mut Storage, _dims: [usize; 9], _scale: f32, _silu: bool, _channels_last: bool, _stream: &Stream) -> Result<()> {
        Err(SynaptixError::Unsupported("chan_rms_mod не поддержан этим backend"))
    }

    fn attention_relpos(
        &self,
        _q: (&Storage, &Layout),
        _k: (&Storage, &Layout),
        _v: (&Storage, &Layout),
        _rel_h: (&Storage, &Layout),
        _rel_w: (&Storage, &Layout),
        _out: &mut Storage,
        _dtype: DType,
        _gns: (usize, usize, usize),
        _scale: f32,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("attention_relpos не поддержан этим backend"))
    }

    /// argmax по строкам `[rows, cols]` → U32 `[rows]` с правилом жадного
    /// сэмплера: NaN пропускается, порядок `total_cmp`, при равенстве —
    /// больший индекс; строка без чисел — `u32::MAX`. Default Unsupported.
    /// Слитый шаг блока DiT с AdaLN (`[rows, d]` BF16/F16, векторы F32 `[d]`):
    /// `v = rnd(x + gate·y)` (без `y` — `v = x`), `v = rnd(v + bias)`, `xout = v`,
    /// `nout = rnd(LN(v)·(1 + scale) + shift)`. Отсутствующие входы и выходы — `None`.
    #[allow(clippy::too_many_arguments)]
    fn dit_mod(
        &self,
        _x: (&Storage, &Layout),
        _y: Option<(&Storage, &Layout)>,
        _vecs: [Option<(&Storage, &Layout)>; 4],
        _xout: Option<&mut Storage>,
        _nout: Option<&mut Storage>,
        _rows: usize,
        _d: usize,
        _eps: f32,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("dit_mod не поддержан этим backend"))
    }

    fn argmax_rows(
        &self,
        _src: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("argmax_rows не поддержан этим backend"))
    }

    /// Top-k по строкам матрицы: `values`/`indices` формы `[rows, k]`. Нужен
    /// роутеру MoE — иначе на хост уезжает вся матрица логитов. Default
    /// Unsupported → caller считает на процессоре.
    fn topk_rows(
        &self,
        _scores: (&Storage, &Layout),
        _indices: (&mut Storage, &Layout),
        _values: (&mut Storage, &Layout),
        _k: usize,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("topk_rows не поддержан этим backend"))
    }

    /// Top-k по широким строкам: индексы `[rows, k]`, незанятые слоты
    /// помечены `u32::MAX`. `valid` задаёт, сколько первых столбцов строки
    /// действительно (у запроса виден лишь его префикс контекста).
    fn topk_wide(
        &self,
        _scores: (&Storage, &Layout),
        _valid: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _k: usize,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("topk_wide не поддержан этим backend"))
    }

    /// Attention по таблице блоков KV: каждый запрос смотрит на свой набор
    /// блоков по `ratio` подряд идущих позиций плюс хвост `tail`. Нужен
    /// разреженному вниманию — иначе выбранные позиции пришлось бы собирать
    /// гатером в отдельный буфер. Default Unsupported → caller fallback.
    #[allow(clippy::too_many_arguments)]
    fn flash_attention_blocks(
        &self,
        _q: (&Storage, &Layout),
        _k: (&Storage, &Layout),
        _v: (&Storage, &Layout),
        _table: (&Storage, &Layout),
        _tail_from: (&Storage, &Layout),
        _tail_len: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _ratio: usize,
        _scale: f32,
        _row_offset: usize,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("flash_attention_blocks не поддержан этим backend"))
    }

    #[allow(clippy::too_many_arguments)]
    fn flash_attention_blocks_mxfp8(
        &self,
        _q: (&Storage, &Layout),
        _k: (&Storage, &Layout),
        _v: (&Storage, &Layout),
        _k_scale: (&Storage, &Layout),
        _v_scale: (&Storage, &Layout),
        _table: (&Storage, &Layout),
        _tail_from: (&Storage, &Layout),
        _tail_len: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _ratio: usize,
        _scale: f32,
        _row_offset: usize,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("flash_attention_blocks_mxfp8 не поддержан этим backend"))
    }

    fn mxfp8_dequant(
        &self,
        _packed: (&Storage, &Layout),
        _scales: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("mxfp8_dequant не поддержан этим backend"))
    }

    fn mxfp6_dequant(
        &self,
        _packed: (&Storage, &Layout),
        _scales: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("mxfp6_dequant не поддержан этим backend"))
    }

    /// Деквант одноблобного веса (`DType::Sq`/`DType::Ggml`) `[n, k]` в
    /// `out` (F16 или BF16 по `out.1.dtype()`): `packed` — `n·row_bytes`
    /// байт подряд. Бит в бит с `synaptix_core::quant::dequant_row_f32`.
    fn block_dequant(
        &self,
        _packed: &Storage,
        _dtype: DType,
        _out: (&mut Storage, &Layout),
        _n: usize,
        _k: usize,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("block_dequant не поддержан этим backend"))
    }

    /// Gather строк упакованной таблицы одноблобного формата (`DType::Sq`/
    /// `DType::Ggml`) `[vocab, k]` по индексам `ids` (U32, `[n]`) с
    /// деквантом в `out` `[n, k]` (F16/BF16 по `out.1.dtype()`). Индекс вне
    /// таблицы — строка нулей. Путь эмбеддингов GGUF-моделей.
    fn block_gather_dequant(
        &self,
        _table: &Storage,
        _dtype: DType,
        _ids: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _vocab: usize,
        _k: usize,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("block_gather_dequant не поддержан этим backend"))
    }

    /// Батч GEMV по квантованным весам любого формата с плотной активацией
    /// (портируемый путь MoE): `out[e, n] = x[x_rows[e], k] · W_e[n, k]ᵀ`.
    /// `x` — `[rows, k]` подряд в dtype выхода (F16/BF16), `w_scales[e]` —
    /// масштабы NVFP4/MXFP8 или `None` у одноблобных.
    #[allow(clippy::too_many_arguments)]
    fn quant_gemv_batched(
        &self,
        _w_packed: &[&Storage],
        _w_scales: &[Option<&Storage>],
        _dtype: DType,
        _x: &Storage,
        _x_rows: &[usize],
        _out: (&mut Storage, &Layout),
        _n: usize,
        _k: usize,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("quant_gemv_batched не поддержан этим backend"))
    }

    /// Двунаправленный sliding-window flash (band ±window). Default Unsupported
    /// → caller fallback (наивная маска).
    #[allow(clippy::too_many_arguments)]
    fn flash_attention_window(
        &self,
        _q: (&Storage, &Layout),
        _k: (&Storage, &Layout),
        _v: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _scale: f32,
        _window: i32,
        _causal: bool,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("flash_attention_window не поддержан этим backend"))
    }

    #[allow(clippy::too_many_arguments)]
    fn flash_attention_window_dev(
        &self,
        _q: (&Storage, &Layout),
        _k: (&Storage, &Layout),
        _v: (&Storage, &Layout),
        _t_cache: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _scale: f32,
        _window: i32,
        _causal: bool,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("flash_attention_window_dev не поддержан этим backend"))
    }

    #[allow(clippy::too_many_arguments)]
    fn flash_attention_bshd(
        &self,
        _q: (&Storage, &Layout),
        _k: (&Storage, &Layout),
        _v: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _scale: f32,
        _causal: bool,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("flash_attention_bshd не поддержан этим backend"))
    }

    #[allow(clippy::too_many_arguments)]
    fn flash_attention_varlen_bshd(
        &self,
        _q: (&Storage, &Layout),
        _k: (&Storage, &Layout),
        _v: (&Storage, &Layout),
        _tile_meta: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _scale: f32,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("flash_attention_varlen_bshd"))
    }

    fn randn_seeded(
        &self,
        _out: (&mut Storage, &Layout),
        _seed: u64,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("randn_seeded"))
    }

    /// In-place scatter-write нового `src` `[B, nkv, T_new, hd]` (contiguous) в
    /// preallocated `dst` `[B, nkv, max_seq, hd]` (contiguous) на позицию
    /// `seq_pos` по dim-T. Заменяет `Tensor::cat` для KV-кеша (O(1) запись вместо
    /// O(S) реаллокации+копии всего буфера). `max_seq` берётся из `dst.dims()[2]`.
    /// Default `Unsupported`.
    fn kv_append(
        &self,
        _dst: (&mut Storage, &Layout),
        _src: (&Storage, &Layout),
        _seq_pos: usize,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("kv_append не поддержан этим backend"))
    }

    /// Device-resident-position Split RoPE (для CUDA-graph decode). Как
    /// [`Backend::rope_split`], но: `cos`/`sin` — в dtype `x` (не F32) и в
    /// *дублированном* layout `[max_seq, rotary_dim]` (ядро индексирует
    /// `cos[pos*rotary_dim + d]`); активная позиция приходит device-резидентным
    /// `start_pos` `(&Storage,&Layout)` U32[1] — launch config от значения не
    /// зависит → один граф валиден для всех decode-позиций. `x`/`out`
    /// `[b,h,t,head_dim]` (contiguous). Default `Unsupported`.
    #[allow(clippy::too_many_arguments)]
    fn rope_apply_dev(
        &self,
        _x: (&Storage, &Layout),
        _cos: (&Storage, &Layout),
        _sin: (&Storage, &Layout),
        _start_pos: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _rotary_dim: usize,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("rope_apply_dev не поддержан этим backend"))
    }

    /// Device-resident-position in-place KV append (для CUDA-graph decode). Как
    /// [`Backend::kv_append`], но слот пишется по device-резидентной позиции
    /// `seq_pos` `(&Storage,&Layout)` U32[1] (вместо immediate `usize`) — один
    /// граф валиден для всех decode-позиций. Default `Unsupported`.
    fn kv_append_dev(
        &self,
        _dst: (&mut Storage, &Layout),
        _src: (&Storage, &Layout),
        _seq_pos: (&Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("kv_append_dev не поддержан этим backend"))
    }

    /// Device-resident-length flash-decode (для CUDA-graph decode). Как
    /// [`Backend::flash_attention`], но активная длина KV приходит
    /// device-резидентным `t_cache` `(&Storage,&Layout)` U32[1]; `k`/`v` —
    /// strided-view preallocated буфера `[B,nkv,max_seq,hd]` (физический
    /// `t_stride` выводится из layout). Tq обычно = 1. Default `Unsupported`.
    #[allow(clippy::too_many_arguments)]
    fn flash_attention_dev(
        &self,
        _q: (&Storage, &Layout),
        _k: (&Storage, &Layout),
        _v: (&Storage, &Layout),
        _t_cache: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _scale: f32,
        _causal: bool,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("flash_attention_dev не поддержан этим backend"))
    }

    /// Device-resident-length FA-prefill (для CUDA-graph prefill chunk'а). Как
    /// [`Backend::flash_attention_dev`], но оптимизирован под Tq>1: tensor-core
    /// FA-4 ядро с Q-тайлингом по `BM=16` (WMMA m16n8k16), нет split-K (split-K
    /// — анти-паттерн для prefill, теряется reuse Q-тайла). `t_cache` `U32[1]` —
    /// активная длина KV (для chunk'а на абсолютной позиции `pos_start`:
    /// `t_cache = pos_start + Tq`); `q_pos[ti] = t_cache - Tq + ti = pos_start + ti`.
    /// Default `Unsupported`.
    #[allow(clippy::too_many_arguments)]
    fn flash_attention_prefill_dev(
        &self,
        _q: (&Storage, &Layout),
        _k: (&Storage, &Layout),
        _v: (&Storage, &Layout),
        _t_cache: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _scale: f32,
        _causal: bool,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported(
            "flash_attention_prefill_dev не поддержан этим backend",
        ))
    }

    /// Device-pos MXFP8-KV квантизующий append (CUDA-graph): как
    /// [`Backend::kv_append_quant_mxfp8`], но `seq_pos` device-резидентный U32[1].
    fn kv_append_quant_mxfp8_dev(
        &self,
        _dst: (&mut Storage, &Layout),
        _scale_dst: (&mut Storage, &Layout),
        _src: (&Storage, &Layout),
        _seq_pos: (&Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("kv_append_quant_mxfp8_dev не поддержан этим backend"))
    }

    /// Device-Tkv MXFP8-KV flash-decode (CUDA-graph): как
    /// [`Backend::flash_attention_mxfp8kv`], но активная длина KV `t_cache` U32[1]
    /// device-резидентна. `k`/`v` MXFP8 strided-view; `k_scale`/`v_scale` U8
    /// `[B,nkv,max_seq,hd/32]`. Default `Unsupported`.
    #[allow(clippy::too_many_arguments)]
    fn flash_attention_mxfp8kv_dev(
        &self,
        _q: (&Storage, &Layout),
        _k: (&Storage, &Layout),
        _v: (&Storage, &Layout),
        _k_scale: (&Storage, &Layout),
        _v_scale: (&Storage, &Layout),
        _t_cache: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _scale: f32,
        _causal: bool,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("flash_attention_mxfp8kv_dev не поддержан этим backend"))
    }

    fn kv_append_quant_nvfp4_dev(
        &self,
        _dst: (&mut Storage, &Layout),
        _scale_dst: (&mut Storage, &Layout),
        _src: (&Storage, &Layout),
        _seq_pos: (&Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("kv_append_quant_nvfp4_dev не поддержан этим backend"))
    }

    #[allow(clippy::too_many_arguments)]
    fn flash_attention_nvfp4kv_dev(
        &self,
        _q: (&Storage, &Layout),
        _k: (&Storage, &Layout),
        _v: (&Storage, &Layout),
        _k_scale: (&Storage, &Layout),
        _v_scale: (&Storage, &Layout),
        _t_cache: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _scale: f32,
        _causal: bool,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("flash_attention_nvfp4kv_dev не поддержан этим backend"))
    }

    /// Token-embedding gather: `out[t,:] = table[ids[t],:]`. `table` `[vocab,dim]`,
    /// `ids` `[n]` U32 (читаются с **device** — без host round-trip, в отличие от
    /// `index_select`, который `clone_dtoh`'ит индексы и ломает CUDA-graph capture),
    /// `out` `[n,dim]`. Default `Unsupported` → `Tensor::embed_gather` падает в
    /// `index_select`-путь. OOB id → строка нулей.
    fn embed_gather(
        &self,
        _table: (&Storage, &Layout),
        _ids: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("embed_gather не поддержан этим backend"))
    }

    /// Перемешать NVFP4-вес в раскладку, которую читают GEMV/GEMM-ядра.
    /// `packed` `[n, k]` → `out` того же размера. Обычно это делает первое
    /// умножение; отдельный вызов нужен, чтобы подготовить веса заранее.
    fn nvfp4_repack(
        &self,
        _packed: &Storage,
        _out: &mut Storage,
        _n: usize,
        _k: usize,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("nvfp4_repack не поддержан этим backend"))
    }

    /// Батч NVFP4-GEMV: `out[e, :] = W_e · x_e`, все веса формы `[n, k]` в
    /// перемешанной раскладке. `x_rows` — номер строки активации в её кванте:
    /// батч умеет читать разные строки одного общего буфера, как выходит после
    /// фьюза swiglu, посчитанного на всех экспертах разом. Нужен MoE-декоду: десяток матриц по одной
    /// строке каждая отдельными запусками упирается в launch overhead.
    /// Default `Unsupported` → вызывающий считает эксперты по одному.
    #[allow(clippy::too_many_arguments)]
    /// Сборка выхода MoE: `out[t, :] = Σ_s w[t·k+s] · y[inv[t·k+s], :]`.
    /// `y` [rows, d], `inv` U32 [t·k], `w` F32 [t·k], `out` [t, d].
    #[allow(clippy::too_many_arguments)]
    fn moe_combine(
        &self,
        _y: (&Storage, &Layout),
        _inv: (&Storage, &Layout),
        _w: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _t: usize,
        _k: usize,
        _d: usize,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("moe_combine не поддержан этим backend"))
    }

    /// Групповой NVFP4-GEMM экспертов MoE на префилле: активация — один
    /// квантованный буфер `[rows_total, k]`, строки эксперта `g` лежат в
    /// сегменте `[row_off[g], row_off[g]+rows[g])` (оба кратны 128); выход
    /// `[rows_total, n]`. Один запуск на все эксперты.
    #[allow(clippy::too_many_arguments)]
    fn nvfp4_gemm_grouped(
        &self,
        _w_shuf: &[&Storage],
        _w_scales: &[&Storage],
        _x_packed: &Storage,
        _x_scales: &Storage,
        _row_off: &[u32],
        _rows: &[u32],
        _out: (&mut Storage, &Layout),
        _n: usize,
        _k: usize,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("nvfp4_gemm_grouped не поддержан этим backend"))
    }

    fn nvfp4_gemv_batched(
        &self,
        _w_shuf: &[&Storage],
        _w_scales: &[&Storage],
        _x_packed: &[&Storage],
        _x_scales: &[&Storage],
        _x_rows: &[usize],
        _out: (&mut Storage, &Layout),
        _n: usize,
        _k: usize,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("nvfp4_gemv_batched не поддержан этим backend"))
    }

    /// Пакетный NVFP4-GEMV, где эксперт для каждой пары выбирается индексом
    /// НА КАРТЕ (`idx`), а не хостом. Таблицы `w_table`/`s_table` — I64-адреса
    /// перемешанных весов и их масштабов, построенные один раз. Нужен
    /// графовому декоду MoE: под захватом графа выгрузки на хост быть не может.
    /// Активация — одна строка (декод), поэтому смещений строк нет.
    #[allow(clippy::too_many_arguments)]
    fn nvfp4_gemv_indexed(
        &self,
        _w_table: &Storage,
        _s_table: &Storage,
        _idx: (&Storage, &Layout),
        _x_packed: &Storage,
        _x_scales: &Storage,
        _out: (&mut Storage, &Layout),
        _n: usize,
        _k: usize,
        _experts: usize,
        _pairs: usize,
        _rows_per_pair: bool,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("nvfp4_gemv_indexed не поддержан этим backend"))
    }

    /// Индексный GEMV по квантованным весам любого формата с плотной
    /// активацией (F16/BF16 по `out`): `out[p] = W[idx[p]] · x[r_p]`, `r_p = p`
    /// при `rows_per_pair`, иначе 0. `w_table`/`s_table` — I64-адреса весов и
    /// масштабов (у одноблобных — адрес веса). Путь графового декода MoE на
    /// картах без FP4 MMA.
    #[allow(clippy::too_many_arguments)]
    fn quant_gemv_indexed(
        &self,
        _w_table: &Storage,
        _s_table: &Storage,
        _dtype: DType,
        _idx: (&Storage, &Layout),
        _x: &Storage,
        _out: (&mut Storage, &Layout),
        _n: usize,
        _k: usize,
        _experts: usize,
        _pairs: usize,
        _rows_per_pair: bool,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("quant_gemv_indexed не поддержан этим backend"))
    }

    /// Групповой GEMM экспертов (префилл MoE без FP4 MMA): строки `x`
    /// (`[R, k]`, F16/BF16, подряд) разбиты на сегменты `(эксперт, начало,
    /// конец)`, строки сегмента умножаются на вес своего эксперта из таблиц
    /// `w_table`/`s_table` (I64-адреса, как у [`Self::quant_gemv_indexed`]).
    /// `x_rows` (U32 `[R]`) — строка `r` берётся из `x[x_rows[r]]` (сбор
    /// строк токенов без копии). `x_len` — строк в `x`. `prefer_fp8` — считать
    /// на FP8 MMA (активация и вес в MXFP8, блочные масштабы в f32-сумме),
    /// если карта умеет (sm_89+); иначе BF16/F16 MMA. Выход `[R, n]` в dtype `x`.
    #[allow(clippy::too_many_arguments)]
    fn quant_gemm_grouped(
        &self,
        _w_table: &Storage,
        _s_table: &Storage,
        _dtype: DType,
        _segments: &[(u32, u32, u32)],
        _x: &Storage,
        _x_len: usize,
        _x_rows: Option<&Storage>,
        _out: (&mut Storage, &Layout),
        _n: usize,
        _k: usize,
        _experts: usize,
        _prefer_fp8: bool,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("quant_gemm_grouped не поддержан этим backend"))
    }

    // ── Слитые ядра шага декода (T = 1) ─────────────────────────────────
    //
    // Все буферы contiguous с нулевым смещением, если не сказано иное; пары
    // квант-активаций — в раскладках `nvfp4_quantize_act` / `mxfp8_quantize_act`
    // (у NVFP4 пишется только строка 0 масштабов — потребитель GEMV).

    /// Хвост после внимания: `hidden = bf16(post_norm?(attn_out) + hidden_in)`
    /// и до трёх норм от `hidden` с разными весами, каждая — в своём формате.
    #[allow(clippy::too_many_arguments)]
    fn dec_attn_tail(
        &self,
        _dtype: DType,
        _attn_out: &Storage,
        _post_w: Option<&Storage>,
        _hidden_in: &Storage,
        _hidden_out: &mut Storage,
        _outs: &mut [DecNormSpec<'_>],
        _h: usize,
        _eps_post: f32,
        _eps: f32,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("dec_attn_tail не поддержан этим backend"))
    }

    /// Хвост FFN-части блока: пост-нормы плотной и MoE-веток, их сумма,
    /// пост-норма MLP, residual, `layer_scalar` и норма входа следующего слоя
    /// (bf16 и/или MXFP8-пара).
    #[allow(clippy::too_many_arguments)]
    fn dec_ffn_tail(
        &self,
        _dtype: DType,
        _dense_out: &Storage,
        _moe_acc: Option<&Storage>,
        _gate_logit: Option<(&Storage, usize)>,
        _hidden_in: &Storage,
        _w_post_dense: Option<&Storage>,
        _w_post_moe: Option<&Storage>,
        _w_post_mlp: Option<&Storage>,
        _layer_scalar: f32,
        _hidden_out: &mut Storage,
        _next_w: Option<&Storage>,
        _next_bf16: Option<&mut Storage>,
        _next_mx: Option<(&mut Storage, &mut Storage)>,
        _h: usize,
        _eps_post: f32,
        _eps: f32,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("dec_ffn_tail не поддержан этим backend"))
    }

    /// `gelu_tanh(gate)·up` → NVFP4-пара строк. `gate`/`up` — (storage,
    /// байтовое смещение), `stride` — шаг строки в элементах, `dtype` F16|BF16.
    /// `topk` — top-k роутера MoE тем же запуском (см. [`DecTopk`]).
    #[allow(clippy::too_many_arguments)]
    fn dec_geglu_quant_nvfp4(
        &self,
        _gate: (&Storage, usize),
        _up: (&Storage, usize),
        _stride: usize,
        _dtype: DType,
        _silu: bool,
        _packed: &mut Storage,
        _scales: &mut Storage,
        _rows: usize,
        _inter: usize,
        _topk: Option<DecTopk<'_>>,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("dec_geglu_quant_nvfp4 не поддержан этим backend"))
    }

    #[allow(clippy::too_many_arguments)]
    fn dec_silu_mul_quant_nvfp4_prescale(
        &self,
        _gu: &Storage,
        _dtype: DType,
        _packed: &mut Storage,
        _scales: &mut Storage,
        _row_scale: &mut Storage,
        _rows: usize,
        _inter: usize,
        _target: f32,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("dec_silu_mul_quant_nvfp4_prescale unsupported"))
    }

    #[allow(clippy::too_many_arguments)]
    fn logit_scale_softcap(
        &self,
        _dtype: DType,
        _x: &Storage,
        _y: &mut Storage,
        _n: usize,
        _scale: f32,
        _cap: f32,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("logit_scale_softcap unsupported"))
    }

    /// `gelu_tanh(gate)·up` → строки `out[rows, inter]` в `dtype` (путь без
    /// FP4 MMA); `topk` — тем же запуском top-k роутера, как у
    /// [`Self::dec_geglu_quant_nvfp4`].
    #[allow(clippy::too_many_arguments)]
    fn dec_geglu(
        &self,
        _gate: (&Storage, usize),
        _up: (&Storage, usize),
        _stride: usize,
        _dtype: DType,
        _silu: bool,
        _out: &mut Storage,
        _rows: usize,
        _inter: usize,
        _topk: Option<DecTopk<'_>>,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("dec_geglu не поддержан этим backend"))
    }

    /// Логиты роутера MoE: f32 `w[e, h]` × bf16 `x[h]` (байтовое смещение) →
    /// f32 `out[e]`.
    #[allow(clippy::too_many_arguments)]
    fn dec_router_logits(
        &self,
        _dtype: DType,
        _w: &Storage,
        _x: (&Storage, usize),
        _out: &mut Storage,
        _e: usize,
        _h: usize,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("dec_router_logits не поддержан этим backend"))
    }

    /// Групповой GEMV по квантованным весам (до четырёх, один формат и один
    /// `k`) над одной строкой `x` (F16|BF16, байтовое смещение): выход —
    /// строки групп подряд. `groups` — `(packed, scales, n)`.
    fn quant_gemv_grouped(
        &self,
        _groups: &[(&Storage, Option<&Storage>, usize)],
        _dtype: DType,
        _k: usize,
        _x: (&Storage, usize),
        _out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("quant_gemv_grouped не поддержан этим backend"))
    }

    /// Индексный GEMV экспертов с накоплением: `acc[n] += Σ_p pw[p] ·
    /// W_{idx[p]} · x[r_p]` (f32, `acc` обнулён заранее).
    #[allow(clippy::too_many_arguments)]
    fn quant_gemv_indexed_acc(
        &self,
        _w_table: &Storage,
        _s_table: &Storage,
        _dtype: DType,
        _idx: &Storage,
        _pw: &Storage,
        _x: (&Storage, DType),
        _acc: &mut Storage,
        _n: usize,
        _k: usize,
        _experts: usize,
        _pairs: usize,
        _rows_per_pair: bool,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("quant_gemv_indexed_acc не поддержан этим backend"))
    }

    /// Слитый индексный `gate_up + SiLU(gate)*up` для экспертов: `n = inter`
    /// (половина строк `gate_up`), выход `[pairs, inter]` в dtype `x`.
    #[allow(clippy::too_many_arguments)]
    fn quant_gemv_indexed_swiglu(
        &self,
        _w_table: &Storage,
        _s_table: &Storage,
        _dtype: DType,
        _idx: (&Storage, &Layout),
        _x: (&Storage, DType),
        _out: (&mut Storage, &Layout),
        _inter: usize,
        _k: usize,
        _experts: usize,
        _pairs: usize,
        _rows_per_pair: bool,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("quant_gemv_indexed_swiglu не поддержан этим backend"))
    }

    #[allow(clippy::too_many_arguments)]
    fn quant_gemv_indexed_relu2c(
        &self,
        _w_table: &Storage,
        _s_table: &Storage,
        _dtype: DType,
        _idx: (&Storage, &Layout),
        _x: (&Storage, DType),
        _out: (&mut Storage, &Layout),
        _n: usize,
        _k: usize,
        _experts: usize,
        _pairs: usize,
        _rows_per_pair: bool,
        _lim: f32,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("quant_gemv_indexed_relu2c не поддержан этим backend"))
    }

    #[allow(clippy::too_many_arguments)]
    fn dec_attn_prep(
        &self,
        _dtype: DType,
        _q: (&Storage, usize),
        _k: (&Storage, usize),
        _v: Option<(&Storage, usize)>,
        _q_norm: Option<&Storage>,
        _k_norm: Option<&Storage>,
        _v_norm: bool,
        _cos: &Storage,
        _sin: &Storage,
        _pos: &Storage,
        _rotary_dim: usize,
        _kv_pos: &Storage,
        _q_out: &mut Storage,
        _k_cache: &mut Storage,
        _v_cache: &mut Storage,
        _kv_scales: Option<(&mut Storage, &mut Storage)>,
        _kv_fmt: u8,
        _max_seq: usize,
        _nh: usize,
        _nkv: usize,
        _hd: usize,
        _q_stride: usize,
        _eps: f32,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("dec_attn_prep не поддержан этим backend"))
    }

    #[allow(clippy::too_many_arguments)]
    fn dec_gemv_grouped(
        &self,
        _groups: &[(&QuantWeight, usize)],
        _x_packed: &Storage,
        _x_scales: &Storage,
        _row_scale: Option<&Storage>,
        _out: &mut Storage,
        _out_dtype: DType,
        _router: Option<(&Storage, &Storage, &mut Storage, usize)>,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("dec_gemv_grouped не поддержан этим backend"))
    }

    /// Индексный GEMV экспертов без скретчей указателей: эксперт пары `p` —
    /// `idx[p]` (U32 на карте), веса — по таблицам адресов. Эпилог — строки
    /// либо взвешенная f32-сумма (см. [`DecIndexedOut`]).
    #[allow(clippy::too_many_arguments)]
    fn dec_gemv_indexed(
        &self,
        _w_table: &Storage,
        _s_table: &Storage,
        _idx: &Storage,
        _x_packed: &Storage,
        _x_scales: &Storage,
        _rows_per_pair: bool,
        _out: DecIndexedOut<'_>,
        _n: usize,
        _k: usize,
        _experts: usize,
        _pairs: usize,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("dec_gemv_indexed не поддержан этим backend"))
    }

    #[allow(clippy::too_many_arguments)]
    fn dec_flash_gqa(
        &self,
        _dtype: DType,
        _q: &Storage,
        _k: &Storage,
        _v: &Storage,
        _kv_scales: Option<(&Storage, &Storage)>,
        _kv_fmt: u8,
        _tkv: &Storage,
        _scale: f32,
        _window: usize,
        _cap: usize,
        _nh: usize,
        _nkv: usize,
        _hd: usize,
        _splits: usize,
        _parts: (&mut Storage, &mut Storage, &mut Storage),
        _gate: Option<(&Storage, usize, usize)>,
        _out: Option<&mut Storage>,
        _out_mx: Option<(&mut Storage, &mut Storage)>,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("dec_flash_gqa не поддержан этим backend"))
    }

    fn dec_flash_gqa_supported(&self, _hd: usize, _nrep: usize, _kv_fmt: u8) -> bool {
        false
    }

    /// Строки NVFP4-таблицы `[vocab, dim]` (тайловые шкалы движка) по `ids`
    /// (U32) в F16 `[n, dim]`, умноженные на общий множитель `global`.
    /// `shuffled` — коды в перемешанной раскладке GEMV (тайлы 16 строк × 64).
    #[allow(clippy::too_many_arguments)]
    fn embed_gather_nvfp4(
        &self,
        _table: &Storage,
        _scales: &Storage,
        _ids: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _vocab: usize,
        _dim: usize,
        _global: f32,
        _shuffled: bool,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("embed_gather_nvfp4 не поддержан этим backend"))
    }

    fn embed_gather_mxfp8(
        &self,
        _table: &Storage,
        _scales: &Storage,
        _ids: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _vocab: usize,
        _dim: usize,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("embed_gather_mxfp8 не поддержан этим backend"))
    }

    /// MXFP8-KV квантизующий append: `dst` — MXFP8 `[B,nkv,max_seq,hd]` (E4M3
    /// mantissa, 1 байт/элем), `scale_dst` — U8 `[B,nkv,max_seq,hd/32]` (E8M0
    /// per-32-block), `src` — BF16 `[B,nkv,T_new,hd]`. Квантизует `src` (per-32-
    /// block amax→E8M0) в slot `seq_pos`. Default `Unsupported`.
    fn kv_append_quant_mxfp8(
        &self,
        _dst: (&mut Storage, &Layout),
        _scale_dst: (&mut Storage, &Layout),
        _src: (&Storage, &Layout),
        _seq_pos: usize,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("kv_append_quant_mxfp8 не поддержан этим backend"))
    }

    /// MXFP8-KV flash-attention: `out = softmax(scale·Q·Kᵀ [+causal])·V` с MXFP8
    /// K/V (E4M3) и per-32-block E8M0 scale (деквант inline). `q`/`out` — float
    /// `[B,NH,Tq,D]`; `k`/`v` — MXFP8 `[B,NKV,Tkv,D]`; `k_scale`/`v_scale` — U8
    /// `[B,NKV,Tkv,D/32]`. Default `Unsupported`.
    #[allow(clippy::too_many_arguments)]
    fn flash_attention_mxfp8kv(
        &self,
        _q: (&Storage, &Layout),
        _k: (&Storage, &Layout),
        _v: (&Storage, &Layout),
        _k_scale: (&Storage, &Layout),
        _v_scale: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _scale: f32,
        _causal: bool,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("flash_attention_mxfp8kv не поддержан этим backend"))
    }

    fn kv_append_quant_nvfp4(
        &self,
        _dst: (&mut Storage, &Layout),
        _scale_dst: (&mut Storage, &Layout),
        _src: (&Storage, &Layout),
        _seq_pos: usize,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("kv_append_quant_nvfp4 не поддержан этим backend"))
    }

    #[allow(clippy::too_many_arguments)]
    fn flash_attention_nvfp4kv(
        &self,
        _q: (&Storage, &Layout),
        _k: (&Storage, &Layout),
        _v: (&Storage, &Layout),
        _k_scale: (&Storage, &Layout),
        _v_scale: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _scale: f32,
        _causal: bool,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("flash_attention_nvfp4kv не поддержан этим backend"))
    }

    /// Device-резидентный decode-шаг (T=1) GatedDeltaNet linear-attn слоя (для
    /// CUDA-graph). Связывает stateful conv1d-update + prep + gated-delta-rule +
    /// RmsNormGated в одну capture-safe последовательность. `qkv`/`conv_w`/`a`/`b`/
    /// `z`/`norm_w` — F16; `dt_bias`/`a_log`/`ssm_state` — F32; `conv_state` — F16;
    /// `out` — F16 `[1,value_dim]`. `conv_state` `[(K-1),conv_dim]` и `ssm_state`
    /// `[num_v,dk,dv]` обновляются in-place (стабильные указатели persistent-буфера
    /// → один граф валиден для всех decode-шагов). Default `Unsupported`.
    #[allow(clippy::too_many_arguments)]
    fn linear_attn_decode_step(
        &self,
        _qkv: (&Storage, &Layout),
        _conv_w: (&Storage, &Layout),
        _a: (&Storage, &Layout),
        _b: (&Storage, &Layout),
        _dt_bias: (&Storage, &Layout),
        _a_log: (&Storage, &Layout),
        _z: (&Storage, &Layout),
        _norm_w: (&Storage, &Layout),
        _conv_state: (&mut Storage, &Layout),
        _ssm_state: (&mut Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _num_k: usize,
        _num_v: usize,
        _dk: usize,
        _dv: usize,
        _conv_kernel: usize,
        _q_scale: f32,
        _eps: f32,
        _gate_sigmoid: bool,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("linear_attn_decode_step не поддержан этим backend"))
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_attn_verify_steps(
        &self,
        _all_in: (&Storage, &Layout),
        _conv_w: (&Storage, &Layout),
        _dt_bias: (&Storage, &Layout),
        _a_log: (&Storage, &Layout),
        _norm_w: (&Storage, &Layout),
        _conv_state: (&mut Storage, &Layout),
        _ssm_state: (&mut Storage, &Layout),
        _snap_conv: (&mut Storage, &Layout),
        _snap_ssm: (&mut Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _s_steps: usize,
        _num_k: usize,
        _num_v: usize,
        _dk: usize,
        _dv: usize,
        _conv_kernel: usize,
        _q_scale: f32,
        _eps: f32,
        _gate_sigmoid: bool,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("linear_attn_verify_steps не поддержан этим backend"))
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_attn_chunk_prefill(
        &self,
        _qkv: (&Storage, &Layout),
        _conv_w: (&Storage, &Layout),
        _a: (&Storage, &Layout),
        _b: (&Storage, &Layout),
        _dt_bias: (&Storage, &Layout),
        _a_log: (&Storage, &Layout),
        _conv_state: (&mut Storage, &Layout),
        _ssm_state: (&mut Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _num_k: usize,
        _num_v: usize,
        _hk: usize,
        _hv: usize,
        _conv_kernel: usize,
        _t_in: usize,
        _t_pad: usize,
        _chunk_size: usize,
        _q_scale: f32,
        _silu: bool,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported(
            "linear_attn_chunk_prefill не поддержан этим backend",
        ))
    }

    /// Chunked Gated-DeltaNet linear-attn prefill (T>1) на device. Заменяет
    /// рекуррентный host-скан: `q`/`k` `[BH,T,HK]`, `v` `[BH,T,HV]`, `g`/`beta`
    /// `[BH,T]` (g = log-decay, beta = post-sigmoid), `ssm_state` `[BH,HK,HV]`
    /// (F32, in/out), `out` `[BH,T,HV]` — все F32, contiguous, offset 0. q/k
    /// L2-нормализуются внутри, q·=`q_scale`, decay копится пер-чанково.
    /// Требует `T % cs == 0` (caller паддит). Default `Unsupported`.
    #[allow(clippy::too_many_arguments)]
    fn gated_delta_rule_prefill(
        &self,
        _q: (&Storage, &Layout),
        _k: (&Storage, &Layout),
        _v: (&Storage, &Layout),
        _g: (&Storage, &Layout),
        _beta: (&Storage, &Layout),
        _ssm_state: (&mut Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _q_scale: f32,
        _bh: usize,
        _t: usize,
        _hk: usize,
        _hv: usize,
        _cs: usize,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("gated_delta_rule_prefill не поддержан этим backend"))
    }

    /// Direct conv2d (один launch вместо im2col-через-cat decomposed-пути):
    /// `out[B,C_out,H_out,W_out] = conv(input[B,C_in,H,W], weight[C_out,C_in,Kh,Kw])
    /// [+ bias[C_out]]`. F32-аккумулятор. Padding/stride применяются внутри ядра
    /// (без материализации padded-входа). Только dilation=1 и contiguous
    /// input/weight; иначе `Unsupported` → `synaptix-ops::conv2d` падает в generic.
    /// Default `Unsupported` (CPU остаётся на generic-пути). `out_h`/`out_w`
    /// рассчитываются caller'ом.
    #[allow(clippy::too_many_arguments)]
    fn conv2d(
        &self,
        _input: (&Storage, &Layout),
        _weight: (&Storage, &Layout),
        _bias: Option<(&Storage, &Layout)>,
        _out: (&mut Storage, &Layout),
        _stride: (usize, usize),
        _padding: (usize, usize),
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("conv2d не поддержан этим backend"))
    }

    /// Direct conv3d (один thread = один output voxel, F32-аккумулятор). `input`
    /// `[B,C_in,D,H,W]`, `weight` `[C_out,C_in,Kd,Kh,Kw]`, `out`
    /// `[B,C_out,D_out,H_out,W_out]` — все contiguous, dilation=1. Default
    /// `Unsupported` → `synaptix-ops::conv3d` падает в decomposed путь (CPU).
    #[allow(clippy::too_many_arguments)]
    fn conv3d(
        &self,
        _input: (&Storage, &Layout),
        _weight: (&Storage, &Layout),
        _bias: Option<(&Storage, &Layout)>,
        _out: (&mut Storage, &Layout),
        _stride: (usize, usize, usize),
        _padding: (usize, usize, usize),
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("conv3d не поддержан этим backend"))
    }

    /// Depthwise conv1d (groups == C, weight `[C,1,K]`): `transpose=false` —
    /// stride-свёртка с zero-pad; `true` — conv_transpose полной длины
    /// `(L−1)·s+K` (кроп по padding у вызывающего). Один поток = один выходной
    /// элемент (раньше каналный Rust-цикл = C×K микро-launch'ей — вокодер LTX).
    /// Default `Unsupported` → `synaptix-ops` остаётся на decompose-пути (CPU).
    #[allow(clippy::too_many_arguments)]
    fn dwconv1d(
        &self,
        _input: (&Storage, &Layout),
        _weight: (&Storage, &Layout),
        _bias: Option<(&Storage, &Layout)>,
        _out: (&mut Storage, &Layout),
        _stride: usize,
        _padding: usize,
        _transpose: bool,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("dwconv1d не поддержан этим backend"))
    }

    /// Поканальная свёртка K×K «каналы последними»: `input [B,H,W,C]`, `weight [K·K,C]`
    /// → `[B,H,W,C]`, шаг 1, нули по краям. Default `Unsupported`.
    fn dwconv2d_nhwc(&self, _input: (&Storage, &Layout), _weight: (&Storage, &Layout), _out: (&mut Storage, &Layout), _k: usize, _stream: &Stream) -> Result<()> {
        Err(SynaptixError::Unsupported("dwconv2d не поддержан этим backend"))
    }

    /// im2col (row-tiled): `input[B,C_in,H,W]` (contiguous) → `col[m_count,K]`,
    /// `K = C_in*Kh*Kw`; логическая строка `r` ↔ глобальная `m = m_offset + r`
    /// (`m → (b,ho,wo)`). Питает conv2d-через-GEMM (`out[m,C_out] = col @ Wᵀ`).
    /// Тайлинг по `m` ограничивает память col на больших spatial. `B/C_in/H/W` из
    /// `input` layout; `col` `[m_count,K]` аллоцирует caller. Default `Unsupported`.
    #[allow(clippy::too_many_arguments)]
    fn im2col(
        &self,
        _input: (&Storage, &Layout),
        _col: (&mut Storage, &Layout),
        _kh: usize,
        _kw: usize,
        _h_out: usize,
        _w_out: usize,
        _stride: (usize, usize),
        _padding: (usize, usize),
        _m_offset: u64,
        _m_count: u64,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("im2col не поддержан этим backend"))
    }

    /// Fused GroupNorm: `out = ((x-mean)/sqrt(var+eps))*weight [+bias]`, mean/var
    /// по `(C/num_groups каналов × spatial)` на (batch, group). `x`/`out`
    /// `[B,C,*spatial]` (contiguous), `weight`/`bias` опц. `[C]`. Один launch с
    /// F32-аккумулятором (вместо ~12 decomposed-ops + multi-dim reduce). `bias`
    /// без `weight` не поддержан. Default `Unsupported` → `synaptix-ops::group_norm`
    /// падает в decomposed путь.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn group_norm(
        &self,
        _x: (&Storage, &Layout),
        _weight: Option<(&Storage, &Layout)>,
        _bias: Option<(&Storage, &Layout)>,
        _out: (&mut Storage, &Layout),
        _num_groups: usize,
        _eps: f32,
        _silu: bool,
        _nhwc: bool,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("group_norm не поддержан этим backend"))
    }

    /// Fused PixelNorm (+опц. silu): `out = x / sqrt(mean_c(x²)+eps)` per-location
    /// по канальной оси NCHW. `x`/`out` — `[B,C,S]` логически (S = прод. spatial,
    /// contiguous). Заменяет decomposed cast(f32)→sqr→mean→sqrt→div→cast(+silu).
    /// Default `Unsupported` → caller падает в decomposed путь.
    fn pixel_norm(
        &self,
        _x: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _c: usize,
        _eps: f32,
        _silu: bool,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("pixel_norm не поддержан этим backend"))
    }

    /// Fast 4D permute NCHW [B,C,H,W] → NHWC [B,H,W,C] через shmem-tile.
    /// Заменяет generic permute()+contiguous() для входов implicit-GEMM.
    /// Default `Unsupported`.
    fn nchw_to_nhwc(
        &self,
        _src: (&Storage, &Layout),
        _dst: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("nchw_to_nhwc не поддержан этим backend"))
    }

    /// Обратный fast-permute NHWC [B,H,W,C] → NCHW [B,C,H,W] (shmem-tile).
    /// Default `Unsupported`.
    fn nhwc_to_nchw(
        &self,
        _src: (&Storage, &Layout),
        _dst: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("nhwc_to_nchw не поддержан этим backend"))
    }

    /// CUTLASS Implicit-GEMM conv2d (NHWC, cuDNN-стиль). `input_nhwc[N,H,W,C]`,
    /// `filter_krsc[K,R,S,C]`, `out_nhwc[N,P,Q,K]` — все contiguous. F16/BF16
    /// только. Устраняет im2col K-кратное раздутие памяти (361мс ncu для SDXL).
    /// Default `Unsupported` → caller падает в im2col-путь.
    #[allow(clippy::too_many_arguments)]
    fn conv2d_implicit_nhwc(
        &self,
        _input_nhwc: (&Storage, &Layout),
        _filter_krsc: (&Storage, &Layout),
        _bias: Option<(&Storage, &Layout)>,
        _residual: Option<(&Storage, &Layout)>,
        _temb: Option<(&Storage, &Layout)>,
        _out: (&mut Storage, &Layout),
        _out_nhwc: bool,
        _stride: (usize, usize),
        _padding: (usize, usize),
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("conv2d_implicit_nhwc не поддержан этим backend"))
    }

    /// Fused conv2d-эпилог: `out2d[B*H*W, C]` (NHWC-flat) + опц. `bias[C]` +
    /// опц. `residual[B,C,H,W]` + опц. `temb_bc[B,C]` (per-(b,c) broadcast,
    /// для resnet time-embedding) → `out[B, C, H, W]` (NCHW). Заменяет
    /// `broadcast_add(bias) + broadcast_add(temb[:,:,None,None]) +
    /// permute.contiguous + add(residual)` (до 4 проходов → один).
    /// Default `Unsupported`.
    #[allow(clippy::too_many_arguments)]
    fn conv_epilogue(
        &self,
        _out2d: (&Storage, &Layout),
        _bias: Option<(&Storage, &Layout)>,
        _residual: Option<(&Storage, &Layout)>,
        _temb_bc: Option<(&Storage, &Layout)>,
        _out: (&mut Storage, &Layout),
        _b: usize,
        _c: usize,
        _h: usize,
        _w: usize,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("conv_epilogue не поддержан этим backend"))
    }

    /// Fused GEGLU split-activation: `inp[.., 2*I]` → `out[.., I]`,
    /// `out[t,i] = inp[t,i] * gelu_exact(inp[t, I+i])`. Один проход вместо
    /// narrow×2 + contiguous×2 + gelu + mul. Default `Unsupported`.
    fn geglu_split(
        &self,
        _inp: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("geglu_split не поддержан этим backend"))
    }

    /// Fused Snake-активация (Oobleck VAE): `out = x + sin(a[c]*x)^2 * binv[c]`
    /// по канальной оси. `a`/`binv` — предвычисленные per-channel `[C]` f32
    /// (`a=exp(alpha)`, `binv=1/(exp(beta)+eps)`). `x`/`out` — `[..,C,t_len]`
    /// contiguous (channel = `(i / t_len) % c`). Заменяет decomposed
    /// exp/mul/sin/sqr/recip/add (≈5 крупных проходов → 1). Default `Unsupported`.
    #[allow(clippy::too_many_arguments)]
    fn snake(
        &self,
        _x: (&Storage, &Layout),
        _a: (&Storage, &Layout),
        _binv: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _c: usize,
        _t_len: usize,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("snake не поддержан этим backend"))
    }

    fn upsample_nearest2x(
        &self,
        _input: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("upsample_nearest2x не поддержан этим backend"))
    }

    fn upsample_nearest2x_nhwc(
        &self,
        _input: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("upsample_nearest2x_nhwc unsupported"))
    }

    fn upsample_nearest2d(
        &self,
        _input: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _stride: (usize, usize),
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("upsample_nearest2d не поддержан этим backend"))
    }

    #[allow(clippy::too_many_arguments)]
    fn pixel_shuffle_crop_bias(
        &self,
        _input: (&Storage, &Layout),
        _bias: Option<(&Storage, &Layout)>,
        _out: (&mut Storage, &Layout),
        _stride: (usize, usize),
        _pad: (usize, usize),
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("pixel_shuffle_crop_bias не поддержан этим backend"))
    }

    #[allow(clippy::too_many_arguments)]
    fn dflash_block_conv(
        &self,
        _x: (&Storage, &Layout),
        _delta: (&Storage, &Layout),
        _base: (&Storage, &Layout),
        _out: (&mut Storage, &Layout),
        _bs: usize,
        _h: usize,
        _taps: usize,
        _groups: usize,
        _group: usize,
        _side: usize,
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported("dflash_block_conv не поддержан этим backend"))
    }

    fn linear_quant_w4a16_grouped(
        &self,
        _x: (&Storage, &Layout),
        _weights: &[&QuantWeight],
        _outs: &mut [(&mut Storage, &Layout)],
        _stream: &Stream,
    ) -> Result<()> {
        Err(SynaptixError::Unsupported(
            "linear_quant_w4a16_grouped не поддержан этим backend",
        ))
    }

    fn reduce(
        &self,
        op: ReduceOp,
        src: (&Storage, &Layout),
        dst: (&mut Storage, &Layout),
        dims: &[usize],
        stream: &Stream,
    ) -> Result<()>;
}

/// Параметры кодировщика NVFP4 участка строк ([`Backend::nvfp4_encode_rows`]).
#[derive(Debug, Clone, Copy)]
pub struct Nvfp4EncodeArgs<'a> {
    pub n: usize,
    pub width: usize,
    /// Диагональный блок GPTQ `U_bb` `[width·width]` (тогда `width == 128`):
    /// ошибка столбца `i` переносится на `j > i` как `err·u[i,j]/d[j]`.
    pub u: Option<&'a [f32]>,
    /// Поправка эксперта `d` `[width]`.
    pub d: Option<&'a [f32]>,
    /// Важность столбцов `[width]` — вес ошибки при выборе масштаба.
    pub wimp: Option<&'a [f32]>,
    /// Перебор ±2 кодов масштаба (иначе `amax/6`).
    pub search: bool,
    /// Перебор только среди масштабов без обрезки (`6·s ≥ amax`).
    pub noclip: bool,
}
