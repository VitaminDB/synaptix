use crate::dtype::DType;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrecisionConfig {
    pub compute: DType,
    pub attn_w: DType,
    pub mlp_w: DType,
    pub lm_head: DType,
    pub embed: DType,
    pub kv: DType,
}

impl Default for PrecisionConfig {
    fn default() -> Self {
        Self::dense(DType::BF16)
    }
}

impl PrecisionConfig {
    pub fn dense(compute: DType) -> Self {
        Self {
            compute,
            attn_w: compute,
            mlp_w: compute,
            lm_head: compute,
            embed: compute,
            kv: compute,
        }
    }

    pub fn nvfp4() -> Self {
        Self {
            compute: DType::F16,
            attn_w: DType::NVFP4,
            mlp_w: DType::NVFP4,
            // lm_head NVFP4: на 27B экономит чтение 2.5GB→0.7GB/токен (decode +8%) и
            // 1.8GB VRAM (важно для длинного контекста). Качество держится (greedy
            // связно). Override: --lm-head-dtype f16, если нужна максимальная точность.
            lm_head: DType::NVFP4,
            embed: DType::F16,
            kv: DType::F16,
        }
    }

    /// MXFP8 (Blackwell-нативный block-scale FP8): attn/mlp веса MXFP8, compute
    /// F16. Заменил legacy per-tensor FP8 E4M3 (preset `fp8` теперь = MXFP8).
    pub fn mxfp6() -> Self {
        Self {
            compute: DType::BF16,
            attn_w: DType::MXFP6,
            mlp_w: DType::MXFP6,
            lm_head: DType::F16,
            embed: DType::F16,
            kv: DType::F16,
        }
    }

    pub fn mxfp8() -> Self {
        Self {
            compute: DType::F16,
            attn_w: DType::MXFP8,
            mlp_w: DType::MXFP8,
            lm_head: DType::F16,
            embed: DType::F16,
            kv: DType::F16,
        }
    }

    /// SQ`bits` (портируемый одноблобный квант, любая карта sm_80+): attn/mlp
    /// и голова в SQ, эмбеддинг F16, счёт F16.
    pub fn sq(bits: u8) -> Self {
        Self {
            compute: DType::F16,
            attn_w: DType::Sq { bits },
            mlp_w: DType::Sq { bits },
            lm_head: DType::Sq { bits },
            embed: DType::F16,
            kv: DType::F16,
        }
    }

    pub fn from_preset(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "none" | "" => Some(Self::default()),
            "nvfp4" => Some(Self::nvfp4()),
            "fp6" | "mxfp6" => Some(Self::mxfp6()),
            "fp8" | "mxfp8" => Some(Self::mxfp8()),
            other => match parse_dtype(other) {
                Some(DType::Sq { bits }) => Some(Self::sq(bits)),
                _ => None,
            },
        }
    }

    pub fn any_quantized(&self) -> bool {
        self.attn_w.is_quantized()
            || self.mlp_w.is_quantized()
            || self.lm_head.is_quantized()
            || self.embed.is_quantized()
    }

    /// Квантованные веса требуют половинных активаций: `linear_quant`
    /// принимает F16 и (с 09.09.2026) BF16 — где нативного BF16-пути нет,
    /// QLinear сам обходит через F16. Возвращает понятную ошибку иначе.
    pub fn validate(&self) -> Result<(), String> {
        if self.any_quantized() && !matches!(self.compute, DType::F16 | DType::BF16 | DType::F32) {
            return Err(format!(
                "quantized weights требуют compute=f16|bf16|f32 (сейчас {:?}); используйте --quant nvfp4 или --compute-dtype f16",
                self.compute
            ));
        }
        Ok(())
    }
}

pub fn parse_dtype(s: &str) -> Option<DType> {
    match s.to_ascii_lowercase().as_str() {
        "f32" => Some(DType::F32),
        "bf16" => Some(DType::BF16),
        "f16" => Some(DType::F16),
        "fp8" | "mxfp8" => Some(DType::MXFP8),
        "fp6" | "mxfp6" => Some(DType::MXFP6),
        "nvfp4" => Some(DType::NVFP4),
        "q8row" | "i8row" => Some(DType::Q8Row),
        // `sq4`, `sq2`, …: одноблобный формат движка на 1..=8 бит.
        other => other
            .strip_prefix("sq")
            .and_then(|b| b.parse::<u8>().ok())
            .filter(|b| (1..=8).contains(b))
            .map(|bits| DType::Sq { bits }),
    }
}

/// Имя формата для CLI/конфигов, обратное [`parse_dtype`].
pub fn dtype_name(dt: DType) -> String {
    match dt {
        DType::F32 => "f32".into(),
        DType::F16 => "f16".into(),
        DType::BF16 => "bf16".into(),
        DType::NVFP4 => "nvfp4".into(),
        DType::MXFP6 => "mxfp6".into(),
        DType::MXFP8 => "mxfp8".into(),
        DType::Sq { bits } => format!("sq{bits}"),
        DType::Q8Row => "q8row".into(),
        DType::Ggml(t) => format!("ggml:{}", t.name().to_ascii_lowercase()),
        other => format!("{other:?}").to_ascii_lowercase(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_dense_bf16_no_quant() {
        let p = PrecisionConfig::default();
        assert_eq!(p.compute, DType::BF16);
        assert!(!p.any_quantized());
        assert!(p.validate().is_ok());
    }

    #[test]
    fn nvfp4_preset_is_f16_compute_with_quant_weights() {
        let p = PrecisionConfig::nvfp4();
        assert_eq!(p.compute, DType::F16);
        assert_eq!(p.attn_w, DType::NVFP4);
        assert_eq!(p.mlp_w, DType::NVFP4);
        assert!(p.any_quantized());
        assert!(p.validate().is_ok());
    }

    #[test]
    fn quant_with_non_half_compute_rejected() {
        let mut p = PrecisionConfig::nvfp4();
        p.compute = DType::F64;
        assert!(p.validate().is_err());
        p.compute = DType::F32;
        assert!(p.validate().is_ok());
        p.compute = DType::BF16;
        assert!(p.validate().is_ok());
    }

    #[test]
    fn preset_parsing() {
        assert!(PrecisionConfig::from_preset("none").is_some());
        assert!(PrecisionConfig::from_preset("nvfp4").is_some());
        assert!(PrecisionConfig::from_preset("bogus").is_none());
        // defp8: fp8 и mxfp8 пресеты оба → MXFP8-веса (legacy E4M3 убран).
        assert_eq!(PrecisionConfig::from_preset("fp8"), Some(PrecisionConfig::mxfp8()));
        assert_eq!(PrecisionConfig::from_preset("mxfp8"), Some(PrecisionConfig::mxfp8()));
        assert_eq!(PrecisionConfig::mxfp8().attn_w, DType::MXFP8);
        assert_eq!(parse_dtype("nvfp4"), Some(DType::NVFP4));
        assert_eq!(parse_dtype("mxfp8"), Some(DType::MXFP8));
        assert_eq!(parse_dtype("fp8"), Some(DType::MXFP8));
        assert_eq!(parse_dtype("xyz"), None);
    }
}

thread_local! {
    static ATTN_FP8: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static ATTN_FP8_KV_ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static ATTN_FP8_KV_SLOT: std::cell::RefCell<Option<Box<dyn std::any::Any>>> = const { std::cell::RefCell::new(None) };
    static ATTN_SPARSE: std::cell::Cell<Option<AttentionSparseConfig>> = const { std::cell::Cell::new(None) };
}

/// FP8-внимание (e4m3 QKᵀ и P·V) принудительно выключено (04.12.2026,
/// решение владельца): DiT картинок и видео считают внимание в BF16, как
/// эталон. Проверяется гипотеза, что потери качества шли от FP8-внимания, а не
/// от весов. Вернуть — `false` здесь.
pub const ATTENTION_FP8_DISABLED: bool = true;

/// Просьба вызывающего включить FP8-внимание для текущего потока (длинные
/// некаузальные bf16-последовательности с head_dim 128). Пока действует
/// [`ATTENTION_FP8_DISABLED`], не включает ничего.
pub fn set_attention_fp8(on: bool) {
    ATTN_FP8.with(|c| c.set(on));
}

pub fn attention_fp8() -> bool {
    !ATTENTION_FP8_DISABLED && ATTN_FP8.with(|c| c.get())
}

/// Охранник: FP8-внимание на время жизни, затем прежнее значение.
pub struct AttentionFp8Guard(bool);

impl AttentionFp8Guard {
    pub fn new(on: bool) -> Self {
        let prev = ATTN_FP8.with(|c| c.replace(on));
        Self(prev)
    }
}

impl Drop for AttentionFp8Guard {
    fn drop(&mut self) {
        ATTN_FP8.with(|c| c.set(self.0));
    }
}

/// Охранник кэша квантованных K/V в FP8-внимании (для чанкования Q по одним
/// и тем же неизменным K/V внутри одного блока DiT). При выходе из области
/// видимости буферы немедленно освобождаются.
pub struct FlashFp8KvGuard {
    prev_active: bool,
    prev_slot: Option<Box<dyn std::any::Any>>,
}

impl FlashFp8KvGuard {
    pub fn new() -> Self {
        let prev_active = ATTN_FP8_KV_ACTIVE.with(|c| c.replace(true));
        let prev_slot = ATTN_FP8_KV_SLOT.with(|s| s.borrow_mut().take());
        Self { prev_active, prev_slot }
    }
}

impl Default for FlashFp8KvGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for FlashFp8KvGuard {
    fn drop(&mut self) {
        ATTN_FP8_KV_ACTIVE.with(|c| c.set(self.prev_active));
        ATTN_FP8_KV_SLOT.with(|s| *s.borrow_mut() = self.prev_slot.take());
    }
}

pub fn fp8_kv_cache_active() -> bool {
    ATTN_FP8_KV_ACTIVE.with(|c| c.get())
}

pub fn fp8_kv_cache_with<R>(f: impl FnOnce(&mut Option<Box<dyn std::any::Any>>) -> R) -> R {
    ATTN_FP8_KV_SLOT.with(|s| f(&mut s.borrow_mut()))
}

/// Настройки блочно-разреженного FP8-внимания (Sol-подобный роутинг по блокам 64×64).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttentionSparseConfig {
    /// Число первых токенов (Text + Cond + Ref* + Audio), которые всегда
    /// участвуют во внимании целиком (как ключи для всех Q и как запросы ко всем KV).
    pub protected_prefix: usize,
    /// Смещение текущего чанка Q в полной последовательности.
    pub q_offset: usize,
    /// Доля дальних KV-блоков видео, оставляемых по top-k скору (0.1..1.0).
    pub keep_ratio: f32,
    /// Число токенов одного латентного кадра видео (для защиты локального окна ±1 кадр).
    pub frame_tokens: usize,
    /// Указатели весов предиктора Veda-Sparse текущего слоя на GPU (0 = обычный Sol mean-pool).
    pub veda_pq: u64,
    pub veda_pqs: u64,
    pub veda_pk: u64,
    pub veda_pks: u64,
}

pub fn attention_sparse() -> Option<AttentionSparseConfig> {
    ATTN_SPARSE.with(|c| c.get())
}

pub fn set_attention_sparse(cfg: Option<AttentionSparseConfig>) {
    ATTN_SPARSE.with(|c| c.set(cfg));
}

pub struct AttentionSparseGuard(Option<AttentionSparseConfig>);

impl AttentionSparseGuard {
    pub fn new(cfg: Option<AttentionSparseConfig>) -> Self {
        let prev = ATTN_SPARSE.with(|c| c.replace(cfg));
        Self(prev)
    }
}

impl Drop for AttentionSparseGuard {
    fn drop(&mut self) {
        ATTN_SPARSE.with(|c| c.set(self.0));
    }
}
