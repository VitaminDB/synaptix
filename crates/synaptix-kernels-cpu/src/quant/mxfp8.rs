//! MXFP8 (Blackwell-нативный block-scale FP8) E8M0 codec — бит-идентично CUDA
//! `mxfp8_quant.cu` (per-32-block: один E8M0 scale-байт + E4M3 mantissa на 32
//! элемента вдоль оси). Используется для KV-кеша `--kv-dtype mxfp8`.

/// Размер MXFP8-блока: 32 элемента делят один E8M0 scale-байт.
pub const MXFP8_BLOCK: usize = 32;

/// E8M0 scale-байт из amax блока: `2^⌈log2(amax/448)⌉` — максимум блока
/// ложится в E4M3 без обрезки (как vLLM и обучение MXFP8). Прежняя формула
/// OCP `2^(⌊log2 amax⌋−8)` давала `amax/sv ∈ [256, 512)` и обрезала всё
/// выше 448. Бит-идентично `syn_mx_scale_byte` в CUDA-ядрах MXFP8.
pub fn e8m0_scale_byte(amax: f32) -> u8 {
    let b = (amax / 448.0).to_bits();
    let mut e = (b >> 23) & 0xFF;
    if b & 0x7F_FFFF != 0 && e < 254 {
        e += 1;
    }
    e as u8
}

/// E8M0 decode: байт `b` → `2^(b-127)` (mantissa=0), пол `1e-12`.
/// Бит-идентично `mxfp8_quant.cu:33/88` (`uint_as_float(b<<23)`).
pub fn e8m0_decode(sbyte: u8) -> f32 {
    f32::from_bits((sbyte as u32) << 23).max(1e-12)
}

#[cfg(test)]
mod scale_tests {
    use super::*;

    /// Максимум блока после деления на шкалу — в (224, 448]: E4M3 без обрезки
    /// и без лишнего бита запаса.
    #[test]
    fn scale_never_clips() {
        // Ниже ~1e-9 шкала упирается в пол `e8m0_decode` (1e-12).
        let mut a = 1.0e-8f32;
        while a < 1.0e30 {
            for m in [1.0f32, 1.25, 1.5, 1.75, 1.76, 1.9999, 3.5, 448.0 / 256.0] {
                let amax = a * m;
                let r = amax / e8m0_decode(e8m0_scale_byte(amax));
                assert!(r <= 448.0 && r > 224.0, "amax={amax}: amax/шкала = {r}");
            }
            a *= 3.7;
        }
        assert_eq!(e8m0_scale_byte(448.0), 127);
        assert_eq!(e8m0_scale_byte(449.0), 128);
        assert_eq!(e8m0_scale_byte(0.0), 0);
    }
}
