# Аудит оптимизаций моделей

Сводная матрица состояния ускорений по всем моделям в `crates/synaptix-models/`.

## Легенда

- **Fused** — использует слитые CUDA-ядра (`dec_*`, `flash_attention*`, `rms_mod_quant*`, `silu_mul_quant*`, `hy4_launch`, `inkling2_launch`, `qwen4_hc_fused`, `conv2d_implicit_nhwc`).
- **ZC + Mirror** — zero-copy MoE из закреплённой RAM (`ZeroCopyMirror` / `ZcPool` + `OffloadPinCacheGuard`) с автоподбором VRAM-слотов.
- **CUDA Graph** — захват и переиспользование графа шага декода (`DecodeGraphSlot` / `GraphedDecode` / `CudaGraph`).
- **KV-Head** — переносимый префиксный кэш (`KvHeadPipeline`).
- **—** — механизм архитектурно не применим (например, плотная не-MoE модель или non-autoregressive энкодер).

---

## LLM (`crates/synaptix-models/llm/`)

| Модель | Движок | Fused | ZC + Mirror | CUDA Graph | KV-Head | Примечания |
|---|---|:---:|:---:|:---:|:---:|---|
| `gemma3` | `DecoderModel` | ✅ | ✅ | ✅ | ⏳ | Общий `DecoderModel` |
| `gemma4` | `DecoderModel` | ✅ | ✅ | ✅ | ⏳ | Общий `DecoderModel`, NVFP4/MXFP8 |
| `gpt_oss` | Custom | ✅ | ✅ (`ZeroCopyMirror`) | ✅ | ✅ | Переведена на `ZeroCopyMirror` + `MoeZeroCopyModel`, свои ядра `fused/gpt_oss/` |
| `hy_v4_flash` | Custom | ✅ | ✅ (`ZeroCopyMirror`) | ⏳ | ⏳ | Переведена на `ZeroCopyMirror` + `MoeZeroCopyModel`, свои ядра `fused/hy4/` |
| `inkling2` | Custom | ✅ | ✅ (`ZeroCopyMirror`) | ✅ | ⏳ | Переведена на `ZeroCopyMirror`, свои ядра `fused/inkling2/` |
| `lfm3` | `DecoderModel` | ✅ | ✅ | ✅ | ⏳ | Общий `DecoderModel` |
| `ling32` | Custom | ✅ | ✅ (`ZeroCopyMirror`) | ✅ | ✅ | Переведена на `ZeroCopyMirror` + `MoeZeroCopyModel`, свои ядра `fused/ling32/` |
| `llama` | `DecoderModel` | ✅ | ✅ | ✅ | ⏳ | Общий `DecoderModel` |
| `mistral5` | Custom | ✅ | ✅ (`ZeroCopyMirror`) | ✅ | ⏳ | Mistral 5 Nano: слитые ядра `models/mistral5/` (`wide_write_read{,2}`, `gdp_scan_gate_norm`, `moe_reduce_norm`, `mqa_decode`, `cache_put_kv`), `dot32_mxfp4` + `relu2c`, LFU-CLOCK + перекрытие `zc_copy` (76 % скрыто), полный CUDA-граф шага (включая DSA), MXFP8 W8A16 `lm_head` F32-out по умолчанию, спекуляция MTP (авто при VRAM ≥ 72 ГБ), снимок GDP для префикса |
| `muse_glimmer` | `DecoderModel` | ✅ | ✅ | ✅ | ⏳ | Общий `DecoderModel` |
| `qwen3` | `DecoderModel` | ✅ | ✅ | ✅ | ⏳ | Общий `DecoderModel` |
| `qwen3_next_hybrid` | `DecoderModel` | ✅ | ✅ | ✅ | ⏳ | Общий `DecoderModel` (Gated DeltaNet + GQA) |
| `qwen4_exp` | Custom | ✅ | ✅ (`ZeroCopyMirror`) | ✅ | ⏳ | Переведена на `ZeroCopyMirror` + `MoeZeroCopyModel` (исправлен порядок `Drop`), свои ядра `fused/qwen4_decode/` |

---

## Видео, Изображения и VLM

| Модель | Fused | ZC + Mirror | CUDA Graph | Примечания |
|---|:---:|:---:|:---:|---|
| `video/minimax_h3` | ✅ | ✅ | ✅ | MXFP8 + AdaLN rank-8 + Veda-Sparse + `rms_mod_quant` |
| `video/ltx23` | ✅ | ✅ (mirror) | ✅ | `ltx_na_prep` / `ltx_na3d` + Flash + CUDA Graphs |
| `image/flux` | ✅ | — | ⏳ | `flash_attention`, `rms_mod_quant`, NVFP4/MXFP8 |
| `image/flux2` | ✅ | — | ⏳ | `flash_attention`, `rms_mod_quant`, NVFP4/MXFP8 |
| `image/qwen_image` | ✅ | — | ⏳ | `flash_attention`, `rms_mod_quant`, NVFP4/MXFP8 |
| `image/qwen_image21` | ✅ | — | ⏳ | `flash_attention`, `rms_mod_quant`, NVFP4/MXFP8 |
| `image/sdxl` | ❌ | — | ❌ | Классический UNet; кандидат на `conv2d_implicit_nhwc` + `flash_attention` |
| `image/depth_anything` | ❌ | — | — | Лёгкий ViT энкодер |
| `vlm/qwen3_vl` | ✅ | — | — | Vision-башня на `flash_attention` / `linear_quant` |
| `vlm/minicpm_v` | ❌ | — | — | Кандидат на перевод на `flash_attention` |

---

## Аудио, Музыка, ASR, TTS

| Модель | Fused | ZC + Mirror | CUDA Graph | Примечания |
|---|:---:|:---:|:---:|---|
| `music/acestep` | ✅ | ✅ | ✅ | `DecoderModel` |
| `music/minimax3` | ✅ | ✅ | ✅ | `DecoderModel` |
| `music/yue2` | ✅ | ✅ | ✅ | `DecoderModel` |
| `music/sheetsage2` | ✅ | — | — | `flash_attention` / `linear_quant` |
| `tts/drama3` | ✅ | ✅ (ZC) | ✅ | Кандидат на `ZeroCopyMirror` (добавить host mirror) |
| `tts/audio8`, `tts/f5`, `tts/omnivoice`, `tts/vibevoice`, `tts/voxcpm` | ✅ | — | ⏳ | Используют `flash_attention` / `linear_quant` / `conv` |
| `tts/leokani`, `tts/seedvc`, `tts/silero`, `tts/supertonic` | ❌ | — | — | Малые/CPU-ориентированные или стандартные ops |
| `asr/whisper`, `asr/wav2vec2` | ✅ | — | — | `flash_attention` / `linear_quant` |
| `asr/gigaam`, `align/mfa`, `diarization/sortformer`, `embedding/bge_m3` | ❌ | — | — | Компактные энкодеры; при росте нагрузки перевести на `flash_attention` |

---

## Общие интерфейсы оптимизаций (`synaptix-llm-common`)

Чтобы новые и существующие модели не теряли быстрые пути и не дублировали логику:

- `synaptix_llm_common::zc_runtime::{ZeroCopyMirror, MoeZeroCopyModel}` — единый владелец `OffloadPinCacheGuard` (гарантированный порядок `Drop` первым полем!), `ZcPool`, `PlacementProbe`, автоподбора `configure_vram_slots()`, `resume()` и `top_up()`.
- `synaptix_llm_common::graph_decode::GraphedDecode` — единый обёртчик CUDA Graph декода (`tok_buf`, `pos_buf`, `logits_buf`, `warm_steps`, `stamp`-инвалидация, `step_or_capture`).
- **Следующие шаги**:
  1. `hy_v4_flash` → подключить `GraphedDecode` для декода.
  2. `image/sdxl` и `vlm/minicpm_v` → перевести на `flash_attention` и `conv2d_implicit_nhwc`.
