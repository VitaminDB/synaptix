# Утилита `synaptix` (CLI)

Бинарник `synaptix` (крейт `synaptix-cli`) объединяет инспекцию, конвертацию, квантизацию, дообучение, упаковку и прямой инференс всех поддерживаемых модальностей без запуска службы.

## 1. Инспекция, устройства и подготовка моделей

| Команда | Назначение |
|---|---|
| `synaptix devices` | Список CUDA-устройств: compute capability, цель NVRTC, поддержка block-scale MMA / TMA |
| `synaptix inspect <file>` | Содержимое `.syn` / `.gguf` / `.safetensors` (`-v` подробно, `-f <filter>` фильтр по имени тензора) |
| `synaptix convert <in> <out>` | Конвертация HF / GGUF в `.syn`-бандл (`--arch`, `--dtype`, `--mmproj`, `--tokenizer`, `--sha256`, `--blake3`). Каталог оригинала Mistral 5 (`params.json` + `consolidated-*` + `tekken.json`) пакуется без переквантования: эксперты MXFP4 → `ggml:mxfp4`, веса с `qscale_weight` → MXFP8 по заводской шкале (как vLLM), `tekken.json` → `tokenizer.json` |
| `synaptix calibrate <model> <data> -o <out>` | Сбор статистики входов слоёв `E[x²]` (WAV-каталог или текст) для квантования / GPTQ |
| `synaptix quantize <in> <out>` | Квантование `.syn` (`--format nvfp4\|mxfp8\|q8row\|…`, `--calib`, `--gptq`, `--include`, `--plan`, `--lora <каталог PEFT>` — вмёрзить адаптер до кванта, и из бандла, и из каталога HF) |
| `synaptix abliterate <model>` | Вычисление направлений отказа (`ablit.bin`) и запись внутрь `.syn`-бандла |
| `synaptix warmup <model>` | Предсборка графов NPU по всем корзинам длины в локальный кэш |
| `synaptix package-model <recipes…>` | Упаковка `.syn` / `.mfa` в пакеты `pacman` (`.pkg.tar.zst`) для `x86_64` / `aarch64` / NPU (см. [backends/model_packaging.md](backends/model_packaging.md)) |
| `synaptix diff <a> <b>` | Сравнение тензоров двух бандлов или дампов |

> **Правило квантования: GPTQ не используем.** Бандлы собираются простым округлением в наш формат (`--policy llm` или `--format …` без `--calib`); `--gptq` и калибровка под GPTQ на проверенных моделях делали результат хуже. При `--calib` ставить `--gptq off`.

## 2. Языковые и мультимодальные модели (LLM / VLM)

| Команда | Назначение |
|---|---|
| `synaptix run <model> [prompt]` | Однократная генерация текста/медиа (`--prompt-file`, `--max-tokens`, `--temperature`, `--max-seq`, `--kv-dtype bf16\|fp8`, `--quant`) |
| `synaptix chat <model>` | Интерактивный терминальный чат с KV-кэшем и поддержкой вложений |
| `synaptix bench <model>` | Бенчмарк префилла и декода (`--n-tokens`, `--prompt-tokens`, `--repeat`, `--no-graph`, `--no-spec`) |
| `synaptix embed <model> <text…>` | Получение векторных эмбеддингов (например, `bge-m3`) |
| `synaptix rerank <model> <query> <docs…>` | Переранжирование кандидатов (например, `bge-reranker-v2-m3`) |

## 3. Дообучение

| Команда | Назначение |
|---|---|
| `synaptix train <model> <dataset>` | LoRA / QLoRA дообучение LLM (подробно: [backends/train.md](backends/train.md)) |
| `synaptix merge-lora <base> <lora> <out>` | Слияние LoRA-адаптера с базовой моделью |
| `synaptix finetune-ctc <model>` | Дообучение CTC-моделей произношения (`wav2vec2` / `wavlm`) |

## 4. Аудио, речь и музыка

| Команда | Назначение |
|---|---|
| `synaptix transcribe <model> <audio>` | Распознавание речи (Whisper, GigaAM) |
| `synaptix diarize <model> <audio>` | Диаризация спикеров (Sortformer) |
| `synaptix speak <model> <text>` | Синтез речи (OmniVoice, Fish Drama 3, VoxCPM, VibeVoice, F5, Silero, Supertonic) |
| `synaptix speak-batch <model> <list>` | Пакетный синтез речи |
| `synaptix podcast <model> <script>` | Многоголосый синтез диалога / подкаста |
| `synaptix music <model> <prompt>` | Генерация музыки (MiniMax Music 3, ACE-Step) |
| `synaptix song <model>` / `song-decode` | Генерация и декодирование песен (YuE2) |
| `synaptix sheet <model>` / `sheet-pack` | Распознавание нот (SheetSage 2) |

## 5. Изображения и видео

| Команда | Назначение |
|---|---|
| `synaptix imagine <model> <prompt>` | Генерация и редактирование изображений (Qwen-Image 2.1, FLUX.1/2, SDXL) |
| `synaptix depth <model> <image>` | Карта глубины (Depth Anything) |
| `synaptix upscale-video <model> <in.mp4> -o out.mp4 -s 2` | Увеличение видео, звук сохраняется. Модель узнаётся по бандлу: Kandinsky 6 Video SR (×2 / ×2,25 / ×4, окнами по 121 кадру) или VOVR (×1…×4, потоком — память не зависит от длины; ×1 — только восстановление) |
| `synaptix upscale <model> <image> -o out.png -f 4 -c 4` | Улучшение (×1) и увеличение ×2/×4 за один шаг (Kandinsky ImageSR 2.0); `-c` — креативность 0..8 |
| `synaptix svg <model> <image> -o out.svg` | Картинка → редактируемый SVG (Unlimited-SVG; `--temperature 0` — схемы и логотипы, 0,5–0,8 — фото) |
| `synaptix video <model> <prompt>` | Генерация видео LTX-2.3 / LTX-2.5 (DFR, диффузионный декодер, ключевые кадры) |
| `synaptix h3 <model> <prompt>` | Генерация аудио+видео MiniMax-H3 (T2VA, FL2VA, Ref2VA, restyle, Veda-Sparse, LoRA) |

## Сборка

```bash
cargo build -p synaptix-cli --bin synaptix --profile fast-release
```

Для системной установки вместе со службой `synaptixd` используется `syngui`:
```bash
cd ~/Storage/Проекты/2027/synshell && syngui package -w -f arch --only synaptix --install
```
