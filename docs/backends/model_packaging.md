# Упаковка моделей `synaptix` в пакеты `pacman` (`synaptix package-model`)

Подкоманда `synaptix package-model` собирает `.syn` / `.mfa` модели в пакеты `pacman` (`.pkg.tar.zst`) для системной службы `synaptixd` (x86_64, aarch64 и мобильный NPU Hexagon) и формирует локальный репозиторий `synaptix.db.tar.zst`.

## Состав пакетов

| Пакет | Архитектура | Содержимое |
|---|---|---|
| `synaptix-model-<id>` | `x86_64` | `/usr/share/synaptix/models/<id>/` — веса (`f16`/`f32`) и манифест `model.toml` |
| `synaptix-model-<id>` | `aarch64` | веса `q8row` (int8 по каналу) при `npu = true` / `int8 = true` и `model.toml` |
| `synaptix-model-<id>-npu-<arch>` | `aarch64` | предсобранные графы QNN в `/usr/lib/synaptix/npu-cache/<id>/` (по умолчанию Hexagon `v69`, Xiaomi 12T Pro) |
| `synaptix-model-<id>` (`kind = "mfa"`) | `any` | акустический выравниватель MFA (только CPU) |

## Конвейер для моделей с NPU (`npu = true`)

1. **Калибровка** (если задано поле `calib`): `synaptix calibrate <src> <calib> -o model.calib --limit <calib_limit>` — сбор статистики `E[x²]` входов слоёв.
   - Для TTS (`omnivoice`) доступен встроенный 24-фразный корпус `ru/en/kk`: достаточно указать `calib = "builtin:tts"`.
2. **Квантизация**: `synaptix quantize <src> model-npu.syn --format q8row --device cpu [--calib model.calib] [quant_args...]`.
3. **Предсборка графов QNN**: вызов `npu-cache-build.sh <cache_dir> warmup model-npu.syn` (по умолчанию ищется в `../synmobile/hw/npu/npu-cache-build.sh`, либо задаётся флагом `--npu-cache-script`).
4. **Сборка пакетов и репозитория**: генерация `model.toml` + `PKGBUILD` → `makepkg -f -d --nocheck` → `repo-add synaptix.db.tar.zst`.

Промежуточные артефакты кэшируются в `--work` (по умолчанию `target/modelpkg/<id>/`) и пересобираются только если исходный файл модели новее.

## Использование CLI

```bash
synaptix package-model recipes/omnivoice.toml recipes/w2v2-lv60-espeak.toml \
  --out target/modelpkg-out \
  --targets x86_64,aarch64 \
  --npu-arch v69 \
  --npu-device xiaomi-diting
```

Основные флаги:
- `<recipes...>` — один или несколько файлов рецептов (`.toml`, также поддерживается прежний формат `.conf`).
- `--out <DIR>` — каталог готовых `.pkg.tar.zst` и `synaptix.db.tar.zst` (по умолчанию `target/modelpkg-out`).
- `--work <DIR>` — рабочий кэш калибровки, квантизации и NPU-графов (по умолчанию `target/modelpkg`).
- `--targets <LIST>` — список архитектур через запятую (по умолчанию `x86_64,aarch64`).
- `--npu-arch <ARCH>` — архитектура Hexagon NPU (по умолчанию `v69`).
- `--npu-device <DEV>` — целевой профиль устройства для `npu-cache-build.sh` (по умолчанию `xiaomi-diting`).
- `--npu-cache-script <PATH>` — явный путь к `npu-cache-build.sh`.
- `--packager <STR>` — строка `PACKAGER` для `makepkg`.
- `--no-repo-add` — пропустить создание `synaptix.db.tar.zst`.

## Примеры рецептов (`.toml`)

### TTS с NPU (OmniVoice)
```toml
id = "omnivoice"
title = "OmniVoice (синтез речи)"
kind = "tts"
arch = "omnivoice"
languages = ["ru", "en", "kk"]
license = "Apache-2.0"
description = "Многоязычный синтез речи: голос по описанию или по образцу, 24 кГц"
src = "~/Storage/Нейросети/Модели/omnivoice.syn"
calib = "builtin:tts"
calib_limit = 24
quant_args = ["--include", "llm.layers."]
precision = "f32"
ver = "1"
npu = true
```

### CTC-распознаватель фонем с NPU (`wav2vec2` / `wavlm`)
```toml
id = "w2v2-lv60-espeak"
title = "wav2vec2 LV-60 (фонемы IPA)"
kind = "ctc"
arch = "wav2vec2"
languages = ["en"]
license = "Apache-2.0"
description = "Фонемное распознавание английской речи (eSpeak IPA) для оценки произношения"
src = "~/Storage/Нейросети/Модели/pronunciation/w2v2-lv60-espeak/model.syn"
calib = "~/.cache/synaptix/datasets/speechocean762-train-wav"
ver = "1"
npu = true
```

### Акустический выравниватель MFA (`any`, только CPU)
```toml
id = "mfa-english_us_arpa"
title = "MFA English US ARPA"
kind = "mfa"
arch = "mfa"
languages = ["en"]
license = "MIT"
description = "Принудительное выравнивание английской речи (ARPAbet)"
src = "~/Storage/Нейросети/Модели/pronunciation/mfa-english_us_arpa/model.mfa"
ver = "1"
```

## Установка на телефон

```bash
synport scp target/modelpkg-out/aarch64/*.pkg.tar.zst
# на устройстве:
pacman -U synaptix-model-*.pkg.tar.zst
```
Либо подключить локальный репозиторий `[synaptix]` с `Server = file:///…/$arch`.
