# Документация `synaptix`

Единая точка входа по фреймворку, утилите командной строки, системной службе, аппаратным бэкендам и практическим приёмам оптимизации.

## Основные разделы

| Раздел | Файл | Назначение |
|---|---|---|
| CLI | [cli.md](cli.md) | Справочник по всем подкомандам `synaptix` |
| Служба | [service.md](service.md) | Архитектура `synaptixd`, клиент `synaptixctl`, IPC, KV-кэш, медиа, LoRA |
| Замеры | [performance.md](performance.md) | Живая таблица производительности всех моделей («было → стало») |
| Аудит | [optimization_audit.md](optimization_audit.md) | Статус fused-ядер, zero-copy MoE, CUDA-графов и KV-Head по всем моделям |
| Планы | [todo.md](todo.md) | Актуальные задачи и незавершённые улучшения |

## Бэкенды и инструменты (`backends/`)

| Файл | Тема |
|---|---|
| [backends/cpu.md](backends/cpu.md) | CPU-бэкенд (`synaptix-kernels-cpu`): SIMD, многопоточность, кванты |
| [backends/npu.md](backends/npu.md) | NPU-бэкенд (`synaptix-npu`): Qualcomm QNN Hexagon (aarch64) и Intel AI Boost |
| [backends/train.md](backends/train.md) | Дообучение LLM: LoRA / QLoRA (`synaptix train`, `merge-lora`) |
| [backends/model_packaging.md](backends/model_packaging.md) | Упаковка `.syn` / `.mfa` моделей в `pacman`-пакеты (`synaptix package-model`) |

## Практические заметки (`tips/`)

| Файл | Тема |
|---|---|
| [tips/cuda_optimization.md](tips/cuda_optimization.md) | Быстрые пути на CUDA: NVFP4/MXFP8, zero-copy MoE, CUDA-графы, слитые ядра |
| [tips/kv_cache.md](tips/kv_cache.md) | KV-кэш, префиксное переиспользование, единый `KvHeadBundle` (`SYNKVH2`) и длинный контекст |

## Правила оформления документации

- Имена файлов — только `snake_case.md`.
- Без переменных окружения: все режимы и пути документируются через флаги CLI или поля конфига.
- Новые замеры скорости добавляются в [performance.md](performance.md) с указанием даты, кванта, условий и источника (`CLI` / `служба` / `журнал`).
