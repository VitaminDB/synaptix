# Служба `synaptixd` и клиент `synaptixctl`

`synaptixd` — системный демон (`systemd`-юнит `synaptixd.service`), держащий каталог всех локальных моделей, управляющий видеопамятью (VRAM), парковкой KV-кэшей и очередью задач для приложений (`syn-video-editor`, `synshell`, CLI).

- **Сокет IPC**: `/run/synaptix/synaptixd.sock`
- **Управление службой**: `sudo systemctl status|restart synaptixd`, логи: `journalctl -u synaptixd -f`
- **Сборка и установка**: через `syngui package -w -f arch --only synaptix --install` (репозиторий `synshell`)

## 1. Жизненный цикл моделей и памяти

- **Автообнаружение**: при старте и по команде `synaptixctl rescan` демон сканирует подключённые библиотеки моделей (`.syn`, `.mfa`, LoRA) и определяет возможности по `config.json` без загрузки весов (например, `config_supports_media`).
- **Ленивая загрузка**: модель загружается в VRAM по первому запросу и автоматически выгружается по таймауту простоя (`idle_unload_min`, по умолчанию 10 мин) или при нехватке VRAM для другой модели (вытесняются незакреплённые неактивные модели).
- **Уборка VRAM при выгрузке**: при `unload` сбрасываются устройства-кэши, останавливаются фоновые копировщики pinned-зеркал (`OffloadPinCacheGuard`), вызывается `hard_trim_all_pools_device` — вся видеопамять возвращается ОС.
- **Vision/Audio-башни**: подгружаются лениво на время кодирования вложений (`ensure_media_tower`) и сразу отпускаются (`release_media_tower`), чтобы не занимать VRAM во время генерации.

## 2. KV-кэш и сохранение голов на диск

- Активная сессия чата держит KV-кэш на GPU; остальные сессии автоматически паркуются в RAM.
- Поддерживается префиксное переиспользование (`prefix_messages`, `project_messages`) с контрольной точкой `resume_at` — для гибридных архитектур (KDA+MLA, GDN+QSA) сохраняется снимок рекуррентного состояния на границе префикса.
- При выгрузке модели головы кэша сбрасываются на диск в едином формате **`KvHeadBundle` (`SYNKVH2`)** и восстанавливаются за доли секунды при повторной загрузке (см. [tips/kv_cache.md](tips/kv_cache.md)).

## 3. Клиент `synaptixctl`

Основные команды управления и инференса через `synaptixd`:

### Модели и состояние
| Команда | Назначение |
|---|---|
| `synaptixctl list` | Список всех моделей, типов и статусов (`loaded` / `unloaded`) |
| `synaptixctl status` | Текущее состояние демона, устройств и занятости памяти |
| `synaptixctl info <model>` | Подробная карточка модели (окно контекста, медиа-поддержка, точность) |
| `synaptixctl load <model>` / `unload <model>` | Принудительная загрузка или выгрузка модели |
| `synaptixctl set <model> …` | Настройка устройства, `pinned`, `idle_unload_min`, `kv_keep_min`, `preload`, `quant`, LoRA |
| `synaptixctl defaults` / `default <role> <model>` | Просмотр и назначение моделей по умолчанию для ролей |
| `synaptixctl libraries` / `library-add` / `library-remove` / `rescan` | Управление каталогами моделей |
| `synaptixctl watch` | Живой поток событий службы |

### Инференс
| Команда | Назначение |
|---|---|
| `synaptixctl gen <model> <prompt>` | Генерация текста / изображений / видео (поддерживает вложения, историю чата, `prefix_messages`, JSON-схемы) |
| `synaptixctl image <model> <prompt>` | Генерация изображений |
| `synaptixctl music <model> <prompt>` | Генерация музыки |
| `synaptixctl say <model> <text>` | Синтез речи (TTS) |
| `synaptixctl asr <model> <audio>` | Распознавание речи (ASR) |
| `synaptixctl ctc <model> <audio>` | Фонемный разбор / оценка произношения |

### LoRA и фоновое обучение
| Команда | Назначение |
|---|---|
| `synaptixctl loras` / `lora <name>` / `lora-delete <name>` | Управление каталогом LoRA-адаптеров |
| `synaptixctl datasets` / `dataset-check <path>` | Проверка и список датасетов |
| `synaptixctl train …` / `jobs` / `train-stop <id>` | Запуск, мониторинг и остановка задач дообучения в демоне |
