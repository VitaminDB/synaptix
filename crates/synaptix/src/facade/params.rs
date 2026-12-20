use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Task {
    Llm,
    Tts,
    Asr,
    Image,
    Video,
    Music,
    Ctc,
    Mfa,
    Embed,
    /// Кто когда говорит (Sortformer).
    Diarize,
    /// Переранжирование найденного (кросс-энкодер).
    Rerank,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ParamValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    Text(String),
}

#[derive(Debug, Clone, PartialEq)]
pub enum ParamKind {
    Text { multiline: bool },
    Int { min: i64, max: i64, step: i64 },
    Float { min: f64, max: f64, step: f64, decimals: u8 },
    Bool,
    Choice { options: Vec<String> },
    /// Путь к файлу; `patterns` — MIME-типы или маски для диалога выбора.
    File { patterns: Vec<String> },
}

#[derive(Debug, Clone, PartialEq)]
pub struct ParamSpec {
    pub key: &'static str,
    pub label: &'static str,
    pub hint: &'static str,
    pub kind: ParamKind,
    pub default: Option<ParamValue>,
}

fn spec(key: &'static str, label: &'static str, hint: &'static str, kind: ParamKind, default: Option<ParamValue>) -> ParamSpec {
    ParamSpec { key, label, hint, kind, default }
}

fn float(min: f64, max: f64, step: f64, decimals: u8) -> ParamKind {
    ParamKind::Float { min, max, step, decimals }
}

fn int(min: i64, max: i64, step: i64) -> ParamKind {
    ParamKind::Int { min, max, step }
}

fn f(v: f64) -> Option<ParamValue> {
    Some(ParamValue::Float(v))
}

fn i(v: i64) -> Option<ParamValue> {
    Some(ParamValue::Int(v))
}

fn seed() -> ParamSpec {
    spec("seed", "Зерно (seed)", "−1 — случайное; одно зерно даёт повторяемый результат", int(-1, u32::MAX as i64, 1), i(-1))
}

fn steps(default: Option<i64>, hint: &'static str) -> ParamSpec {
    spec("steps", "Шаги", hint, int(1, 200, 1), default.and_then(i))
}

fn guidance(default: f64, label: &'static str) -> ParamSpec {
    spec("guidance", label, "Насколько строго следовать промпту", float(0.0, 30.0, 0.5, 2), f(default))
}

fn negative() -> ParamSpec {
    spec("negative_prompt", "Негативный промпт", "Чего не должно быть в результате", ParamKind::Text { multiline: true }, None)
}

fn size(w: i64, h: i64) -> [ParamSpec; 2] {
    [
        spec("width", "Ширина", "В пикселях", int(64, 4096, 64), i(w)),
        spec("height", "Высота", "В пикселях", int(64, 4096, 64), i(h)),
    ]
}

fn duration(default: f64, max: f64) -> ParamSpec {
    spec("duration", "Длительность, с", "Длина результата в секундах", float(0.5, max, 0.5, 1), f(default))
}

/// Образец голоса для клонирования — у всех движков синтеза речи.
fn ref_audio() -> ParamSpec {
    spec("ref_audio", "Образец голоса", "WAV-запись речи одного человека на 3–10 секунд: голос клонируется с неё", ParamKind::File { patterns: vec!["audio/wav".into(), "audio/x-wav".into(), "*.wav".into()] }, None)
}

fn ref_text() -> ParamSpec {
    spec("ref_text", "Текст образца", "Что именно сказано в записи, слово в слово", ParamKind::Text { multiline: true }, None)
}

fn language(hint: &'static str) -> ParamSpec {
    spec("language", "Язык", hint, ParamKind::Text { multiline: false }, None)
}

/// Голоса Silero из `config.json` бандла.
pub fn silero_speakers(path: &Path) -> Vec<String> {
    let Ok(b) = synaptix_bundle::Bundle::open(path) else { return Vec::new() };
    let Ok(c) = b.read_file("config.json") else { return Vec::new() };
    let v: serde_json::Value = serde_json::from_slice(&c).unwrap_or_default();
    v["packages"][0]["speakers"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default()
}

/// Все родные настройки YuE2 (`YuE2Pipeline`, `yue2 generate`,
/// `yue2_generation_config.json`, навык инструментала) — имена как в оригинале.
fn yue2_params() -> Vec<ParamSpec> {
    let choice = |o: &[&str]| ParamKind::Choice { options: o.iter().map(|s| s.to_string()).collect() };
    let text = |v: &str| Some(ParamValue::Text(v.into()));
    vec![
        spec("lyrics", "Текст песни", "Слова с метками разделов [Verse], [Chorus]… Пусто или только метки — инструментал", ParamKind::Text { multiline: true }, None),
        spec(
            "vocals",
            "Вокал",
            "auto — по тексту (нет слов — без вокала); on — песня; off — инструментал родным путём YuE2: модель пишет партитуру, мелодия голоса переносится на инструмент, стиль с запретом голоса. Отдельной кнопки вокала в оригинале нет — это его официальный процесс",
            choice(&["auto", "on", "off"]),
            text("auto"),
        ),
        spec("cot", "Партитура (CoT)", "full — мелодия и аккорды (умолчание); melody — только мелодия (для каверов); off — без партитуры", choice(&["full", "melody", "off"]), text("full")),
        spec("abc", "Своя партитура (ABC)", "Родная ABC YuE2: голоса Vocal и Ins, аккорды в Vocal (режим full). Вместо сочинённой моделью", ParamKind::Text { multiline: true }, None),
        spec("midi", "Мелодия из MIDI", "Мелодическая дорожка переводится в родную партитуру (сетка 1/32, верхний голос; размер, темп, тональность — из файла). В оригинале MIDI нет — это мост", ParamKind::File { patterns: vec!["audio/midi".into(), "*.mid".into(), "*.midi".into()] }, None),
        spec("midi_track", "Дорожка MIDI", "Номер дорожки с 0; −1 — дорожка с наибольшим числом нот", int(-1, 255, 1), i(-1)),
        spec("cover_audio", "Кавер: запись", "Песня-образец: SheetSage2 снимает с неё партитуру, YuE2 поёт её в новом стиле (нужен и текст)", ParamKind::File { patterns: vec!["audio/*".into()] }, None),
        spec("cover_harmony", "Кавер с аккордами", "Сохранить гармонию оригинала (full); иначе только мелодия (melody, рекомендуется)", ParamKind::Bool, Some(ParamValue::Bool(false))),
        duration(180.0, 360.0),
        spec("min_duration", "Не короче, с", "Нижняя граница длины (min_tokens музыки, 25 токенов = 1 с)", float(0.0, 360.0, 1.0, 0), f(8.0)),
        spec("cfg_scale", "Guidance (CFG)", "Сила следования стилю и тексту; 0 — умолчание режима (1.0, у off — 1.01); попробуйте 1.2", float(0.0, 20.0, 0.05, 2), f(0.0)),
        steps(Some(32), "Шаги ODE (midpoint) акустики"),
        spec("context", "Окно модели", "Токенов на акустический чанк; меньше — меньше памяти, но больше швов", int(4096, 24576, 1024), i(24576)),
        spec("abc_temperature", "Партитура: температура", "Сэмплинг партитуры", float(0.0, 5.0, 0.05, 2), f(0.7)),
        spec("abc_top_p", "Партитура: top-p", "", float(0.01, 1.0, 0.01, 2), f(0.9)),
        spec("abc_top_k", "Партитура: top-k", "", int(1, 1000, 1), i(30)),
        spec("abc_repetition_penalty", "Партитура: штраф повторов", "", float(0.5, 2.0, 0.005, 3), f(1.005)),
        spec("abc_penalty_window", "Партитура: окно штрафа", "Последних токенов", int(1, 100, 1), i(100)),
        spec("abc_min_tokens", "Партитура: не короче", "Токенов", int(0, 4096, 1), i(32)),
        spec("abc_max_tokens", "Партитура: не длиннее", "Токенов", int(1, 12288, 1), i(8192)),
        spec("semantic_temperature", "Музыка: температура", "Сэмплинг семантических токенов", float(0.0, 5.0, 0.05, 2), f(1.0)),
        spec("semantic_top_p", "Музыка: top-p", "", float(0.01, 1.0, 0.01, 2), f(0.95)),
        spec("semantic_top_k", "Музыка: top-k", "", int(1, 1000, 1), i(100)),
        spec("semantic_repetition_penalty", "Музыка: штраф повторов", "", float(0.5, 3.0, 0.05, 2), f(1.2)),
        spec("semantic_penalty_window", "Музыка: окно штрафа", "Последних токенов", int(1, 100, 1), i(50)),
        spec("plan_only", "Только партитура", "Вернуть партитуру без звука — для правки и повторного рендера с abc", ParamKind::Bool, Some(ParamValue::Bool(false))),
        seed(),
    ]
}

pub fn param_schema(task: Task, arch: &str, id: &str, path: Option<&Path>) -> Vec<ParamSpec> {
    let arch = arch.to_ascii_lowercase();
    let id = id.to_ascii_lowercase();
    match task {
        Task::Llm => llm(path),
        Task::Tts => match arch.as_str() {
            "vibevoice" => vec![ref_audio(), steps(Some(10), "Шаги диффузии"), guidance(1.3, "Guidance (CFG)"), seed()],
            "f5" => vec![
                ref_audio(),
                spec("ref_text", "Текст образца", "Что именно сказано в записи, слово в слово. Без своего образца голос — персонаж (опорный клип)", ParamKind::Text { multiline: true }, None),
                spec("speed", "Скорость речи", "1 — обычная (длительность фразы делится на неё)", float(0.3, 2.0, 0.05, 2), f(1.0)),
                steps(Some(32), "Шаги Эйлера (NFE; как в оригинале — 32; 16 — вдвое быстрее)"),
                guidance(2.0, "Guidance (CFG)"),
                seed(),
            ],
            "silero" => {
                let speakers = path.map(silero_speakers).unwrap_or_default();
                // У пакетов СНГ (голоса с префиксом языка) голос по умолчанию не задаётся: его выбирает
                // язык текста; у русских — xenia.
                let def = speakers.iter().find(|s| *s == "xenia").cloned();
                vec![
                    spec("voice", "Голос", "Готовый голос модели (у пакетов СНГ — префикс языка: kaz_, tat_, ukr_ …; ru_ — тот же голос по-русски). Пусто — по языку текста и полу персонажа", ParamKind::Choice { options: speakers }, def.map(ParamValue::Text)),
                    language("Код языка (ru, kk, uk, tt …) — выбирает голоса пакета СНГ и замену алфавита; пусто — по письму текста"),
                    spec("speed", "Скорость речи", "1 — обычная (длительности звуков делятся на неё)", float(0.5, 2.0, 0.05, 2), f(1.0)),
                    spec("pitch", "Высота голоса", "1 — родная; больше — выше, меньше — ниже", float(0.5, 1.5, 0.05, 2), f(1.0)),
                    spec("english", "Латиница по-английски", "Латинские слова и английский текст — английским произношением с акцентом голоса (у aze_/uzb_ по умолчанию латиница — родная письменность)", ParamKind::Bool, None),
                    spec("accents", "Ударения автоматически", "Ударения, «ё» и омографы (русские версии); вручную — «+» перед ударной гласной", ParamKind::Bool, Some(ParamValue::Bool(true))),
                ]
            }
            "leokani" => vec![
                spec(
                    "voice",
                    "Голос",
                    "Dala — женский, Pono — мужской (американский английский)",
                    ParamKind::Choice { options: vec!["dala".into(), "pono".into()] },
                    Some(ParamValue::Text("dala".into())),
                ),
                spec("speed", "Скорость речи", "1 — обычная (длительности фонем делятся на неё)", float(0.5, 2.0, 0.05, 2), f(1.0)),
            ],
            "supertonic" => vec![
                language("Код языка (ru, en, de, …: 31 язык); пусто — по письму текста (ru/en)"),
                spec(
                    "voice",
                    "Голос",
                    "Готовый голос: F1…F5 — женские, M1…M5 — мужские",
                    ParamKind::Choice { options: ["F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3", "M4", "M5"].iter().map(|s| s.to_string()).collect() },
                    Some(ParamValue::Text("M1".into())),
                ),
                spec("speed", "Скорость речи", "1 — обычная (длительность по модели)", float(0.5, 2.0, 0.05, 2), f(1.0)),
                steps(Some(8), "Шаги flow matching (как в оригинале — 8)"),
                seed(),
            ],
            "audio8" => vec![
                ref_audio(),
                spec("ref_text", "Текст образца", "Что именно сказано в записи, слово в слово. Для клона по образцу обязателен: без него Audio8 голос не клонирует", ParamKind::Text { multiline: true }, None),
                spec("speed", "Скорость речи", "1 — обычная (растяжение времени после синтеза)", float(0.25, 4.0, 0.05, 2), f(1.0)),
                spec("temperature", "Температура", "Выше — живее и разнообразнее, ниже — ровнее (как в оригинале — 0.7)", float(0.1, 1.5, 0.05, 2), f(0.7)),
                spec("top_p", "Top-p", "Доля вероятности, из которой выбирается токен (0.9)", float(0.1, 1.0, 0.05, 2), f(0.9)),
                spec("top_k", "Top-k", "Сколько лучших токенов рассматривать (50)", int(1, 4096, 1), i(50)),
                seed(),
            ],
            "seedvc" | "seedvc_v1" => {
                let mut v = vec![
                    spec("source_audio", "Исходная речь", "Запись, которую нужно переозвучить другим голосом (любой длины)", ParamKind::File { patterns: vec!["audio/*".into(), "*.wav".into(), "*.mp3".into(), "*.flac".into()] }, None),
                    spec("ref_audio", "Образец голоса", "Запись целевого голоса на 3–25 секунд (текст образца не нужен)", ParamKind::File { patterns: vec!["audio/*".into(), "*.wav".into(), "*.mp3".into(), "*.flac".into()] }, None),
                    steps(Some(30), "Шаги flow matching (30 — качество, 10 — втрое быстрее)"),
                    spec("speed", "Скорость речи", "1 — как в источнике", float(0.5, 2.0, 0.05, 2), f(1.0)),
                ];
                if arch == "seedvc" {
                    v.push(spec("convert_style", "Переносить манеру", "Кроме тембра — акцент, интонация и эмоция образца (длительность реплики может измениться)", ParamKind::Bool, Some(ParamValue::Bool(false))));
                    v.push(spec("similarity", "Похожесть на образец", "CFG по голосу (0.7)", float(0.0, 1.0, 0.05, 2), f(0.7)));
                    v.push(spec("intelligibility", "Разборчивость", "CFG по содержанию (0.7)", float(0.0, 1.0, 0.05, 2), f(0.7)));
                } else {
                    v.push(spec("guidance", "CFG", "Сила следования образцу (0.7)", float(0.0, 1.0, 0.05, 2), f(0.7)));
                }
                v.push(seed());
                v
            }
            "drama3" => vec![
                ref_audio(),
                spec("ref_text", "Текст образца", "Что сказано в записи, слово в слово (без него клон заметно хуже). Несколько образцов — по строке на образец, в порядке говорящих <|speaker:0|>, <|speaker:1|>, …", ParamKind::Text { multiline: true }, None),
                spec("speed", "Скорость речи", "1 — обычная (растяжение времени после синтеза)", float(0.25, 4.0, 0.05, 2), f(1.0)),
                spec("temperature", "Температура", "Выше — живее и разнообразнее, ниже — ровнее (как в оригинале — 1.0)", float(0.1, 1.5, 0.05, 2), f(1.0)),
                spec("top_p", "Top-p", "Доля вероятности, из которой выбирается токен (0.9)", float(0.1, 1.0, 0.05, 2), f(0.9)),
                seed(),
            ],
            "voxcpm" | "voxcpm2" => vec![
                spec(
                    "voice",
                    "Голос",
                    "Подробное описание по-английски: кто, возраст, высота и тембр, манера — например, A little boy, about 7 years old, high-pitched childish voice, playful. Короткое (small boy) модель почти не слушает. С образцом — манера поверх его тембра (slightly faster, cheerful tone); с текстом образца не действует",
                    ParamKind::Text { multiline: true },
                    None,
                ),
                ref_audio(),
                ref_text(),
                steps(Some(10), "Шаги диффузии"),
                guidance(2.0, "Guidance (CFG)"),
                seed(),
            ],
            _ => vec![
                language("Код языка (ru, en, kk); пусто — определять по тексту"),
                spec("voice", "Голос", "Описание голоса по-английски: пол, возраст, манера (например, calm female voice); цифры и русский текст модель может прочитать вслух. Не нужно, если задан образец", ParamKind::Text { multiline: true }, None),
                ref_audio(),
                ref_text(),
                spec("speed", "Скорость речи", "1 — обычная", float(0.25, 4.0, 0.05, 2), f(1.0)),
                steps(None, "Шаги маскированного декода; авто — 16 на NPU, 32 на остальных"),
                guidance(2.0, "Guidance (CFG)"),
                spec(
                    "position_temperature",
                    "Температура позиций",
                    "Шум в порядке раскрытия токенов (как в оригинале — 5); 0 — без случайности, зерно не действует",
                    float(0.0, 20.0, 0.5, 1),
                    f(5.0),
                ),
                spec("class_temperature", "Температура токенов", "Выбор токена из верхних 10 % вместо самого вероятного; 0 — как в оригинале", float(0.0, 2.0, 0.05, 2), f(0.0)),
                seed(),
            ],
        },
        Task::Asr => vec![language("Код языка (ru, en, kk); пусто — определять самой")],
        Task::Image => {
            let [w, h] = size(1024, 1024);
            match arch.as_str() {
                "sdxl" => vec![negative(), steps(Some(30), "Больше — качественнее и дольше"), guidance(5.0, "CFG"), w, h, seed()],
                "flux" => vec![steps(Some(28), "Больше — качественнее и дольше"), guidance(3.5, "Guidance"), w, h, seed()],
                "flux2" => vec![steps(None, "Авто — по варианту модели (dev 50, klein 4)"), guidance(4.0, "Guidance"), w, h, seed()],
                "qwen_image" => vec![negative(), steps(None, "Авто — по варианту модели"), guidance(4.0, "CFG"), w, h, seed()],
                "qwen_image21" => vec![steps(None, "Авто — 40"), guidance(1.0, "CFG"), w, h, seed()],
                "ideogram" => {
                    // 0 — размер первого референса (у правки выход ложится на исходник), иначе 1024.
                    let auto = "0 — по первому референсу (у картинки по тексту — 1024); кратно 16";
                    vec![
                        steps(None, "Авто — 12 (без CFG)"),
                        spec("width", "Ширина", auto, int(0, 8192, 16), i(0)),
                        spec("height", "Высота", auto, int(0, 8192, 16), i(0)),
                        spec(
                            "magic_prompt",
                            "Улучшатель промпта",
                            "Простой текст переписывается в подробное JSON-описание (Qwen3-VL с LoRA Ideogram; у правки он смотрит на картинки) — как у оригинала по умолчанию; +4–16 с",
                            ParamKind::Bool,
                            Some(ParamValue::Bool(true)),
                        ),
                        spec(
                            "snapback",
                            "Сохранять неизменённое",
                            "У правки пиксели, которые модель не меняла, берутся из исходника бит в бит (мелкие правки вроде отдельных снежинок могут пропасть — тогда выключить)",
                            ParamKind::Bool,
                            Some(ParamValue::Bool(true)),
                        ),
                        seed(),
                    ]
                }
                _ => vec![negative(), steps(None, "Больше — качественнее и дольше"), w, h, seed()],
            }
        }
        Task::Video => match arch.as_str() {
            "minimax_h3" | "h3" => {
                let [w, h] = size(1344, 768);
                vec![negative(), steps(Some(20), "Больше — качественнее и дольше"), guidance(5.0, "CFG"), w, h, duration(5.0, 20.0), seed()]
            }
            _ => {
                let [w, h] = size(1024, 576);
                let dur = if id.contains("2-5") || id.contains("2.5") {
                    spec("duration", "Длительность, с", "Длина результата в секундах (0 — авто по описанию сцены)", float(0.0, 20.0, 0.5, 1), f(0.0))
                } else {
                    duration(10.0, 20.0)
                };
                vec![
                    negative(),
                    w,
                    h,
                    dur,
                    spec("fps", "Кадров в секунду", "Частота кадров видео", ParamKind::Choice { options: vec!["24".into(), "25".into(), "48".into(), "50".into()] }, Some(ParamValue::Text("24".into()))),
                    seed(),
                ]
            }
        },
        Task::Music => match arch.as_str() {
            "yue2" => yue2_params(),
            "ace_music_flash" => vec![
                spec("lyrics", "Текст песни", "Пусто — инструментал", ParamKind::Text { multiline: true }, None),
                spec("duration", "Длительность, с", "Длина результата в секундах (0 — авто по тексту и стилю)", float(0.0, 600.0, 1.0, 0), f(0.0)),
                steps(Some(15), "Шаги AB3 DiT (15 = 16 проходов)"),
                seed(),
            ],
            _ => {
                let (st, cfg) = if id.contains("turbo") {
                    (8, 1.0)
                } else if id.contains("sft") {
                    (50, 7.0)
                } else {
                    (32, 7.0)
                };
                vec![
                    spec("lyrics", "Текст песни", "Пусто — инструментал", ParamKind::Text { multiline: true }, None),
                    spec("duration", "Длительность, с", "Длина результата в секундах (0 — авто по тексту и стилю)", float(0.0, 240.0, 1.0, 0), f(0.0)),
                    steps(Some(st), "Больше — качественнее и дольше"),
                    guidance(cfg, "CFG"),
                    seed(),
                ]
            }
        },
        Task::Ctc | Task::Mfa | Task::Embed | Task::Diarize | Task::Rerank => Vec::new(),
    }
}

/// Сэмплинг хода с размышлениями: значения пресета размышлений, где они
/// отличаются от умолчаний схемы (те взяты из пресета без размышлений).
/// Служба подставляет их под запрос с `thinking`, если пользователь их не
/// задал сам: у Qwen3.5+ без размышлений `presence_penalty` 1.5 — с ним
/// штрафуются токены самого рассуждения. Пусто — модель без такого пресета.
pub fn llm_thinking_sampling(path: &Path) -> Vec<(&'static str, ParamValue)> {
    let profile = super::sampling::sampling_profile(path);
    let (Some(think), Some(plain)) = (profile.pick("", true), profile.pick("", false)) else { return Vec::new() };
    if think.thinking != Some(true) || think.id == plain.id {
        return Vec::new();
    }
    let pairs: [(&'static str, f64, f64); 6] = [
        ("temperature", think.temperature as f64, plain.temperature as f64),
        ("top_p", think.top_p as f64, plain.top_p as f64),
        ("top_k", think.top_k as f64, plain.top_k as f64),
        ("min_p", think.min_p as f64, plain.min_p as f64),
        ("repeat_penalty", think.repetition_penalty as f64, plain.repetition_penalty as f64),
        ("presence_penalty", think.presence_penalty as f64, plain.presence_penalty as f64),
    ];
    pairs
        .into_iter()
        .filter(|(_, t, p)| t != p)
        .map(|(k, t, _)| (k, if k == "top_k" { ParamValue::Int(t as i64) } else { ParamValue::Float(t) }))
        .collect()
}

fn llm(path: Option<&Path>) -> Vec<ParamSpec> {
    let profile = path.map(super::sampling::sampling_profile).unwrap_or_default();
    let template = path.and_then(super::llm::load_template_source).unwrap_or_default();
    let preset = profile.pick("", false).or_else(|| profile.presets.first());
    let p = |get: fn(&super::sampling::SamplingPreset) -> f64, fallback: f64| f(preset.map(get).unwrap_or(fallback));
    let window = path.and_then(super::arch::config_max_seq).unwrap_or(131072).max(2048);
    // Модели, обученные с фиксированной системной репликой (WeMM-Video —
    // «You are a helpful assistant.» из processor_config.json): она и есть
    // стартовый промпт по умолчанию, иначе служба подставит свой.
    let is_wemm = path.and_then(super::arch::model_type).is_some_and(|t| t == "wemm_qwen3_5_moe");
    let is_moss = path.and_then(super::arch::model_type).is_some_and(|t| t == "moss_audio");
    let is_af = path.and_then(super::arch::model_type).is_some_and(|t| t == "musicflamingo");
    // Qwen3-Omni: шаблон без системной реплики, Captioner её не ждёт —
    // пустой стартовый промпт (клиенты пустой не ставят), а не общий службы.
    let is_omni = path.and_then(super::arch::model_type).is_some_and(|t| t == "qwen3_omni_moe");
    let system_default = if is_omni {
        Some(ParamValue::Text(String::new()))
    } else if is_af {
        af_next_system().map(|s| ParamValue::Text(s.into()))
    } else {
        (is_wemm || is_moss).then(|| ParamValue::Text("You are a helpful assistant.".into()))
    };
    let mut out = vec![
        spec("system_prompt", "Стартовый промпт", "Системное сообщение в начале диалога; у программ со своим (ассистент) добавляется к нему", ParamKind::Text { multiline: true }, system_default),
        spec("context", "Размер контекста, токенов", "Сколько токенов модель держит в памяти: промпт, история и ответ. Кэш растёт по мере разговора до этого предела", int(2048, window as i64, 1024), i(window as i64)),
        spec("max_tokens", "Максимум генерируемых токенов", "Предел длины одного ответа вместе с размышлениями", int(16, window as i64, 64), i(16384.min(window as i64))),
        spec("temperature", "Температура", "Выше — разнообразнее, ниже — точнее", float(0.0, 2.0, 0.05, 2), p(|s| s.temperature as f64, 0.7)),
        spec("top_p", "Top-p", "Доля вероятности, из которой выбирается слово", float(0.0, 1.0, 0.05, 2), p(|s| s.top_p as f64, 0.95)),
        spec("top_k", "Top-k", "Из скольких самых вероятных слов выбирать; 0 — без ограничения", int(0, 1000, 1), i(preset.map(|s| s.top_k as i64).unwrap_or(20))),
        spec("min_p", "Min-p", "Отсекать слова вероятностью ниже этой доли от лучшего", float(0.0, 1.0, 0.01, 2), p(|s| s.min_p as f64, 0.0)),
        spec("repeat_penalty", "Штраф за повторы", "1 — без штрафа", float(0.5, 2.0, 0.05, 2), p(|s| s.repetition_penalty as f64, 1.0)),
        spec("presence_penalty", "Штраф за присутствие", "Против повторов уже сказанного; 0 — без штрафа", float(-2.0, 2.0, 0.1, 2), p(|s| s.presence_penalty as f64, 0.0)),
        spec("frequency_penalty", "Штраф за частоту", "Сильнее против слов, повторённых много раз; 0 — без штрафа", float(-2.0, 2.0, 0.1, 2), f(0.0)),
        spec("repeat_last_n", "Окно штрафа за повторы, токенов", "Сколько последних токенов учитывают штрафы за повторы", int(0, 4096, 16), i(64)),
        spec("uncensored", "Без цензуры", "Подавлять отказы на лету без изменения весов (при первом включении создаёт .ablit рядом с моделью)", ParamKind::Bool, Some(ParamValue::Bool(false))),
    ];
    // Переключатель размышлений: шаблон знает `enable_thinking` или уровень
    // «без размышлений» `no_think` (Hy4-flash).
    let thinking_switch = template.contains("enable_thinking") || profile.reasoning.as_ref().is_some_and(|r| r.levels.iter().any(|l| l == "no_think"));
    if thinking_switch {
        out.push(spec("thinking", "Размышления", "Модель сначала рассуждает, потом отвечает — точнее и дольше", ParamKind::Bool, Some(ParamValue::Bool(false))));
    }
    if thinking_switch {
        out.push(spec(
            "thinking_budget",
            "Бюджет размышлений, токенов",
            "Предел длины размышлений: по его исчерпании они закрываются, и модель переходит к ответу. 0 — авто (по глубине размышлений, не больше трёх четвертей длины ответа)",
            int(0, window as i64, 256),
            // WeMM-Video обучен отвечать без размышлений (у процессора
            // enable_thinking=False): в размышлениях он не останавливается сам.
            i(if is_wemm { 2048 } else { 0 }),
        ));
    }
    if let Some(r) = &profile.reasoning {
        out.push(spec(
            "reasoning",
            "Глубина размышлений",
            if r.instruct_default.is_some() {
                "Режим модели: сколько думать перед ответом; действует и без размышлений (режимы инструкта)"
            } else {
                "Сколько модель думает перед ответом"
            },
            ParamKind::Choice { options: r.levels.clone() },
            Some(ParamValue::Text(r.default.clone())),
        ));
    }
    // Модели с MTP-головой (гибрид Qwen3.5+): сколько черновых токенов сверяет
    // один шаг. Больше единицы — быстрее, особенно на длинном контексте, но
    // текст ответа при том же зерне может отличаться в мелочах.
    if path.is_some_and(llm_has_mtp) {
        out.push(spec(
            "mtp_depth",
            "Глубина черновиков",
            "Сколько токенов наперёд угадывается за один шаг: больше — быстрее, особенно на длинном контексте; ответ при том же зерне может отличаться в мелочах",
            int(1, 3, 1),
            i(1),
        ));
    }
    if path.is_some_and(llm_has_vision) {
        out.push(spec(
            "max_image_tokens",
            "Зрение: токены на картинку",
            "Потолок vision-токенов на одно изображение; 0 — без предела",
            int(0, 16384, 128),
            i(1024),
        ));
        out.push(spec(
            "video_fps",
            "Видео: кадров/с (FPS)",
            "Целевая частота выборки кадров: для часового видео 0.2–0.5, для роликов и анимации 2–8",
            float(0.1, 16.0, 0.1, 1),
            f(2.0),
        ));
        out.push(spec(
            "video_max_frames",
            "Видео: макс. кадров",
            "Потолок кадров на видео; длинное видео равномерно режется по всей длительности (до 1024)",
            int(4, 1024, 8),
            i(128),
        ));
        out.push(spec(
            "video_max_tokens",
            "Видео: бюджет токенов",
            "Общий потолок vision-токенов на видео (определяет разрешение кадров); при нехватке VRAM ужимается автоматически",
            int(512, 131072, 512),
            i(16384),
        ));
    }
    out.push(seed());
    out
}

/// Бюджет размышлений хода в токенах: явный (`explicit` > 0) либо авто — по
/// глубине размышлений; в любом случае не больше трёх четвертей `max_tokens`,
/// чтобы ответу и вызову инструмента осталось место.
pub fn thinking_budget(explicit: i64, reasoning: Option<&str>, max_tokens: usize) -> usize {
    let cap = (max_tokens * 3 / 4).max(1);
    if explicit > 0 {
        return (explicit as usize).min(cap);
    }
    let by_level = match reasoning.map(|r| r.trim().to_ascii_lowercase()).as_deref() {
        Some("minimal" | "none") => 1024,
        Some("low") => 2048,
        Some("medium") => 6144,
        Some("high") => 12288,
        _ => cap,
    };
    by_level.min(cap)
}

pub fn llm_has_mtp(path: &Path) -> bool {
    let Some(bytes) = super::arch::read_model_file(path, "config.json") else { return false };
    let Ok(v) = serde_json::from_slice::<serde_json::Value>(&bytes) else { return false };
    let n = |v: &serde_json::Value| v.get("mtp_num_hidden_layers").and_then(|x| x.as_u64()).unwrap_or(0);
    n(&v) > 0 || v.get("text_config").is_some_and(|t| n(t) > 0)
}

pub fn llm_has_vision(path: &Path) -> bool {
    if let Some(bytes) = super::arch::read_model_file(path, "config.json") {
        if let Ok(v) = serde_json::from_slice::<serde_json::Value>(&bytes) {
            if v.get("vision_config").is_some()
                || v.get("visual").is_some()
                || v.get("mm_projector_type").is_some()
            {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn families_differ() {
        let flux = param_schema(Task::Image, "flux", "flux-1-dev", None);
        let sdxl = param_schema(Task::Image, "sdxl", "sdxl-base", None);
        assert!(!flux.iter().any(|p| p.key == "negative_prompt"));
        assert!(sdxl.iter().any(|p| p.key == "negative_prompt"));
        let ltx = param_schema(Task::Video, "ltx23", "ltx-2.3", None);
        assert!(!ltx.iter().any(|p| p.key == "steps"));
        let turbo = param_schema(Task::Music, "acestep", "acestep-v15-turbo", None);
        assert_eq!(turbo.iter().find(|p| p.key == "steps").unwrap().default, Some(ParamValue::Int(8)));
        assert!(param_schema(Task::Ctc, "wav2vec2", "w2v2", None).is_empty());
    }

    /// `SYNAPTIX_TEST_QWEN4EXP=<бандл Qwen3.8-Flash-Next>`: под размышления —
    /// температура 1.0, top_p 0.95 и без presence_penalty (у пресета без
    /// размышлений 0.7 / 0.8 / 1.5).
    #[test]
    fn thinking_sampling_of_qwen4exp() {
        let Some(path) = std::env::var_os("SYNAPTIX_TEST_QWEN4EXP") else { return };
        let path = std::path::PathBuf::from(path);
        let schema = param_schema(Task::Llm, "qwen4_exp", "q", Some(&path));
        let def = |k: &str| schema.iter().find(|s| s.key == k).and_then(|s| s.default.clone());
        assert_eq!(def("presence_penalty"), Some(ParamValue::Float(1.5)));
        let t = llm_thinking_sampling(&path);
        let get = |k: &str| t.iter().find(|(key, _)| *key == k).map(|(_, v)| v.clone());
        assert_eq!(get("presence_penalty"), Some(ParamValue::Float(0.0)));
        assert_eq!(get("temperature"), Some(ParamValue::Float(1.0)));
        assert_eq!(get("top_p"), Some(ParamValue::Float(0.95f32 as f64)));
        assert_eq!(get("top_k"), None);
    }

    #[test]
    fn llm_without_files() {
        let s = param_schema(Task::Llm, "gemma4", "g", None);
        assert!(s.iter().any(|p| p.key == "temperature"));
        assert!(!s.iter().any(|p| p.key == "reasoning"));
    }
}

/// Стартовый промпт Audio Flamingo-Next — из крейта модели; без движка
/// (клиенты службы: Synthos, «Модели») крейт не линкуется, умолчание даёт служба.
#[cfg(feature = "engine")]
fn af_next_system() -> Option<&'static str> {
    Some(synaptix_llm_qwen3_next_hybrid::pipeline::AF_NEXT_SYSTEM)
}

#[cfg(not(feature = "engine"))]
fn af_next_system() -> Option<&'static str> {
    None
}
