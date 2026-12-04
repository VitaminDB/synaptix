//! Длинные тесты качества квантования: генерация эталона и teacher forcing.
//!
//!   long_eval gen   <модель> <каталог теста> <выход> [макс. новых, 16384]
//!   long_eval score <модель> <выход эталона> [отчёт.json]
//!
//! Каталог теста: `messages.json` (сообщения без ассистента), необязательные
//! `tools.json` (функции) и `mock.json` (ответы инструментов для цикла
//! агента: `{"<tool>": {"key", "cases", "default", "first_error"}}`).
//!
//! `gen` рендерит шаблон модели, генерирует жадно; на вызовы инструментов
//! отвечает из `mock.json` и продолжает. В `<выход>/` пишутся `ids.bin`
//! (все токены), `mask.bin` (1 — токен сгенерирован моделью), `topk.bin`
//! (top-K log-вероятностей на каждый сгенерированный токен), `answer.txt`
//! (последняя реплика после размышлений), `transcript.txt`,
//! `trajectory.json` (вызовы инструментов), `stats.json`.
//!
//! `score` прогоняет вариант по токенам эталона (teacher forcing) и
//! сравнивает на сгенерированных позициях: KL к эталону (по top-K и
//! хвосту), совпадение top-1, NLL токенов эталона — по всему ответу и по
//! последней четверти.
//!
//! Флаги: `--precision f16|bf16|mxfp8|nvfp4` (каталог HF), `--effort` —
//! reasoning_effort шаблона (high); у `score`: `--save-tf` — записать свои
//! top-K в `topk_tf.bin`, `--against topk_tf.bin` — сравнивать с ним, а не с
//! `topk.bin`.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::{json, Value};
use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::precision::PrecisionConfig;
use synaptix_core::tensor::Tensor;
use synaptix_llm_qwen4_exp::Qwen4ExpPipeline;
use synaptix_tokenizer::templates::chat_template::RenderOptions;
use synaptix_tokenizer::{ChatTemplate, Message, SpecialTokens};

type Res<T> = Result<T, Box<dyn std::error::Error>>;

const TOPK: usize = 64;
const CHUNK: usize = 1024;
const MAX_TURNS: usize = 40;

fn precision_named(name: Option<&str>) -> PrecisionConfig {
    match name {
        Some("bf16") => PrecisionConfig::dense(DType::BF16),
        Some("f16") => PrecisionConfig::dense(DType::F16),
        Some("mxfp8") => PrecisionConfig::mxfp8(),
        _ => PrecisionConfig::nvfp4(),
    }
}

/// Забрать из аргументов `--имя значение` (переменные окружения не используем).
fn take_flag(args: &mut Vec<String>, name: &str) -> Option<String> {
    let i = args.iter().position(|a| a == name)?;
    if i + 1 >= args.len() {
        return None;
    }
    let v = args.remove(i + 1);
    args.remove(i);
    Some(v)
}

fn rows(t: &Tensor) -> Res<Vec<f32>> {
    Ok(t.to_device(Device::Cpu)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?)
}

fn log_softmax(r: &[f32]) -> Vec<f32> {
    let m = r.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let s: f64 = r.iter().map(|x| ((x - m) as f64).exp()).sum();
    let l = m + s.ln() as f32;
    r.iter().map(|x| x - l).collect()
}

fn topk(lp: &[f32]) -> Vec<(u32, f32)> {
    let mut idx: Vec<u32> = (0..lp.len() as u32).collect();
    idx.select_nth_unstable_by(TOPK, |a, b| lp[*b as usize].total_cmp(&lp[*a as usize]));
    let mut v: Vec<(u32, f32)> = idx[..TOPK].iter().map(|i| (*i, lp[*i as usize])).collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1));
    v
}

fn write_u32(path: &Path, v: &[u32]) -> Res<()> {
    std::fs::write(path, bytemuck::cast_slice(v))?;
    Ok(())
}

fn read_u32(path: &Path) -> Res<Vec<u32>> {
    let b = std::fs::read(path)?;
    Ok(bytemuck::cast_slice::<u8, u32>(&b).to_vec())
}

fn render(p: &Qwen4ExpPipeline, dir: &Path, effort: &str) -> Res<String> {
    let src = p.chat_template.clone().ok_or("у модели нет шаблона чата")?;
    let tmpl = ChatTemplate::from_source_with_specials(src, SpecialTokens::default());
    let msgs: Vec<Message> = serde_json::from_slice(&std::fs::read(dir.join("messages.json"))?)?;
    let mut opts = RenderOptions::new().with_generation_prompt(true).with_var("reasoning_effort", json!(effort));
    if let Ok(t) = std::fs::read(dir.join("tools.json")) {
        opts = opts.with_var("tools", serde_json::from_slice(&t)?);
    }
    Ok(tmpl.render(&msgs, &opts)?)
}

/// Вызовы `<tool_call><function=N><parameter=P>\nV\n</parameter>…</function></tool_call>`.
fn parse_calls(text: &str) -> Vec<(String, serde_json::Map<String, Value>)> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(i) = rest.find("<tool_call>") {
        let after = &rest[i + "<tool_call>".len()..];
        let end = after.find("</tool_call>").unwrap_or(after.len());
        let body = &after[..end];
        rest = &after[end.min(after.len())..];
        let Some(f) = body.find("<function=") else { continue };
        let fb = &body[f + "<function=".len()..];
        let Some(gt) = fb.find('>') else { continue };
        let name = fb[..gt].trim().to_string();
        let mut args = serde_json::Map::new();
        let mut pr = &fb[gt + 1..];
        while let Some(pi) = pr.find("<parameter=") {
            let pb = &pr[pi + "<parameter=".len()..];
            let Some(pg) = pb.find('>') else { break };
            let key = pb[..pg].trim().to_string();
            let vb = &pb[pg + 1..];
            let ve = vb.find("</parameter>").unwrap_or(vb.len());
            let raw = vb[..ve].trim_matches('\n');
            let val = serde_json::from_str::<Value>(raw).unwrap_or_else(|_| Value::String(raw.to_string()));
            args.insert(key, val);
            pr = &vb[ve.min(vb.len())..];
        }
        out.push((name, args));
    }
    out
}

struct Mock {
    spec: Value,
    used: std::collections::HashSet<String>,
}

impl Mock {
    fn answer(&mut self, name: &str, args: &serde_json::Map<String, Value>) -> String {
        let Some(t) = self.spec.get(name) else {
            return json!({"error": format!("unknown tool `{name}`")}).to_string();
        };
        if !self.used.contains(name) {
            self.used.insert(name.to_string());
            if let Some(e) = t.get("first_error").filter(|e| !e.is_null()) {
                return as_text(e);
            }
        }
        let key = t.get("key").and_then(|k| k.as_str());
        let val = key.and_then(|k| args.get(k)).map(|v| v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string()));
        if let (Some(v), Some(cases)) = (val, t.get("cases").and_then(|c| c.as_object())) {
            if let Some(r) = cases.get(&v) {
                return as_text(r);
            }
        }
        t.get("default").map(as_text).unwrap_or_else(|| json!({"ok": true}).to_string())
    }
}

fn as_text(v: &Value) -> String {
    v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string())
}

fn gen(model: &str, dir: &Path, out: &Path, max_new: usize, prec: PrecisionConfig, effort: &str) -> Res<()> {
    std::fs::create_dir_all(out)?;
    let p = Qwen4ExpPipeline::load_with_precision(&PathBuf::from(model), Device::Cuda(0), prec, Some(160_000))?;
    let prompt = render(&p, dir, effort)?;
    let mut ids = p.encode(&prompt)?;
    let mut mask = vec![0u32; ids.len()];
    let im_end = p.encode("<|im_end|>")?[0];
    let eot = p.encode("<|endoftext|>")?[0];
    let mut mock = std::fs::read(dir.join("mock.json"))
        .ok()
        .map(|b| serde_json::from_slice::<Value>(&b))
        .transpose()?
        .map(|spec| Mock { spec, used: Default::default() });
    let mut cache = p.make_cache(ids.len() + max_new + 32_768)?;
    let mut top = std::io::BufWriter::new(std::fs::File::create(out.join("topk.bin"))?);
    let mut traj = Vec::new();
    let t0 = Instant::now();
    let mut done = 0usize;
    let mut generated = 0usize;
    let mut turns = 0usize;
    let mut last_turn: Vec<u32>;
    let mut prefill_s = 0f64;
    'outer: loop {
        let tp = Instant::now();
        let mut pos = done;
        let mut last = None;
        while pos < ids.len() {
            let end = (pos + CHUNK).min(ids.len());
            last = Some(p.model.forward_last(&ids[pos..end], &mut cache)?);
            pos = end;
        }
        prefill_s += tp.elapsed().as_secs_f64();
        done = ids.len();
        let mut logits = last.ok_or("пустой промпт")?;
        let start = ids.len();
        loop {
            let lp = log_softmax(&rows(&logits)?);
            let k = topk(&lp);
            for (id, l) in &k {
                top.write_all(&id.to_le_bytes())?;
                top.write_all(&l.to_le_bytes())?;
            }
            let tok = k[0].0;
            ids.push(tok);
            mask.push(1);
            generated += 1;
            if tok == im_end || tok == eot || generated >= max_new {
                break;
            }
            logits = p.model.forward_last(&[tok], &mut cache)?;
        }
        done = ids.len() - 1;
        turns += 1;
        last_turn = ids[start..].to_vec();
        let text = p.decode(&last_turn)?;
        let calls = parse_calls(&text);
        let Some(m) = mock.as_mut().filter(|_| !calls.is_empty()) else { break };
        if generated >= max_new || turns >= MAX_TURNS {
            break;
        }
        let mut tail = String::new();
        if *ids.last().unwrap() != im_end {
            tail.push_str("<|im_end|>");
        }
        tail.push('\n');
        for (name, args) in &calls {
            let r = m.answer(name, args);
            traj.push(json!({"name": name, "arguments": args, "result": r}));
            tail.push_str(&format!("<|im_start|>tool\n{r}\n<|im_end|>\n"));
        }
        tail.push_str("<|im_start|>assistant\n<think>");
        let add = p.encode(&tail)?;
        mask.extend(std::iter::repeat(0).take(add.len()));
        ids.extend(add);
        eprintln!("[long_eval] ход {turns}: вызовов {}, сгенерировано {generated}, контекст {}", calls.len(), ids.len());
        if ids.len() + 1024 > cache_cap(&p) {
            break 'outer;
        }
    }
    top.flush()?;
    let secs = t0.elapsed().as_secs_f64();
    let full = p.decode(&ids)?;
    let last_text = p.decode(&last_turn)?;
    let answer = last_text.rsplit("</think>").next().unwrap_or(&last_text).replace("<|im_end|>", "");
    write_u32(&out.join("ids.bin"), &ids)?;
    write_u32(&out.join("mask.bin"), &mask)?;
    std::fs::write(out.join("answer.txt"), answer.trim())?;
    std::fs::write(out.join("transcript.txt"), full)?;
    std::fs::write(out.join("trajectory.json"), serde_json::to_string_pretty(&traj)?)?;
    let prompt_len = mask.iter().position(|m| *m == 1).unwrap_or(ids.len());
    let stats = json!({
        "model": model, "prompt_tokens": prompt_len, "total_tokens": ids.len(), "generated": generated,
        "turns": turns, "tool_calls": traj.len(), "seconds": secs, "prefill_seconds": prefill_s,
        "decode_tok_s": generated as f64 / (secs - prefill_s).max(1e-9),
    });
    std::fs::write(out.join("stats.json"), serde_json::to_string_pretty(&stats)?)?;
    println!("{stats}");
    Ok(())
}

fn cache_cap(_p: &Qwen4ExpPipeline) -> usize {
    190_000
}

fn score(model: &str, refdir: &Path, report: Option<&Path>, prec: PrecisionConfig, against: &str, save_tf: bool) -> Res<()> {
    let ids = read_u32(&refdir.join("ids.bin"))?;
    let mask = read_u32(&refdir.join("mask.bin"))?;
    let mut tb = Vec::new();
    // Эталон для сравнения: `topk.bin` (декод при генерации) или
    // `topk_tf.bin` — тот же эталон через teacher forcing (путь префилла, как
    // у сравниваемого варианта: шум путей не смешивается).
    std::fs::File::open(refdir.join(against))?.read_to_end(&mut tb)?;
    let mut save = match save_tf {
        true => Some(std::io::BufWriter::new(std::fs::File::create(refdir.join("topk_tf.bin"))?)),
        false => None,
    };
    let rec = TOPK * 8;
    let n_gen = mask.iter().filter(|m| **m == 1).count();
    if tb.len() != n_gen * rec {
        return Err(format!("topk.bin: {} байт, ожидалось {}", tb.len(), n_gen * rec).into());
    }
    let p = Qwen4ExpPipeline::load_with_precision(&PathBuf::from(model), Device::Cuda(0), prec, Some(ids.len() + 64))?;
    let mut cache = p.make_cache(ids.len() + 64)?;
    let t0 = Instant::now();
    let mut stats: Vec<(f64, bool, f64)> = Vec::with_capacity(n_gen);
    let mut g = 0usize;
    let mut pos = 0usize;
    while pos < ids.len() {
        let end = (pos + CHUNK).min(ids.len());
        // Строка i логитов предсказывает токен i+1: нужна, если i+1 — сгенерированный.
        let need = (pos..end).any(|i| i + 1 < ids.len() && mask[i + 1] == 1);
        if !need {
            p.model.forward_last(&ids[pos..end], &mut cache)?;
            pos = end;
            continue;
        }
        let lg = rows(&p.model.forward(&ids[pos..end], &mut cache)?)?;
        let v = lg.len() / (end - pos);
        for i in pos..end {
            if i + 1 >= ids.len() || mask[i + 1] != 1 {
                continue;
            }
            let lq = log_softmax(&lg[(i - pos) * v..(i - pos + 1) * v]);
            if let Some(w) = save.as_mut() {
                for (id, l) in topk(&lq) {
                    w.write_all(&id.to_le_bytes())?;
                    w.write_all(&l.to_le_bytes())?;
                }
            }
            let r = &tb[g * rec..(g + 1) * rec];
            let mut kl = 0f64;
            let (mut pm, mut qm) = (0f64, 0f64);
            let mut ref_top = 0u32;
            for k in 0..TOPK {
                let id = u32::from_le_bytes(r[k * 8..k * 8 + 4].try_into()?);
                let lp = f32::from_le_bytes(r[k * 8 + 4..k * 8 + 8].try_into()?) as f64;
                if k == 0 {
                    ref_top = id;
                }
                let pp = lp.exp();
                let q = lq[id as usize] as f64;
                kl += pp * (lp - q);
                pm += pp;
                qm += q.exp();
            }
            let (pt, qt) = ((1.0 - pm).max(1e-12), (1.0 - qm).max(1e-12));
            kl += pt * (pt.ln() - qt.ln());
            let am = lq.iter().enumerate().fold(0usize, |b, (j, x)| if *x > lq[b] { j } else { b });
            let nll = -(lq[ids[i + 1] as usize] as f64);
            stats.push((kl.max(0.0), am as u32 == ref_top, nll));
            g += 1;
        }
        pos = end;
    }
    let summary = |s: &[(f64, bool, f64)]| -> Value {
        let n = s.len().max(1) as f64;
        let mut kls: Vec<f64> = s.iter().map(|x| x.0).collect();
        kls.sort_by(|a, b| a.total_cmp(b));
        json!({
            "tokens": s.len(),
            "kl_mean": s.iter().map(|x| x.0).sum::<f64>() / n,
            "kl_p99": kls.get((kls.len() * 99 / 100).min(kls.len().saturating_sub(1))).copied().unwrap_or(0.0),
            "kl_max": kls.last().copied().unwrap_or(0.0),
            "top1": s.iter().filter(|x| x.1).count() as f64 / n,
            "nll": s.iter().map(|x| x.2).sum::<f64>() / n,
        })
    };
    if let Some(mut w) = save {
        w.flush()?;
    }
    let q = stats.len() * 3 / 4;
    let out = json!({
        "model": model, "ref": refdir, "against": against, "seconds": t0.elapsed().as_secs_f64(),
        "all": summary(&stats), "last_quarter": summary(&stats[q..]),
    });
    println!("{out}");
    if let Some(r) = report {
        std::fs::write(r, serde_json::to_string_pretty(&out)?)?;
    }
    Ok(())
}

fn main() -> Res<()> {
    let mut a: Vec<String> = std::env::args().collect();
    let prec = precision_named(take_flag(&mut a, "--precision").as_deref());
    let effort = take_flag(&mut a, "--effort").unwrap_or_else(|| "high".into());
    let against = take_flag(&mut a, "--against").unwrap_or_else(|| "topk.bin".into());
    let save_tf = match a.iter().position(|x| x == "--save-tf") {
        Some(i) => {
            a.remove(i);
            true
        }
        None => false,
    };
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    match a.get(1).map(String::as_str) {
        Some("gen") if a.len() >= 5 => gen(&a[2], Path::new(&a[3]), Path::new(&a[4]), a.get(5).and_then(|s| s.parse().ok()).unwrap_or(16_384), prec, &effort),
        Some("score") if a.len() >= 4 => score(&a[2], Path::new(&a[3]), a.get(4).map(Path::new), prec, &against, save_tf),
        _ => Err("usage: long_eval gen <модель> <тест> <выход> [макс.] | score <модель> <эталон> [отчёт]".into()),
    }
}
