//! Упаковка оригинала Mistral 5 (`params.json`, `consolidated-*.safetensors`,
//! `tekken.json`) в `.syn` без переквантования.
//!
//! * Эксперты — заводской MXFP4 (`experts.<e>.w{1,2}.weight` U8 по два
//!   значения в байте, чётное в младшем полубайте, + `weight_scale` E8M0 на
//!   блок 32). Перекладываются без потерь в стопки `ggml:mxfp4`
//!   `[E, N, K]` (`gate_up_proj` — w1, эксперты без гейта; `down_proj` — w2).
//! * Проекции с заводской шкалой `qscale_weight` (F32 степень двойки
//!   `2^⌈log2(amax/448)⌉` на блок 32 вдоль K): веса — BF16, шкала — та, с
//!   которой Mistral/vLLM подают их в MXFP8 (округление к ближайшему чётному
//!   при загрузке; модель обучалась с MXFP8-вычислениями). Пишутся как MXFP8
//!   (`.qpacked` e4m3 `[N, K]`, `.qscales` E8M0 `[N·K/32]`) бит в бит как у
//!   vLLM; сколько значений изменилось при округлении — печатается.
//! * Остальное (GDP, роутер, латентные проекции, нормы, эмбеддинг, голова,
//!   зрение, MTP) — байт в байт BF16/F32.
//!
//! Имена переводятся из подслоёв (`layers.<подслой>.…`) в блоки
//! (`model.layers.<блок>.…`, см. [`crate::config`]).

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use rayon::prelude::*;
use synaptix_bundle::cdir::FileTag;
use synaptix_bundle::quant_layout::{self, QuantEntry, QuantManifest};
use synaptix_bundle::stream::{StDtype, StreamTensor, TensorStream};
use synaptix_bundle::{BundleBuilder, CAP_QUANT_WEIGHTS};
use synaptix_core::dtype::DType;
use synaptix_io::weights::safetensors::{scan_shards, SafetensorsLoader};
use synaptix_io::weights::WeightLoader;

use crate::config::{Ffn, Mistral5Config};

pub const CHAT_TEMPLATE: &str = include_str!("chat_template.jinja");

/// OCP MXFP4 (чётный элемент в младшем полубайте) → блок `ggml:mxfp4`
/// (`[e8m0, 16 байт: элемент j в младшем, j+16 — в старшем]`).
#[inline]
pub fn repack_mxfp4_block(scale: u8, src: &[u8], dst: &mut [u8]) {
    dst[0] = scale;
    for j in 0..16 {
        let lo = (src[j >> 1] >> ((j & 1) << 2)) & 0x0F;
        let h = j + 16;
        let hi = (src[h >> 1] >> ((h & 1) << 2)) & 0x0F;
        dst[1 + j] = lo | (hi << 4);
    }
}

/// F32 → FP8 e4m3fn, округление к ближайшему чётному, насыщение ±448.
#[inline]
pub fn f32_to_e4m3(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7F;
    }
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0 };
    let a = x.abs();
    if a >= 448.0 {
        return sign | 0x7E;
    }
    // Субнормали e4m3: шаг 2^-9, порог нормалей 2^-6.
    if a < 2f32.powi(-6) {
        let q = (a * 512.0).round_ties_even() as u32; // 0..=8
        return sign | q as u8; // q = 8 даёт 0x08 = 2^-6 — первая нормаль, верно
    }
    let bits = a.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127; // -6..=8
    let mant = bits & 0x7F_FFFF;
    // Оставить 3 бита мантиссы с округлением к чётному.
    let shift = 20;
    let mut m = mant >> shift;
    let rem = mant & ((1 << shift) - 1);
    let half = 1 << (shift - 1);
    if rem > half || (rem == half && (m & 1) == 1) {
        m += 1;
    }
    let mut e = exp + 7;
    if m == 8 {
        m = 0;
        e += 1;
    }
    if e > 15 || (e == 15 && m == 7) {
        return sign | 0x7E;
    }
    sign | ((e as u8) << 3) | m as u8
}

#[inline]
pub fn e4m3_to_f32(b: u8) -> f32 {
    let s = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = ((b >> 3) & 0xF) as i32;
    let m = (b & 7) as f32;
    if e == 0 {
        s * m * 2f32.powi(-9)
    } else {
        s * (1.0 + m / 8.0) * 2f32.powi(e - 7)
    }
}

#[inline]
fn bf16(b: &[u8], i: usize) -> f32 {
    f32::from_bits((u16::from_le_bytes([b[2 * i], b[2 * i + 1]]) as u32) << 16)
}

#[inline]
fn f32le(b: &[u8], i: usize) -> f32 {
    f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])
}

#[derive(Default)]
pub struct Stats {
    /// Элементы MXFP8, изменившиеся при округлении в e4m3 по заводской шкале.
    pub off_grid: AtomicU64,
    /// Из них насыщенные (|w/шкала| > 448).
    pub saturated: AtomicU64,
    pub mxfp8_elems: AtomicU64,
    /// Шкалы — не степени двойки.
    pub bad_scales: AtomicU64,
}

enum Item {
    Copy { src: String },
    Mxfp8Packed { w: String, s: String, n: usize, k: usize },
    Mxfp8Scales { s: String, n: usize, k: usize },
    /// Стопка экспертов: `src` — шаблон с `{e}`, `.weight`/`.weight_scale`.
    Experts { src: String, experts: usize, rows: usize, k: usize },
}

struct Stream {
    loader: SafetensorsLoader,
    plan: Vec<StreamTensor>,
    items: Vec<Item>,
    stats: Arc<Stats>,
}

impl TensorStream for Stream {
    fn plan(&self) -> &[StreamTensor] {
        &self.plan
    }

    fn write_tensor(&mut self, index: usize, w: &mut dyn Write) -> synaptix_bundle::Result<()> {
        let io_err = |msg: String| synaptix_bundle::Error::Io(std::io::Error::other(msg));
        let raw = |name: &str| -> synaptix_bundle::Result<&[u8]> { self.loader.raw_bytes(name).map(|(b, _, _)| b).ok_or_else(|| io_err(format!("нет тензора {name}"))) };
        match &self.items[index] {
            Item::Copy { src } => w.write_all(raw(src)?)?,
            Item::Mxfp8Packed { w: wn, s, n, k } => {
                let (wb, sb) = (raw(wn)?, raw(s)?);
                let (n, k, kb) = (*n, *k, *k / 32);
                let st = &self.stats;
                let mut out = vec![0u8; n * k];
                out.par_chunks_mut(k).enumerate().for_each(|(r, row)| {
                    let (mut off, mut sat) = (0u64, 0u64);
                    for b in 0..kb {
                        let sc = f32le(sb, r * kb + b);
                        let inv = 1.0 / sc;
                        for j in 0..32 {
                            let i = r * k + b * 32 + j;
                            let x = bf16(wb, i) * inv;
                            let q = f32_to_e4m3(x);
                            if e4m3_to_f32(q) != x {
                                off += 1;
                                if x.abs() > 448.0 {
                                    sat += 1;
                                }
                            }
                            row[b * 32 + j] = q;
                        }
                    }
                    st.off_grid.fetch_add(off, Ordering::Relaxed);
                    st.saturated.fetch_add(sat, Ordering::Relaxed);
                });
                st.mxfp8_elems.fetch_add((n * k) as u64, Ordering::Relaxed);
                w.write_all(&out)?;
            }
            Item::Mxfp8Scales { s, n, k } => {
                let sb = raw(s)?;
                let cnt = n * k / 32;
                let mut out = vec![0u8; cnt];
                let mut bad = 0u64;
                for (i, o) in out.iter_mut().enumerate() {
                    let bits = f32le(sb, i).to_bits();
                    if bits & 0x807F_FFFF != 0 {
                        bad += 1;
                    }
                    *o = ((bits >> 23) & 0xFF) as u8;
                }
                self.stats.bad_scales.fetch_add(bad, Ordering::Relaxed);
                w.write_all(&out)?;
            }
            Item::Experts { src, experts, rows, k } => {
                let (rows, k) = (*rows, *k);
                let bpr = k / 32;
                let dst_expert = rows * bpr * 17;
                let names: Vec<(String, String)> = (0..*experts).map(|e| {
                    let p = src.replace("{e}", &e.to_string());
                    (format!("{p}.weight"), format!("{p}.weight_scale"))
                }).collect();
                for chunk in names.chunks(32) {
                    let srcs: Vec<(&[u8], &[u8])> = chunk.iter().map(|(wn, sn)| Ok((raw(wn)?, raw(sn)?))).collect::<synaptix_bundle::Result<_>>()?;
                    for (wb, sb) in &srcs {
                        if wb.len() != rows * k / 2 || sb.len() != rows * bpr {
                            return Err(io_err(format!("{src}: эксперт {} Б + шкалы {} Б, ожидалось {} + {}", wb.len(), sb.len(), rows * k / 2, rows * bpr)));
                        }
                    }
                    let mut buf = vec![0u8; chunk.len() * dst_expert];
                    buf.par_chunks_mut(dst_expert).zip(srcs.par_iter()).for_each(|(dst, (wb, sb))| {
                        for r in 0..rows {
                            for b in 0..bpr {
                                let si = r * bpr + b;
                                repack_mxfp4_block(sb[si], &wb[si * 16..si * 16 + 16], &mut dst[si * 17..si * 17 + 17]);
                            }
                        }
                    });
                    w.write_all(&buf)?;
                }
            }
        }
        Ok(())
    }
}

fn st_dtype(dt: DType) -> Result<StDtype, String> {
    Ok(match dt {
        DType::F32 => StDtype::F32,
        DType::F16 => StDtype::F16,
        DType::BF16 => StDtype::BF16,
        DType::U8 => StDtype::U8,
        DType::I32 => StDtype::I32,
        DType::I64 => StDtype::I64,
        o => return Err(format!("тип {o:?} не поддержан")),
    })
}

/// Имя в бандле для веса подслоя (`rest` — хвост после `layers.<подслой>.`).
fn block_name(b: usize, rest: &str) -> String {
    let p = format!("model.layers.{b}");
    let conn = |branch: &str, r: &str| -> Option<String> {
        let tail = r.strip_prefix(&format!("{branch}_connection."))?;
        let kind = tail.strip_prefix("reader.").or_else(|| tail.strip_prefix("writer.discount.")).or_else(|| tail.strip_prefix("writer."))?;
        Some(kind.to_string())
    };
    if let Some(k) = conn("attention", rest) {
        return format!("{p}.attention_wide_residual.{k}");
    }
    if let Some(k) = conn("ffn", rest) {
        return format!("{p}.ffn_wide_residual.{k}");
    }
    if rest == "shortcut_moe_reader.read_logit" {
        return format!("{p}.mlp.shortcut_wide_residual.read_logit");
    }
    let map: &[(&str, &str)] = &[
        ("attention_norm.", "input_layernorm."),
        ("ffn_norm.", "post_attention_layernorm."),
        ("shortcut_moe_pre_norm.", "mlp.shortcut_norm."),
        ("attention.decay.A_log", "self_attn.A_log"),
        ("attention.decay.dt_bias", "self_attn.dt_bias"),
        ("attention.wo.", "self_attn.o_proj."),
        ("attention.", "self_attn."),
        ("ffn.ffn.", "mlp."),
        ("gate.", "mlp.gate."),
        ("router_biases", "mlp.router_biases"),
        ("routed_expert_", "mlp.routed_expert_"),
        ("shared_experts.", "mlp.shared_experts."),
    ];
    for (from, to) in map {
        if let Some(t) = rest.strip_prefix(from) {
            return format!("{p}.{to}{t}");
        }
    }
    format!("{p}.{rest}")
}

/// Имя в бандле для веса оригинала; `None` — вес идёт в стопку экспертов.
fn map_name(name: &str, sub_block: &[usize]) -> Result<Option<String>, String> {
    if name.contains(".experts.") && !name.contains("shared_experts") {
        return Ok(None);
    }
    Ok(Some(match name {
        "tok_embeddings.weight" => "model.embed_tokens.weight".into(),
        "norm.weight" => "model.norm.weight".into(),
        "output.weight" => "lm_head.weight".into(),
        "wide_residual_readout.read_logit" => "model.wide_residual_readout.read_logit".into(),
        _ => {
            if let Some(rest) = name.strip_prefix("layers.") {
                let (idx, tail) = rest.split_once('.').ok_or_else(|| format!("{name}: нет номера подслоя"))?;
                let s: usize = idx.parse().map_err(|_| format!("{name}: номер подслоя"))?;
                let b = *sub_block.get(s).filter(|b| **b != usize::MAX).ok_or_else(|| format!("{name}: подслой {s} вне шаблона"))?;
                block_name(b, tail)
            } else {
                // MTP, зрение, адаптер — как в оригинале.
                name.to_string()
            }
        }
    }))
}

pub struct ConvertReport {
    pub tensors: usize,
    pub mxfp8: usize,
    pub expert_stacks: usize,
    pub stats: Arc<Stats>,
}

/// Упаковать каталог оригинала в `.syn`.
pub fn convert(src_dir: &Path, out: &Path, progress: Option<synaptix_bundle::ProgressCallback>) -> Result<ConvertReport, String> {
    let params = std::fs::read(src_dir.join("params.json")).map_err(|e| format!("params.json: {e}"))?;
    let cfg = Mistral5Config::from_bytes(&params)?;
    let sub_block = cfg.block_of_sublayer();
    let shards: Vec<_> = scan_shards(src_dir).map_err(|e| format!("шарды: {e}"))?;
    if shards.is_empty() {
        return Err(format!("нет .safetensors в {}", src_dir.display()));
    }
    let loader = SafetensorsLoader::open_sharded(&shards).map_err(|e| format!("safetensors: {e}"))?;
    let mut names: Vec<String> = loader.names().into_iter().map(str::to_string).collect();
    names.sort();
    let has = |n: &str| names.binary_search_by(|x| x.as_str().cmp(n)).is_ok();

    let mut manifest = QuantManifest::new();
    let mut plan = Vec::new();
    let mut items = Vec::new();
    let mut mxfp8 = 0usize;
    let mut seen: BTreeMap<String, String> = BTreeMap::new();
    for name in &names {
        if name.ends_with(".qscale_weight") || name.ends_with(".qscale_act") {
            continue;
        }
        let Some(dst) = map_name(name, &sub_block)? else { continue };
        if let Some(prev) = seen.insert(dst.clone(), name.clone()) {
            return Err(format!("{name} и {prev} → одно имя {dst}"));
        }
        let (_, dt, shape) = loader.raw_bytes(name).ok_or_else(|| format!("{name}: нет метаданных"))?;
        let shape = shape.to_vec();
        let qs = name.strip_suffix(".weight").map(|p| format!("{p}.qscale_weight"));
        match qs.filter(|q| has(q)) {
            Some(q) => {
                let (_, sdt, sshape) = loader.raw_bytes(&q).ok_or_else(|| format!("{q}: нет метаданных"))?;
                if dt != DType::BF16 || sdt != DType::F32 || shape.len() != 2 || sshape != [shape[0], shape[1] / 32] || shape[1] % 32 != 0 {
                    return Err(format!("{name}: {dt:?} {shape:?} + шкала {sdt:?} {sshape:?} — не блок 32 вдоль K"));
                }
                let (n, k) = (shape[0], shape[1]);
                let base = dst;
                manifest.tensors.insert(base.clone(), QuantEntry { format: "mxfp8".into(), shape: vec![n, k] });
                plan.push(StreamTensor { name: manifest.packed_name(&base), dtype: StDtype::U8, shape: vec![n, k] });
                items.push(Item::Mxfp8Packed { w: name.clone(), s: q.clone(), n, k });
                plan.push(StreamTensor { name: manifest.scales_name(&base), dtype: StDtype::U8, shape: vec![n * k / 32] });
                items.push(Item::Mxfp8Scales { s: q, n, k });
                mxfp8 += 1;
            }
            None => {
                plan.push(StreamTensor { name: dst, dtype: st_dtype(dt)?, shape });
                items.push(Item::Copy { src: name.clone() });
            }
        }
    }

    // Стопки экспертов: блоки с MoE и слой MTP.
    let (e, lat, inter) = (cfg.moe.experts, cfg.moe.latent, cfg.moe.expert_hidden);
    let mut stacks: Vec<(String, String)> = Vec::new();
    for (b, blk) in cfg.blocks.iter().enumerate() {
        if blk.ffn == Ffn::Moe {
            // Shortcut-MoE (`shortcut_moe_pos1`): веса MoE лежат при подслое
            // смесителя, подслой `E` пустой.
            let s = [Some(blk.mixer_sub), blk.ffn_sub].into_iter().flatten().find(|s| has(&format!("layers.{s}.experts.0.w1.weight"))).ok_or_else(|| format!("блок {b}: нет экспертов"))?;
            stacks.push((format!("layers.{s}.experts.{{e}}"), format!("model.layers.{b}.mlp.experts")));
        }
    }
    let mut m = 0;
    while has(&format!("mtp_layers.{m}.experts.0.w1.weight")) {
        stacks.push((format!("mtp_layers.{m}.experts.{{e}}"), format!("mtp_layers.{m}.experts")));
        m += 1;
    }
    for (src, dst) in &stacks {
        for (wn, rows, k, out) in [("w1", inter, lat, "gate_up_proj"), ("w2", lat, inter, "down_proj")] {
            let name = format!("{dst}.{out}");
            plan.push(StreamTensor { name: format!("{name}{}", quant_layout::PACKED_SUFFIX), dtype: StDtype::U8, shape: vec![e, rows, k / 32 * 17] });
            // `src` — «…experts.{e}.w1»; `.weight[_scale]` дописываются при чтении.
            items.push(Item::Experts { src: format!("{src}.{wn}"), experts: e, rows, k });
            manifest.tensors.insert(name, QuantEntry { format: "ggml:mxfp4".into(), shape: vec![e, rows, k] });
        }
    }

    // config.json — params.json с model_type для определения архитектуры.
    let mut pv: serde_json::Value = serde_json::from_slice(&params).map_err(|e| format!("params.json: {e}"))?;
    pv["model_type"] = serde_json::json!("mistral5");
    let config_json = serde_json::to_vec_pretty(&pv).map_err(|e| e.to_string())?;
    let tok_json = synaptix_tokenizer::tiktoken::tekken_to_tokenizer_json(src_dir.join("tekken.json")).map_err(|e| format!("tekken.json: {e}"))?;
    let tok_cfg = serde_json::json!({
        "bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>", "pad_token": "<pad>",
        "add_bos_token": false, "add_eos_token": false,
        "chat_template": CHAT_TEMPLATE,
        "model_max_length": cfg.max_positions,
    });
    let gen_cfg = serde_json::json!({ "bos_token_id": 1, "eos_token_id": 2, "temperature": 1.0, "top_p": 1.0, "min_p": 0.005 });

    let stats = Arc::new(Stats::default());
    let report = ConvertReport { tensors: plan.len(), mxfp8, expert_stacks: stacks.len() * 2, stats: stats.clone() };
    let stream = Stream { loader, plan, items, stats };
    let manifest_bytes = serde_json::to_vec_pretty(&manifest).map_err(|e| format!("quant_manifest: {e}"))?;
    let bundle_id = out.file_stem().and_then(|s| s.to_str()).unwrap_or("mistral5").to_string();
    let mut b = BundleBuilder::new(&bundle_id, "1.0.0")
        .arch("mistral5")
        .require_capability(CAP_QUANT_WEIGHTS)
        .add_tensor_stream("main", Box::new(stream))
        .add_file_bytes(quant_layout::MANIFEST_NAME, manifest_bytes, FileTag::Inference)
        .and_then(|b| b.add_file_bytes("config.json", config_json, FileTag::Inference))
        .and_then(|b| b.add_file_bytes("tokenizer.json", tok_json, FileTag::Inference))
        .and_then(|b| b.add_file_bytes("tokenizer_config.json", serde_json::to_vec_pretty(&tok_cfg).unwrap_or_default(), FileTag::Inference))
        .and_then(|b| b.add_file_bytes("chat_template.jinja", CHAT_TEMPLATE.as_bytes().to_vec(), FileTag::Inference))
        .and_then(|b| b.add_file_bytes("generation_config.json", serde_json::to_vec_pretty(&gen_cfg).unwrap_or_default(), FileTag::Inference))
        .map_err(|e| format!("файлы бандла: {e}"))?;
    for f in ["params.json", "tekken.json"] {
        b = b.add_file_path(f, src_dir.join(f), FileTag::Inference).map_err(|e| format!("{f}: {e}"))?;
    }
    if let Some(cb) = progress {
        b = b.with_progress(cb);
    }
    b.write(out).map_err(|e| format!("запись .syn: {e}"))?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e4m3_roundtrip_all_codes() {
        for b in 0u8..=255 {
            if b & 0x7F == 0x7F {
                continue; // NaN
            }
            let x = e4m3_to_f32(b);
            let q = f32_to_e4m3(x);
            // ±0 совпадают по значению.
            assert_eq!(e4m3_to_f32(q), x, "код {b:#x}");
        }
        assert_eq!(f32_to_e4m3(1000.0), 0x7E);
        assert_eq!(e4m3_to_f32(0x7E), 448.0);
        // Середина между 1.0 и 1.125 → к чётному (1.0).
        assert_eq!(e4m3_to_f32(f32_to_e4m3(1.0625)), 1.0);
        assert_eq!(e4m3_to_f32(f32_to_e4m3(1.1875)), 1.25);
    }

    #[test]
    fn names() {
        let cfg = Mistral5Config::from_bytes(br#"{"dim":8,"n_layers":7,"head_dim":4,"hidden_dim":16,"n_heads":2,"n_kv_heads":1,"norm_eps":1e-5,"vocab_size":10,
            "nope":"nope","ffn_type":"squared_relu","squared_relu_tanh_clamp_scale":16.0,"hybrid_layer_pattern":"M-M*EME",
            "gdp":{"n_qk_heads":2,"n_v_heads":2,"qk_head_dim":4,"v_head_dim":2,"conv_kernel_size":4,"output_gate":"mamba2","num_householder":3},
            "moe":{"num_experts":4,"num_experts_per_tok":2,"expert_hidden_dim":8,"expert_latent_dim":4,"shortcut_moe_pos1":true,"expert_latent_rms_norm":true,"renorm_strategy":"NORMALIZED_SIGMOID"},
            "residual":{"wide_residual":{"num_residuals":3,"retention":{"max_forget":0.1}}}}"#).unwrap();
        let sb = cfg.block_of_sublayer();
        assert_eq!(sb, vec![0, 0, 1, 2, 2, 3, 3]);
        let m = |n: &str| map_name(n, &sb).unwrap();
        assert_eq!(m("layers.3.attention.wq.weight").unwrap(), "model.layers.2.self_attn.wq.weight");
        assert_eq!(m("layers.4.gate.weight").unwrap(), "model.layers.2.mlp.gate.weight");
        assert_eq!(m("layers.4.ffn_connection.writer.discount.retention_logit").unwrap(), "model.layers.2.ffn_wide_residual.retention_logit");
        assert_eq!(m("layers.3.attention_connection.reader.read_logit").unwrap(), "model.layers.2.attention_wide_residual.read_logit");
        assert_eq!(m("layers.4.shortcut_moe_reader.read_logit").unwrap(), "model.layers.2.mlp.shortcut_wide_residual.read_logit");
        assert_eq!(m("layers.1.ffn.ffn.w1.weight").unwrap(), "model.layers.0.mlp.w1.weight");
        assert_eq!(m("layers.1.ffn_norm.weight").unwrap(), "model.layers.0.post_attention_layernorm.weight");
        assert_eq!(m("layers.0.attention.wo.weight").unwrap(), "model.layers.0.self_attn.o_proj.weight");
        assert!(m("layers.4.experts.3.w1.weight").is_none());
        assert_eq!(m("layers.4.shared_experts.w1.weight").unwrap(), "model.layers.2.mlp.shared_experts.w1.weight");
    }
}
