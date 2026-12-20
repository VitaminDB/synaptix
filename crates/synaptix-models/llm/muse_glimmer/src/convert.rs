//! Упаковка заводского ModelOpt NVFP4 Muse Glimmer 1.5 в `.syn` без
//! переквантования.
//!
//! * Линейные слои языковой модели, эмбеддинг и голова (`X.weight` U8
//!   `[N, K/2]`, `X.weight_scale` e4m3 `[N, K/16]`, `X.weight_scale_2` F32)
//!   переносятся без потерь: коды — байт в байт (чётный столбец в младшем
//!   полубайте, как у движка), блочные шкалы — в тайловую раскладку движка,
//!   `weight_scale_2` — общим множителем в `quant_globals.json`.
//! * `q_proj` и `gate_proj` внимания склеиваются по головам
//!   (`[q голова h; gate голова h]`, как в [`crate::loader`]) в один
//!   `q_proj` с `2·N` строками; множитель у них общий (проверяется).
//! * Статические шкалы активаций (`input_scale`) не переносятся: движок
//!   квантует вход динамически (так модель и обучалась — QAT с динамической
//!   шкалой на токен).
//! * Башня зрения, адаптер и проекция берутся из BF16-оригинала: в NVFP4-
//!   пакете они квантованы после обучения (PTQ), BF16 точнее.
//! * Драфтер DFlash-2 (каталог `-assistant`) — под префиксом
//!   [`crate::dflash::DFLASH_PREFIX`] теми же правилами.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

use synaptix_bundle::cdir::FileTag;
use synaptix_bundle::quant_layout::{self, QuantEntry, QuantManifest};
use synaptix_bundle::stream::{StDtype, StreamTensor, TensorStream};
use synaptix_bundle::{BundleBuilder, CAP_QUANT_GLOBALS, CAP_QUANT_WEIGHTS};
use synaptix_core::dtype::DType;
use synaptix_io::weights::safetensors::{scan_shards, SafetensorsLoader};
use synaptix_io::weights::WeightLoader;

/// Индекс шкалы блока `(строка, блок 16)` в тайловой раскладке движка
/// (тайлы 128 строк × 4 блока, как у FP4 MMA).
#[inline]
pub fn nvfp4_scale_index(row: usize, blk: usize, sf_inner: usize) -> usize {
    let (tile_row, tile_col) = (row >> 7, blk >> 2);
    let (lr, lc) = (row & 127, blk & 3);
    (tile_col * 4 + tile_row * sf_inner) * 128 + (lr & 31) * 16 + (lr >> 5) * 4 + lc
}

/// Байт шкал NVFP4-матрицы `[n, k]` в раскладке движка.
pub fn nvfp4_scale_bytes(n: usize, k: usize) -> usize {
    k.div_ceil(64) * 4 * n.div_ceil(128) * 128
}

/// Шкалы `[n, k/16]` построчно → тайловая раскладка (хвосты нулями).
pub fn swizzle_scales(src: &[u8], n: usize, k: usize) -> Vec<u8> {
    let (kb, sf_inner) = (k / 16, k.div_ceil(64) * 4);
    let mut out = vec![0u8; nvfp4_scale_bytes(n, k)];
    for r in 0..n {
        for b in 0..kb {
            out[nvfp4_scale_index(r, b, sf_inner)] = src[r * kb + b];
        }
    }
    out
}

/// Откуда брать тензор: NVFP4-пакет, BF16-оригинал или драфтер.
#[derive(Clone, Copy)]
enum Src {
    Quant,
    Bf16,
    Draft,
}

enum Item {
    Copy { src: Src, name: String },
    /// Коды NVFP4: склейка строк `parts` (`(тензор, строк в куске)`)
    /// с чередованием по головам `head_rows` (0 — подряд).
    Packed { src: Src, parts: Vec<String>, head_rows: usize },
    Scales { src: Src, parts: Vec<String>, head_rows: usize, n: usize, k: usize },
}

struct Stream {
    quant: Option<SafetensorsLoader>,
    bf16: Option<SafetensorsLoader>,
    draft: Option<SafetensorsLoader>,
    plan: Vec<StreamTensor>,
    items: Vec<Item>,
}

impl Stream {
    fn loader(&self, s: Src) -> Option<&SafetensorsLoader> {
        match s {
            Src::Quant => self.quant.as_ref(),
            Src::Bf16 => self.bf16.as_ref(),
            Src::Draft => self.draft.as_ref(),
        }
    }
}

/// Строки кусков, чередуя головы: голова `h` — `head_rows` строк из каждого
/// куска по очереди. `head_rows == 0` — куски целиком подряд.
fn interleave_rows(parts: &[&[u8]], row_bytes: usize, head_rows: usize) -> Vec<u8> {
    let total: usize = parts.iter().map(|p| p.len()).sum();
    let mut out = Vec::with_capacity(total);
    if head_rows == 0 || parts.len() == 1 {
        for p in parts {
            out.extend_from_slice(p);
        }
        return out;
    }
    let chunk = head_rows * row_bytes;
    let heads = parts[0].len() / chunk;
    for h in 0..heads {
        for p in parts {
            out.extend_from_slice(&p[h * chunk..(h + 1) * chunk]);
        }
    }
    out
}

impl TensorStream for Stream {
    fn plan(&self) -> &[StreamTensor] {
        &self.plan
    }

    fn write_tensor(&mut self, index: usize, w: &mut dyn Write) -> synaptix_bundle::Result<()> {
        let io_err = |msg: String| synaptix_bundle::Error::Io(std::io::Error::other(msg));
        let raw = |s: Src, name: &str| -> synaptix_bundle::Result<&[u8]> {
            self.loader(s)
                .and_then(|l| l.raw_bytes(name))
                .map(|(b, _, _)| b)
                .ok_or_else(|| io_err(format!("нет тензора {name}")))
        };
        match &self.items[index] {
            Item::Copy { src, name } => w.write_all(raw(*src, name)?)?,
            Item::Packed { src, parts, head_rows } => {
                let bufs: Vec<&[u8]> = parts.iter().map(|p| raw(*src, p)).collect::<synaptix_bundle::Result<_>>()?;
                let shape = self.loader(*src).and_then(|l| l.raw_bytes(&parts[0])).map(|(_, _, s)| s.to_vec()).unwrap_or_default();
                let row_bytes = shape.get(1).copied().unwrap_or(1);
                w.write_all(&interleave_rows(&bufs, row_bytes, *head_rows))?;
            }
            Item::Scales { src, parts, head_rows, n, k } => {
                let bufs: Vec<&[u8]> = parts.iter().map(|p| raw(*src, p)).collect::<synaptix_bundle::Result<_>>()?;
                let rows = interleave_rows(&bufs, k / 16, *head_rows);
                if rows.len() != n * k / 16 {
                    return Err(io_err(format!("{}: шкал {} Б, ожидалось {}", parts[0], rows.len(), n * k / 16)));
                }
                w.write_all(&swizzle_scales(&rows, *n, *k))?;
            }
        }
        Ok(())
    }
}

fn open(dir: &Path) -> Result<SafetensorsLoader, String> {
    let shards = scan_shards(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    if shards.is_empty() {
        return Err(format!("нет .safetensors в {}", dir.display()));
    }
    SafetensorsLoader::open_sharded(&shards).map_err(|e| format!("{}: {e}", dir.display()))
}

fn scalar_f32(l: &SafetensorsLoader, name: &str) -> Result<f32, String> {
    let (b, dt, _) = l.raw_bytes(name).ok_or_else(|| format!("нет {name}"))?;
    if dt != DType::F32 || b.len() != 4 {
        return Err(format!("{name}: ожидалось одно F32"));
    }
    Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

pub struct ConvertReport {
    pub tensors: usize,
    pub nvfp4: usize,
    pub bf16_vision: usize,
    pub draft: usize,
}

/// Пути исходников упаковки.
pub struct Sources {
    /// ModelOpt NVFP4-пакет (`Muse-Glimmer-1.5-30B-NVFP4`).
    pub quant: PathBuf,
    /// BF16-оригинал (`Muse-Glimmer-1.5-30B`) — башня зрения. `None` —
    /// бандл без зрения.
    pub bf16: Option<PathBuf>,
    /// Драфтер DFlash-2 (`-NVFP4-assistant` или BF16 `-assistant`).
    pub draft: Option<PathBuf>,
}

/// Разобрать имена NVFP4-пакета: базы квантованных весов (`X` для
/// `X.weight` + `X.weight_scale` + `X.weight_scale_2`).
fn nvfp4_bases(names: &[String]) -> Vec<String> {
    names
        .iter()
        .filter_map(|n| n.strip_suffix(".weight_scale_2"))
        .map(str::to_string)
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn push_nvfp4(
    l: &SafetensorsLoader,
    src: Src,
    parts: &[String],
    head_rows: usize,
    dst: &str,
    plan: &mut Vec<StreamTensor>,
    items: &mut Vec<Item>,
    manifest: &mut QuantManifest,
    globals: &mut BTreeMap<String, f32>,
) -> Result<(), String> {
    let mut n = 0usize;
    let mut k = 0usize;
    let mut g: Option<f32> = None;
    for p in parts {
        let (_, dt, shape) = l.raw_bytes(&format!("{p}.weight")).ok_or_else(|| format!("нет {p}.weight"))?;
        let (_, sdt, sshape) = l.raw_bytes(&format!("{p}.weight_scale")).ok_or_else(|| format!("нет {p}.weight_scale"))?;
        if dt != DType::U8 || sdt != DType::U8 || shape.len() != 2 || sshape != [shape[0], shape[1] / 8] {
            return Err(format!("{p}: {dt:?} {shape:?} + шкалы {sdt:?} {sshape:?} — не NVFP4 блок 16"));
        }
        let pk = shape[1] * 2;
        if k != 0 && k != pk {
            return Err(format!("{p}: K {pk} ≠ {k} у склеиваемых"));
        }
        k = pk;
        n += shape[0];
        let pg = scalar_f32(l, &format!("{p}.weight_scale_2"))?;
        if let Some(g0) = g {
            if g0 != pg {
                return Err(format!("{p}: множитель {pg} ≠ {g0} у склеиваемых — склейка исказит веса"));
            }
        }
        g = Some(pg);
    }
    if k % 64 != 0 || n % 16 != 0 {
        return Err(format!("{dst}: [{n}, {k}] — ядрам нужны N%16, K%64"));
    }
    let pn: Vec<String> = parts.iter().map(|p| format!("{p}.weight")).collect();
    let sn: Vec<String> = parts.iter().map(|p| format!("{p}.weight_scale")).collect();
    manifest.tensors.insert(dst.to_string(), QuantEntry { format: "nvfp4".into(), shape: vec![n, k] });
    plan.push(StreamTensor { name: manifest.packed_name(dst), dtype: StDtype::U8, shape: vec![n, k / 2] });
    items.push(Item::Packed { src, parts: pn, head_rows });
    plan.push(StreamTensor { name: manifest.scales_name(dst), dtype: StDtype::U8, shape: vec![nvfp4_scale_bytes(n, k)] });
    items.push(Item::Scales { src, parts: sn, head_rows, n, k });
    if let Some(g) = g.filter(|g| *g != 1.0) {
        globals.insert(dst.to_string(), g);
    }
    Ok(())
}

/// Упаковать Muse Glimmer 1.5 в `.syn`.
pub fn convert(srcs: &Sources, out: &Path, progress: Option<synaptix_bundle::ProgressCallback>) -> Result<ConvertReport, String> {
    let quant = open(&srcs.quant)?;
    let bf16 = srcs.bf16.as_deref().map(open).transpose()?;
    let draft = srcs.draft.as_deref().map(open).transpose()?;
    let cfg_bytes = std::fs::read(srcs.quant.join("config.json")).map_err(|e| format!("config.json: {e}"))?;
    let mut cfg: serde_json::Value = serde_json::from_slice(&cfg_bytes).map_err(|e| format!("config.json: {e}"))?;
    let tc = &cfg["text_config"];
    let hd = tc["head_dim"].as_u64().ok_or("text_config.head_dim")? as usize;

    let mut names: Vec<String> = quant.names().into_iter().map(str::to_string).collect();
    names.sort();
    let bases = nvfp4_bases(&names);
    let is_base = |n: &str| bases.binary_search_by(|b| b.as_str().cmp(n)).is_ok();

    let mut manifest = QuantManifest::new();
    let mut globals: BTreeMap<String, f32> = BTreeMap::new();
    let mut plan = Vec::new();
    let mut items = Vec::new();
    let mut nvfp4 = 0usize;
    for b in &bases {
        if b.starts_with("model.vision") {
            continue;
        }
        if b.ends_with(".self_attn.gate_proj") {
            continue; // склеен с q_proj
        }
        if let Some(pre) = b.strip_suffix(".self_attn.q_proj") {
            let gate = format!("{pre}.self_attn.gate_proj");
            if !is_base(&gate) {
                return Err(format!("{b}: нет парного {gate}"));
            }
            push_nvfp4(&quant, Src::Quant, &[b.clone(), gate], hd, &format!("{b}.weight"), &mut plan, &mut items, &mut manifest, &mut globals)?;
        } else {
            push_nvfp4(&quant, Src::Quant, std::slice::from_ref(b), 0, &format!("{b}.weight"), &mut plan, &mut items, &mut manifest, &mut globals)?;
        }
        nvfp4 += 1;
    }
    // Остальное языковой модели (нормы) — как есть.
    for n in &names {
        if n.starts_with("model.vision") {
            continue;
        }
        let quant_part = [".weight", ".weight_scale", ".weight_scale_2", ".input_scale"]
            .iter()
            .any(|s| n.strip_suffix(s).is_some_and(|b| is_base(b)) || (s == &".input_scale" && n.ends_with(s)));
        if quant_part {
            continue;
        }
        let (_, dt, shape) = quant.raw_bytes(n).ok_or_else(|| format!("{n}: нет метаданных"))?;
        plan.push(StreamTensor { name: n.clone(), dtype: StDtype::from_dtype(dt).ok_or_else(|| format!("{n}: тип {dt:?} не поддержан"))?, shape: shape.to_vec() });
        items.push(Item::Copy { src: Src::Quant, name: n.clone() });
    }
    // Зрение — из BF16-оригинала.
    let mut bf16_vision = 0usize;
    if let Some(l) = &bf16 {
        let mut vn: Vec<String> = l.names().into_iter().filter(|n| n.starts_with("model.vision")).map(str::to_string).collect();
        vn.sort();
        for n in vn {
            let (_, dt, shape) = l.raw_bytes(&n).ok_or_else(|| format!("{n}: нет метаданных"))?;
            plan.push(StreamTensor { name: n.clone(), dtype: StDtype::from_dtype(dt).ok_or_else(|| format!("{n}: тип {dt:?} не поддержан"))?, shape: shape.to_vec() });
            items.push(Item::Copy { src: Src::Bf16, name: n });
            bf16_vision += 1;
        }
    }
    // Драфтер DFlash-2 — отдельным компонентом `dflash` (как у 1.0).
    let mut dplan = Vec::new();
    let mut ditems = Vec::new();
    let mut draft_n = 0usize;
    let mut draft_cfg: Option<Vec<u8>> = None;
    if let (Some(l), Some(dir)) = (&draft, &srcs.draft) {
        let dc = std::fs::read(dir.join("config.json")).map_err(|e| format!("assistant config.json: {e}"))?;
        let dv: serde_json::Value = serde_json::from_slice(&dc).map_err(|e| format!("assistant config.json: {e}"))?;
        let (dnh, dhd) = (dv["num_attention_heads"].as_u64().unwrap_or(0) as usize, dv["head_dim"].as_u64().unwrap_or(0) as usize);
        let _ = (dnh, dhd);
        let mut dn: Vec<String> = l.names().into_iter().map(str::to_string).collect();
        dn.sort();
        let dbases = nvfp4_bases(&dn);
        let is_dbase = |n: &str| dbases.binary_search_by(|b| b.as_str().cmp(n)).is_ok();
        let pfx = crate::dflash::DFLASH_PREFIX;
        for b in &dbases {
            push_nvfp4(l, Src::Draft, std::slice::from_ref(b), 0, &format!("{pfx}.{b}.weight"), &mut dplan, &mut ditems, &mut manifest, &mut globals)?;
            draft_n += 1;
        }
        for n in &dn {
            let skip = [".weight", ".weight_scale", ".weight_scale_2", ".input_scale"]
                .iter()
                .any(|s| n.strip_suffix(s).is_some_and(|b| is_dbase(b)));
            if skip {
                continue;
            }
            let (_, dt, shape) = l.raw_bytes(n).ok_or_else(|| format!("{n}: нет метаданных"))?;
            dplan.push(StreamTensor { name: format!("{pfx}.{n}"), dtype: StDtype::from_dtype(dt).ok_or_else(|| format!("{n}: тип {dt:?} не поддержан"))?, shape: shape.to_vec() });
            ditems.push(Item::Copy { src: Src::Draft, name: n.clone() });
            draft_n += 1;
        }
        draft_cfg = Some(dc);
    }

    // config.json без описания чужого кванта: веса движка описывает манифест.
    if let Some(o) = cfg.as_object_mut() {
        o.remove("quantization_config");
    }
    if bf16.is_none() {
        if let Some(o) = cfg.as_object_mut() {
            o.remove("vision_config");
        }
    }
    let config_json = serde_json::to_vec_pretty(&cfg).map_err(|e| e.to_string())?;
    let report = ConvertReport { tensors: plan.len() + dplan.len(), nvfp4, bf16_vision, draft: draft_n };
    let has_draft = !dplan.is_empty();
    let stream = Stream { quant: Some(quant), bf16, draft, plan, items };
    let draft_stream = match (&srcs.draft, has_draft) {
        (Some(dir), true) => Some(Stream { quant: None, bf16: None, draft: Some(open(dir)?), plan: dplan, items: ditems }),
        _ => None,
    };
    let manifest_bytes = serde_json::to_vec_pretty(&manifest).map_err(|e| format!("quant_manifest: {e}"))?;
    let globals_bytes = serde_json::to_vec_pretty(&globals).map_err(|e| format!("quant_globals: {e}"))?;
    let bundle_id = out.file_stem().and_then(|s| s.to_str()).unwrap_or("muse-glimmer-1.5").to_string();
    let mut b = BundleBuilder::new(&bundle_id, "1.5.0")
        .arch("muse_glimmer")
        .require_capability(CAP_QUANT_WEIGHTS)
        .require_capability(CAP_QUANT_GLOBALS)
        .add_tensor_stream("main", Box::new(stream));
    if let Some(ds) = draft_stream {
        b = b.add_tensor_stream(crate::dflash::DFLASH_COMPONENT, Box::new(ds));
    }
    let mut b = b
        .add_file_bytes(quant_layout::MANIFEST_NAME, manifest_bytes, FileTag::Inference)
        .and_then(|b| b.add_file_bytes(quant_layout::GLOBALS_NAME, globals_bytes, FileTag::Inference))
        .and_then(|b| b.add_file_bytes("config.json", config_json, FileTag::Inference))
        .map_err(|e| format!("файлы бандла: {e}"))?;
    if let Some(dc) = draft_cfg {
        b = b.add_file_bytes("dflash_config.json", dc, FileTag::Inference).map_err(|e| format!("dflash_config.json: {e}"))?;
    }
    for f in ["generation_config.json", "processor_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"] {
        let p = srcs.quant.join(f);
        if p.is_file() {
            b = b.add_file_path(f, &p, FileTag::Inference).map_err(|e| format!("{f}: {e}"))?;
        }
    }
    if let Some(cb) = progress {
        b = b.with_progress(cb);
    }
    b.write(out).map_err(|e| format!("запись .syn: {e}"))?;
    Ok(report)
}

/// Каталог — ModelOpt NVFP4-пакет Muse Glimmer.
pub fn is_modelopt_origin(dir: &Path) -> bool {
    let read = |f: &str| std::fs::read(dir.join(f)).ok().and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok());
    let is_muse = read("config.json").is_some_and(|v| v["model_type"] == "muse_glimmer");
    let modelopt = read("hf_quant_config.json").is_some_and(|v| v["producer"]["name"] == "modelopt");
    is_muse && modelopt
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swizzle_matches_engine_index() {
        // Та же формула, что `synaptix_kernels_cpu::quant::dequant::nvfp4_scale_index`.
        let (n, k) = (200usize, 192usize);
        let src: Vec<u8> = (0..n * k / 16).map(|i| (i % 251) as u8).collect();
        let out = swizzle_scales(&src, n, k);
        assert_eq!(out.len(), nvfp4_scale_bytes(n, k));
        let sf = k.div_ceil(64) * 4;
        for r in [0usize, 31, 32, 127, 128, 199] {
            for b in 0..k / 16 {
                let tile_row = r >> 7;
                let tile_col = b >> 2;
                let lo = r & 127;
                let li = b & 3;
                let idx = (tile_col * 4 + tile_row * sf) * 128 + (lo & 31) * 16 + (lo >> 5) * 4 + li;
                assert_eq!(out[idx], src[r * (k / 16) + b]);
            }
        }
    }

    #[test]
    fn interleave_heads() {
        let q = [1u8, 1, 2, 2]; // 2 головы по 1 строке из 2 байт
        let g = [9u8, 9, 8, 8];
        assert_eq!(interleave_rows(&[&q, &g], 2, 1), vec![1, 1, 9, 9, 2, 2, 8, 8]);
        assert_eq!(interleave_rows(&[&q], 2, 0), q.to_vec());
    }
}
