//! Потоковый конвертер HF-чекпойнта Ling-3.2-Air (`bailing_moe_v3_vl`, FP8 block-128)
//! в `.syn`-бандл по политике **NVFP4 + MXFP8**:
//! - Маршрутизируемые эксперты (`layers.2..41`, 512/слой): стопки `[E, 2I, H]` (`gate_up_proj`)
//!   и `[E, H, I]` (`down_proj`) в **NVFP4** с по-экспертным масштабом `alpha = amax / (6 * 448)`.
//! - Плотные MLP (слои 0–1), проекции внимания (KDA/MLA), общие эксперты и `lm_head`: **MXFP8**.
//! - Эмбеддинги, нормы, роутеры, малые проекции (`b_proj`, MLA `g_proj`), conv1d, A_log, dt_bias,
//!   и vision-башня (`model.visual.*`, `linear_proj.*`): как есть (BF16/F32).

use std::collections::HashMap;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

use half::bf16;
use rayon::prelude::*;
use synaptix_bundle::quant_layout::{MANIFEST_NAME, PACKED_SUFFIX, SCALES_SUFFIX};
use synaptix_bundle::{BundleBuilder, FileTag, QuantEntry, QuantManifest, StDtype, StreamTensor, TensorStream};
use synaptix_core::dtype::DType;
use synaptix_io::weights::safetensors::{scan_shards, SafetensorsLoader};
use synaptix_kernels_cpu::quant::dequant::nvfp4_scale_bytes;
use synaptix_kernels_cpu::quant::encode::{quantize_mxfp8_rows, quantize_nvfp4_rows};

use crate::config::Ling32Config;

const E4M3_MAX: f32 = 448.0;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    Packed,
    Scales,
    Alpha,
}

#[derive(Clone)]
enum Item {
    Copy { src: String },
    DenseMxfp8 { src: String, part: Part },
    ExpertStack { layer: usize, is_gate_up: bool, part: Part },
}

struct QuantCache {
    packed: Vec<u8>,
    scales: Vec<u8>,
    alpha: Vec<f32>,
}

fn dequant_matrix_f32(loader: &SafetensorsLoader, name: &str) -> Result<(Vec<f32>, usize, usize), String> {
    let (raw, dt, shape) = loader
        .raw_bytes(name)
        .ok_or_else(|| format!("тензор {name} не найден"))?;
    if shape.len() != 2 {
        return Err(format!("{name}: ожидалась 2D матрица, получено {shape:?}"));
    }
    let (n, k) = (shape[0], shape[1]);
    let scale_name = format!("{name}_scale_inv");
    if let Some((sraw, sdt, sshape)) = loader.raw_bytes(&scale_name) {
        if sdt != DType::F32 {
            return Err(format!("{scale_name}: ожидался F32, получено {sdt:?}"));
        }
        let sk = sshape[1];
        let scales: &[f32] = bytemuck_f32(sraw);
        let mut out = vec![0.0f32; n * k];
        for r in 0..n {
            let sr = r / 128;
            let row_in = &raw[r * k..(r + 1) * k];
            let row_out = &mut out[r * k..(r + 1) * k];
            for c in 0..k {
                let sc = scales[sr * sk + (c / 128)];
                row_out[c] = synaptix_core::quant::nvfp4_ct::e4m3_to_f32(row_in[c]) * sc;
            }
        }
        Ok((out, n, k))
    } else {
        let mut out = vec![0.0f32; n * k];
        match dt {
            DType::BF16 => {
                for (i, ch) in raw.chunks_exact(2).enumerate() {
                    out[i] = bf16::from_le_bytes([ch[0], ch[1]]).to_f32();
                }
            }
            DType::F16 => {
                for (i, ch) in raw.chunks_exact(2).enumerate() {
                    out[i] = half::f16::from_le_bytes([ch[0], ch[1]]).to_f32();
                }
            }
            DType::F32 => {
                out.copy_from_slice(bytemuck_f32(raw));
            }
            other => return Err(format!("{name}: неподдерживаемый dtype {other:?}")),
        }
        Ok((out, n, k))
    }
}

fn bytemuck_f32(bytes: &[u8]) -> &[f32] {
    assert!(bytes.len() % 4 == 0);
    unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f32, bytes.len() / 4) }
}

fn nvfp4_alpha(w: &[f32], n: usize, k: usize) -> Result<(Vec<u8>, Vec<u8>, f32), String> {
    let amax = w.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let g = if amax > 0.0 { amax / (6.0 * E4M3_MAX) } else { 1.0 };
    let inv_g = 1.0 / g;
    let scaled: Vec<f32> = w.iter().map(|v| v * inv_g).collect();
    let (p, s) = quantize_nvfp4_rows(&scaled, n, k).map_err(|e| e.to_string())?;
    Ok((p, s, g))
}

fn is_dense_mxfp8_target(name: &str, cfg: &Ling32Config) -> bool {
    if name == "lm_head.weight" {
        return true;
    }
    if !name.starts_with("model.layers.") || !name.ends_with(".weight") {
        return false;
    }
    let rest = &name["model.layers.".len()..];
    let Some((l_str, tail)) = rest.split_once('.') else { return false };
    let Ok(l) = l_str.parse::<usize>() else { return false };
    if l >= cfg.text.num_hidden_layers {
        return false;
    }
    // Маршрутизируемые эксперты пакуются отдельно стопками NVFP4
    if tail.starts_with("mlp.experts.") {
        return false;
    }
    // Малые чувствительные проекции оставляем BF16
    if tail == "mlp.gate.weight"
        || tail == "attention.b_proj.weight"
        || tail.contains("layernorm")
        || tail.contains("o_norm")
        || tail.contains("conv1d")
    {
        return false;
    }
    if cfg.is_mla(l) && tail == "attention.g_proj.weight" {
        return false;
    }
    // Все остальные 2D-матрицы внимания, плотного MLP (0–1) и shared_experts → MXFP8
    tail.starts_with("attention.") || tail.starts_with("mlp.")
}

struct Ling32Stream {
    loader: Arc<SafetensorsLoader>,
    cfg: Ling32Config,
    plan: Vec<StreamTensor>,
    items: Vec<Item>,
    cache: HashMap<String, Arc<QuantCache>>,
}

impl Ling32Stream {
    fn new(dir: &Path, cfg: &Ling32Config, manifest: &mut QuantManifest) -> Result<Self, String> {
        let shards = scan_shards(dir).map_err(|e| e.to_string())?;
        let loader = Arc::new(SafetensorsLoader::open_sharded(&shards).map_err(|e| e.to_string())?);

        let mut names: Vec<(String, DType, Vec<usize>)> = loader
            .infos()
            .map(|(n, d, s)| (n.to_string(), d, s.to_vec()))
            .collect();
        names.sort_by(|a, b| a.0.cmp(&b.0));

        let mut plan = Vec::new();
        let mut items = Vec::new();
        let st_dtype = |d: DType| -> Result<StDtype, String> {
            Ok(match d {
                DType::F32 => StDtype::F32,
                DType::F16 => StDtype::F16,
                DType::BF16 => StDtype::BF16,
                DType::U8 => StDtype::U8,
                DType::I32 => StDtype::I32,
                DType::I64 => StDtype::I64,
                o => return Err(format!("неподдерживаемый dtype для копирования: {o:?}")),
            })
        };

        let n_layers = cfg.text.num_hidden_layers;
        let e_n = cfg.text.num_experts;
        let h = cfg.text.hidden_size;
        let inter = cfg.text.moe_intermediate_size;

        // 1. Все не-экспертные тензоры (пропуская MTP-слой >= num_hidden_layers и *_scale_inv)
        for (name, dt, shape) in &names {
            if name.ends_with("_scale_inv") {
                continue;
            }
            if let Some(rest) = name.strip_prefix("model.layers.") {
                if let Some((l_str, tail)) = rest.split_once('.') {
                    if let Ok(l) = l_str.parse::<usize>() {
                        if l >= n_layers {
                            continue; // MTP-слой пока не включаем
                        }
                        if tail.starts_with("mlp.experts.") {
                            continue; // соберём ниже стопками NVFP4
                        }
                    }
                }
            }
            if is_dense_mxfp8_target(name, cfg) && shape.len() == 2 && shape[1] % 32 == 0 {
                let (n, k) = (shape[0], shape[1]);
                let packed_name = format!("{name}{PACKED_SUFFIX}");
                let scales_name = format!("{name}{SCALES_SUFFIX}");
                manifest.tensors.insert(
                    name.clone(),
                    QuantEntry { format: "mxfp8".into(), shape: vec![n, k] },
                );
                plan.push(StreamTensor { name: packed_name, dtype: StDtype::U8, shape: vec![n, k] });
                items.push(Item::DenseMxfp8 { src: name.clone(), part: Part::Packed });
                plan.push(StreamTensor { name: scales_name, dtype: StDtype::U8, shape: vec![n, k / 32] });
                items.push(Item::DenseMxfp8 { src: name.clone(), part: Part::Scales });
            } else {
                plan.push(StreamTensor { name: name.clone(), dtype: st_dtype(*dt)?, shape: shape.clone() });
                items.push(Item::Copy { src: name.clone() });
            }
        }

        // 2. Стопки маршрутизируемых экспертов NVFP4 по каждому MoE-слою
        let gu_n = 2 * inter;
        let gu_k = h;
        let gu_sf = nvfp4_scale_bytes(gu_n, gu_k);
        let dn_n = h;
        let dn_k = inter;
        let dn_sf = nvfp4_scale_bytes(dn_n, dn_k);

        for l in 0..n_layers {
            if !cfg.is_moe(l) {
                continue;
            }
            // gate_up_proj: [E, 2*I, H] NVFP4 + alpha [E] F32
            let gu_base = format!("model.layers.{l}.mlp.experts.gate_up_proj");
            let gu_p = format!("{gu_base}{PACKED_SUFFIX}");
            let gu_s = format!("{gu_base}{SCALES_SUFFIX}");
            let gu_a = format!("{gu_base}_alpha");
            manifest.tensors.insert(
                gu_base.clone(),
                QuantEntry { format: "nvfp4".into(), shape: vec![e_n, gu_n, gu_k] },
            );
            plan.push(StreamTensor { name: gu_p, dtype: StDtype::U8, shape: vec![e_n, gu_n, gu_k / 2] });
            items.push(Item::ExpertStack { layer: l, is_gate_up: true, part: Part::Packed });
            plan.push(StreamTensor { name: gu_s, dtype: StDtype::U8, shape: vec![e_n * gu_sf] });
            items.push(Item::ExpertStack { layer: l, is_gate_up: true, part: Part::Scales });
            plan.push(StreamTensor { name: gu_a, dtype: StDtype::F32, shape: vec![e_n] });
            items.push(Item::ExpertStack { layer: l, is_gate_up: true, part: Part::Alpha });

            // down_proj: [E, H, I] NVFP4 + alpha [E] F32
            let dn_base = format!("model.layers.{l}.mlp.experts.down_proj");
            let dn_p = format!("{dn_base}{PACKED_SUFFIX}");
            let dn_s = format!("{dn_base}{SCALES_SUFFIX}");
            let dn_a = format!("{dn_base}_alpha");
            manifest.tensors.insert(
                dn_base.clone(),
                QuantEntry { format: "nvfp4".into(), shape: vec![e_n, dn_n, dn_k] },
            );
            plan.push(StreamTensor { name: dn_p, dtype: StDtype::U8, shape: vec![e_n, dn_n, dn_k / 2] });
            items.push(Item::ExpertStack { layer: l, is_gate_up: false, part: Part::Packed });
            plan.push(StreamTensor { name: dn_s, dtype: StDtype::U8, shape: vec![e_n * dn_sf] });
            items.push(Item::ExpertStack { layer: l, is_gate_up: false, part: Part::Scales });
            plan.push(StreamTensor { name: dn_a, dtype: StDtype::F32, shape: vec![e_n] });
            items.push(Item::ExpertStack { layer: l, is_gate_up: false, part: Part::Alpha });
        }

        Ok(Self { loader, cfg: cfg.clone(), plan, items, cache: HashMap::new() })
    }

    fn compute_dense_mxfp8(&mut self, src: &str) -> Result<Arc<QuantCache>, String> {
        if let Some(c) = self.cache.get(src) {
            return Ok(c.clone());
        }
        let (w, n, k) = dequant_matrix_f32(&self.loader, src)?;
        let (packed, scales) = quantize_mxfp8_rows(&w, n, k).map_err(|e| e.to_string())?;
        let c = Arc::new(QuantCache { packed, scales, alpha: Vec::new() });
        self.cache.insert(src.to_string(), c.clone());
        Ok(c)
    }

    fn compute_expert_stack(&mut self, layer: usize, is_gate_up: bool) -> Result<Arc<QuantCache>, String> {
        let key = format!("L{layer}:{}", if is_gate_up { "gu" } else { "dn" });
        if let Some(c) = self.cache.get(&key) {
            return Ok(c.clone());
        }
        let e_n = self.cfg.text.num_experts;
        let h = self.cfg.text.hidden_size;
        let inter = self.cfg.text.moe_intermediate_size;
        let loader = &self.loader;

        let per_expert: Result<Vec<(Vec<u8>, Vec<u8>, f32)>, String> = (0..e_n)
            .into_par_iter()
            .map(|e| {
                if is_gate_up {
                    let g_name = format!("model.layers.{layer}.mlp.experts.{e}.gate_proj.weight");
                    let u_name = format!("model.layers.{layer}.mlp.experts.{e}.up_proj.weight");
                    let (mut g, gn, gk) = dequant_matrix_f32(loader, &g_name)?;
                    let (u, un, uk) = dequant_matrix_f32(loader, &u_name)?;
                    if gn != inter || un != inter || gk != h || uk != h {
                        return Err(format!("L{layer}E{e} gate/up shape mismatch"));
                    }
                    g.extend_from_slice(&u); // [2*I, H] = [gate; up]
                    nvfp4_alpha(&g, 2 * inter, h)
                } else {
                    let d_name = format!("model.layers.{layer}.mlp.experts.{e}.down_proj.weight");
                    let (d, dn, dk) = dequant_matrix_f32(loader, &d_name)?;
                    if dn != h || dk != inter {
                        return Err(format!("L{layer}E{e} down shape mismatch"));
                    }
                    nvfp4_alpha(&d, h, inter)
                }
            })
            .collect();
        let per_expert = per_expert?;

        let p_each = per_expert[0].0.len();
        let s_each = per_expert[0].1.len();
        let mut packed = Vec::with_capacity(e_n * p_each);
        let mut scales = Vec::with_capacity(e_n * s_each);
        let mut alpha = Vec::with_capacity(e_n);
        for (p, s, a) in per_expert {
            packed.extend_from_slice(&p);
            scales.extend_from_slice(&s);
            alpha.push(a);
        }
        if is_gate_up {
            eprintln!("[ling32] слой {layer:2}/{} gate_up NVFP4 готов ({:.1} МБ)", self.cfg.text.num_hidden_layers - 1, (packed.len() + scales.len()) as f64 / 1e6);
        }
        let c = Arc::new(QuantCache { packed, scales, alpha });
        self.cache.insert(key, c.clone());
        Ok(c)
    }
}

impl TensorStream for Ling32Stream {
    fn plan(&self) -> &[StreamTensor] {
        &self.plan
    }

    fn write_tensor(&mut self, index: usize, dst: &mut dyn Write) -> Result<(), synaptix_bundle::Error> {
        let item = self.items[index].clone();
        let io_err = |e: String| synaptix_bundle::Error::Io(std::io::Error::new(std::io::ErrorKind::Other, e));
        match item {
            Item::Copy { src } => {
                let (raw, _, _) = self
                    .loader
                    .raw_bytes(&src)
                    .ok_or_else(|| io_err(format!("тензор {src} не найден")))?;
                dst.write_all(raw).map_err(synaptix_bundle::Error::Io)
            }
            Item::DenseMxfp8 { src, part } => {
                let c = self.compute_dense_mxfp8(&src).map_err(io_err)?;
                let res = match part {
                    Part::Packed => dst.write_all(&c.packed).map_err(synaptix_bundle::Error::Io),
                    Part::Scales => dst.write_all(&c.scales).map_err(synaptix_bundle::Error::Io),
                    Part::Alpha => Ok(()),
                };
                if part == Part::Scales {
                    self.cache.remove(&src);
                }
                res
            }
            Item::ExpertStack { layer, is_gate_up, part } => {
                let key = format!("L{layer}:{}", if is_gate_up { "gu" } else { "dn" });
                let c = self.compute_expert_stack(layer, is_gate_up).map_err(io_err)?;
                let res = match part {
                    Part::Packed => dst.write_all(&c.packed).map_err(synaptix_bundle::Error::Io),
                    Part::Scales => dst.write_all(&c.scales).map_err(synaptix_bundle::Error::Io),
                    Part::Alpha => {
                        let bytes = unsafe {
                            std::slice::from_raw_parts(c.alpha.as_ptr() as *const u8, c.alpha.len() * 4)
                        };
                        dst.write_all(bytes).map_err(synaptix_bundle::Error::Io)
                    }
                };
                if part == Part::Alpha {
                    self.cache.remove(&key);
                }
                res
            }
        }
    }
}

/// Упаковать HF-каталог `inclusionAI/Ling-3.2-air` в `.syn` (NVFP4 эксперты + MXFP8 плотные/внимание/shared/lm_head).
pub fn convert_hf_to_syn(hf_dir: &Path, out_path: &Path) -> Result<(), String> {
    let cfg_bytes = std::fs::read(hf_dir.join("config.json"))
        .map_err(|e| format!("config.json: {e}"))?;
    let cfg = Ling32Config::from_bytes(&cfg_bytes)?;
    let mut manifest = QuantManifest::default();
    let stream = Ling32Stream::new(hf_dir, &cfg, &mut manifest)?;

    let manifest_bytes = serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?;
    let mut b = BundleBuilder::new("ling-3.2-air", "1.0.0")
        .arch("bailing_moe_v3_vl")
        .require_capability(synaptix_bundle::CAP_QUANT_WEIGHTS)
        .add_tensor_stream("main", Box::new(stream))
        .add_file_bytes(MANIFEST_NAME, manifest_bytes, FileTag::Inference)
        .map_err(|e| format!("manifest: {e}"))?;

    for fname in [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "generation_config.json",
        "preprocessor_config.json",
    ] {
        let p = hf_dir.join(fname);
        if p.is_file() {
            b = b.add_file_path(fname, p, FileTag::Inference)
                .map_err(|e| format!("{fname}: {e}"))?;
        }
    }
    b.write(out_path).map_err(|e| format!("запись .syn: {e}"))
}
