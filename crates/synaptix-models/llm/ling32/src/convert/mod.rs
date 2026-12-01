pub mod gptq;

use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use half::bf16;
use rayon::prelude::*;
use synaptix_bundle::quant_layout::{MANIFEST_NAME, PACKED_SUFFIX, SCALES_SUFFIX};
use synaptix_bundle::{BundleBuilder, FileTag, QuantEntry, QuantManifest, StDtype, StreamTensor, TensorStream};
use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::quant::calib::{self, GRAM_SUFFIX};
use synaptix_io::weights::safetensors::{scan_shards, SafetensorsLoader};
use synaptix_kernels_cpu::quant::dequant::nvfp4_scale_bytes;
use synaptix_kernels_cpu::quant::encode::{quantize_mxfp8_rows, quantize_nvfp4_rows};

use crate::config::Ling32Config;

const E4M3_MAX: f32 = 448.0;
const GPTQ_ALPHA_HEADROOM: f32 = 1.05;
const GPTQ_DAMP: f64 = 0.15;

#[derive(Clone, Copy, PartialEq, Eq)]
enum DenseFormat {
    Mxfp8,
    Mxfp6,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    Packed,
    Scales,
    Alpha,
}

#[derive(Clone)]
enum Item {
    Copy { src: String },
    DenseQuant { src: String, fmt: DenseFormat, part: Part },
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
        .ok_or_else(|| format!("tensor {name} not found"))?;
    if shape.len() != 2 {
        return Err(format!("{name}: expected 2D matrix, got {shape:?}"));
    }
    let (n, k) = (shape[0], shape[1]);
    let scale_name = format!("{name}_scale_inv");
    if let Some((sraw, sdt, sshape)) = loader.raw_bytes(&scale_name) {
        if sdt != DType::F32 {
            return Err(format!("{scale_name}: expected F32, got {sdt:?}"));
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
            other => return Err(format!("{name}: unsupported dtype {other:?}")),
        }
        Ok((out, n, k))
    }
}

fn bytemuck_f32(bytes: &[u8]) -> &[f32] {
    assert!(bytes.len() % 4 == 0);
    unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f32, bytes.len() / 4) }
}

fn scale_for_nvfp4(w: &[f32], headroom: f32) -> (Vec<f32>, f32) {
    let amax = w.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let g = if amax > 0.0 { (amax * headroom) / (6.0 * E4M3_MAX) } else { 1.0 };
    let inv_g = 1.0 / g;
    let scaled: Vec<f32> = w.iter().map(|v| v * inv_g).collect();
    (scaled, g)
}

fn dense_quant_target(name: &str, cfg: &Ling32Config, keep_attn_mxfp8: bool) -> Option<DenseFormat> {
    if name == "lm_head.weight" {
        return Some(if keep_attn_mxfp8 { DenseFormat::Mxfp8 } else { DenseFormat::Mxfp6 });
    }
    if !name.starts_with("model.layers.") || !name.ends_with(".weight") {
        return None;
    }
    let rest = &name["model.layers.".len()..];
    let (l_str, tail) = rest.split_once('.')?;
    let l = l_str.parse::<usize>().ok()?;
    let n_layers = cfg.text.num_hidden_layers;
    if l >= n_layers {
        return None;
    }
    if tail.starts_with("mlp.experts.") {
        return None;
    }
    if tail == "mlp.gate.weight"
        || tail == "attention.b_proj.weight"
        || tail.contains("layernorm")
        || tail.contains("o_norm")
        || tail.contains("conv1d")
    {
        return None;
    }
    if cfg.is_mla(l) && tail == "attention.g_proj.weight" {
        return None;
    }
    if !(tail.starts_with("attention.") || tail.starts_with("mlp.")) {
        return None;
    }
    if keep_attn_mxfp8 && tail.starts_with("attention.") {
        return Some(DenseFormat::Mxfp8);
    }
    if l < cfg.text.first_k_dense_replace
        || l == n_layers - 1
        || tail == "attention.f_proj.weight"
        || tail == "attention.kv_b_proj.weight"
    {
        if tail.starts_with("mlp.shared_experts.") {
            return Some(DenseFormat::Mxfp6);
        }
        return Some(DenseFormat::Mxfp8);
    }
    Some(DenseFormat::Mxfp6)
}

struct Ling32Stream {
    loader: Arc<SafetensorsLoader>,
    cfg: Ling32Config,
    device: Device,
    calib: Option<BTreeMap<String, Vec<f32>>>,
    plan: Vec<StreamTensor>,
    items: Vec<Item>,
    cache: HashMap<String, Arc<QuantCache>>,
}

impl Ling32Stream {
    fn new(
        dir: &Path,
        cfg: &Ling32Config,
        device: Device,
        calib_table: Option<BTreeMap<String, Vec<f32>>>,
        keep_attn_mxfp8: bool,
        manifest: &mut QuantManifest,
    ) -> Result<Self, String> {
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
                o => return Err(format!("unsupported copy dtype: {o:?}")),
            })
        };

        let n_layers = cfg.text.num_hidden_layers;
        let e_n = cfg.text.num_experts;
        let h = cfg.text.hidden_size;
        let inter = cfg.text.moe_intermediate_size;

        for (name, dt, shape) in &names {
            if name.ends_with("_scale_inv") {
                continue;
            }
            if let Some(rest) = name.strip_prefix("model.layers.") {
                if let Some((l_str, tail)) = rest.split_once('.') {
                    if let Ok(l) = l_str.parse::<usize>() {
                        if l >= n_layers {
                            continue;
                        }
                        if tail.starts_with("mlp.experts.") {
                            continue;
                        }
                    }
                }
            }
            if let Some(fmt) = dense_quant_target(name, cfg, keep_attn_mxfp8) {
                if shape.len() == 2 && shape[1] % 32 == 0 {
                    let (n, k) = (shape[0], shape[1]);
                    let packed_name = format!("{name}{PACKED_SUFFIX}");
                    let scales_name = format!("{name}{SCALES_SUFFIX}");
                    let (fmt_str, packed_cols) = match fmt {
                        DenseFormat::Mxfp8 => ("mxfp8", k),
                        DenseFormat::Mxfp6 => ("mxfp6", k * 3 / 4),
                    };
                    manifest.tensors.insert(
                        name.clone(),
                        QuantEntry { format: fmt_str.into(), shape: vec![n, k] },
                    );
                    plan.push(StreamTensor { name: packed_name, dtype: StDtype::U8, shape: vec![n, packed_cols] });
                    items.push(Item::DenseQuant { src: name.clone(), fmt, part: Part::Packed });
                    plan.push(StreamTensor { name: scales_name, dtype: StDtype::U8, shape: vec![n, k / 32] });
                    items.push(Item::DenseQuant { src: name.clone(), fmt, part: Part::Scales });
                    continue;
                }
            }
            plan.push(StreamTensor { name: name.clone(), dtype: st_dtype(*dt)?, shape: shape.clone() });
            items.push(Item::Copy { src: name.clone() });
        }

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

        Ok(Self { loader, cfg: cfg.clone(), device, calib: calib_table, plan, items, cache: HashMap::new() })
    }

    fn compute_dense(&mut self, src: &str, fmt: DenseFormat) -> Result<Arc<QuantCache>, String> {
        if let Some(c) = self.cache.get(src) {
            return Ok(c.clone());
        }
        let (w, n, k) = dequant_matrix_f32(&self.loader, src)?;
        let (packed, scales) = match fmt {
            DenseFormat::Mxfp8 => quantize_mxfp8_rows(&w, n, k).map_err(|e| e.to_string())?,
            DenseFormat::Mxfp6 => gptq::quantize_mxfp6_gpu(&w, n, k, self.device)?,
        };
        let c = Arc::new(QuantCache { packed, scales, alpha: Vec::new() });
        self.cache.insert(src.to_string(), c.clone());
        Ok(c)
    }

    fn compute_expert_stack(&mut self, layer: usize, is_gate_up: bool) -> Result<Arc<QuantCache>, String> {
        let key = format!("L{layer}:{}", if is_gate_up { "gu" } else { "dn" });
        if let Some(c) = self.cache.get(&key) {
            return Ok(c.clone());
        }
        let t0 = Instant::now();
        let e_n = self.cfg.text.num_experts;
        let h = self.cfg.text.hidden_size;
        let inter = self.cfg.text.moe_intermediate_size;
        let loader = &self.loader;
        let base = if is_gate_up {
            format!("model.layers.{layer}.mlp.experts.gate_up_proj")
        } else {
            format!("model.layers.{layer}.mlp.experts.down_proj")
        };

        let transfers = if is_gate_up && !self.device.is_cpu() {
            let gram_key = format!("{base}{GRAM_SUFFIX}");
            match self.calib.as_ref().and_then(|m| m.get(&gram_key)) {
                Some(hg) if hg.len() == h * h => Some(gptq::build_transfers(hg, h, GPTQ_DAMP, self.device)?),
                _ => None,
            }
        } else {
            None
        };

        let (n, k) = if is_gate_up { (2 * inter, h) } else { (h, inter) };
        let use_gpu = !self.device.is_cpu();
        let headroom = if transfers.is_some() { GPTQ_ALPHA_HEADROOM } else { 1.0 };

        let deq_all: Result<Vec<(Vec<f32>, f32)>, String> = (0..e_n)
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
                    g.extend_from_slice(&u);
                    Ok(scale_for_nvfp4(&g, headroom))
                } else {
                    let d_name = format!("model.layers.{layer}.mlp.experts.{e}.down_proj.weight");
                    let (d, dn, dk) = dequant_matrix_f32(loader, &d_name)?;
                    if dn != h || dk != inter {
                        return Err(format!("L{layer}E{e} down shape mismatch"));
                    }
                    Ok(scale_for_nvfp4(&d, 1.0))
                }
            })
            .collect();
        let deq_all = deq_all?;

        let p_each = n * k / 2;
        let s_each = nvfp4_scale_bytes(n, k);
        let mut packed = Vec::with_capacity(e_n * p_each);
        let mut scales = Vec::with_capacity(e_n * s_each);
        let mut alpha = Vec::with_capacity(e_n);

        let fallback_imp = self.calib.as_ref().and_then(|m| m.get(&base)).map(|v| v.as_slice());

        if use_gpu {
            for (e, (w_scaled, g)) in deq_all.into_iter().enumerate() {
                let imp_key = format!("{base}#{e}");
                let imp = self
                    .calib
                    .as_ref()
                    .and_then(|m| m.get(&imp_key))
                    .map(|v| v.as_slice())
                    .or(fallback_imp);
                let (p, s) = match &transfers {
                    Some(tr) => gptq::gptq_nvfp4_gpu(&w_scaled, n, k, imp, tr, self.device)?,
                    None => gptq::search_nvfp4_gpu(&w_scaled, n, k, imp, self.device)?,
                };
                packed.extend_from_slice(&p);
                scales.extend_from_slice(&s);
                alpha.push(g);
            }
        } else {
            let per_expert: Result<Vec<(Vec<u8>, Vec<u8>, f32)>, String> = deq_all
                .into_par_iter()
                .map(|(w_scaled, g)| {
                    let (p, s) = quantize_nvfp4_rows(&w_scaled, n, k).map_err(|e| e.to_string())?;
                    Ok((p, s, g))
                })
                .collect();
            for (p, s, g) in per_expert? {
                packed.extend_from_slice(&p);
                scales.extend_from_slice(&s);
                alpha.push(g);
            }
        }

        let tag = if transfers.is_some() {
            "NVFP4+GPTQ"
        } else if use_gpu {
            "NVFP4+search"
        } else {
            "NVFP4"
        };
        eprintln!(
            "[ling32] L{layer:02}/{} {} {tag} ({:.1} MB, {:.1}s)",
            self.cfg.text.num_hidden_layers - 1,
            if is_gate_up { "gate_up" } else { "down   " },
            (packed.len() + scales.len()) as f64 / 1e6,
            t0.elapsed().as_secs_f64()
        );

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
                    .ok_or_else(|| io_err(format!("tensor {src} not found")))?;
                dst.write_all(raw).map_err(synaptix_bundle::Error::Io)
            }
            Item::DenseQuant { src, fmt, part } => {
                let c = self.compute_dense(&src, fmt).map_err(io_err)?;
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

pub fn convert_hf_to_syn(hf_dir: &Path, out_path: &Path) -> Result<(), String> {
    convert_hf_to_syn_with_calib(hf_dir, out_path, None, Device::Cuda(0))
}

pub fn convert_hf_to_syn_with_calib(
    hf_dir: &Path,
    out_path: &Path,
    calib_path: Option<&Path>,
    device: Device,
) -> Result<(), String> {
    convert_hf_to_syn_with_options(hf_dir, out_path, calib_path, false, device)
}

pub fn convert_hf_to_syn_with_options(
    hf_dir: &Path,
    out_path: &Path,
    calib_path: Option<&Path>,
    keep_attn_mxfp8: bool,
    device: Device,
) -> Result<(), String> {
    let cfg_bytes = std::fs::read(hf_dir.join("config.json"))
        .map_err(|e| format!("config.json: {e}"))?;
    let cfg = Ling32Config::from_bytes(&cfg_bytes)?;
    let calib_table = match calib_path {
        Some(p) => {
            let t = calib::load(p).map_err(|e| format!("calib {}: {e}", p.display()))?;
            eprintln!("[ling32] loaded calib: {} ({} entries)", p.display(), t.len());
            Some(t)
        }
        None => None,
    };
    let mut manifest = QuantManifest::default();
    let stream = Ling32Stream::new(hf_dir, &cfg, device, calib_table, keep_attn_mxfp8, &mut manifest)?;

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
    b.write(out_path).map_err(|e| format!("write .syn: {e}"))
}
