//! Конвертер HuggingFace `openai/gpt-oss-120b` (нативный MXFP4 safetensors) → `.syn`-бандл.
//!
//! 1. Эксперты `gate_up_proj_{blocks,scales}` и `down_proj_{blocks,scales}` переупаковываются
//!    без потери точности из HF-раскладки (чётный/нечётный полубайт, чередующиеся строки
//!    `[gate_0, up_0, gate_1, up_1, …]`) в нативный формат `ggml:mxfp4` (1 байт E8M0 + 16 байт
//!    полубайтов `0..16` в младших / `16..32` в старших, строки `[gate_0..gate_{I-1}, up_0..up_{I-1}]`).
//! 2. `gate_up_proj_bias` `[E, 2*I]` так же раскладывается в `[gate | up]` по каждому эксперту.
//! 3. Все плотные веса (`embed_tokens`, `lm_head`, `self_attn.*`, `router.*`, `sinks`, нормы)
//!    копируются байт в байт. Стриминг идёт по одному тензору, пик RAM < 1.5 ГБ.

use std::io::Write;
use std::path::Path;

use rayon::prelude::*;
use synaptix_bundle::cdir::FileTag;
use synaptix_bundle::quant_layout::{self, QuantEntry, QuantManifest, PACKED_SUFFIX};
use synaptix_bundle::stream::{StDtype, StreamTensor, TensorStream};
use synaptix_bundle::{BundleBuilder, CAP_QUANT_WEIGHTS};
use synaptix_core::dtype::DType;
use synaptix_io::weights::WeightLoader;
use synaptix_io::weights::safetensors::{scan_shards, SafetensorsLoader};

use crate::config::GptOssConfig;

/// Переупаковка одного блока из 32 элементов MXFP4:
/// HF: `scale` (E8M0 u8) + `src[16]` (байт `i` содержит элементы `2*i` в lo и `2*i+1` в hi).
/// GGML `Mxfp4`: `dst[0] = scale`, `dst[1 + j]` содержит элемент `j` (0..15) в lo и `j+16` (16..31) в hi.
#[inline]
pub fn repack_mxfp4_block(scale: u8, src: &[u8], dst: &mut [u8]) {
    dst[0] = scale;
    for j in 0..16 {
        let lo_idx = j;
        let hi_idx = j + 16;
        let lo_nib = (src[lo_idx >> 1] >> ((lo_idx & 1) << 2)) & 0x0F;
        let hi_nib = (src[hi_idx >> 1] >> ((hi_idx & 1) << 2)) & 0x0F;
        dst[1 + j] = lo_nib | (hi_nib << 4);
    }
}

fn to_st_dtype(dt: DType) -> Result<StDtype, String> {
    match dt {
        DType::F64 => Ok(StDtype::F64),
        DType::F32 => Ok(StDtype::F32),
        DType::F16 => Ok(StDtype::F16),
        DType::BF16 => Ok(StDtype::BF16),
        DType::I64 => Ok(StDtype::I64),
        DType::I32 => Ok(StDtype::I32),
        DType::U8 => Ok(StDtype::U8),
        o => Err(format!("неподдерживаемый тип тензора в HF safetensors: {o:?}")),
    }
}

enum Item {
    Copy { src: String },
    DeinterleaveBias { src: String, experts: usize, inter: usize, elem_bytes: usize },
    RepackMxfp4 {
        blocks_key: String,
        scales_key: String,
        experts: usize,
        out_dim: usize,
        blocks_per_row: usize,
        deinterleave: bool,
    },
}

struct GptOssStream {
    loader: SafetensorsLoader,
    plan: Vec<StreamTensor>,
    items: Vec<Item>,
}

impl TensorStream for GptOssStream {
    fn plan(&self) -> &[StreamTensor] {
        &self.plan
    }

    fn write_tensor(&mut self, index: usize, w: &mut dyn Write) -> synaptix_bundle::Result<()> {
        let io_err = |msg: String| synaptix_bundle::Error::Io(std::io::Error::other(msg));
        match &self.items[index] {
            Item::Copy { src } => {
                let (bytes, _, _) = self
                    .loader
                    .raw_bytes(src)
                    .ok_or_else(|| io_err(format!("нет тензора {src}")))?;
                w.write_all(bytes)?;
            }
            Item::DeinterleaveBias { src, experts, inter, elem_bytes } => {
                let (bytes, _, _) = self
                    .loader
                    .raw_bytes(src)
                    .ok_or_else(|| io_err(format!("нет тензора {src}")))?;
                let row_bytes = 2 * inter * elem_bytes;
                let mut out = vec![0u8; experts * row_bytes];
                for e in 0..*experts {
                    let s = &bytes[e * row_bytes..(e + 1) * row_bytes];
                    let d = &mut out[e * row_bytes..(e + 1) * row_bytes];
                    for i in 0..*inter {
                        let g_src = (2 * i) * elem_bytes;
                        let u_src = (2 * i + 1) * elem_bytes;
                        let g_dst = i * elem_bytes;
                        let u_dst = (*inter + i) * elem_bytes;
                        d[g_dst..g_dst + elem_bytes].copy_from_slice(&s[g_src..g_src + elem_bytes]);
                        d[u_dst..u_dst + elem_bytes].copy_from_slice(&s[u_src..u_src + elem_bytes]);
                    }
                }
                w.write_all(&out)?;
            }
            Item::RepackMxfp4 { blocks_key, scales_key, experts, out_dim, blocks_per_row, deinterleave } => {
                let (blk_bytes, _, _) = self
                    .loader
                    .raw_bytes(blocks_key)
                    .ok_or_else(|| io_err(format!("нет тензора {blocks_key}")))?;
                let (scl_bytes, _, _) = self
                    .loader
                    .raw_bytes(scales_key)
                    .ok_or_else(|| io_err(format!("нет тензора {scales_key}")))?;
                let dst_row_bytes = blocks_per_row * 17;
                let src_row_blk = blocks_per_row * 16;
                let src_row_scl = *blocks_per_row;
                let expert_dst_bytes = out_dim * dst_row_bytes;
                let half_out = out_dim / 2;

                // Конвертируем по одному эксперту (128 итераций, пик RAM ~8.8 МБ/поток).
                // Для скорости считаем пачками по 16 экспертов параллельно через rayon.
                let chunk_e = 16usize;
                for e0 in (0..*experts).step_by(chunk_e) {
                    let e1 = (e0 + chunk_e).min(*experts);
                    let mut buf = vec![0u8; (e1 - e0) * expert_dst_bytes];
                    buf.par_chunks_mut(expert_dst_bytes)
                        .enumerate()
                        .for_each(|(di, edst)| {
                            let e = e0 + di;
                            let e_blk_base = e * out_dim * src_row_blk;
                            let e_scl_base = e * out_dim * src_row_scl;
                            for r in 0..*out_dim {
                                let src_r = if *deinterleave {
                                    if r < half_out { 2 * r } else { 2 * (r - half_out) + 1 }
                                } else {
                                    r
                                };
                                let rb = &blk_bytes[e_blk_base + src_r * src_row_blk..e_blk_base + (src_r + 1) * src_row_blk];
                                let rs = &scl_bytes[e_scl_base + src_r * src_row_scl..e_scl_base + (src_r + 1) * src_row_scl];
                                let rd = &mut edst[r * dst_row_bytes..(r + 1) * dst_row_bytes];
                                for b in 0..*blocks_per_row {
                                    repack_mxfp4_block(rs[b], &rb[b * 16..(b + 1) * 16], &mut rd[b * 17..(b + 1) * 17]);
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

/// Упаковать каталог HF `openai/gpt-oss-120b` (или `20b`) в `.syn`-бандл с нативным `ggml:mxfp4`.
pub fn convert_hf_to_syn(
    hf_dir: &Path,
    out_syn: &Path,
    bundle_id: &str,
    progress: Option<synaptix_bundle::ProgressCallback>,
) -> Result<(), String> {
    let cfg_bytes = std::fs::read(hf_dir.join("config.json"))
        .map_err(|e| format!("config.json: {e}"))?;
    let cfg = GptOssConfig::from_bytes(&cfg_bytes)?;
    let shards = scan_shards(hf_dir).map_err(|e| format!("scan_shards: {e}"))?;
    if shards.is_empty() {
        return Err(format!("нет .safetensors в {}", hf_dir.display()));
    }
    let loader = SafetensorsLoader::open_sharded(&shards)
        .map_err(|e| format!("open_sharded: {e}"))?;

    let mut plan = Vec::new();
    let mut items = Vec::new();
    let mut manifest = QuantManifest::new();

    let mut names: Vec<String> = loader.names().into_iter().map(str::to_string).collect();
    names.sort();

    for name in &names {
        if name.ends_with("_blocks") || name.ends_with("_scales") {
            continue;
        }
        let (_, dt, shape) = loader
            .raw_bytes(name)
            .ok_or_else(|| format!("нет метаданных {name}"))?;
        let st_dt = to_st_dtype(dt)?;
        if name.ends_with(".mlp.experts.gate_up_proj_bias") {
            if shape.len() != 2 || shape[0] != cfg.num_local_experts || shape[1] != 2 * cfg.intermediate_size {
                return Err(format!("{name}: неожиданная форма {shape:?}"));
            }
            plan.push(StreamTensor { name: name.clone(), dtype: st_dt, shape: shape.to_vec() });
            items.push(Item::DeinterleaveBias {
                src: name.clone(),
                experts: cfg.num_local_experts,
                inter: cfg.intermediate_size,
                elem_bytes: st_dt.size(),
            });
        } else {
            plan.push(StreamTensor { name: name.clone(), dtype: st_dt, shape: shape.to_vec() });
            items.push(Item::Copy { src: name.clone() });
        }
    }

    // Эксперты MXFP4 всех слоёв: gate_up_proj и down_proj.
    let e = cfg.num_local_experts;
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    if h % 32 != 0 || inter % 32 != 0 {
        return Err(format!("gpt_oss: hidden={h} и inter={inter} должны делиться на 32"));
    }
    for l in 0..cfg.num_hidden_layers {
        let base = format!("model.layers.{l}.mlp.experts");
        // gate_up_proj: [E, 2*inter, h]
        let gu_name = format!("{base}.gate_up_proj");
        let gu_blocks = format!("{gu_name}_blocks");
        let gu_scales = format!("{gu_name}_scales");
        let gu_bpr = h / 32;
        plan.push(StreamTensor {
            name: format!("{gu_name}{PACKED_SUFFIX}"),
            dtype: StDtype::U8,
            shape: vec![e, 2 * inter, gu_bpr * 17],
        });
        items.push(Item::RepackMxfp4 {
            blocks_key: gu_blocks,
            scales_key: gu_scales,
            experts: e,
            out_dim: 2 * inter,
            blocks_per_row: gu_bpr,
            deinterleave: true,
        });
        manifest.tensors.insert(
            gu_name,
            QuantEntry { format: "ggml:mxfp4".into(), shape: vec![e, 2 * inter, h] },
        );

        // down_proj: [E, h, inter]
        let dn_name = format!("{base}.down_proj");
        let dn_blocks = format!("{dn_name}_blocks");
        let dn_scales = format!("{dn_name}_scales");
        let dn_bpr = inter / 32;
        plan.push(StreamTensor {
            name: format!("{dn_name}{PACKED_SUFFIX}"),
            dtype: StDtype::U8,
            shape: vec![e, h, dn_bpr * 17],
        });
        items.push(Item::RepackMxfp4 {
            blocks_key: dn_blocks,
            scales_key: dn_scales,
            experts: e,
            out_dim: h,
            blocks_per_row: dn_bpr,
            deinterleave: false,
        });
        manifest.tensors.insert(
            dn_name,
            QuantEntry { format: "ggml:mxfp4".into(), shape: vec![e, h, inter] },
        );
    }

    let manifest_bytes = serde_json::to_vec_pretty(&manifest)
        .map_err(|e| format!("quant_manifest: {e}"))?;

    let stream = GptOssStream { loader, plan, items };
    let mut b = BundleBuilder::new(bundle_id, "1.0.0")
        .arch("gpt_oss")
        .require_capability(CAP_QUANT_WEIGHTS)
        .add_tensor_stream("main", Box::new(stream))
        .add_file_bytes(quant_layout::MANIFEST_NAME, manifest_bytes, FileTag::Inference)
        .map_err(|e| format!("manifest: {e}"))?;

    for fname in [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "generation_config.json",
        "special_tokens_map.json",
    ] {
        let p = hf_dir.join(fname);
        if p.is_file() {
            b = b.add_file_path(fname, p, FileTag::Inference)
                .map_err(|e| format!("{fname}: {e}"))?;
        }
    }
    if let Some(cb) = progress {
        b = b.with_progress(cb);
    }
    b.write(out_syn).map_err(|e| format!("write .syn: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use synaptix_core::quant::ggml::GgmlType;
    use synaptix_core::quant::ggml_dequant::dequantize;

    #[test]
    fn repack_mxfp4_matches_hf_fp4_values() {
        const FP4: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        // HF block: 32 elements packed as 16 bytes (even in lo, odd in hi), scale=129 (2^2 = 4.0)
        let scale: u8 = 129;
        let mut src = [0u8; 16];
        for i in 0..16 {
            let lo = (i * 2) as u8 & 0x0F;
            let hi = (i * 2 + 1) as u8 & 0x0F;
            src[i] = lo | (hi << 4);
        }
        let mut dst = [0u8; 17];
        repack_mxfp4_block(scale, &src, &mut dst);
        let mut out = [0f32; 32];
        dequantize(GgmlType::Mxfp4, &dst, 32, &mut out).unwrap();
        for k in 0..32 {
            let expected = FP4[k & 0x0F] * 4.0;
            assert!((out[k] - expected).abs() < 1e-6, "k={k}: got {} expected {}", out[k], expected);
        }
    }
}
