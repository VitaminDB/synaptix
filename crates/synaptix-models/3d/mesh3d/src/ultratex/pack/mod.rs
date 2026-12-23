use crate::error::{Mesh3dError, Result};
use safetensors::SafeTensors;
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use synaptix_bundle::quant_layout::{QuantManifest, MANIFEST_NAME};
use synaptix_bundle::stream::{StDtype, StreamTensor, TensorStream};
use synaptix_bundle::{Bundle, BundleBuilder, ChunkType, FileTag, CAP_QUANT_WEIGHTS};

fn st_dtype(dt: safetensors::Dtype) -> Result<StDtype> {
    Ok(match dt {
        safetensors::Dtype::F64 => StDtype::F64,
        safetensors::Dtype::F32 => StDtype::F32,
        safetensors::Dtype::F16 => StDtype::F16,
        safetensors::Dtype::BF16 => StDtype::BF16,
        safetensors::Dtype::I64 => StDtype::I64,
        safetensors::Dtype::I32 => StDtype::I32,
        safetensors::Dtype::I16 => StDtype::I16,
        safetensors::Dtype::I8 => StDtype::I8,
        safetensors::Dtype::U8 => StDtype::U8,
        safetensors::Dtype::BOOL => StDtype::Bool,
        other => {
            return Err(Mesh3dError::Safetensors(format!(
                "unsupported safetensors dtype: {other:?}"
            )))
        }
    })
}

fn parse_dtype_str(s: &str) -> Result<StDtype> {
    Ok(match s {
        "F64" => StDtype::F64,
        "F32" => StDtype::F32,
        "F16" => StDtype::F16,
        "BF16" => StDtype::BF16,
        "I64" => StDtype::I64,
        "I32" => StDtype::I32,
        "I16" => StDtype::I16,
        "I8" => StDtype::I8,
        "U8" => StDtype::U8,
        "BOOL" => StDtype::Bool,
        other => {
            return Err(Mesh3dError::Safetensors(format!(
                "unsupported dtype string: {other}"
            )))
        }
    })
}

struct FileTensorLoc {
    dtype: StDtype,
    shape: Vec<usize>,
    abs_start: u64,
    nbytes: u64,
}

fn read_safetensors_index(path: &Path) -> Result<HashMap<String, FileTensorLoc>> {
    let mut f = File::open(path)?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf);
    let data_base = 8 + header_len;
    let mut hdr = vec![0u8; header_len as usize];
    f.read_exact(&mut hdr)?;
    let root: serde_json::Value =
        serde_json::from_slice(&hdr).map_err(|e| Mesh3dError::Config(e.to_string()))?;
    let obj = root
        .as_object()
        .ok_or_else(|| Mesh3dError::Safetensors("safetensors header is not an object".into()))?;
    let mut map = HashMap::with_capacity(obj.len());
    for (k, v) in obj {
        if k == "__metadata__" {
            continue;
        }
        let dtype_s = v
            .get("dtype")
            .and_then(|x| x.as_str())
            .ok_or_else(|| Mesh3dError::Safetensors(format!("missing dtype for {k}")))?;
        let shape: Vec<usize> = v
            .get("shape")
            .and_then(|x| x.as_array())
            .ok_or_else(|| Mesh3dError::Safetensors(format!("missing shape for {k}")))?
            .iter()
            .filter_map(|x| x.as_u64().map(|u| u as usize))
            .collect();
        let offs = v
            .get("data_offsets")
            .and_then(|x| x.as_array())
            .ok_or_else(|| Mesh3dError::Safetensors(format!("missing offsets for {k}")))?;
        let s0 = offs[0].as_u64().unwrap_or(0);
        let s1 = offs[1].as_u64().unwrap_or(0);
        map.insert(
            k.clone(),
            FileTensorLoc {
                dtype: parse_dtype_str(dtype_s)?,
                shape,
                abs_start: data_base + s0,
                nbytes: s1 - s0,
            },
        );
    }
    Ok(map)
}

fn stream_copy_range(
    file: &mut File,
    abs_start: u64,
    nbytes: u64,
    w: &mut dyn Write,
) -> synaptix_bundle::Result<()> {
    file.seek(SeekFrom::Start(abs_start))?;
    let mut rem = nbytes;
    let mut buf = vec![0u8; (4 * 1024 * 1024).min(nbytes as usize).max(4096)];
    while rem > 0 {
        let take = (buf.len() as u64).min(rem) as usize;
        file.read_exact(&mut buf[..take])?;
        w.write_all(&buf[..take])?;
        rem -= take as u64;
    }
    Ok(())
}

enum FileWriteOp {
    Copy { abs_start: u64, nbytes: u64 },
    SwapHalves { abs_start: u64, nbytes: u64 },
}

struct FileMappedStream {
    path: PathBuf,
    file: Option<File>,
    plan: Vec<StreamTensor>,
    ops: Vec<FileWriteOp>,
}

impl FileMappedStream {
    fn open_file(&mut self) -> synaptix_bundle::Result<&mut File> {
        if self.file.is_none() {
            self.file = Some(File::open(&self.path)?);
        }
        Ok(self.file.as_mut().unwrap())
    }
}

impl TensorStream for FileMappedStream {
    fn plan(&self) -> &[StreamTensor] {
        &self.plan
    }

    fn write_tensor(&mut self, index: usize, w: &mut dyn Write) -> synaptix_bundle::Result<()> {
        let op = match &self.ops[index] {
            FileWriteOp::Copy { abs_start, nbytes } => (*abs_start, *nbytes, false),
            FileWriteOp::SwapHalves { abs_start, nbytes } => (*abs_start, *nbytes, true),
        };
        let file = self.open_file()?;
        if !op.2 {
            stream_copy_range(file, op.0, op.1, w)
        } else {
            let half = op.1 / 2;
            stream_copy_range(file, op.0 + half, half, w)?;
            stream_copy_range(file, op.0, half, w)
        }
    }
}

fn build_bfl_transformer_stream(path: &Path) -> Result<Box<dyn TensorStream>> {
    let idx = read_safetensors_index(path)?;
    let mut plan = Vec::with_capacity(idx.len() + 32);
    let mut ops = Vec::with_capacity(idx.len() + 32);

    let mut keys: Vec<String> = idx.keys().cloned().collect();
    keys.sort();

    for k in keys {
        let loc = &idx[&k];
        if k == "final_layer.adaLN_modulation.1.weight" {
            plan.push(StreamTensor {
                name: "norm_out.linear.weight".into(),
                dtype: loc.dtype,
                shape: loc.shape.clone(),
            });
            ops.push(FileWriteOp::SwapHalves {
                abs_start: loc.abs_start,
                nbytes: loc.nbytes,
            });
            continue;
        }
        if let Some(rest) = k.strip_prefix("double_blocks.") {
            let mut parts = rest.splitn(2, '.');
            let bi = parts.next().unwrap();
            let sub = parts.next().unwrap_or("");
            let p = format!("transformer_blocks.{bi}");
            match sub {
                "img_attn.qkv.weight" | "txt_attn.qkv.weight" => {
                    let names = if sub.starts_with("img_") {
                        [
                            format!("{p}.attn.to_q.weight"),
                            format!("{p}.attn.to_k.weight"),
                            format!("{p}.attn.to_v.weight"),
                        ]
                    } else {
                        [
                            format!("{p}.attn.add_q_proj.weight"),
                            format!("{p}.attn.add_k_proj.weight"),
                            format!("{p}.attn.add_v_proj.weight"),
                        ]
                    };
                    let mut sh = loc.shape.clone();
                    sh[0] /= 3;
                    let third = loc.nbytes / 3;
                    for (j, name) in names.into_iter().enumerate() {
                        plan.push(StreamTensor {
                            name,
                            dtype: loc.dtype,
                            shape: sh.clone(),
                        });
                        ops.push(FileWriteOp::Copy {
                            abs_start: loc.abs_start + j as u64 * third,
                            nbytes: third,
                        });
                    }
                    continue;
                }
                _ => {
                    let mapped = match sub {
                        "img_attn.proj.weight" => format!("{p}.attn.to_out.0.weight"),
                        "img_attn.norm.query_norm.scale" => format!("{p}.attn.norm_q.weight"),
                        "img_attn.norm.key_norm.scale" => format!("{p}.attn.norm_k.weight"),
                        "txt_attn.proj.weight" => format!("{p}.attn.to_add_out.weight"),
                        "txt_attn.norm.query_norm.scale" => format!("{p}.attn.norm_added_q.weight"),
                        "txt_attn.norm.key_norm.scale" => format!("{p}.attn.norm_added_k.weight"),
                        "img_mlp.0.weight" => format!("{p}.ff.linear_in.weight"),
                        "img_mlp.2.weight" => format!("{p}.ff.linear_out.weight"),
                        "txt_mlp.0.weight" => format!("{p}.ff_context.linear_in.weight"),
                        "txt_mlp.2.weight" => format!("{p}.ff_context.linear_out.weight"),
                        other => {
                            return Err(Mesh3dError::Config(format!(
                                "unmapped BFL double_blocks key: {other}"
                            )))
                        }
                    };
                    plan.push(StreamTensor {
                        name: mapped,
                        dtype: loc.dtype,
                        shape: loc.shape.clone(),
                    });
                    ops.push(FileWriteOp::Copy {
                        abs_start: loc.abs_start,
                        nbytes: loc.nbytes,
                    });
                    continue;
                }
            }
        }
        if let Some(rest) = k.strip_prefix("single_blocks.") {
            let mut parts = rest.splitn(2, '.');
            let bi = parts.next().unwrap();
            let sub = parts.next().unwrap_or("");
            let p = format!("single_transformer_blocks.{bi}.attn");
            let mapped = match sub {
                "linear1.weight" => format!("{p}.to_qkv_mlp_proj.weight"),
                "linear2.weight" => format!("{p}.to_out.weight"),
                "norm.query_norm.scale" => format!("{p}.norm_q.weight"),
                "norm.key_norm.scale" => format!("{p}.norm_k.weight"),
                other => {
                    return Err(Mesh3dError::Config(format!(
                        "unmapped BFL single_blocks key: {other}"
                    )))
                }
            };
            plan.push(StreamTensor {
                name: mapped,
                dtype: loc.dtype,
                shape: loc.shape.clone(),
            });
            ops.push(FileWriteOp::Copy {
                abs_start: loc.abs_start,
                nbytes: loc.nbytes,
            });
            continue;
        }
        let mapped = match k.as_str() {
            "img_in.weight" => "x_embedder.weight",
            "txt_in.weight" => "context_embedder.weight",
            "time_in.in_layer.weight" => "time_guidance_embed.timestep_embedder.linear_1.weight",
            "time_in.out_layer.weight" => "time_guidance_embed.timestep_embedder.linear_2.weight",
            "double_stream_modulation_img.lin.weight" => "double_stream_modulation_img.linear.weight",
            "double_stream_modulation_txt.lin.weight" => "double_stream_modulation_txt.linear.weight",
            "single_stream_modulation.lin.weight" => "single_stream_modulation.linear.weight",
            "final_layer.linear.weight" => "proj_out.weight",
            other => {
                return Err(Mesh3dError::Config(format!(
                    "unmapped BFL top-level key: {other}"
                )))
            }
        };
        plan.push(StreamTensor {
            name: mapped.into(),
            dtype: loc.dtype,
            shape: loc.shape.clone(),
        });
        ops.push(FileWriteOp::Copy {
            abs_start: loc.abs_start,
            nbytes: loc.nbytes,
        });
    }

    Ok(Box::new(FileMappedStream {
        path: path.to_path_buf(),
        file: None,
        plan,
        ops,
    }))
}

fn build_bfl_lora_stream(path: &Path) -> Result<Box<dyn TensorStream>> {
    let idx = read_safetensors_index(path)?;
    let mut plan = Vec::with_capacity(idx.len() + 64);
    let mut ops = Vec::with_capacity(idx.len() + 64);

    let mut keys: Vec<String> = idx.keys().cloned().collect();
    keys.sort();

    for k in keys {
        let loc = &idx[&k];
        let trimmed = k.strip_prefix("base_model.model.").unwrap_or(&k);
        let (mod_path, kind) = if let Some(s) = trimmed.strip_suffix(".lora_A.default.weight") {
            (s, "lora_A.weight")
        } else if let Some(s) = trimmed.strip_suffix(".lora_B.default.weight") {
            (s, "lora_B.weight")
        } else if let Some(s) = trimmed.strip_suffix(".lora_A.weight") {
            (s, "lora_A.weight")
        } else if let Some(s) = trimmed.strip_suffix(".lora_B.weight") {
            (s, "lora_B.weight")
        } else {
            return Err(Mesh3dError::Config(format!("unmapped LoRA key: {k}")));
        };

        if let Some(rest) = mod_path.strip_prefix("double_blocks.") {
            let mut parts = rest.splitn(2, '.');
            let bi = parts.next().unwrap();
            let sub = parts.next().unwrap_or("");
            let p = format!("transformer_blocks.{bi}.attn");
            match sub {
                "img_attn.qkv" | "txt_attn.qkv" => {
                    let targets = if sub.starts_with("img_") {
                        [
                            format!("{p}.to_q.{kind}"),
                            format!("{p}.to_k.{kind}"),
                            format!("{p}.to_v.{kind}"),
                        ]
                    } else {
                        [
                            format!("{p}.add_q_proj.{kind}"),
                            format!("{p}.add_k_proj.{kind}"),
                            format!("{p}.add_v_proj.{kind}"),
                        ]
                    };
                    if kind == "lora_A.weight" {
                        for name in targets {
                            plan.push(StreamTensor {
                                name,
                                dtype: loc.dtype,
                                shape: loc.shape.clone(),
                            });
                            ops.push(FileWriteOp::Copy {
                                abs_start: loc.abs_start,
                                nbytes: loc.nbytes,
                            });
                        }
                    } else {
                        let mut sh = loc.shape.clone();
                        sh[0] /= 3;
                        let third = loc.nbytes / 3;
                        for (j, name) in targets.into_iter().enumerate() {
                            plan.push(StreamTensor {
                                name,
                                dtype: loc.dtype,
                                shape: sh.clone(),
                            });
                            ops.push(FileWriteOp::Copy {
                                abs_start: loc.abs_start + j as u64 * third,
                                nbytes: third,
                            });
                        }
                    }
                }
                "img_attn.proj" => {
                    plan.push(StreamTensor {
                        name: format!("{p}.to_out.0.{kind}"),
                        dtype: loc.dtype,
                        shape: loc.shape.clone(),
                    });
                    ops.push(FileWriteOp::Copy {
                        abs_start: loc.abs_start,
                        nbytes: loc.nbytes,
                    });
                }
                "txt_attn.proj" => {
                    plan.push(StreamTensor {
                        name: format!("{p}.to_add_out.{kind}"),
                        dtype: loc.dtype,
                        shape: loc.shape.clone(),
                    });
                    ops.push(FileWriteOp::Copy {
                        abs_start: loc.abs_start,
                        nbytes: loc.nbytes,
                    });
                }
                other => {
                    return Err(Mesh3dError::Config(format!(
                        "unmapped double LoRA module: {other}"
                    )))
                }
            }
        } else if let Some(rest) = mod_path.strip_prefix("single_blocks.") {
            let mut parts = rest.splitn(2, '.');
            let bi = parts.next().unwrap();
            let sub = parts.next().unwrap_or("");
            let p = format!("single_transformer_blocks.{bi}.attn");
            let mapped = match sub {
                "linear1" => format!("{p}.to_qkv_mlp_proj.{kind}"),
                "linear2" => format!("{p}.to_out.{kind}"),
                other => {
                    return Err(Mesh3dError::Config(format!(
                        "unmapped single LoRA module: {other}"
                    )))
                }
            };
            plan.push(StreamTensor {
                name: mapped,
                dtype: loc.dtype,
                shape: loc.shape.clone(),
            });
            ops.push(FileWriteOp::Copy {
                abs_start: loc.abs_start,
                nbytes: loc.nbytes,
            });
        } else {
            return Err(Mesh3dError::Config(format!(
                "unmapped LoRA module path: {mod_path}"
            )));
        }
    }

    Ok(Box::new(FileMappedStream {
        path: path.to_path_buf(),
        file: None,
        plan,
        ops,
    }))
}

struct BundleCopyStream {
    bundle: Arc<Bundle>,
    component: String,
    plan: Vec<StreamTensor>,
    meta: Option<BTreeMap<String, String>>,
}

impl BundleCopyStream {
    fn new(bundle: Arc<Bundle>, component: &str) -> Result<Self> {
        let (slice, _) = bundle.tensors_slice_for(component)?;
        let (_, header_meta) = SafeTensors::read_metadata(slice)
            .map_err(|e| Mesh3dError::Safetensors(e.to_string()))?;
        let meta = header_meta
            .metadata()
            .as_ref()
            .map(|m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect());
        let st = SafeTensors::deserialize(slice)
            .map_err(|e| Mesh3dError::Safetensors(e.to_string()))?;
        let mut names: Vec<String> = st.names().into_iter().map(str::to_string).collect();
        names.sort();
        let mut plan = Vec::with_capacity(names.len());
        for name in names {
            let tv = st
                .tensor(&name)
                .map_err(|e| Mesh3dError::Safetensors(e.to_string()))?;
            plan.push(StreamTensor {
                name,
                dtype: st_dtype(tv.dtype())?,
                shape: tv.shape().to_vec(),
            });
        }
        Ok(Self {
            bundle,
            component: component.to_string(),
            plan,
            meta,
        })
    }
}

impl TensorStream for BundleCopyStream {
    fn plan(&self) -> &[StreamTensor] {
        &self.plan
    }

    fn metadata(&self) -> Option<&BTreeMap<String, String>> {
        self.meta.as_ref()
    }

    fn write_tensor(&mut self, index: usize, w: &mut dyn Write) -> synaptix_bundle::Result<()> {
        let (slice, _) = self.bundle.tensors_slice_for(&self.component)?;
        let st = SafeTensors::deserialize(slice)
            .map_err(|e| synaptix_bundle::Error::Safetensors(e.to_string()))?;
        let tv = st
            .tensor(&self.plan[index].name)
            .map_err(|e| synaptix_bundle::Error::Safetensors(e.to_string()))?;
        w.write_all(tv.data())?;
        Ok(())
    }
}

enum VaeSrc {
    BaseBundle(String),
    DecoderFile { abs_start: u64, nbytes: u64 },
}

struct MergedVaeStream {
    bundle: Arc<Bundle>,
    dec_path: PathBuf,
    dec_file: Option<File>,
    plan: Vec<StreamTensor>,
    srcs: Vec<VaeSrc>,
}

fn map_bfl_vae_decoder_key(k: &str, shape: &[usize]) -> Result<(String, Vec<usize>)> {
    if k == "post_quant_conv.weight" || k == "post_quant_conv.bias" {
        return Ok((k.to_string(), shape.to_vec()));
    }
    if k == "conv_in.weight" || k == "conv_in.bias" {
        return Ok((format!("decoder.{k}"), shape.to_vec()));
    }
    if k == "conv_out.weight" || k == "conv_out.bias" {
        return Ok((format!("decoder.{k}"), shape.to_vec()));
    }
    if let Some(sfx) = k.strip_prefix("norm_out.") {
        return Ok((format!("decoder.conv_norm_out.{sfx}"), shape.to_vec()));
    }
    if let Some(rest) = k.strip_prefix("mid.block_1.") {
        return Ok((format!("decoder.mid_block.resnets.0.{rest}"), shape.to_vec()));
    }
    if let Some(rest) = k.strip_prefix("mid.block_2.") {
        return Ok((format!("decoder.mid_block.resnets.1.{rest}"), shape.to_vec()));
    }
    if let Some(rest) = k.strip_prefix("mid.attn_1.") {
        let (dst, squeeze) = if let Some(s) = rest.strip_prefix("norm.") {
            (format!("decoder.mid_block.attentions.0.group_norm.{s}"), false)
        } else if let Some(s) = rest.strip_prefix("q.") {
            (format!("decoder.mid_block.attentions.0.to_q.{s}"), s == "weight")
        } else if let Some(s) = rest.strip_prefix("k.") {
            (format!("decoder.mid_block.attentions.0.to_k.{s}"), s == "weight")
        } else if let Some(s) = rest.strip_prefix("v.") {
            (format!("decoder.mid_block.attentions.0.to_v.{s}"), s == "weight")
        } else if let Some(s) = rest.strip_prefix("proj_out.") {
            (
                format!("decoder.mid_block.attentions.0.to_out.0.{s}"),
                s == "weight",
            )
        } else {
            return Err(Mesh3dError::Config(format!("unmapped VAE mid attn key: {k}")));
        };
        let out_shape = if squeeze && shape.len() == 4 && shape[2] == 1 && shape[3] == 1 {
            vec![shape[0], shape[1]]
        } else {
            shape.to_vec()
        };
        return Ok((dst, out_shape));
    }
    if let Some(rest) = k.strip_prefix("up.") {
        let mut parts = rest.splitn(2, '.');
        let idx: usize = parts
            .next()
            .unwrap()
            .parse()
            .map_err(|_| Mesh3dError::Config(format!("bad VAE up idx: {k}")))?;
        let rev = 3usize
            .checked_sub(idx)
            .ok_or_else(|| Mesh3dError::Config(format!("VAE up idx > 3: {k}")))?;
        let sub = parts.next().unwrap_or("");
        if let Some(ups) = sub.strip_prefix("upsample.conv.") {
            return Ok((
                format!("decoder.up_blocks.{rev}.upsamplers.0.conv.{ups}"),
                shape.to_vec(),
            ));
        }
        if let Some(brest) = sub.strip_prefix("block.") {
            let mut bp = brest.splitn(2, '.');
            let r = bp.next().unwrap();
            let field = bp.next().unwrap_or("");
            let renamed = if let Some(s) = field.strip_prefix("nin_shortcut.") {
                format!("conv_shortcut.{s}")
            } else {
                field.to_string()
            };
            return Ok((
                format!("decoder.up_blocks.{rev}.resnets.{r}.{renamed}"),
                shape.to_vec(),
            ));
        }
    }
    Err(Mesh3dError::Config(format!("unmapped VAE decoder key: {k}")))
}

impl MergedVaeStream {
    fn new(bundle: Arc<Bundle>, dec_path: &Path) -> Result<Self> {
        let mut plan = Vec::new();
        let mut srcs = Vec::new();

        {
            let (slice, _) = bundle.tensors_slice_for("vae")?;
            let st = SafeTensors::deserialize(slice)
                .map_err(|e| Mesh3dError::Safetensors(e.to_string()))?;
            let mut names: Vec<String> = st.names().into_iter().map(str::to_string).collect();
            names.sort();
            for name in names {
                if name.starts_with("decoder.") || name.starts_with("post_quant_conv.") {
                    continue;
                }
                let tv = st
                    .tensor(&name)
                    .map_err(|e| Mesh3dError::Safetensors(e.to_string()))?;
                plan.push(StreamTensor {
                    name: name.clone(),
                    dtype: st_dtype(tv.dtype())?,
                    shape: tv.shape().to_vec(),
                });
                srcs.push(VaeSrc::BaseBundle(name));
            }
        }

        let dec_idx = read_safetensors_index(dec_path)?;
        let mut dkeys: Vec<String> = dec_idx.keys().cloned().collect();
        dkeys.sort();
        for dk in dkeys {
            let loc = &dec_idx[&dk];
            let (mapped, shape) = map_bfl_vae_decoder_key(&dk, &loc.shape)?;
            plan.push(StreamTensor {
                name: mapped,
                dtype: loc.dtype,
                shape,
            });
            srcs.push(VaeSrc::DecoderFile {
                abs_start: loc.abs_start,
                nbytes: loc.nbytes,
            });
        }

        Ok(Self {
            bundle,
            dec_path: dec_path.to_path_buf(),
            dec_file: None,
            plan,
            srcs,
        })
    }
}

impl TensorStream for MergedVaeStream {
    fn plan(&self) -> &[StreamTensor] {
        &self.plan
    }

    fn write_tensor(&mut self, index: usize, w: &mut dyn Write) -> synaptix_bundle::Result<()> {
        match &self.srcs[index] {
            VaeSrc::BaseBundle(name) => {
                let (slice, _) = self.bundle.tensors_slice_for("vae")?;
                let st = SafeTensors::deserialize(slice)
                    .map_err(|e| synaptix_bundle::Error::Safetensors(e.to_string()))?;
                let tv = st
                    .tensor(name)
                    .map_err(|e| synaptix_bundle::Error::Safetensors(e.to_string()))?;
                w.write_all(tv.data())?;
                Ok(())
            }
            VaeSrc::DecoderFile { abs_start, nbytes } => {
                let (start, len) = (*abs_start, *nbytes);
                if self.dec_file.is_none() {
                    self.dec_file = Some(File::open(&self.dec_path)?);
                }
                stream_copy_range(self.dec_file.as_mut().unwrap(), start, len, w)
            }
        }
    }
}

pub fn pack_ultratex(raw_dir: &Path, base_flux2_syn: &Path, out_syn: &Path) -> Result<()> {
    let base_bundle = Arc::new(Bundle::open(base_flux2_syn)?);

    let base_dit = raw_dir.join("base_flux2/flux-2-klein-base-9b.safetensors");
    let base_index = raw_dir.join("base_flux2/model_index.json");
    let base_tr_cfg = raw_dir.join("base_flux2/transformer/config.json");
    let lora_albedo = raw_dir.join("flux2/lora/dit_lora.safetensors");
    let lora_mr = raw_dir.join("flux2_mr/lora/dit_lora.safetensors");
    let dec_st = raw_dir.join("flux2/decoder.safetensors");

    for req in [
        &base_dit,
        &base_index,
        &base_tr_cfg,
        &lora_albedo,
        &lora_mr,
        &dec_st,
    ] {
        if !req.is_file() {
            return Err(Mesh3dError::Config(format!(
                "missing UltraTex source file: {}",
                req.display()
            )));
        }
    }

    let mut b = BundleBuilder::new("ultratex-2k", "1.0.0")
        .arch("ultratex-flux2")
        .purpose("mesh2pbr-2k")
        .with_blake3(true)
        .add_file_path("model_index.json", &base_index, FileTag::Inference)?
        .add_file_path("transformer/config.json", &base_tr_cfg, FileTag::Inference)?;

    for entry in base_bundle.cdir().entries.iter() {
        if !entry.is_alive() || !matches!(entry.kind_typed(), ChunkType::File) {
            continue;
        }
        let name = entry.name.as_str();
        if name == "model_index.json"
            || name == "transformer/config.json"
            || name == MANIFEST_NAME
        {
            continue;
        }
        let bytes = base_bundle.read_file(name)?.into_owned();
        b = b.add_file_bytes(name, bytes, FileTag::Inference)?;
    }

    if let Some(mut qm) = QuantManifest::read_from(&base_bundle) {
        let (te_slice, _) = base_bundle.tensors_slice_for("text_encoder")?;
        let te_st = SafeTensors::deserialize(te_slice)
            .map_err(|e| Mesh3dError::Safetensors(e.to_string()))?;
        let packed_sfx = qm.packed_suffix.clone();
        qm.tensors
            .retain(|k, _| te_st.tensor(&format!("{k}{packed_sfx}")).is_ok());
        if !qm.is_empty() {
            let bytes =
                serde_json::to_vec_pretty(&qm).map_err(|e| Mesh3dError::Config(e.to_string()))?;
            b = b
                .require_capability(CAP_QUANT_WEIGHTS)
                .add_file_bytes(MANIFEST_NAME, bytes, FileTag::Inference)?;
        }
    }

    b = b
        .add_tensor_stream("transformer", build_bfl_transformer_stream(&base_dit)?)
        .add_tensor_stream("lora_albedo", build_bfl_lora_stream(&lora_albedo)?)
        .add_tensor_stream("lora_mr", build_bfl_lora_stream(&lora_mr)?)
        .add_tensor_stream("vae", Box::new(MergedVaeStream::new(base_bundle.clone(), &dec_st)?))
        .add_tensor_stream(
            "text_encoder",
            Box::new(BundleCopyStream::new(base_bundle.clone(), "text_encoder")?),
        );

    b.write(out_syn)?;
    Ok(())
}
