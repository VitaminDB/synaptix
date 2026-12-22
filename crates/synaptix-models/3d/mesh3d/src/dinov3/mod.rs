use crate::error::{Mesh3dError, Result};
use image::{imageops::FilterType, RgbImage};
use safetensors::SafeTensors;
use serde::Deserialize;
use std::collections::HashMap;
use synaptix_bundle::Bundle;
use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;
use synaptix_ops::{
    activation::{gelu_exact, silu},
    attention::softmax_dim,
    conv::conv2d,
    norm::layer_norm,
};

#[derive(Clone, Debug, Deserialize)]
pub struct DinoV3Config {
    #[serde(default = "default_hidden")]
    pub hidden_size: usize,
    #[serde(default = "default_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_patch")]
    pub patch_size: usize,
    #[serde(default = "default_reg")]
    pub num_register_tokens: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
}

fn default_hidden() -> usize {
    1024
}
fn default_layers() -> usize {
    24
}
fn default_heads() -> usize {
    16
}
fn default_patch() -> usize {
    16
}
fn default_reg() -> usize {
    4
}
fn default_rope_theta() -> f32 {
    100.0
}

impl Default for DinoV3Config {
    fn default() -> Self {
        Self {
            hidden_size: 1024,
            num_hidden_layers: 24,
            num_attention_heads: 16,
            patch_size: 16,
            num_register_tokens: 4,
            rope_theta: 100.0,
        }
    }
}

struct DinoBlock {
    norm1_w: Tensor,
    norm1_b: Tensor,
    q_w: Tensor,
    q_b: Option<Tensor>,
    k_w: Tensor,
    k_b: Option<Tensor>,
    v_w: Tensor,
    v_b: Option<Tensor>,
    o_w: Tensor,
    o_b: Option<Tensor>,
    ls1: Option<Tensor>,
    norm2_w: Tensor,
    norm2_b: Tensor,
    mlp_up_w: Tensor,
    mlp_up_b: Option<Tensor>,
    mlp_gate_w: Option<Tensor>,
    mlp_gate_b: Option<Tensor>,
    mlp_down_w: Tensor,
    mlp_down_b: Option<Tensor>,
    ls2: Option<Tensor>,
}

pub struct DinoV3Encoder {
    pub config: DinoV3Config,
    patch_w: Tensor,
    patch_b: Option<Tensor>,
    cls_token: Tensor,
    reg_tokens: Option<Tensor>,
    blocks: Vec<DinoBlock>,
    final_norm_w: Tensor,
    final_norm_b: Tensor,
    device: Device,
    dtype: DType,
}

fn load_tensor_from_st(
    st: &SafeTensors<'_>,
    names: &[&str],
    device: Device,
    dtype: DType,
) -> Result<Option<Tensor>> {
    for &name in names {
        if let Ok(view) = st.tensor(name) {
            let src_dt = match view.dtype() {
                safetensors::Dtype::F32 => DType::F32,
                safetensors::Dtype::F16 => DType::F16,
                safetensors::Dtype::BF16 => DType::BF16,
                other => {
                    return Err(Mesh3dError::Safetensors(format!(
                        "unsupported dtype {other:?} for {name}"
                    )))
                }
            };
            let t = Tensor::from_raw_bytes(view.data().to_vec(), view.shape(), src_dt, Device::Cpu)?
                .to_device(device)?
                .to_dtype(dtype)?;
            return Ok(Some(t));
        }
    }
    Ok(None)
}

use crate::ops::linear_proj as linear;

fn build_2d_rope(gh: usize, gw: usize, head_dim: usize, theta: f32, dev: Device, dt: DType) -> Result<(Tensor, Tensor)> {
    let half = head_dim / 2;
    let quarter = half / 2;
    let mut cos_v = Vec::with_capacity(gh * gw * head_dim);
    let mut sin_v = Vec::with_capacity(gh * gw * head_dim);
    let freqs: Vec<f32> = (0..quarter)
        .map(|i| 1.0 / theta.powf((2 * i) as f32 / half as f32))
        .collect();

    for y in 0..gh {
        let ny = ((y as f32 + 0.5) / gh as f32) * 2.0 - 1.0;
        for x in 0..gw {
            let nx = ((x as f32 + 0.5) / gw as f32) * 2.0 - 1.0;
            let mut row_c = Vec::with_capacity(head_dim);
            let mut row_s = Vec::with_capacity(head_dim);
            for &f in &freqs {
                let ay = ny * f;
                row_c.push(ay.cos());
                row_s.push(ay.sin());
            }
            for &f in &freqs {
                let ax = nx * f;
                row_c.push(ax.cos());
                row_s.push(ax.sin());
            }
            for i in 0..half {
                row_c.push(row_c[i]);
                row_s.push(row_s[i]);
            }
            cos_v.extend_from_slice(&row_c);
            sin_v.extend_from_slice(&row_s);
        }
    }
    let cos = Tensor::from_vec(cos_v, (1, 1, gh * gw, head_dim), dev)?.to_dtype(dt)?;
    let sin = Tensor::from_vec(sin_v, (1, 1, gh * gw, head_dim), dev)?.to_dtype(dt)?;
    Ok((cos, sin))
}

fn apply_rope_patches(x: &Tensor, prefix_tokens: usize, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let dims = x.dims();
    let seq = dims[2];
    let d = dims[3];
    if seq <= prefix_tokens {
        return Ok(x.contiguous()?);
    }
    let pref = x.narrow(2, 0, prefix_tokens)?.contiguous()?;
    let patches = x.narrow(2, prefix_tokens, seq - prefix_tokens)?.contiguous()?;
    let half = d / 2;
    let p1 = patches.narrow(3, 0, half)?.contiguous()?;
    let p2 = patches.narrow(3, half, half)?.contiguous()?;
    let rot = Tensor::cat(&[&p2.neg()?, &p1], 3)?.contiguous()?;
    let rotated = patches.broadcast_mul(cos)?.add(&rot.broadcast_mul(sin)?)?;
    Ok(Tensor::cat(&[&pref, &rotated], 2)?.contiguous()?)
}

impl DinoV3Encoder {
    pub fn load_from_bundle(bundle: &Bundle, device: Device, dtype: DType) -> Result<Self> {
        let cfg: DinoV3Config = match bundle.read_file("dinov3/config.json") {
            Ok(b) => serde_json::from_slice(b.as_ref())?,
            Err(_) => DinoV3Config::default(),
        };
        let (slice, _) = bundle.tensors_slice_for("dinov3")?;
        let st = SafeTensors::deserialize(slice)
            .map_err(|e| Mesh3dError::Safetensors(e.to_string()))?;

        let req = |names: &[&str]| -> Result<Tensor> {
            load_tensor_from_st(&st, names, device, dtype)?.ok_or_else(|| {
                Mesh3dError::Safetensors(format!("missing tensor {:?}", names))
            })
        };

        let patch_w = req(&[
            "embeddings.patch_embeddings.weight",
            "patch_embed.proj.weight",
        ])?;
        let patch_b = load_tensor_from_st(
            &st,
            &["embeddings.patch_embeddings.bias", "patch_embed.proj.bias"],
            device,
            dtype,
        )?;
        let cls_token = req(&["embeddings.cls_token", "cls_token"])?;
        let reg_tokens = load_tensor_from_st(
            &st,
            &["embeddings.register_tokens", "storage_tokens", "register_tokens"],
            device,
            dtype,
        )?;

        let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p_hf = format!("layer.{i}");
            let p_tm = format!("blocks.{i}");
            let norm1_w = req(&[&format!("{p_hf}.norm1.weight"), &format!("{p_tm}.norm1.weight")])?;
            let norm1_b = req(&[&format!("{p_hf}.norm1.bias"), &format!("{p_tm}.norm1.bias")])?;
            let q_w = req(&[
                &format!("{p_hf}.attention.q_proj.weight"),
                &format!("{p_tm}.attn.q_proj.weight"),
            ])?;
            let q_b = load_tensor_from_st(
                &st,
                &[
                    &format!("{p_hf}.attention.q_proj.bias"),
                    &format!("{p_tm}.attn.q_proj.bias"),
                ],
                device,
                dtype,
            )?;
            let k_w = req(&[
                &format!("{p_hf}.attention.k_proj.weight"),
                &format!("{p_tm}.attn.k_proj.weight"),
            ])?;
            let k_b = load_tensor_from_st(
                &st,
                &[
                    &format!("{p_hf}.attention.k_proj.bias"),
                    &format!("{p_tm}.attn.k_proj.bias"),
                ],
                device,
                dtype,
            )?;
            let v_w = req(&[
                &format!("{p_hf}.attention.v_proj.weight"),
                &format!("{p_tm}.attn.v_proj.weight"),
            ])?;
            let v_b = load_tensor_from_st(
                &st,
                &[
                    &format!("{p_hf}.attention.v_proj.bias"),
                    &format!("{p_tm}.attn.v_proj.bias"),
                ],
                device,
                dtype,
            )?;
            let o_w = req(&[
                &format!("{p_hf}.attention.o_proj.weight"),
                &format!("{p_tm}.attn.proj.weight"),
            ])?;
            let o_b = load_tensor_from_st(
                &st,
                &[
                    &format!("{p_hf}.attention.o_proj.bias"),
                    &format!("{p_tm}.attn.proj.bias"),
                ],
                device,
                dtype,
            )?;
            let ls1 = load_tensor_from_st(
                &st,
                &[&format!("{p_hf}.layer_scale1.lambda1"), &format!("{p_tm}.ls1.gamma")],
                device,
                dtype,
            )?;
            let norm2_w = req(&[&format!("{p_hf}.norm2.weight"), &format!("{p_tm}.norm2.weight")])?;
            let norm2_b = req(&[&format!("{p_hf}.norm2.bias"), &format!("{p_tm}.norm2.bias")])?;
            let mlp_up_w = req(&[
                &format!("{p_hf}.mlp.up_proj.weight"),
                &format!("{p_hf}.mlp.fc1.weight"),
                &format!("{p_tm}.mlp.fc1.weight"),
            ])?;
            let mlp_up_b = load_tensor_from_st(
                &st,
                &[
                    &format!("{p_hf}.mlp.up_proj.bias"),
                    &format!("{p_hf}.mlp.fc1.bias"),
                    &format!("{p_tm}.mlp.fc1.bias"),
                ],
                device,
                dtype,
            )?;
            let mlp_gate_w = load_tensor_from_st(
                &st,
                &[&format!("{p_hf}.mlp.gate_proj.weight"), &format!("{p_tm}.mlp.w12.weight")],
                device,
                dtype,
            )?;
            let mlp_gate_b = load_tensor_from_st(
                &st,
                &[&format!("{p_hf}.mlp.gate_proj.bias")],
                device,
                dtype,
            )?;
            let mlp_down_w = req(&[
                &format!("{p_hf}.mlp.down_proj.weight"),
                &format!("{p_hf}.mlp.fc2.weight"),
                &format!("{p_tm}.mlp.fc2.weight"),
            ])?;
            let mlp_down_b = load_tensor_from_st(
                &st,
                &[
                    &format!("{p_hf}.mlp.down_proj.bias"),
                    &format!("{p_hf}.mlp.fc2.bias"),
                    &format!("{p_tm}.mlp.fc2.bias"),
                ],
                device,
                dtype,
            )?;
            let ls2 = load_tensor_from_st(
                &st,
                &[&format!("{p_hf}.layer_scale2.lambda1"), &format!("{p_tm}.ls2.gamma")],
                device,
                dtype,
            )?;
            blocks.push(DinoBlock {
                norm1_w,
                norm1_b,
                q_w,
                q_b,
                k_w,
                k_b,
                v_w,
                v_b,
                o_w,
                o_b,
                ls1,
                norm2_w,
                norm2_b,
                mlp_up_w,
                mlp_up_b,
                mlp_gate_w,
                mlp_gate_b,
                mlp_down_w,
                mlp_down_b,
                ls2,
            });
        }

        let final_norm_w = req(&["norm.weight", "layernorm.weight"])?;
        let final_norm_b = req(&["norm.bias", "layernorm.bias"])?;

        Ok(Self {
            config: cfg,
            patch_w,
            patch_b,
            cls_token,
            reg_tokens,
            blocks,
            final_norm_w,
            final_norm_b,
            device,
            dtype,
        })
    }

    pub fn encode_image_layers(
        &self,
        image: &RgbImage,
        image_size: u32,
        tap_layers: &[usize],
    ) -> Result<Tensor> {
        let _ng = synaptix_core::grad::NoGradGuard::new();
        let resized = image::imageops::resize(image, image_size, image_size, FilterType::CatmullRom);
        let side = image_size as usize;
        let mean = [0.485f32, 0.456, 0.406];
        let std = [0.229f32, 0.224, 0.225];
        let mut chw = vec![0.0f32; 3 * side * side];
        for y in 0..side {
            for x in 0..side {
                let p = resized.get_pixel(x as u32, y as u32);
                for c in 0..3 {
                    chw[c * side * side + y * side + x] = (p[c] as f32 / 255.0 - mean[c]) / std[c];
                }
            }
        }
        let img_t = Tensor::from_vec(chw, (1, 3, side, side), self.device)?.to_dtype(self.dtype)?;
        let ps = self.config.patch_size;
        let patched = conv2d(&img_t, &self.patch_w, self.patch_b.as_ref(), (ps, ps), (0, 0), (1, 1))?;
        let gh = side / ps;
        let gw = side / ps;
        let mut x = patched
            .reshape((1, self.config.hidden_size, gh * gw))?
            .transpose(1, 2)?
            .contiguous()?;

        let mut tokens = vec![self.cls_token.clone()];
        let mut prefix_len = 1usize;
        if let Some(reg) = &self.reg_tokens {
            prefix_len += reg.dims()[1];
            tokens.push(reg.clone());
        }
        tokens.push(x);
        let refs: Vec<&Tensor> = tokens.iter().collect();
        x = Tensor::cat(&refs, 1)?.contiguous()?;

        let heads = self.config.num_attention_heads;
        let head_dim = self.config.hidden_size / heads;
        let scale = (head_dim as f32).sqrt().recip();
        let (cos, sin) = build_2d_rope(gh, gw, head_dim, self.config.rope_theta, self.device, self.dtype)?;

        let mut tapped: HashMap<usize, Tensor> = HashMap::new();
        for (li, blk) in self.blocks.iter().enumerate() {
            let h = layer_norm(&x, Some(&blk.norm1_w), Some(&blk.norm1_b), 1e-6)?;
            let seq = h.dims()[1];
            let q = linear(&h, &blk.q_w, blk.q_b.as_ref())?
                .reshape((1, seq, heads, head_dim))?
                .transpose(1, 2)?
                .contiguous()?;
            let k = linear(&h, &blk.k_w, blk.k_b.as_ref())?
                .reshape((1, seq, heads, head_dim))?
                .transpose(1, 2)?
                .contiguous()?;
            let v = linear(&h, &blk.v_w, blk.v_b.as_ref())?
                .reshape((1, seq, heads, head_dim))?
                .transpose(1, 2)?
                .contiguous()?;
            let q = apply_rope_patches(&q, prefix_len, &cos, &sin)?;
            let k = apply_rope_patches(&k, prefix_len, &cos, &sin)?;
            let scores = q.matmul(&k.transpose(2, 3)?)?.mul_scalar(scale)?;
            let probs = softmax_dim(&scores, 3)?;
            let attn = probs.matmul(&v)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((1, seq, self.config.hidden_size))?;
            let mut attn_out = linear(&attn, &blk.o_w, blk.o_b.as_ref())?;
            if let Some(ls) = &blk.ls1 {
                attn_out = attn_out.broadcast_mul(ls)?;
            }
            x = x.add(&attn_out)?;

            let h2 = layer_norm(&x, Some(&blk.norm2_w), Some(&blk.norm2_b), 1e-6)?;
            let mlp_hid = if let Some(gw_t) = &blk.mlp_gate_w {
                let g = silu(&linear(&h2, gw_t, blk.mlp_gate_b.as_ref())?)?;
                let u = linear(&h2, &blk.mlp_up_w, blk.mlp_up_b.as_ref())?;
                g.mul(&u)?
            } else {
                gelu_exact(&linear(&h2, &blk.mlp_up_w, blk.mlp_up_b.as_ref())?)?
            };
            let mut mlp_out = linear(&mlp_hid, &blk.mlp_down_w, blk.mlp_down_b.as_ref())?;
            if let Some(ls) = &blk.ls2 {
                mlp_out = mlp_out.broadcast_mul(ls)?;
            }
            x = x.add(&mlp_out)?;

            if tap_layers.contains(&li) {
                let normed = layer_norm(&x, Some(&self.final_norm_w), Some(&self.final_norm_b), 1e-6)?;
                let patches_only = normed.narrow(1, prefix_len, gh * gw)?.contiguous()?;
                tapped.insert(li, patches_only);
            }
        }

        if tap_layers.is_empty() {
            let normed = layer_norm(&x, Some(&self.final_norm_w), Some(&self.final_norm_b), 1e-6)?;
            return Ok(normed.narrow(1, prefix_len, gh * gw)?.contiguous()?);
        }

        let mut outs = Vec::with_capacity(tap_layers.len());
        for &l in tap_layers {
            if let Some(t) = tapped.get(&l) {
                outs.push(t);
            }
        }
        Ok(Tensor::cat(&outs, 2)?.contiguous()?)
    }
}
