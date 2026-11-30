//! Модель Ling-3.2-Air (`bailing_moe_v3_vl`):
//! 42 слоя (35 KDA + 7 Absorbed MLA), плотные MLP в слоях 0–1, MoE 512/8 (NVFP4 + MXFP8) в слоях 2–41,
//! zero-copy декод из закреплённой RAM + захват всего 42-слойного шага декода в один CUDA-граф.

use std::sync::{Arc, Mutex};

use synaptix_core::device::cuda::OffloadPinCacheGuard;
use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;
use synaptix_llm_common::moe::ExpertSource;
use synaptix_llm_common::moe_zc::{ZcLayer, ZcPool};
use synaptix_llm_common::{ModelError, QLinear};
use synaptix_ops::norm::rms_norm;

use crate::config::Ling32Config;
use crate::kern::{self, R};
use crate::loader::Ling32Weights;

const ACT: DType = DType::BF16;
const MLA_SPLIT_K: usize = 32;

fn fe(e: impl std::fmt::Display) -> ModelError {
    ModelError::Forward(e.to_string())
}

// ---- CUDA Graph handle ----

struct GraphHandle(Arc<synaptix_core::device::cuda::CudaGraph>);
unsafe impl Send for GraphHandle {}
unsafe impl Sync for GraphHandle {}

struct DecodeGraph {
    graph: GraphHandle,
    tok_buf: Tensor,    // [1] U32
    pos_buf: Tensor,    // [1] I32
    logits_buf: Tensor, // [1, V] F32
    stamp: u64,
}

// ---- Cache ----

#[derive(Clone)]
pub struct KdaSnapshot {
    pub len: usize,
    layers: Vec<(usize, Tensor, Tensor, Tensor, Tensor)>,
}

/// Сериализуемое состояние головы KV-сессии Ling-3.2 на хосте (KDA + Conv1D + сжатый MLA KV)
/// для переживания полной выгрузки модели с карты и парковки на диск.
#[derive(Clone)]
pub struct HeadState {
    pub len: usize,
    /// (layer_idx, conv_q_shape, conv_q_bf16, conv_k_bf16, conv_v_bf16, kda_shape, kda_f32)
    pub kda: Vec<(usize, Vec<usize>, Vec<u16>, Vec<u16>, Vec<u16>, Vec<usize>, Vec<f32>)>,
    /// (layer_idx, kv_dim, kv_bf16 [len * kv_dim])
    pub mla: Vec<(usize, usize, Vec<u16>)>,
}

impl HeadState {
    pub fn bytes(&self) -> usize {
        let kda_b: usize = self
            .kda
            .iter()
            .map(|(_, _, cq, ck, cv, _, ks)| (cq.len() + ck.len() + cv.len()) * 2 + ks.len() * 4)
            .sum();
        let mla_b: usize = self.mla.iter().map(|(_, _, kv)| kv.len() * 2).sum();
        kda_b + mla_b
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.bytes() + 256);
        out.extend_from_slice(b"LING32H1");
        out.extend_from_slice(&(self.len as u64).to_le_bytes());
        out.extend_from_slice(&(self.kda.len() as u32).to_le_bytes());
        for (l, csh, cq, ck, cv, ksh, ks) in &self.kda {
            out.extend_from_slice(&(*l as u32).to_le_bytes());
            out.extend_from_slice(&(csh.len() as u32).to_le_bytes());
            for &d in csh {
                out.extend_from_slice(&(d as u64).to_le_bytes());
            }
            out.extend_from_slice(&(cq.len() as u64).to_le_bytes());
            for &v in cq {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for &v in ck {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for &v in cv {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out.extend_from_slice(&(ksh.len() as u32).to_le_bytes());
            for &d in ksh {
                out.extend_from_slice(&(d as u64).to_le_bytes());
            }
            out.extend_from_slice(&(ks.len() as u64).to_le_bytes());
            for &v in ks {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out.extend_from_slice(&(self.mla.len() as u32).to_le_bytes());
        for (l, kv_dim, kv) in &self.mla {
            out.extend_from_slice(&(*l as u32).to_le_bytes());
            out.extend_from_slice(&(*kv_dim as u64).to_le_bytes());
            out.extend_from_slice(&(kv.len() as u64).to_le_bytes());
            for &v in kv {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    pub fn from_bytes(b: &[u8]) -> R<Self> {
        let bad = || ModelError::Forward("ling32 HeadState: повреждён формат".into());
        let mut p = b.strip_prefix(b"LING32H1".as_slice()).ok_or_else(bad)?;
        let take_u32 = |p: &mut &[u8]| -> R<u32> {
            let (h, t) = p.split_at_checked(4).ok_or_else(bad)?;
            *p = t;
            Ok(u32::from_le_bytes(h.try_into().unwrap()))
        };
        let take_u64 = |p: &mut &[u8]| -> R<u64> {
            let (h, t) = p.split_at_checked(8).ok_or_else(bad)?;
            *p = t;
            Ok(u64::from_le_bytes(h.try_into().unwrap()))
        };
        let take_u16s = |p: &mut &[u8], n: usize| -> R<Vec<u16>> {
            let nb = n.checked_mul(2).ok_or_else(bad)?;
            let (h, t) = p.split_at_checked(nb).ok_or_else(bad)?;
            *p = t;
            Ok(h.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
        };
        let take_f32s = |p: &mut &[u8], n: usize| -> R<Vec<f32>> {
            let nb = n.checked_mul(4).ok_or_else(bad)?;
            let (h, t) = p.split_at_checked(nb).ok_or_else(bad)?;
            *p = t;
            Ok(h.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
        };

        let len = take_u64(&mut p)? as usize;
        let n_kda = take_u32(&mut p)? as usize;
        let mut kda = Vec::with_capacity(n_kda);
        for _ in 0..n_kda {
            let l = take_u32(&mut p)? as usize;
            let csh_n = take_u32(&mut p)? as usize;
            let mut csh = Vec::with_capacity(csh_n);
            for _ in 0..csh_n {
                csh.push(take_u64(&mut p)? as usize);
            }
            let cn = take_u64(&mut p)? as usize;
            let cq = take_u16s(&mut p, cn)?;
            let ck = take_u16s(&mut p, cn)?;
            let cv = take_u16s(&mut p, cn)?;
            let ksh_n = take_u32(&mut p)? as usize;
            let mut ksh = Vec::with_capacity(ksh_n);
            for _ in 0..ksh_n {
                ksh.push(take_u64(&mut p)? as usize);
            }
            let kn = take_u64(&mut p)? as usize;
            let ks = take_f32s(&mut p, kn)?;
            kda.push((l, csh, cq, ck, cv, ksh, ks));
        }
        let n_mla = take_u32(&mut p)? as usize;
        let mut mla = Vec::with_capacity(n_mla);
        for _ in 0..n_mla {
            let l = take_u32(&mut p)? as usize;
            let kv_dim = take_u64(&mut p)? as usize;
            let kn = take_u64(&mut p)? as usize;
            let kv = take_u16s(&mut p, kn)?;
            mla.push((l, kv_dim, kv));
        }
        Ok(Self { len, kda, mla })
    }
}

fn bf16_tensor_to_u16(t: &Tensor) -> R<Vec<u16>> {
    let cpu = t.to_device(Device::Cpu).map_err(fe)?;
    let flat = cpu.flatten_all().map_err(fe)?;
    let v: Vec<half::bf16> = flat.to_vec1::<half::bf16>().map_err(fe)?;
    Ok(v.into_iter().map(half::bf16::to_bits).collect())
}

fn u16_to_bf16_tensor(bits: &[u16], shape: &[usize], dev: Device) -> R<Tensor> {
    let v: Vec<half::bf16> = bits.iter().copied().map(half::bf16::from_bits).collect();
    Tensor::from_slice(&v, shape, dev).map_err(fe)
}

fn f32_tensor_to_vec(t: &Tensor) -> R<Vec<f32>> {
    let cpu = t.to_device(Device::Cpu).map_err(fe)?;
    cpu.flatten_all().map_err(fe)?.to_vec1::<f32>().map_err(fe)
}

pub enum LayerState {
    Kda {
        conv_q: Tensor,    // [4096, 3] BF16
        conv_k: Tensor,    // [4096, 3] BF16
        conv_v: Tensor,    // [4096, 3] BF16
        kda_state: Tensor, // [32, 128, 128] F32
    },
    Mla {
        kv: Tensor, // [CAP, 576] BF16 ([c_kv_norm (512) || k_rot (64)])
    },
}

pub struct ModelCache {
    pub layers: Vec<LayerState>,
    pub max_seq: usize,
    pub ids: Vec<u32>,
    split_m: Tensor, // [NH, MLA_SPLIT_K] F32
    split_l: Tensor, // [NH, MLA_SPLIT_K] F32
    split_o: Tensor, // [NH, MLA_SPLIT_K, 512] F32
    decode_graph: Option<DecodeGraph>,
    warm_steps: u32,
    graph_failed: bool,
    pub graph_launches: u64,
}

impl ModelCache {
    pub fn new(cfg: &Ling32Config, max_seq: usize, dev: Device) -> R<Self> {
        let t = &cfg.text;
        let nh = t.num_attention_heads;
        let hd = t.head_dim;
        let proj = nh * hd;
        let kv_dim = t.kv_lora_rank + t.qk_rope_head_dim;
        let conv_k = t.short_conv_kernel_size.saturating_sub(1);
        let mut layers = Vec::with_capacity(t.num_hidden_layers);
        for l in 0..t.num_hidden_layers {
            if cfg.is_mla(l) {
                let kv = kern::zeros(vec![max_seq, kv_dim], ACT, dev)?;
                layers.push(LayerState::Mla { kv });
            } else {
                let conv_q = kern::zeros(vec![proj, conv_k], ACT, dev)?;
                let conv_k_t = kern::zeros(vec![proj, conv_k], ACT, dev)?;
                let conv_v = kern::zeros(vec![proj, conv_k], ACT, dev)?;
                let kda_state = kern::zeros(vec![nh, hd, hd], DType::F32, dev)?;
                layers.push(LayerState::Kda { conv_q, conv_k: conv_k_t, conv_v, kda_state });
            }
        }
        let split_m = kern::zeros(vec![nh, MLA_SPLIT_K], DType::F32, dev)?;
        let split_l = kern::zeros(vec![nh, MLA_SPLIT_K], DType::F32, dev)?;
        let split_o = kern::zeros(vec![nh, MLA_SPLIT_K, t.kv_lora_rank], DType::F32, dev)?;
        Ok(Self {
            layers,
            max_seq,
            ids: Vec::new(),
            split_m,
            split_l,
            split_o,
            decode_graph: None,
            warm_steps: 0,
            graph_failed: false,
            graph_launches: 0,
        })
    }

    pub fn seq_len(&self) -> usize {
        self.ids.len()
    }

    pub fn has_decode_graph(&self) -> bool {
        self.decode_graph.is_some()
    }

    pub fn device_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|s| match s {
                LayerState::Mla { kv } => kv.numel() * ACT.bytes_for_numel(1),
                LayerState::Kda { conv_q, conv_k, conv_v, kda_state } => {
                    (conv_q.numel() + conv_k.numel() + conv_v.numel()) * ACT.bytes_for_numel(1)
                        + kda_state.numel() * 4
                }
            })
            .sum()
    }

    pub fn reset(&mut self) -> R<()> {
        let dev = self.split_m.device();
        self.ids.clear();
        self.decode_graph = None;
        self.warm_steps = 0;
        self.graph_failed = false;
        for s in &mut self.layers {
            match s {
                LayerState::Kda { conv_q, conv_k, conv_v, kda_state } => {
                    *conv_q = kern::zeros(conv_q.dims().to_vec(), ACT, dev)?;
                    *conv_k = kern::zeros(conv_k.dims().to_vec(), ACT, dev)?;
                    *conv_v = kern::zeros(conv_v.dims().to_vec(), ACT, dev)?;
                    *kda_state = kern::zeros(kda_state.dims().to_vec(), DType::F32, dev)?;
                }
                LayerState::Mla { .. } => {}
            }
        }
        Ok(())
    }

    pub fn move_to(&mut self, dev: Device) -> R<Device> {
        let prev = self.split_m.device();
        self.decode_graph = None;
        self.warm_steps = 0;
        self.graph_failed = false;
        for s in &mut self.layers {
            match s {
                LayerState::Kda { conv_q, conv_k, conv_v, kda_state } => {
                    *conv_q = conv_q.to_device(dev).map_err(fe)?;
                    *conv_k = conv_k.to_device(dev).map_err(fe)?;
                    *conv_v = conv_v.to_device(dev).map_err(fe)?;
                    *kda_state = kda_state.to_device(dev).map_err(fe)?;
                }
                LayerState::Mla { kv } => {
                    *kv = kv.to_device(dev).map_err(fe)?;
                }
            }
        }
        self.split_m = self.split_m.to_device(dev).map_err(fe)?;
        self.split_l = self.split_l.to_device(dev).map_err(fe)?;
        self.split_o = self.split_o.to_device(dev).map_err(fe)?;
        Ok(prev)
    }

    /// Сохранить снимок KDA + Conv1D состояний на CPU (~70 МБ, 0 байт VRAM) для отката при расхождении хвоста чата.
    pub fn save_kda_snapshot(&self) -> R<KdaSnapshot> {
        let mut layers = Vec::new();
        for (idx, s) in self.layers.iter().enumerate() {
            if let LayerState::Kda { conv_q, conv_k, conv_v, kda_state } = s {
                layers.push((
                    idx,
                    conv_q.to_device(Device::Cpu).map_err(fe)?,
                    conv_k.to_device(Device::Cpu).map_err(fe)?,
                    conv_v.to_device(Device::Cpu).map_err(fe)?,
                    kda_state.to_device(Device::Cpu).map_err(fe)?,
                ));
            }
        }
        Ok(KdaSnapshot { len: self.ids.len(), layers })
    }

    /// Откатить KDA + Conv1D состояния к снимку и обрезать `ids` (MLA KV append-only — откатывается бесплатно).
    pub fn restore_kda_snapshot(&mut self, snap: &KdaSnapshot) -> R<()> {
        let dev = self.split_m.device();
        for (idx, cq, ck, cv, ks) in &snap.layers {
            if let Some(LayerState::Kda { conv_q, conv_k, conv_v, kda_state }) = self.layers.get_mut(*idx) {
                let cq_d = cq.to_device(dev).map_err(fe)?;
                let ck_d = ck.to_device(dev).map_err(fe)?;
                let cv_d = cv.to_device(dev).map_err(fe)?;
                let ks_d = ks.to_device(dev).map_err(fe)?;
                if dev.is_cuda() {
                    copy_d2d(conv_q, &cq_d)?;
                    copy_d2d(conv_k, &ck_d)?;
                    copy_d2d(conv_v, &cv_d)?;
                    copy_d2d(kda_state, &ks_d)?;
                } else {
                    *conv_q = cq_d;
                    *conv_k = ck_d;
                    *conv_v = cv_d;
                    *kda_state = ks_d;
                }
            }
        }
        self.ids.truncate(snap.len);
        Ok(())
    }

    /// Расширить MLA KV-буферы до `new_max`, сохранив все накопленные KDA-состояния и MLA KV `[0..seq_len]`.
    pub fn grow(&mut self, new_max: usize) -> R<()> {
        if new_max <= self.max_seq {
            return Ok(());
        }
        let dev = self.split_m.device();
        let used = self.ids.len();
        for s in &mut self.layers {
            if let LayerState::Mla { kv } = s {
                let kv_dim = kv.dims()[1];
                let new_kv = kern::zeros(vec![new_max, kv_dim], ACT, dev)?;
                if used > 0 {
                    let bytes = used * kv_dim * ACT.bytes_for_numel(1);
                    if let Device::Cuda(ord) = dev {
                        let (d, _) = new_kv.cuda_region().map_err(fe)?;
                        let (src_p, _) = kv.cuda_region().map_err(fe)?;
                        let ds = synaptix_core::device::cuda::default_stream(ord).map_err(fe)?;
                        synaptix_core::device::cuda::dtod_into_region(&ds, d, src_p, bytes).map_err(fe)?;
                    } else {
                        let old_used = kv.narrow(0, 0, used).map_err(fe)?.contiguous().map_err(fe)?;
                        let pad = kern::zeros(vec![new_max - used, kv_dim], ACT, dev)?;
                        let merged = Tensor::cat(&[&old_used, &pad], 0).map_err(fe)?;
                        *kv = merged;
                        continue;
                    }
                }
                *kv = new_kv;
            }
        }
        self.max_seq = new_max;
        self.decode_graph = None;
        self.warm_steps = 0;
        Ok(())
    }

    /// Экспорт головы кэша на хост (из `snap`, если он есть, иначе из текущего конца `ids`).
    pub fn export_head(&self, snap: Option<&KdaSnapshot>) -> R<Option<(Vec<u32>, HeadState)>> {
        let len = snap.map(|s| s.len).unwrap_or(self.ids.len());
        if len == 0 || len > self.ids.len() {
            return Ok(None);
        }
        let mut kda = Vec::new();
        if let Some(cp) = snap {
            for (l, cq, ck, cv, ks) in &cp.layers {
                kda.push((
                    *l,
                    cq.dims().to_vec(),
                    bf16_tensor_to_u16(cq)?,
                    bf16_tensor_to_u16(ck)?,
                    bf16_tensor_to_u16(cv)?,
                    ks.dims().to_vec(),
                    f32_tensor_to_vec(ks)?,
                ));
            }
        } else {
            for (l, s) in self.layers.iter().enumerate() {
                if let LayerState::Kda { conv_q, conv_k, conv_v, kda_state } = s {
                    kda.push((
                        l,
                        conv_q.dims().to_vec(),
                        bf16_tensor_to_u16(conv_q)?,
                        bf16_tensor_to_u16(conv_k)?,
                        bf16_tensor_to_u16(conv_v)?,
                        kda_state.dims().to_vec(),
                        f32_tensor_to_vec(kda_state)?,
                    ));
                }
            }
        }
        let mut mla = Vec::new();
        for (l, s) in self.layers.iter().enumerate() {
            if let LayerState::Mla { kv } = s {
                let kv_dim = kv.dims()[1];
                let slice = kv.narrow(0, 0, len).map_err(fe)?.contiguous().map_err(fe)?;
                mla.push((l, kv_dim, bf16_tensor_to_u16(&slice)?));
            }
        }
        Ok(Some((self.ids[..len].to_vec(), HeadState { len, kda, mla })))
    }

    /// Импорт головы кэша в пустой `ModelCache` (заполняет KDA, MLA KV и возвращает `KdaSnapshot`).
    pub fn import_head(&mut self, ids: &[u32], head: &HeadState) -> R<KdaSnapshot> {
        if ids.len() != head.len || head.len > self.max_seq {
            return Err(ModelError::Forward(format!(
                "ling32 import_head: длина {} != {} или > max_seq {}",
                ids.len(),
                head.len,
                self.max_seq
            )));
        }
        let dev = self.split_m.device();
        let mut snap_layers = Vec::with_capacity(head.kda.len());
        for (l, csh, cq, ck, cv, ksh, ks) in &head.kda {
            let Some(LayerState::Kda { conv_q, conv_k, conv_v, kda_state }) = self.layers.get_mut(*l) else {
                return Err(ModelError::Forward(format!("ling32 import_head: слой {l} не KDA")));
            };
            if conv_q.dims() != csh.as_slice() || kda_state.dims() != ksh.as_slice() {
                return Err(ModelError::Forward(format!("ling32 import_head: несовпадение форм KDA на слое {l}")));
            }
            let cq_cpu = u16_to_bf16_tensor(cq, csh, Device::Cpu)?;
            let ck_cpu = u16_to_bf16_tensor(ck, csh, Device::Cpu)?;
            let cv_cpu = u16_to_bf16_tensor(cv, csh, Device::Cpu)?;
            let ks_cpu = Tensor::from_slice(ks, ksh.as_slice(), Device::Cpu).map_err(fe)?;
            *conv_q = cq_cpu.to_device(dev).map_err(fe)?;
            *conv_k = ck_cpu.to_device(dev).map_err(fe)?;
            *conv_v = cv_cpu.to_device(dev).map_err(fe)?;
            *kda_state = ks_cpu.to_device(dev).map_err(fe)?;
            snap_layers.push((*l, cq_cpu, ck_cpu, cv_cpu, ks_cpu));
        }
        for (l, kv_dim, kv_bits) in &head.mla {
            let Some(LayerState::Mla { kv }) = self.layers.get_mut(*l) else {
                return Err(ModelError::Forward(format!("ling32 import_head: слой {l} не MLA")));
            };
            if kv.dims()[1] != *kv_dim || kv_bits.len() != head.len * *kv_dim {
                return Err(ModelError::Forward(format!("ling32 import_head: несовпадение форм MLA на слое {l}")));
            }
            if head.len > 0 {
                let src = u16_to_bf16_tensor(kv_bits, &[head.len, *kv_dim], dev)?;
                let bytes = head.len * *kv_dim * ACT.bytes_for_numel(1);
                if let Device::Cuda(ord) = dev {
                    let (d, _) = kv.cuda_region().map_err(fe)?;
                    let (s, _) = src.cuda_region().map_err(fe)?;
                    let ds = synaptix_core::device::cuda::default_stream(ord).map_err(fe)?;
                    synaptix_core::device::cuda::dtod_into_region(&ds, d, s, bytes).map_err(fe)?;
                } else {
                    let pad = kern::zeros(vec![self.max_seq - head.len, *kv_dim], ACT, dev)?;
                    *kv = Tensor::cat(&[&src, &pad], 0).map_err(fe)?;
                }
            }
        }
        self.ids = ids.to_vec();
        self.decode_graph = None;
        self.warm_steps = 0;
        Ok(KdaSnapshot { len: head.len, layers: snap_layers })
    }
}

fn copy_d2d(dst: &Tensor, src: &Tensor) -> R<()> {
    let src_c = kern::contig(src)?;
    let (d, dl) = dst.cuda_region().map_err(fe)?;
    let (s, sl) = src_c.cuda_region().map_err(fe)?;
    if dl != sl {
        return Err(ModelError::Shape(format!("copy_d2d: {dl} != {sl}")));
    }
    if d == s {
        return Ok(());
    }
    let Device::Cuda(ord) = dst.device() else {
        return Err(ModelError::Forward("copy_d2d: не CUDA".into()));
    };
    let ds = synaptix_core::device::cuda::default_stream(ord).map_err(fe)?;
    synaptix_core::device::cuda::dtod_into_region(&ds, d, s, dl).map_err(fe)
}

fn upload_u32_fixed(dst: &Tensor, val: u32) -> R<()> {
    let tmp = Tensor::from_slice(&[val], &[1], dst.device()).map_err(fe)?;
    copy_d2d(dst, &tmp)
}

fn upload_i32_fixed(dst: &Tensor, val: i32) -> R<()> {
    let tmp = Tensor::from_slice(&[val], &[1], dst.device()).map_err(fe)?;
    copy_d2d(dst, &tmp)
}

// ---- Weights ----

struct KdaAttn {
    q_proj: QLinear,
    k_proj: QLinear,
    v_proj: QLinear,
    q_conv: Tensor,  // [4096, 4] BF16
    k_conv: Tensor,  // [4096, 4] BF16
    v_conv: Tensor,  // [4096, 4] BF16
    f_proj: QLinear,
    b_proj: Tensor,  // [32, 2560] BF16
    a_log: Tensor,   // [32] F32
    dt_bias: Tensor, // [4096] F32
    g_proj: QLinear,
    o_norm: Tensor,  // [128] F32
    o_proj: QLinear,
}

struct MlaAttn {
    q_proj: QLinear,         // [32*192, 2560] MXFP8
    kv_a_proj: QLinear,      // [576, 2560] MXFP8
    kv_a_norm: Tensor,       // [512] BF16
    w_uk: Tensor,            // [32, 128, 512] BF16 (для префилла matmul)
    w_uk_t: Tensor,          // [32, 512, 128] BF16 (для слитого BMM декода)
    w_uv: Tensor,            // [32, 128, 512] BF16 (для слитого BMM декода)
    w_uv_t: Tensor,          // [32, 512, 128] BF16 (для префилла matmul)
    g_proj: Option<Tensor>,  // [32, 2560] BF16 (head-wise gate)
    dense: QLinear,          // [2560, 4096] MXFP8
}

enum AttnBlock {
    Kda(KdaAttn),
    Mla(MlaAttn),
}

struct DenseMlp {
    gate_proj: QLinear,
    up_proj: QLinear,
    down_proj: QLinear,
    limit: f32,
}

impl DenseMlp {
    fn forward(&self, x: &Tensor) -> R<Tensor> {
        let g = self.gate_proj.forward(x).map_err(fe)?;
        let u = self.up_proj.forward(x).map_err(fe)?;
        let gu = Tensor::cat(&[&g, &u], 1).map_err(fe)?;
        let act = kern::swiglu_alpha_limit(&gu, None, None, self.limit)?;
        self.down_proj.forward(&act).map_err(fe)
    }
}

struct MoeBlock {
    layer_idx: usize,
    router_w: Tensor,       // [512, 2560] F32
    expert_bias: Tensor,    // [512] F32
    alpha_dn: Vec<f32>,     // [512]
    alpha_gu_dev: Tensor,   // [512] F32
    alpha_dn_dev: Tensor,   // [512] F32
    expert_limit: f32,
    shared: DenseMlp,
    zc: Mutex<Option<ZcLayer>>,
    counts: Mutex<Vec<f32>>,
}

enum MlpBlock {
    Dense(DenseMlp),
    Moe(MoeBlock),
}

struct Layer {
    input_norm: Tensor,
    attn: AttnBlock,
    post_norm: Tensor,
    mlp: MlpBlock,
}

/// Предвычисление таблиц cos/sin [max_seq, 32] F32 для pair-interleaved RoPE (rope_dim=64).
fn build_rope_tables(max_seq: usize, rope_dim: usize, theta: f64, dev: Device) -> R<(Tensor, Tensor)> {
    let half = rope_dim / 2;
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0 / theta.powf((2 * i) as f64 / rope_dim as f64))
        .collect();
    let mut cos_v = vec![0.0f32; max_seq * half];
    let mut sin_v = vec![0.0f32; max_seq * half];
    for pos in 0..max_seq {
        let p = pos as f64;
        for i in 0..half {
            let ang = p * inv_freq[i];
            cos_v[pos * half + i] = ang.cos() as f32;
            sin_v[pos * half + i] = ang.sin() as f32;
        }
    }
    let cos_t = Tensor::from_slice(&cos_v, &[max_seq, half], dev).map_err(fe)?;
    let sin_t = Tensor::from_slice(&sin_v, &[max_seq, half], dev).map_err(fe)?;
    Ok((cos_t, sin_t))
}

fn load_kv_b_absorbed(w: &Ling32Weights, layer: usize, nh: usize, nope: usize, vhd: usize, lora: usize, dev: Device) -> R<(Tensor, Tensor, Tensor, Tensor)> {
    let name = format!("model.layers.{layer}.attention.kv_b_proj.weight");
    let full = if let Some(res) = w.bundle.load_quant(&name, dev) {
        let qw = res.map_err(|e| ModelError::Load(format!("{name}: {e}")))?;
        qw.dequantize(ACT).map_err(fe)?
    } else {
        w.tensor(&name, dev, ACT)?
    };
    // full: [nh * (nope + vhd), lora] → [nh, nope + vhd, lora]
    let full3 = full.reshape(vec![nh, nope + vhd, lora]).map_err(fe)?;
    let w_uk = full3.narrow(1, 0, nope).map_err(fe)?.contiguous().map_err(fe)?;
    let w_uk_t = w_uk.transpose(1, 2).map_err(fe)?.contiguous().map_err(fe)?;
    let w_uv = full3.narrow(1, nope, vhd).map_err(fe)?.contiguous().map_err(fe)?;
    let w_uv_t = w_uv.transpose(1, 2).map_err(fe)?.contiguous().map_err(fe)?;
    Ok((w_uk, w_uk_t, w_uv, w_uv_t))
}

pub struct Ling32Model {
    pub config: Ling32Config,
    pub device: Device,
    embed: Tensor,     // [V, H] BF16
    layers: Vec<Layer>,
    norm: Tensor,      // [H] BF16
    lm_head: QLinear,  // [V, H] MXFP8
    cos_table: Tensor, // [max_seq, 32] F32
    sin_table: Tensor, // [max_seq, 32] F32
    expert_source: Arc<dyn ExpertSource>,
    zc_pool: Option<Arc<ZcPool>>,
    zc_slots: usize,
    _host_mirror: Option<OffloadPinCacheGuard>,
}

impl Ling32Model {
    pub fn load(
        w: &Ling32Weights,
        device: Device,
        max_seq: usize,
        zc_slots: usize,
        expert_source: Arc<dyn ExpertSource>,
        zc_pool: Option<Arc<ZcPool>>,
        host_mirror: Option<OffloadPinCacheGuard>,
    ) -> R<Self> {
        let cfg = w.config.clone();
        let t = &cfg.text;
        let nh = t.num_attention_heads;
        let nope = t.qk_nope_head_dim;
        let vhd = t.v_head_dim;
        let lora = t.kv_lora_rank;

        let embed = w.tensor("model.word_embeddings.weight", device, ACT)?;
        let norm = w.tensor("model.norm.weight", device, ACT)?;
        let lm_head = w.linear("lm_head.weight", device, ACT)?;

        let mut layers = Vec::with_capacity(t.num_hidden_layers);
        for l in 0..t.num_hidden_layers {
            let p = format!("model.layers.{l}");
            let input_norm = w.tensor(&format!("{p}.input_layernorm.weight"), device, ACT)?;
            let post_norm = w.tensor(&format!("{p}.post_attention_layernorm.weight"), device, ACT)?;

            let attn = if cfg.is_mla(l) {
                let q_proj = w.linear(&format!("{p}.attention.q_proj.weight"), device, ACT)?;
                let kv_a_proj = w.linear(&format!("{p}.attention.kv_a_proj_with_mqa.weight"), device, ACT)?;
                let kv_a_norm = w.tensor(&format!("{p}.attention.kv_a_layernorm.weight"), device, ACT)?;
                let (w_uk, w_uk_t, w_uv, w_uv_t) = load_kv_b_absorbed(w, l, nh, nope, vhd, lora, device)?;
                let g_proj = if t.gated_attention_proj_granularity_type.is_some() {
                    Some(w.tensor(&format!("{p}.attention.g_proj.weight"), device, ACT)?)
                } else {
                    None
                };
                let dense = w.linear(&format!("{p}.attention.dense.weight"), device, ACT)?;
                AttnBlock::Mla(MlaAttn { q_proj, kv_a_proj, kv_a_norm, w_uk, w_uk_t, w_uv, w_uv_t, g_proj, dense })
            } else {
                let q_proj = w.linear(&format!("{p}.attention.q_proj.weight"), device, ACT)?;
                let k_proj = w.linear(&format!("{p}.attention.k_proj.weight"), device, ACT)?;
                let v_proj = w.linear(&format!("{p}.attention.v_proj.weight"), device, ACT)?;
                // conv1d.weight в HF имеет форму [C, 1, 4] или [C, 4] → приводим к [C, 4]
                let q_conv = w.tensor(&format!("{p}.attention.q_conv1d.weight"), device, ACT)?
                    .reshape(vec![nh * t.head_dim, t.short_conv_kernel_size]).map_err(fe)?;
                let k_conv = w.tensor(&format!("{p}.attention.k_conv1d.weight"), device, ACT)?
                    .reshape(vec![nh * t.head_dim, t.short_conv_kernel_size]).map_err(fe)?;
                let v_conv = w.tensor(&format!("{p}.attention.v_conv1d.weight"), device, ACT)?
                    .reshape(vec![nh * t.head_dim, t.short_conv_kernel_size]).map_err(fe)?;
                let f_proj = w.linear(&format!("{p}.attention.f_proj.weight"), device, ACT)?;
                let b_proj = w.tensor(&format!("{p}.attention.b_proj.weight"), device, ACT)?;
                let a_log = w.tensor(&format!("{p}.attention.A_log"), device, DType::F32)?;
                let dt_bias = w.tensor(&format!("{p}.attention.dt_bias"), device, DType::F32)?;
                let g_proj = w.linear(&format!("{p}.attention.g_proj.weight"), device, ACT)?;
                let o_norm = w.tensor(&format!("{p}.attention.o_norm.weight"), device, DType::F32)?;
                let o_proj = w.linear(&format!("{p}.attention.o_proj.weight"), device, ACT)?;
                AttnBlock::Kda(KdaAttn {
                    q_proj, k_proj, v_proj, q_conv, k_conv, v_conv,
                    f_proj, b_proj, a_log, dt_bias, g_proj, o_norm, o_proj,
                })
            };

            let mlp = if cfg.is_moe(l) {
                let router_w = w.tensor(&format!("{p}.mlp.gate.weight"), device, DType::F32)?;
                let expert_bias = w.tensor(&format!("{p}.mlp.gate.expert_bias"), device, DType::F32)?;
                let alpha_gu_dev = w.tensor(&format!("{p}.mlp.experts.gate_up_proj_alpha"), device, DType::F32)?;
                let alpha_dn_dev = w.tensor(&format!("{p}.mlp.experts.down_proj_alpha"), device, DType::F32)?;
                let alpha_dn: Vec<f32> = alpha_dn_dev.to_vec1::<f32>().map_err(fe)?;
                let shared = DenseMlp {
                    gate_proj: w.linear(&format!("{p}.mlp.shared_experts.gate_proj.weight"), device, ACT)?,
                    up_proj: w.linear(&format!("{p}.mlp.shared_experts.up_proj.weight"), device, ACT)?,
                    down_proj: w.linear(&format!("{p}.mlp.shared_experts.down_proj.weight"), device, ACT)?,
                    limit: cfg.shared_swiglu_limit(l),
                };
                MlpBlock::Moe(MoeBlock {
                    layer_idx: l,
                    router_w,
                    expert_bias,
                    alpha_dn,
                    alpha_gu_dev,
                    alpha_dn_dev,
                    expert_limit: cfg.expert_swiglu_limit(l),
                    shared,
                    zc: Mutex::new(None),
                    counts: Mutex::new(vec![0.0f32; t.num_experts]),
                })
            } else {
                MlpBlock::Dense(DenseMlp {
                    gate_proj: w.linear(&format!("{p}.mlp.gate_proj.weight"), device, ACT)?,
                    up_proj: w.linear(&format!("{p}.mlp.up_proj.weight"), device, ACT)?,
                    down_proj: w.linear(&format!("{p}.mlp.down_proj.weight"), device, ACT)?,
                    limit: 0.0,
                })
            };

            layers.push(Layer { input_norm, attn, post_norm, mlp });
        }

        let (cos_table, sin_table) = build_rope_tables(max_seq, t.qk_rope_head_dim, t.rope_theta, device)?;

        Ok(Self {
            config: cfg,
            device,
            embed,
            layers,
            norm,
            lm_head,
            cos_table,
            sin_table,
            expert_source,
            zc_pool,
            zc_slots,
            _host_mirror: host_mirror,
        })
    }

    pub fn zc_active_layers(&self) -> usize {
        self.layers
            .iter()
            .filter(|l| match &l.mlp {
                MlpBlock::Moe(m) => m.zc.lock().unwrap_or_else(|e| e.into_inner()).is_some(),
                MlpBlock::Dense(_) => false,
            })
            .count()
    }

    pub fn moe_layer_count(&self) -> usize {
        self.layers.iter().filter(|l| matches!(l.mlp, MlpBlock::Moe(_))).count()
    }

    pub fn host_mirror(&self) -> Option<&OffloadPinCacheGuard> {
        self._host_mirror.as_ref()
    }

    fn ensure_zc(&self, moe: &MoeBlock) -> R<bool> {
        let Some(pool) = &self.zc_pool else { return Ok(false) };
        let mut guard = moe.zc.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_some() {
            return Ok(true);
        }
        let e_n = self.config.text.num_experts;
        let mut blobs = Vec::with_capacity(e_n);
        for e in 0..e_n {
            let Some(b) = self.expert_source.blob_addrs4(moe.layer_idx, e) else {
                return Ok(false);
            };
            blobs.push(b);
        }
        let counts = moe.counts.lock().unwrap_or_else(|e| e.into_inner());
        let has_seed = counts.iter().any(|&c| c > 0.0);
        let seed = if has_seed { Some(counts.as_slice()) } else { None };
        let inter = self.config.text.moe_intermediate_size;
        let h = self.config.text.hidden_size;
        let built = ZcLayer::build_from_blobs(
            &blobs,
            DType::NVFP4,
            (2 * inter, h),
            (h, inter),
            pool,
            seed,
        )?;
        let ok = built.is_some();
        *guard = built;
        Ok(ok)
    }

    fn graph_stamp(&self) -> u64 {
        let slots = self.zc_pool.as_ref().map(|p| p.slots_per_layer()).unwrap_or(self.zc_slots);
        (self.zc_active_layers() as u64) << 16 | (slots as u64)
    }

    /// Прогон `ids` (префилл `T > 1` или декод `T = 1` через CUDA-граф). Возвращает логиты `[1, V]` F32.
    pub fn forward(&self, ids: &[u32], cache: &mut ModelCache) -> R<Tensor> {
        let t = ids.len();
        let pos0 = cache.seq_len();
        if pos0 + t > cache.max_seq {
            return Err(ModelError::Forward(format!(
                "контекст переполнен: pos={pos0} + {t} > max_seq={}",
                cache.max_seq
            )));
        }
        let logits = if t == 1 && self.device.is_cuda() && !cache.graph_failed {
            if let Some(lg) = self.forward_decode_graphed(ids[0], pos0 as i32, cache)? {
                lg
            } else {
                let ids_t = Tensor::from_slice(ids, &[1], self.device).map_err(fe)?;
                let pos_t = Tensor::from_slice(&[pos0 as i32], &[1], self.device).map_err(fe)?;
                self.forward_core(&ids_t, &pos_t, 1, cache)?
            }
        } else {
            let ids_t = Tensor::from_slice(ids, &[t], self.device).map_err(fe)?;
            let pos_v: Vec<i32> = (pos0..pos0 + t).map(|p| p as i32).collect();
            let pos_t = Tensor::from_slice(&pos_v, &[t], self.device).map_err(fe)?;
            self.forward_core(&ids_t, &pos_t, t, cache)?
        };
        cache.ids.extend_from_slice(ids);
        Ok(logits)
    }

    fn forward_decode_graphed(&self, tok: u32, pos: i32, cache: &mut ModelCache) -> R<Option<Tensor>> {
        let Device::Cuda(ord) = self.device else { return Ok(None) };
        let stamp = self.graph_stamp();

        if let Some(dg) = &cache.decode_graph {
            if dg.stamp == stamp {
                upload_u32_fixed(&dg.tok_buf, tok)?;
                upload_i32_fixed(&dg.pos_buf, pos)?;
                dg.graph.0.launch().map_err(|e| ModelError::Forward(format!("ling32 graph launch: {e:?}")))?;
                cache.graph_launches += 1;
                return Ok(Some(dg.logits_buf.clone()));
            }
            cache.decode_graph = None;
            cache.warm_steps = 0;
        }

        cache.warm_steps += 1;
        if cache.warm_steps < 3 {
            return Ok(None);
        }
        if self.zc_pool.is_some() && self.zc_active_layers() < self.moe_layer_count() {
            return Ok(None);
        }

        let tok_buf = Tensor::from_slice(&[tok], &[1], self.device).map_err(fe)?;
        let pos_buf = Tensor::from_slice(&[pos], &[1], self.device).map_err(fe)?;
        let logits_buf = kern::empty(vec![1, self.config.text.vocab_size], DType::F32, self.device)?;
        let stream = synaptix_core::device::cuda::default_stream(ord).map_err(fe)?;
        stream.synchronize().map_err(|e| ModelError::Forward(format!("ling32 pre-capture sync: {e:?}")))?;

        let mut capture_err: Option<ModelError> = None;
        let mut cap = synaptix_infer::graph_capture::GraphCapturer::new(0);
        let cap_res = cap.capture_with(&stream, |_| {
            let out = self.forward_core(&tok_buf, &pos_buf, 1, cache).and_then(|lg| copy_d2d(&logits_buf, &lg));
            if let Err(e) = out {
                let msg = e.to_string();
                capture_err = Some(e);
                return Err(synaptix_infer::InferError::Other(msg));
            }
            Ok(())
        });
        match (cap_res, capture_err) {
            (Ok(g), None) => {
                g.launch().map_err(|e| ModelError::Forward(format!("ling32 graph launch: {e:?}")))?;
                cache.graph_launches += 1;
                cache.decode_graph = Some(DecodeGraph {
                    graph: GraphHandle(g),
                    tok_buf,
                    pos_buf,
                    logits_buf: logits_buf.clone(),
                    stamp,
                });
                Ok(Some(logits_buf))
            }
            (Err(e), _) => {
                eprintln!("[ling32] захват CUDA-графа не удался ({e}) — работаю без графа");
                cache.graph_failed = true;
                Ok(None)
            }
            (_, Some(e)) => {
                eprintln!("[ling32] захват CUDA-графа не удался ({e}) — работаю без графа");
                cache.graph_failed = true;
                Ok(None)
            }
        }
    }

    fn forward_core(&self, ids_t: &Tensor, pos_t: &Tensor, t: usize, cache: &ModelCache) -> R<Tensor> {
        let mut x = kern::gather_u16(&self.embed, ids_t)?; // [T, H] BF16
        let cfg = &self.config.text;
        let nh = cfg.num_attention_heads;
        let hd = cfg.head_dim;
        let qk_hd = self.config.qk_head_dim();
        let lora = cfg.kv_lora_rank;
        let nope = cfg.qk_nope_head_dim;
        let eps = cfg.rms_norm_eps;
        let kda_lb = cfg.kda_lower_bound.unwrap_or(-5.0);
        let kda_scale = 1.0f32 / (hd as f32).sqrt();
        let mla_scale = 1.0f32 / (qk_hd as f32).sqrt();

        for (l, layer) in self.layers.iter().enumerate() {
            let hn = rms_norm(&x, &layer.input_norm, eps).map_err(fe)?;
            let attn_out = match (&layer.attn, &cache.layers[l]) {
                (AttnBlock::Kda(kda), LayerState::Kda { conv_q, conv_k, conv_v, kda_state }) => {
                    let q_raw = kda.q_proj.forward(&hn).map_err(fe)?;
                    let k_raw = kda.k_proj.forward(&hn).map_err(fe)?;
                    let v_raw = kda.v_proj.forward(&hn).map_err(fe)?;
                    let q = kern::conv1d_silu(&q_raw, &kda.q_conv, conv_q)?
                        .reshape(vec![t, nh, hd]).map_err(fe)?;
                    let k = kern::conv1d_silu(&k_raw, &kda.k_conv, conv_k)?
                        .reshape(vec![t, nh, hd]).map_err(fe)?;
                    let v = kern::conv1d_silu(&v_raw, &kda.v_conv, conv_v)?
                        .reshape(vec![t, nh, hd]).map_err(fe)?;
                    let g_in = kda.f_proj.forward(&hn).map_err(fe)?
                        .reshape(vec![t, nh, hd]).map_err(fe)?;
                    let beta_in = hn.linear(&kda.b_proj).map_err(fe)?;
                    let o = kern::kda_step(&q, &k, &v, &g_in, &beta_in, &kda.a_log, &kda.dt_bias, kda_state, kda_lb, kda_scale)?;
                    let gate = kda.g_proj.forward(&hn).map_err(fe)?
                        .reshape(vec![t, nh, hd]).map_err(fe)?;
                    let o_norm = kern::rmsnorm_gated_sigmoid(&o, &gate, &kda.o_norm, eps)?;
                    let o_flat = o_norm.reshape(vec![t, nh * hd]).map_err(fe)?;
                    kda.o_proj.forward(&o_flat).map_err(fe)?
                }
                (AttnBlock::Mla(mla), LayerState::Mla { kv }) => {
                    let q_raw = mla.q_proj.forward(&hn).map_err(fe)?
                        .reshape(vec![t, nh, qk_hd]).map_err(fe)?;
                    // In-place pair-interleaved RoPE на q_rot ([.., 128..192])
                    kern::mla_rope_interleave(&q_raw, &self.cos_table, &self.sin_table, pos_t, t, nh, qk_hd, nope)?;

                    let ckv_raw = mla.kv_a_proj.forward(&hn).map_err(fe)?; // [T, 576]
                    // In-place pair-interleaved RoPE на k_rot ([.., 512..576])
                    kern::mla_rope_interleave(&ckv_raw, &self.cos_table, &self.sin_table, pos_t, t, 1, lora + cfg.qk_rope_head_dim, lora)?;
                    let c_kv = ckv_raw.narrow(1, 0, lora).map_err(fe)?.contiguous().map_err(fe)?;
                    let c_kv_norm = rms_norm(&c_kv, &mla.kv_a_norm, eps).map_err(fe)?;
                    kern::mla_kv_put(&c_kv_norm, &ckv_raw, kv, pos_t)?;

                    // Absorbed MLA: q_abs = q_nope @ W_uk → [T, NH, 512]
                    let q_abs = if t <= 8 {
                        kern::mla_bmm_bf16(&q_raw, &mla.w_uk_t, t, nh, lora, nope, qk_hd)?
                    } else {
                        let q_nope = q_raw.narrow(2, 0, nope).map_err(fe)?;
                        let q_nope_ht = q_nope.transpose(0, 1).map_err(fe)?.contiguous().map_err(fe)?;
                        let q_abs_ht = q_nope_ht.matmul(&mla.w_uk).map_err(fe)?;
                        q_abs_ht.transpose(0, 1).map_err(fe)?.contiguous().map_err(fe)?
                    };

                    let o_lat = if t == 1 {
                        kern::mla_decode_splitk(
                            &q_abs, &q_raw, kv, pos_t,
                            &cache.split_m, &cache.split_l, &cache.split_o,
                            nh, mla_scale,
                        )?
                    } else {
                        kern::mla_prefill(&q_abs, &q_raw, kv, pos_t, nh, mla_scale)?
                    };

                    // o = o_lat @ W_uv^T → [T, NH, 128]
                    let o = if t <= 8 {
                        kern::mla_bmm_bf16(&o_lat, &mla.w_uv, t, nh, cfg.v_head_dim, lora, lora)?
                    } else {
                        let o_lat_ht = o_lat.transpose(0, 1).map_err(fe)?.contiguous().map_err(fe)?;
                        let o_ht = o_lat_ht.matmul(&mla.w_uv_t).map_err(fe)?;
                        o_ht.transpose(0, 1).map_err(fe)?.contiguous().map_err(fe)?
                    };

                    if let Some(gp) = &mla.g_proj {
                        let gate = hn.linear(gp).map_err(fe)?; // [T, NH]
                        kern::mla_head_gate(&o, &gate)?;
                    }
                    let o_flat = o.reshape(vec![t, nh * cfg.v_head_dim]).map_err(fe)?;
                    mla.dense.forward(&o_flat).map_err(fe)?
                }
                _ => return Err(ModelError::Forward(format!("слой {l}: несоответствие типа кэша"))),
            };
            x = x.add(&attn_out).map_err(fe)?;

            let hn2 = rms_norm(&x, &layer.post_norm, eps).map_err(fe)?;
            let mlp_out = match &layer.mlp {
                MlpBlock::Dense(d) => d.forward(&hn2)?,
                MlpBlock::Moe(m) => self.forward_moe(m, &hn2)?,
            };
            x = x.add(&mlp_out).map_err(fe)?;
            if t > 1 {
                let n_layers = self.layers.len().max(1);
                synaptix_llm_common::prefill_progress::add(t * (l + 1) / n_layers - t * l / n_layers);
            }
        }

        let h_last = if t == 1 {
            x
        } else {
            x.narrow(0, t - 1, 1).map_err(fe)?.contiguous().map_err(fe)?
        };
        let h_norm = rms_norm(&h_last, &self.norm, eps).map_err(fe)?;
        let logits = self.lm_head.forward(&h_norm).map_err(fe)?;
        kern::to(&logits, DType::F32)
    }

    fn forward_moe(&self, moe: &MoeBlock, hn: &Tensor) -> R<Tensor> {
        let t = hn.dims()[0];
        let cfg = &self.config.text;
        let h = cfg.hidden_size;
        let k = cfg.num_experts_per_tok;

        let hn_f32 = kern::to(hn, DType::F32)?;
        let logits = hn_f32.linear(&moe.router_w).map_err(fe)?;
        let (idx_gpu, w_gpu) = kern::router_group_topk(
            &logits,
            &moe.expert_bias,
            cfg.n_group,
            cfg.topk_group,
            k,
            cfg.routed_scaling_factor,
        )?;

        let shared_out = moe.shared.forward(hn)?;

        // Zero-copy декод (T <= 4): 0 D2H-синхронизаций, BF16 без переполнения F16 до умножения на alpha!
        if t <= 4 && self.ensure_zc(moe)? {
            let pool = self.zc_pool.as_ref().unwrap();
            let guard = moe.zc.lock().unwrap_or_else(|e| e.into_inner());
            let zc = guard.as_ref().unwrap();
            let (gu_t, dn_t, iota) = zc.stage(pool, &idx_gpu)?;
            let gu = if t == 1 {
                gu_t.gemv_indexed_dense(&iota, hn, false).map_err(fe)?
            } else {
                let rep_ids: Vec<u32> = (0..t as u32).flat_map(|i| std::iter::repeat_n(i, k)).collect();
                let rep_t = Tensor::from_slice(&rep_ids, &[t * k], self.device).map_err(fe)?;
                let x_rows = kern::gather_u16(hn, &rep_t)?;
                gu_t.gemv_indexed_dense(&iota, &x_rows, true).map_err(fe)?
            };
            let act = kern::swiglu_alpha_limit(&gu, Some(&moe.alpha_gu_dev), Some(&idx_gpu), moe.expert_limit)?;
            let dn = dn_t.gemv_indexed_dense(&iota, &act, true).map_err(fe)?;
            let routed = kern::weighted_sum_alpha(&dn, &moe.alpha_dn_dev, &idx_gpu, &w_gpu, t, k)?;
            return routed.add(&shared_out).map_err(fe);
        }

        // Префилл: забираем индексы/веса на хост и обновляем статистику экспертов
        let idx_host: Vec<u32> = idx_gpu.to_vec1::<u32>().map_err(fe)?;
        let w_host: Vec<f32> = w_gpu.to_vec1::<f32>().map_err(fe)?;
        {
            let mut counts = moe.counts.lock().unwrap_or_else(|e| e.into_inner());
            for &e in &idx_host {
                if let Some(c) = counts.get_mut(e as usize) {
                    *c += 1.0;
                }
            }
        }

        let dev = self.device;
        let acc = kern::zeros(vec![t, h], DType::F32, dev)?;

        // Быстрый групповой zero-copy префилл через VRAM-слоты + gemm_grouped_dense_rows (FP8 MMA):
        // вместо 512 отдельных fetch + nvfp4_w_repack — ~8–9 групп по половине слотов VRAM.
        if self.ensure_zc(moe)? {
            let pool = self.zc_pool.as_ref().unwrap();
            let guard = moe.zc.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(zc) = guard.as_ref() {
                let mut order: Vec<u32> = (0..(t * k) as u32).collect();
                order.sort_unstable_by_key(|p| (idx_host[*p as usize], *p));
                let mut segs: Vec<(u32, usize, usize)> = Vec::new();
                let mut i = 0usize;
                while i < order.len() {
                    let e = idx_host[order[i] as usize];
                    let mut j = i + 1;
                    while j < order.len() && idx_host[order[j] as usize] == e {
                        j += 1;
                    }
                    segs.push((e, i, j));
                    i = j;
                }
                let rows_all: Vec<u32> = order.iter().map(|p| *p / k as u32).collect();
                let exp_all: Vec<u32> = order.iter().map(|p| idx_host[*p as usize]).collect();
                let w_alpha_all: Vec<f32> = order
                    .iter()
                    .map(|p| {
                        let e = idx_host[*p as usize] as usize;
                        w_host[*p as usize] * moe.alpha_dn[e]
                    })
                    .collect();
                let xc = kern::contig(hn)?;
                let group = (zc.slots() / 2).max(1);
                for g in segs.chunks(group) {
                    let ids: Vec<u32> = g.iter().map(|s| s.0).collect();
                    let idx_g = Tensor::from_slice(&ids, &[ids.len()], dev).map_err(fe)?;
                    let (gu_t, dn_t, _) = zc.stage(pool, &idx_g)?;
                    let (r0, r1) = (g[0].1, g[g.len() - 1].2);
                    let segments: Vec<(u32, u32, u32)> = g
                        .iter()
                        .enumerate()
                        .map(|(u, s)| (u as u32, (s.1 - r0) as u32, (s.2 - r0) as u32))
                        .collect();
                    let row_idx = Tensor::from_slice(&rows_all[r0..r1], &[r1 - r0], dev).map_err(fe)?;
                    let gu = gu_t.gemm_grouped_dense_rows(&xc, Some(&row_idx), &segments, true).map_err(fe)?;
                    let exp_ids_g = Tensor::from_slice(&exp_all[r0..r1], &[r1 - r0], dev).map_err(fe)?;
                    let act = kern::swiglu_alpha_limit(&gu, Some(&moe.alpha_gu_dev), Some(&exp_ids_g), moe.expert_limit)?;
                    let dn = dn_t.gemm_grouped_dense_rows(&act, None, &segments, true).map_err(fe)?;
                    let w_t = Tensor::from_slice(&w_alpha_all[r0..r1], &[r1 - r0], dev).map_err(fe)?;
                    kern::scatter_add_bf16_w(&acc, &dn, &w_t, &row_idx)?;
                }
                drop(guard);
                let routed = kern::to(&acc, ACT)?;
                return routed.add(&shared_out).map_err(fe);
            }
        }

        // Фолбэк по бакетам экспертов (пока зеркало в RAM ещё докопируется)
        let e_n = cfg.num_experts;
        let mut buckets: Vec<Vec<(usize, f32)>> = vec![Vec::new(); e_n];
        for tok in 0..t {
            for s in 0..k {
                let e = idx_host[tok * k + s] as usize;
                let w = w_host[tok * k + s];
                buckets[e].push((tok, w));
            }
        }
        for (e, pairs) in buckets.iter().enumerate() {
            if pairs.is_empty() {
                continue;
            }
            let n = pairs.len();
            let tok_ids: Vec<u32> = pairs.iter().map(|&(tok, _)| tok as u32).collect();
            let a_dn = moe.alpha_dn[e];
            let wts: Vec<f32> = pairs.iter().map(|&(_, w)| w * a_dn).collect();
            let tok_t = Tensor::from_slice(&tok_ids, &[n], dev).map_err(fe)?;
            let x_e = hn.index_select(0, &tok_t).map_err(fe)?;

            let (gu_w, dn_w) = self.expert_source.fetch(moe.layer_idx, e, dev)?;
            let gu = gu_w.forward(&x_e).map_err(fe)?;
            let e_ids = Tensor::from_slice(&vec![e as u32; n], &[n], dev).map_err(fe)?;
            let act = kern::swiglu_alpha_limit(&gu, Some(&moe.alpha_gu_dev), Some(&e_ids), moe.expert_limit)?;
            let dn = dn_w.forward(&act).map_err(fe)?;
            let dn_f32 = kern::to(&dn, DType::F32)?;
            let w_t = Tensor::from_slice(&wts, &[n, 1], dev).map_err(fe)?;
            let weighted = dn_f32.broadcast_mul(&w_t).map_err(fe)?;
            kern::scatter_add(&acc, &weighted, &tok_t)?;
        }
        let routed = kern::to(&acc, ACT)?;
        routed.add(&shared_out).map_err(fe)
    }
}
