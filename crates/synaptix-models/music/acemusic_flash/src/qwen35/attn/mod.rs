use synaptix_core::{device::Device, dtype::DType, tensor::Tensor};

use crate::{
    config::Qwen35TowerConfig,
    loader::Comp,
    qwen35::{linear::Linear, norm::Qwen35RmsNorm, RopeTable},
    R,
};

pub struct KvState {
    k: Tensor,
    v: Tensor,
    len: usize,
    cap: usize,
}

impl KvState {
    pub fn new(num_kv: usize, max_len: usize, head_dim: usize, dtype: DType, device: Device) -> R<Self> {
        let k = Tensor::zeros(vec![1, num_kv, max_len, head_dim], dtype, device)?;
        let v = Tensor::zeros(vec![1, num_kv, max_len, head_dim], dtype, device)?;
        Ok(Self { k, v, len: 0, cap: max_len })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn truncate(&mut self, new_len: usize) {
        self.len = new_len.min(self.len);
    }

    pub fn active_kv(&self) -> R<(Tensor, Tensor)> {
        Ok((self.k.narrow(2, 0, self.len)?, self.v.narrow(2, 0, self.len)?))
    }

    pub fn preview_with(&mut self, k_extra: &Tensor, v_extra: &Tensor) -> R<(Tensor, Tensor)> {
        let add = k_extra.dims()[2];
        if self.len + add > self.cap {
            let next_cap = (self.len + add).next_power_of_two().max(self.cap * 2);
            let num_kv = self.k.dims()[1];
            let hd = self.k.dims()[3];
            let mut k_buf = Tensor::zeros(vec![1, num_kv, next_cap, hd], self.k.dtype(), self.k.device())?;
            let mut v_buf = Tensor::zeros(vec![1, num_kv, next_cap, hd], self.v.dtype(), self.v.device())?;
            if self.len > 0 {
                k_buf.kv_append_inplace(&self.k.narrow(2, 0, self.len)?.contiguous()?, 0)?;
                v_buf.kv_append_inplace(&self.v.narrow(2, 0, self.len)?.contiguous()?, 0)?;
            }
            self.k = k_buf;
            self.v = v_buf;
            self.cap = next_cap;
        }
        self.k.kv_append_inplace(k_extra, self.len)?;
        self.v.kv_append_inplace(v_extra, self.len)?;
        let total = self.len + add;
        Ok((self.k.narrow(2, 0, total)?, self.v.narrow(2, 0, total)?))
    }

    pub fn append_dev(&mut self, k_new: &Tensor, v_new: &Tensor, pos_dev: &Tensor) -> R<(&Tensor, &Tensor)> {
        self.k.kv_append_dev(k_new, pos_dev)?;
        self.v.kv_append_dev(v_new, pos_dev)?;
        Ok((&self.k, &self.v))
    }

    pub fn set_len(&mut self, new_len: usize) {
        self.len = new_len;
    }

    pub fn append(&mut self, k_new: &Tensor, v_new: &Tensor) -> R<(Tensor, Tensor)> {
        let add = k_new.dims()[2];
        if self.len + add > self.cap {
            let next_cap = (self.len + add).next_power_of_two().max(self.cap * 2);
            let num_kv = self.k.dims()[1];
            let hd = self.k.dims()[3];
            let mut k_buf = Tensor::zeros(vec![1, num_kv, next_cap, hd], self.k.dtype(), self.k.device())?;
            let mut v_buf = Tensor::zeros(vec![1, num_kv, next_cap, hd], self.v.dtype(), self.v.device())?;
            if self.len > 0 {
                k_buf.kv_append_inplace(&self.k.narrow(2, 0, self.len)?.contiguous()?, 0)?;
                v_buf.kv_append_inplace(&self.v.narrow(2, 0, self.len)?.contiguous()?, 0)?;
            }
            self.k = k_buf;
            self.v = v_buf;
            self.cap = next_cap;
        }
        self.k.kv_append_inplace(k_new, self.len)?;
        self.v.kv_append_inplace(v_new, self.len)?;
        self.len += add;
        Ok((self.k.narrow(2, 0, self.len)?, self.v.narrow(2, 0, self.len)?))
    }
}

pub struct FullAttention {
    qkv_proj: Linear,
    o_proj: Linear,
    q_norm: Qwen35RmsNorm,
    k_norm: Qwen35RmsNorm,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    q_dim: usize,
    kv_dim: usize,
    scale: f32,
}

impl FullAttention {
    pub fn load(comp: &Comp, prefix: &str, cfg: &Qwen35TowerConfig, dtype: DType) -> R<Self> {
        let head_dim = cfg.head_dim;
        let q_dim = cfg.num_attention_heads * 2 * head_dim;
        let kv_dim = cfg.num_key_value_heads * head_dim;
        let wq = comp.get(&format!("{prefix}.q_proj.weight"), dtype)?;
        let wk = comp.get(&format!("{prefix}.k_proj.weight"), dtype)?;
        let wv = comp.get(&format!("{prefix}.v_proj.weight"), dtype)?;
        let w_qkv = Tensor::cat(&[&wq, &wk, &wv], 0)?;
        Ok(Self {
            qkv_proj: Linear::from_dense(w_qkv, None),
            o_proj: Linear::load(comp, &format!("{prefix}.o_proj"), false, dtype)?,
            q_norm: Qwen35RmsNorm::load(comp, &format!("{prefix}.q_norm.weight"), cfg.rms_norm_eps, dtype)?,
            k_norm: Qwen35RmsNorm::load(comp, &format!("{prefix}.k_norm.weight"), cfg.rms_norm_eps, dtype)?,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim,
            q_dim,
            kv_dim,
            scale: (head_dim as f32).sqrt().recip(),
        })
    }

    pub fn new_kv(&self, max_len: usize, dtype: DType, device: Device) -> R<KvState> {
        KvState::new(self.num_kv_heads, max_len, self.head_dim, dtype, device)
    }

    fn project_qkv(
        &self,
        h: &Tensor,
        rope: &RopeTable,
        offset: usize,
    ) -> R<(Tensor, Tensor, Tensor, Tensor)> {
        let s = h.dims()[1];
        let qkv = self.qkv_proj.forward(h)?;
        let qg = qkv
            .narrow(2, 0, self.q_dim)?
            .contiguous()?
            .reshape(vec![1, s, self.num_heads, 2 * self.head_dim])?;
        let q_raw = qg.narrow(3, 0, self.head_dim)?.contiguous()?;
        let gate = qg
            .narrow(3, self.head_dim, self.head_dim)?
            .contiguous()?
            .reshape(vec![1, s, self.num_heads * self.head_dim])?;
        let q = self.q_norm.forward(&q_raw)?.transpose(1, 2)?.contiguous()?;
        let k_raw = qkv
            .narrow(2, self.q_dim, self.kv_dim)?
            .contiguous()?
            .reshape(vec![1, s, self.num_kv_heads, self.head_dim])?;
        let k = self.k_norm.forward(&k_raw)?.transpose(1, 2)?.contiguous()?;
        let v = qkv
            .narrow(2, self.q_dim + self.kv_dim, self.kv_dim)?
            .contiguous()?
            .reshape(vec![1, s, self.num_kv_heads, self.head_dim])?
            .transpose(1, 2)?
            .contiguous()?;
        let q_rot = rope.apply(&q, offset)?;
        let k_rot = rope.apply(&k, offset)?;
        Ok((q_rot, k_rot, v, gate))
    }

    pub fn forward_dev(
        &self,
        h: &Tensor,
        rope: &RopeTable,
        kv: &mut KvState,
        pos_dev: &Tensor,
        tcache_dev: &Tensor,
    ) -> R<Tensor> {
        let s = h.dims()[1];
        let qkv = self.qkv_proj.forward(h)?;
        let qg = qkv
            .narrow(2, 0, self.q_dim)?
            .contiguous()?
            .reshape(vec![1, s, self.num_heads, 2 * self.head_dim])?;
        let q_raw = qg.narrow(3, 0, self.head_dim)?.contiguous()?;
        let gate = qg
            .narrow(3, self.head_dim, self.head_dim)?
            .contiguous()?
            .reshape(vec![1, s, self.num_heads * self.head_dim])?;
        let q = self.q_norm.forward(&q_raw)?.transpose(1, 2)?.contiguous()?;
        let k_raw = qkv
            .narrow(2, self.q_dim, self.kv_dim)?
            .contiguous()?
            .reshape(vec![1, s, self.num_kv_heads, self.head_dim])?;
        let k = self.k_norm.forward(&k_raw)?.transpose(1, 2)?.contiguous()?;
        let v = qkv
            .narrow(2, self.q_dim + self.kv_dim, self.kv_dim)?
            .contiguous()?
            .reshape(vec![1, s, self.num_kv_heads, self.head_dim])?
            .transpose(1, 2)?
            .contiguous()?;
        let q_rot = rope.apply_dev(&q, pos_dev)?;
        let k_rot = rope.apply_dev(&k, pos_dev)?;
        let (k_buf, v_buf) = kv.append_dev(&k_rot, &v, pos_dev)?;
        let attn = if s > 1 {
            q_rot.flash_attention_prefill_dev(k_buf, v_buf, tcache_dev, self.scale, true)?
        } else {
            q_rot.flash_attention_dev(k_buf, v_buf, tcache_dev, self.scale, false)?
        };
        let out = attn
            .transpose(1, 2)?
            .contiguous()?
            .reshape(vec![1, s, self.num_heads * self.head_dim])?;
        let gated = out.mul(&gate.sigmoid()?)?;
        self.o_proj.forward(&gated)
    }

    pub fn forward_cached(&self, h: &Tensor, rope: &RopeTable, kv: &mut KvState) -> R<Tensor> {
        let s = h.dims()[1];
        let offset = kv.len();
        let (q, k, v, gate) = self.project_qkv(h, rope, offset)?;
        let (k_all, v_all) = kv.append(&k, &v)?;
        let attn = q.flash_attention(&k_all, &v_all, self.scale, s > 1)?;
        let out = attn
            .transpose(1, 2)?
            .contiguous()?
            .reshape(vec![1, s, self.num_heads * self.head_dim])?;
        let gated = out.mul(&gate.sigmoid()?)?;
        self.o_proj.forward(&gated)
    }

    pub fn forward_full(&self, h: &Tensor, rope: &RopeTable, causal: bool) -> R<Tensor> {
        let (out, _) = self.forward_full_with_query(h, rope, causal)?;
        Ok(out)
    }

    pub fn forward_full_with_query(
        &self,
        h: &Tensor,
        rope: &RopeTable,
        causal: bool,
    ) -> R<(Tensor, Tensor)> {
        let s = h.dims()[1];
        let (q, k, v, gate) = self.project_qkv(h, rope, 0)?;
        let attn = q.flash_attention(&k, &v, self.scale, causal)?;
        let out = attn
            .transpose(1, 2)?
            .contiguous()?
            .reshape(vec![1, s, self.num_heads * self.head_dim])?;
        let gated = out.mul(&gate.sigmoid()?)?;
        let mixed = self.o_proj.forward(&gated)?;
        let q_bshd = q.transpose(1, 2)?.contiguous()?;
        Ok((mixed, q_bshd))
    }
}
