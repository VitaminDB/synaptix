use synaptix_core::{device::Device, dtype::DType, tensor::Tensor};
use synaptix_ops::{activation::silu, conv::causal_conv1d::causal_conv1d};

use crate::{
    config::Qwen35TowerConfig,
    loader::Comp,
    qwen35::{linear::Linear, norm::gated_rms_norm},
    R,
};

pub struct GdnSnapPool {
    pub conv: Tensor,
    pub ssm: Tensor,
}

pub struct GdnState {
    pub conv_state: Tensor,
    pub ssm_state: Tensor,
}

impl GdnState {
    pub fn zeros(
        conv_dim: usize,
        conv_k: usize,
        num_v: usize,
        dk: usize,
        dv: usize,
        dtype: DType,
        device: Device,
    ) -> R<Self> {
        let conv_state = Tensor::zeros(vec![conv_k - 1, conv_dim], dtype, device)?;
        let ssm_state = Tensor::zeros(vec![num_v, dk, dv], DType::F32, device)?;
        Ok(Self { conv_state, ssm_state })
    }

    pub fn snapshot(&self) -> R<Self> {
        let mut cs = Tensor::zeros(self.conv_state.dims().to_vec(), self.conv_state.dtype(), self.conv_state.device())?;
        cs.copy_from(&self.conv_state)?;
        let mut ss = Tensor::zeros(self.ssm_state.dims().to_vec(), self.ssm_state.dtype(), self.ssm_state.device())?;
        ss.copy_from(&self.ssm_state)?;
        Ok(Self { conv_state: cs, ssm_state: ss })
    }

    pub fn snapshot_into(&self, dst: &mut Self) -> R<()> {
        dst.conv_state.copy_from(&self.conv_state)?;
        dst.ssm_state.copy_from(&self.ssm_state)?;
        Ok(())
    }

    pub fn restore(&mut self, snap: &Self) -> R<()> {
        self.conv_state.copy_from(&snap.conv_state)?;
        self.ssm_state.copy_from(&snap.ssm_state)?;
        Ok(())
    }

    pub fn clear(&mut self) -> R<()> {
        let zc = Tensor::zeros(self.conv_state.dims().to_vec(), self.conv_state.dtype(), self.conv_state.device())?;
        let zs = Tensor::zeros(self.ssm_state.dims().to_vec(), self.ssm_state.dtype(), self.ssm_state.device())?;
        self.conv_state.copy_from(&zc)?;
        self.ssm_state.copy_from(&zs)?;
        Ok(())
    }

    pub fn new_snap_pool(&self, max_snaps: usize) -> R<GdnSnapPool> {
        let cd = self.conv_state.dims();
        let sd = self.ssm_state.dims();
        let conv = Tensor::zeros(
            vec![max_snaps, cd[0], cd[1]],
            self.conv_state.dtype(),
            self.conv_state.device(),
        )?;
        let ssm = Tensor::zeros(
            vec![max_snaps, sd[0], sd[1], sd[2]],
            self.ssm_state.dtype(),
            self.ssm_state.device(),
        )?;
        Ok(GdnSnapPool { conv, ssm })
    }

    pub fn restore_from_pool(&mut self, pool: &GdnSnapPool, step_idx: usize) -> R<()> {
        let c = pool.conv.narrow(0, step_idx, 1)?.squeeze(0)?.contiguous()?;
        let s = pool.ssm.narrow(0, step_idx, 1)?.squeeze(0)?.contiguous()?;
        self.conv_state.copy_from(&c)?;
        self.ssm_state.copy_from(&s)?;
        Ok(())
    }
}

pub struct GatedDeltaNet {
    in_proj_all: Linear,
    out_proj: Linear,
    conv_w_2d: Tensor,
    conv_w_q_3d: Option<Tensor>,
    dt_bias: Tensor,
    a_log: Tensor,
    norm_w: Tensor,
    num_k: usize,
    num_v: usize,
    dk: usize,
    dv: usize,
    conv_dim: usize,
    value_dim: usize,
    conv_k: usize,
    q_scale: f32,
    eps: f32,
}

impl GatedDeltaNet {
    pub fn load(
        comp: &Comp,
        prefix: &str,
        cfg: &Qwen35TowerConfig,
        keep_q_conv: bool,
        dtype: DType,
    ) -> R<Self> {
        let num_k = cfg.linear_num_key_heads;
        let num_v = cfg.linear_num_value_heads;
        let dk = cfg.linear_key_head_dim;
        let dv = cfg.linear_value_head_dim;
        let conv_k = cfg.linear_conv_kernel_dim;
        let key_dim = num_k * dk;
        let value_dim = num_v * dv;
        let conv_dim = 2 * key_dim + value_dim;
        let conv_w_3d = comp.get(&format!("{prefix}.conv1d.weight"), dtype)?;
        let conv_w_2d = conv_w_3d.reshape(vec![conv_dim, conv_k])?;
        let conv_w_q_3d = if keep_q_conv {
            Some(conv_w_3d.narrow(0, 0, key_dim)?.contiguous()?)
        } else {
            None
        };
        let w_qkv = comp.get(&format!("{prefix}.in_proj_qkv.weight"), dtype)?;
        let w_z = comp.get(&format!("{prefix}.in_proj_z.weight"), dtype)?;
        let w_a = comp.get(&format!("{prefix}.in_proj_a.weight"), dtype)?;
        let w_b = comp.get(&format!("{prefix}.in_proj_b.weight"), dtype)?;
        let w_all = Tensor::cat(&[&w_qkv, &w_z, &w_a, &w_b], 0)?;
        Ok(Self {
            in_proj_all: Linear::from_dense(w_all, None),
            out_proj: Linear::load(comp, &format!("{prefix}.out_proj"), false, dtype)?,
            conv_w_2d,
            conv_w_q_3d,
            dt_bias: comp.get(&format!("{prefix}.dt_bias"), DType::F32)?,
            a_log: comp.get(&format!("{prefix}.A_log"), DType::F32)?,
            norm_w: comp.get(&format!("{prefix}.norm.weight"), dtype)?,
            num_k,
            num_v,
            dk,
            dv,
            conv_dim,
            value_dim,
            conv_k,
            q_scale: (dk as f32).sqrt().recip(),
            eps: cfg.rms_norm_eps,
        })
    }

    pub fn new_state(&self, dtype: DType, device: Device) -> R<GdnState> {
        GdnState::zeros(self.conv_dim, self.conv_k, self.num_v, self.dk, self.dv, dtype, device)
    }

    pub fn forward_prefill(&self, h: &Tensor, state: &mut GdnState) -> R<Tensor> {
        let s = h.dims()[1];
        let dtype = h.dtype();
        let all = self.in_proj_all.forward(h)?;
        let qkv = all.narrow(2, 0, self.conv_dim)?.contiguous()?;
        let z = all
            .narrow(2, self.conv_dim, self.value_dim)?
            .contiguous()?
            .reshape(vec![1, s, self.num_v, self.dv])?;
        let a = all
            .narrow(2, self.conv_dim + self.value_dim, self.num_v)?
            .contiguous()?
            .to_dtype(DType::F16)?;
        let b = all
            .narrow(2, self.conv_dim + self.value_dim + self.num_v, self.num_v)?
            .contiguous()?
            .to_dtype(DType::F16)?;
        let chunk_size = if s <= 16 { 16 } else { 64 };
        let out = qkv.linear_attn_chunk_prefill(
            &self.conv_w_2d,
            &a,
            &b,
            &self.dt_bias,
            &self.a_log,
            &mut state.conv_state,
            &mut state.ssm_state,
            self.num_k,
            self.num_v,
            self.dk,
            self.dv,
            self.conv_k,
            chunk_size,
            self.q_scale,
            true,
        )?;
        let core = out
            .transpose(0, 1)?
            .contiguous()?
            .reshape(vec![1, s, self.num_v, self.dv])?
            .to_dtype(dtype)?;
        let normed = gated_rms_norm(&core, &z, &self.norm_w, self.eps)?
            .reshape(vec![1, s, self.value_dim])?;
        self.out_proj.forward(&normed)
    }

    pub fn forward_decode(&self, h: &Tensor, state: &mut GdnState) -> R<Tensor> {
        let h2 = h.reshape(vec![1, h.dims()[2]])?;
        let all = self.in_proj_all.forward(&h2)?;
        let qkv = all.narrow(1, 0, self.conv_dim)?;
        let z = all.narrow(1, self.conv_dim, self.value_dim)?;
        let a = all.narrow(1, self.conv_dim + self.value_dim, self.num_v)?;
        let b = all.narrow(1, self.conv_dim + self.value_dim + self.num_v, self.num_v)?;
        let out = qkv.linear_attn_decode_step(
            &self.conv_w_2d,
            &a,
            &b,
            &self.dt_bias,
            &self.a_log,
            &z,
            &self.norm_w,
            &mut state.conv_state,
            &mut state.ssm_state,
            self.num_k,
            self.num_v,
            self.dk,
            self.dv,
            self.conv_k,
            self.q_scale,
            self.eps,
            false,
        )?;
        let out3 = out.reshape(vec![1, 1, self.value_dim])?;
        self.out_proj.forward(&out3)
    }

    pub fn forward_verify_steps(
        &self,
        h: &Tensor,
        state: &mut GdnState,
        pool: &mut GdnSnapPool,
    ) -> R<Tensor> {
        let s = h.dims()[1];
        let all = self.in_proj_all.forward(h)?;
        let out = all.linear_attn_verify_steps(
            &self.conv_w_2d,
            &self.dt_bias,
            &self.a_log,
            &self.norm_w,
            &mut state.conv_state,
            &mut state.ssm_state,
            &mut pool.conv,
            &mut pool.ssm,
            s,
            self.num_k,
            self.num_v,
            self.dk,
            self.dv,
            self.conv_k,
            self.q_scale,
            self.eps,
            false,
        )?;
        self.out_proj.forward(&out)
    }

    pub fn forward_full(&self, h: &Tensor) -> R<Tensor> {
        let mut st = self.new_state(h.dtype(), h.device())?;
        self.forward_prefill(h, &mut st)
    }

    pub fn forward_full_with_query(&self, h: &Tensor) -> R<(Tensor, Tensor)> {
        let s = h.dims()[1];
        let dtype = h.dtype();
        let key_dim = self.num_k * self.dk;
        let all = self.in_proj_all.forward(h)?;
        let qkv = all.narrow(2, 0, self.conv_dim)?.contiguous()?;
        let z = all
            .narrow(2, self.conv_dim, self.value_dim)?
            .contiguous()?
            .reshape(vec![1, s, self.num_v, self.dv])?;
        let a = all
            .narrow(2, self.conv_dim + self.value_dim, self.num_v)?
            .contiguous()?
            .to_dtype(DType::F16)?;
        let b = all
            .narrow(2, self.conv_dim + self.value_dim + self.num_v, self.num_v)?
            .contiguous()?
            .to_dtype(DType::F16)?;
        let mut state = self.new_state(dtype, h.device())?;
        let chunk_size = if s <= 16 { 16 } else { 64 };
        let out = qkv.linear_attn_chunk_prefill(
            &self.conv_w_2d,
            &a,
            &b,
            &self.dt_bias,
            &self.a_log,
            &mut state.conv_state,
            &mut state.ssm_state,
            self.num_k,
            self.num_v,
            self.dk,
            self.dv,
            self.conv_k,
            chunk_size,
            self.q_scale,
            true,
        )?;
        let core = out
            .transpose(0, 1)?
            .contiguous()?
            .reshape(vec![1, s, self.num_v, self.dv])?
            .to_dtype(dtype)?;
        let normed = gated_rms_norm(&core, &z, &self.norm_w, self.eps)?
            .reshape(vec![1, s, self.value_dim])?;
        let mixed = self.out_proj.forward(&normed)?;

        let q_raw = qkv.narrow(2, 0, key_dim)?.transpose(1, 2)?.contiguous()?;
        let cw = self.conv_w_q_3d.as_ref().unwrap();
        let q_conv = causal_conv1d(&q_raw, cw, None, 1)?;
        let q_act = silu(&q_conv)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape(vec![1, s, self.num_k, self.dk])?;
        Ok((mixed, q_act))
    }
}
