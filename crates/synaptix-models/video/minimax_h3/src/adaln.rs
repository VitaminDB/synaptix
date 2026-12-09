use synaptix_core::{device::Device, dtype::DType, error::SynaptixError, tensor::Tensor};

use crate::config::{
    ADALN_CHUNKS, ADALN_MODALITIES, AUDIO_COND_TIMESTEP, FINAL_ADALN_CHUNKS,
    VISUAL_COND_TIMESTEP,
};
use crate::layout::{PackedLayout, SegmentKind};
use crate::scheduler::H3Scheduler;
use crate::H3Error;

type R<T> = Result<T, SynaptixError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimeRole {
    Base,
    Audio,
    VisualCond,
    AudioCond,
}

#[derive(Debug, Clone)]
pub struct RoleTable {
    pub roles: Vec<TimeRole>,
}

impl RoleTable {
    pub fn for_layout(layout: &PackedLayout) -> Self {
        let mut roles = vec![TimeRole::Base, TimeRole::Audio];
        if layout.has_visual_cond() {
            roles.push(TimeRole::VisualCond);
        }
        if layout.has_audio_cond() {
            roles.push(TimeRole::AudioCond);
        }
        Self { roles }
    }

    pub fn len(&self) -> usize {
        self.roles.len()
    }

    pub fn is_empty(&self) -> bool {
        self.roles.is_empty()
    }

    pub fn index(&self, role: TimeRole) -> usize {
        self.roles.iter().position(|r| *r == role).unwrap_or(0)
    }

    pub fn role_for(&self, kind: SegmentKind) -> TimeRole {
        match kind {
            SegmentKind::Text | SegmentKind::Video => TimeRole::Base,
            SegmentKind::Audio => TimeRole::Audio,
            SegmentKind::Cond | SegmentKind::RefImg => {
                if self.roles.contains(&TimeRole::VisualCond) {
                    TimeRole::VisualCond
                } else {
                    TimeRole::Base
                }
            }
            SegmentKind::RefAudio => {
                if self.roles.contains(&TimeRole::AudioCond) {
                    TimeRole::AudioCond
                } else {
                    TimeRole::Audio
                }
            }
        }
    }

    pub fn timesteps(
        &self,
        sched: &H3Scheduler,
        step: usize,
        visual_cond_aug: f32,
        audio_cond_aug: f32,
    ) -> Vec<f32> {
        let t_v = sched.video_t(step) as f32;
        let t_a = sched.audio_t(step) as f32;
        self.roles
            .iter()
            .map(|r| match r {
                TimeRole::Base => t_v,
                TimeRole::Audio => t_a,
                TimeRole::VisualCond => t_v.max(visual_cond_aug),
                TimeRole::AudioCond => t_a.max(audio_cond_aug),
            })
            .collect()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ModSegment {
    pub start: usize,
    pub stop: usize,
    pub row: usize,
}

pub fn mod_segments(
    layout: &PackedLayout,
    roles: &RoleTable,
    text_tags: Option<&[u8]>,
) -> Vec<ModSegment> {
    let mut out = Vec::with_capacity(layout.segments.len() + 8);
    for seg in &layout.segments {
        if seg.is_empty() {
            continue;
        }
        let role_base = roles.index(roles.role_for(seg.kind)) * ADALN_MODALITIES;
        if seg.kind == SegmentKind::Text {
            if let Some(tags) = text_tags {
                let n = seg.len();
                let tags = &tags[..n.min(tags.len())];
                let mut run_start = 0usize;
                for i in 1..=tags.len() {
                    if i == tags.len() || tags[i] != tags[run_start] {
                        out.push(ModSegment {
                            start: seg.start + run_start,
                            stop: seg.start + i,
                            row: role_base + tags[run_start] as usize,
                        });
                        run_start = i;
                    }
                }
                if tags.len() < n {
                    out.push(ModSegment {
                        start: seg.start + tags.len(),
                        stop: seg.stop,
                        row: role_base + crate::config::MODALITY_TEXT,
                    });
                }
                continue;
            }
        }
        if seg.kind == SegmentKind::Video && (layout.prefix_video_t > 0 || layout.suffix_video_t > 0) {
            let pref_rows = (layout.prefix_video_t * layout.frame_rows).min(seg.len());
            let suff_rows = (layout.suffix_video_t * layout.frame_rows).min(seg.len().saturating_sub(pref_rows));
            let cond_base = roles.index(TimeRole::VisualCond) * ADALN_MODALITIES;
            if pref_rows > 0 {
                out.push(ModSegment {
                    start: seg.start,
                    stop: seg.start + pref_rows,
                    row: cond_base + crate::config::MODALITY_VIDEO,
                });
            }
            let mid_start = seg.start + pref_rows;
            let mid_stop = seg.stop - suff_rows;
            if mid_start < mid_stop {
                out.push(ModSegment {
                    start: mid_start,
                    stop: mid_stop,
                    row: role_base + crate::config::MODALITY_VIDEO,
                });
            }
            if suff_rows > 0 {
                out.push(ModSegment {
                    start: mid_stop,
                    stop: seg.stop,
                    row: cond_base + crate::config::MODALITY_VIDEO,
                });
            }
            continue;
        }
        if seg.kind == SegmentKind::Audio && (layout.prefix_audio_t > 0 || layout.suffix_audio_t > 0) && layout.audio_t > 0 {
            let at = layout.audio_t;
            let pa = layout.prefix_audio_t.min(at);
            let sa = layout.suffix_audio_t.min(at.saturating_sub(pa));
            let cond_base = roles.index(TimeRole::AudioCond) * ADALN_MODALITIES;
            let channels = seg.len() / at;
            for ch in 0..channels {
                let ch_start = seg.start + ch * at;
                if pa > 0 {
                    out.push(ModSegment {
                        start: ch_start,
                        stop: ch_start + pa,
                        row: cond_base + crate::config::MODALITY_AUDIO,
                    });
                }
                let mid_start = ch_start + pa;
                let mid_stop = ch_start + at - sa;
                if mid_start < mid_stop {
                    out.push(ModSegment {
                        start: mid_start,
                        stop: mid_stop,
                        row: role_base + crate::config::MODALITY_AUDIO,
                    });
                }
                if sa > 0 {
                    out.push(ModSegment {
                        start: mid_stop,
                        stop: ch_start + at,
                        row: cond_base + crate::config::MODALITY_AUDIO,
                    });
                }
            }
            continue;
        }
        out.push(ModSegment {
            start: seg.start,
            stop: seg.stop,
            row: role_base + seg.kind.modality_tag(),
        });
    }
    out
}

pub fn timestep_sinusoidal(vals: &[f32], dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut emb = vec![0f32; vals.len() * dim];
    for (n, &t) in vals.iter().enumerate() {
        for i in 0..half {
            let freq = (-(10000f32.ln()) * (i as f32) / (half as f32)).exp();
            let ang = t * freq;
            emb[n * dim + i] = ang.cos();
            emb[n * dim + half + i] = ang.sin();
        }
    }
    emb
}

pub struct TimeEmbedder {
    proj_in_w: Tensor,
    proj_in_b: Tensor,
    proj_out_w: Tensor,
    proj_out_b: Tensor,
    freq_dim: usize,
}

impl TimeEmbedder {
    pub fn new(
        proj_in_w: Tensor,
        proj_in_b: Tensor,
        proj_out_w: Tensor,
        proj_out_b: Tensor,
        freq_dim: usize,
    ) -> Self {
        Self { proj_in_w, proj_in_b, proj_out_w, proj_out_b, freq_dim }
    }

    pub fn forward(&self, vals: &[f32], device: Device) -> R<Tensor> {
        let emb = timestep_sinusoidal(vals, self.freq_dim);
        let x = Tensor::from_vec(emb, vec![vals.len(), self.freq_dim], device)?;
        let h = x
            .matmul(&self.proj_in_w.transpose(0, 1)?.contiguous()?)?
            .broadcast_add(&self.proj_in_b)?;
        let h = h.silu()?;
        h.matmul(&self.proj_out_w.transpose(0, 1)?.contiguous()?)?
            .broadcast_add(&self.proj_out_b)
    }
}

pub struct AdalnProj {
    w: Tensor,
    b: Tensor,
    expand: usize,
    modalities: usize,
    hidden: usize,
    /// Для свёрнутой проекции ранга R (обычно 8): `(basis [R, hidden], mean [hidden])`.
    folded: Option<(Tensor, Tensor)>,
}

impl AdalnProj {
    pub fn new(w: Tensor, b: Tensor, expand: usize, modalities: usize, hidden: usize) -> Self {
        Self { w, b, expand, modalities, hidden, folded: None }
    }

    pub fn new_folded(
        w: Tensor,
        b: Tensor,
        expand: usize,
        modalities: usize,
        hidden: usize,
        basis: Tensor,
        mean: Tensor,
    ) -> Self {
        Self { w, b, expand, modalities, hidden, folded: Some((basis, mean)) }
    }

    pub fn expand(&self) -> usize {
        self.expand
    }

    pub fn modalities(&self) -> usize {
        self.modalities
    }

    pub fn forward(&self, t_emb: &Tensor) -> R<Tensor> {
        let m = t_emb.dims()[0];
        let x = t_emb.silu()?;
        let x = if x.dtype() == self.w.dtype() { x } else { x.to_dtype(self.w.dtype())? };
        let x = if let Some((basis, mean)) = &self.folded {
            x.broadcast_sub(mean)?
                .matmul(&basis.transpose(0, 1)?.contiguous()?)?
        } else {
            x
        };
        let y = x
            .matmul(&self.w.transpose(0, 1)?.contiguous()?)?
            .broadcast_add(&self.b)?;
        y.reshape(vec![m * self.modalities, self.expand, self.hidden])?
            .permute([1, 0, 2])?
            .contiguous()
    }
}

pub struct AdalnCache {
    blocks: Vec<Tensor>,
    final_layer: Tensor,
    pub rows: usize,
    pub final_rows: usize,
    pub hidden: usize,
    pub steps: usize,
}

impl AdalnCache {
    pub fn new(
        blocks: Vec<Tensor>,
        final_layer: Tensor,
        rows: usize,
        final_rows: usize,
        hidden: usize,
        steps: usize,
    ) -> Self {
        Self { blocks, final_layer, rows, final_rows, hidden, steps }
    }

    pub fn block_bytes(&self) -> usize {
        self.blocks
            .iter()
            .map(|t| t.dtype().bytes_for_numel(t.dims().iter().product::<usize>()))
            .sum::<usize>()
            + self
                .final_layer
                .dtype()
                .bytes_for_numel(self.final_layer.dims().iter().product::<usize>())
    }

    pub fn chunk(&self, block: usize, step: usize, chunk: usize) -> R<Tensor> {
        self.blocks[block]
            .narrow(0, step, 1)?
            .narrow(1, chunk, 1)?
            .contiguous()?
            .reshape(vec![self.rows, self.hidden])
    }

    pub fn row(&self, block: usize, step: usize, chunk: usize, row: usize) -> R<Tensor> {
        self.blocks[block]
            .narrow(0, step, 1)?
            .narrow(1, chunk, 1)?
            .narrow(2, row, 1)?
            .contiguous()?
            .reshape(vec![1, self.hidden])
    }

    pub fn final_chunk(&self, step: usize, chunk: usize) -> R<Tensor> {
        self.final_layer
            .narrow(0, step, 1)?
            .narrow(1, chunk, 1)?
            .contiguous()?
            .reshape(vec![self.final_rows, self.hidden])
    }

    pub fn final_row(&self, step: usize, chunk: usize, row: usize) -> R<Tensor> {
        self.final_layer
            .narrow(0, step, 1)?
            .narrow(2, row, 1)?
            .narrow(1, chunk, 1)?
            .contiguous()?
            .reshape(vec![1, self.hidden])
    }

    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }
}

pub struct AdalnPlan {
    pub roles: RoleTable,
    pub timesteps: Vec<Vec<f32>>,
    pub visual_cond_aug: f32,
    pub audio_cond_aug: f32,
}

impl AdalnPlan {
    pub fn build(
        layout: &PackedLayout,
        sched: &H3Scheduler,
        visual_cond_aug: Option<f32>,
        audio_cond_aug: Option<f32>,
    ) -> Self {
        let roles = RoleTable::for_layout(layout);
        let vis = visual_cond_aug.unwrap_or(VISUAL_COND_TIMESTEP);
        let aud = audio_cond_aug.unwrap_or(AUDIO_COND_TIMESTEP);
        let timesteps = (0..sched.steps())
            .map(|s| roles.timesteps(sched, s, vis, aud))
            .collect();
        Self { roles, timesteps, visual_cond_aug: vis, audio_cond_aug: aud }
    }

    pub fn steps(&self) -> usize {
        self.timesteps.len()
    }

    pub fn rows(&self) -> usize {
        self.roles.len() * ADALN_MODALITIES
    }

    pub fn final_rows(&self) -> usize {
        self.roles.len()
    }

    pub fn estimated_bytes(&self, num_blocks: usize, hidden: usize, dtype: DType) -> usize {
        let per_block = self.steps() * ADALN_CHUNKS * self.rows() * hidden;
        let final_layer = self.steps() * FINAL_ADALN_CHUNKS * self.final_rows() * hidden;
        dtype.bytes_for_numel(per_block * num_blocks + final_layer)
    }
}

pub fn stack_steps(per_step: Vec<Tensor>, dtype: DType) -> Result<Tensor, H3Error> {
    let refs: Vec<&Tensor> = per_step.iter().collect();
    let t = Tensor::stack(&refs, 0)?;
    Ok(if t.dtype() == dtype { t } else { t.to_dtype(dtype)? })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{MODALITY_AUDIO, MODALITY_VIDEO};
    use crate::layout::{LayoutRequest, PackedLayout};

    #[test]
    fn prefix_splits_video_and_stereo_audio_segments() {
        let req = LayoutRequest::new(16, 12, 6, 8, 40).with_prefix(7, 15);
        let layout = PackedLayout::build(&req).unwrap();
        assert!(layout.has_visual_cond());
        assert!(layout.has_audio_cond());
        let roles = RoleTable::for_layout(&layout);
        assert_eq!(roles.roles, vec![TimeRole::Base, TimeRole::Audio, TimeRole::VisualCond, TimeRole::AudioCond]);

        let segs = mod_segments(&layout, &roles, None);
        let frame_rows = (6 / 2) * (8 / 2); // 12 tokens per latent video frame
        let vis_row = roles.index(TimeRole::VisualCond) * ADALN_MODALITIES + MODALITY_VIDEO;
        let base_vid_row = roles.index(TimeRole::Base) * ADALN_MODALITIES + MODALITY_VIDEO;
        let aud_cond_row = roles.index(TimeRole::AudioCond) * ADALN_MODALITIES + MODALITY_AUDIO;
        let aud_row = roles.index(TimeRole::Audio) * ADALN_MODALITIES + MODALITY_AUDIO;

        let vid_seg = layout.segments.iter().find(|s| s.kind == SegmentKind::Video).unwrap();
        let vid_mods: Vec<_> = segs.iter().filter(|m| m.start >= vid_seg.start && m.stop <= vid_seg.stop).collect();
        assert_eq!(vid_mods.len(), 2);
        assert_eq!(vid_mods[0].row, vis_row);
        assert_eq!(vid_mods[0].stop - vid_mods[0].start, 7 * frame_rows);
        assert_eq!(vid_mods[1].row, base_vid_row);
        assert_eq!(vid_mods[1].stop - vid_mods[1].start, 5 * frame_rows);

        let aud_seg = layout.segments.iter().find(|s| s.kind == SegmentKind::Audio).unwrap();
        let aud_mods: Vec<_> = segs.iter().filter(|m| m.start >= aud_seg.start && m.stop <= aud_seg.stop).collect();
        assert_eq!(aud_mods.len(), 4);
        assert_eq!((aud_mods[0].row, aud_mods[0].stop - aud_mods[0].start), (aud_cond_row, 15));
        assert_eq!((aud_mods[1].row, aud_mods[1].stop - aud_mods[1].start), (aud_row, 25));
        assert_eq!((aud_mods[2].row, aud_mods[2].stop - aud_mods[2].start), (aud_cond_row, 15));
        assert_eq!((aud_mods[3].row, aud_mods[3].stop - aud_mods[3].start), (aud_row, 25));
    }
}
