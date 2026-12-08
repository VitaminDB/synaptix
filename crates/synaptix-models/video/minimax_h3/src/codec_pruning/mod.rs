pub mod signals;

use crate::refs::{encoder_sample_indices, RefMedia};
use crate::text_encoder::RefItem;

const IMAGE_MOTION_PX: f32 = 4.0;
const IMAGE_RESIDUAL: f32 = 1.5;
const IMAGE_RESIDUAL_SHORT_SIDE: f32 = 1024.0;

const VIDEO_MOTION_PX: f32 = 5.0;
const VIDEO_RESIDUAL: f32 = 1.0;
const VIDEO_DEFAULT_DROP: f32 = 0.70;
const PRIORITY_LAM: f32 = 1.0;
const VLM_PICTURE_SCALE: f32 = 0.25;

#[derive(Debug, Clone)]
pub struct PruneMasks {
    pub t: usize,
    pub h: usize,
    pub w: usize,
    pub keep: Vec<bool>,
    pub vlm_keep: Vec<bool>,
}

impl PruneMasks {
    pub fn kept_count(&self) -> usize {
        self.keep.iter().filter(|&&b| b).count()
    }

    pub fn total_count(&self) -> usize {
        self.keep.len()
    }

    pub fn drop_ratio(&self) -> f32 {
        if self.keep.is_empty() {
            return 0.0;
        }
        1.0 - self.kept_count() as f32 / self.keep.len() as f32
    }
}

pub fn frame_groups(num_frames: usize) -> Vec<usize> {
    let mut starts = Vec::new();
    let mut start = 0usize;
    while start < num_frames {
        starts.push(start);
        let end = (start + 17).min(num_frames);
        let mut f = start + 1;
        while f < end {
            starts.push(f);
            f += 4;
        }
        start += 17;
    }
    starts
}

fn aggregate_tokens(
    sig: &signals::MbSignals,
    frames: usize,
    width: usize,
    height: usize,
    groups: &[usize],
) -> (Vec<f32>, Vec<f32>) {
    let mb_w = width / 16;
    let mb_h = height / 16;
    let tok_w = width / 32;
    let tok_h = height / 32;
    let tok_t = groups.len();
    let n = tok_t * tok_h * tok_w;
    let mut motion = vec![0.0f32; n];
    let mut res = vec![0.0f32; n];
    let mb_per_frame = mb_w * mb_h;

    for (gi, &g_start) in groups.iter().enumerate() {
        let g_end = if gi + 1 < groups.len() { groups[gi + 1] } else { frames };
        for f in g_start..g_end {
            let f_off = f * mb_per_frame;
            for ty in 0..tok_h {
                for tx in 0..tok_w {
                    let mut m_max = 0.0f32;
                    let mut r_sum = 0.0f32;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let idx = f_off + (ty * 2 + dy) * mb_w + (tx * 2 + dx);
                            if !sig.skip[idx] {
                                m_max = m_max.max(sig.motion_sq[idx]);
                                r_sum += sig.residual_sum[idx];
                            }
                        }
                    }
                    let tidx = (gi * tok_h + ty) * tok_w + tx;
                    motion[tidx] = motion[tidx].max(m_max);
                    res[tidx] = res[tidx].max(r_sum);
                }
            }
        }
    }

    for i in 0..n {
        motion[i] = motion[i].sqrt();
        res[i] /= 1024.0;
    }
    (motion, res)
}

fn threshold_mask(
    motion: &[f32],
    res: &[f32],
    motion_px: f32,
    residual: f32,
    residual_short_side: Option<f32>,
    width: usize,
    height: usize,
    scale: f32,
) -> Vec<bool> {
    let m_thr = motion_px * scale * ((height * width) as f32 / (480.0 * 640.0)).sqrt();
    let mut r_thr = residual * scale;
    if let Some(s0) = residual_short_side {
        r_thr *= (s0 / s0.max(height.min(width) as f32)).sqrt();
    }
    motion
        .iter()
        .zip(res.iter())
        .map(|(&m, &r)| m >= m_thr || r > r_thr)
        .collect()
}

fn percentile_rank(vals: &[f32]) -> Vec<f32> {
    let n = vals.len();
    let mut out = vec![0.0f32; n];
    if n <= 1 {
        return out;
    }
    let mut lo = f32::MAX;
    let mut hi = f32::MIN;
    for &v in vals {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    if lo == hi {
        return out;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| vals[a].total_cmp(&vals[b]));
    let denom = (n - 1) as f32;
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && vals[order[j]] == vals[order[i]] {
            j += 1;
        }
        let mean_rank = (i + j - 1) as f32 * 0.5 / denom;
        for &idx in &order[i..j] {
            out[idx] = mean_rank;
        }
        i = j;
    }
    out
}

fn priority_drop(motion: &[f32], res: &[f32], drop: f32) -> Vec<bool> {
    let n = motion.len();
    let r_rank = percentile_rank(res);
    let m_rank = percentile_rank(motion);
    let score: Vec<f32> = r_rank
        .iter()
        .zip(m_rank.iter())
        .map(|(&r, &m)| r * (1.0 + PRIORITY_LAM * m))
        .collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| score[b].total_cmp(&score[a]).then_with(|| a.cmp(&b)));
    let k = (((1.0 - drop) * n as f32).round() as usize).max(1).min(n);
    let mut keep = vec![false; n];
    for &idx in &order[..k] {
        keep[idx] = true;
    }
    keep
}

pub fn prune_image(rgb: &[u8], width: usize, height: usize) -> PruneMasks {
    let sig = signals::analyze_image(rgb, width, height);
    let groups = [0usize];
    let (motion, res) = aggregate_tokens(&sig, 1, width, height, &groups);
    let mut keep = threshold_mask(
        &motion,
        &res,
        IMAGE_MOTION_PX,
        IMAGE_RESIDUAL,
        Some(IMAGE_RESIDUAL_SHORT_SIDE),
        width,
        height,
        1.0,
    );
    if !keep.is_empty() && !keep.iter().any(|&b| b) {
        keep[0] = true;
    }
    let vlm_raw = threshold_mask(
        &motion,
        &res,
        IMAGE_MOTION_PX,
        IMAGE_RESIDUAL,
        Some(IMAGE_RESIDUAL_SHORT_SIDE),
        width,
        height,
        VLM_PICTURE_SCALE,
    );
    let vlm_keep: Vec<bool> = vlm_raw.iter().zip(keep.iter()).map(|(&a, &b)| a || b).collect();
    PruneMasks { t: 1, h: height / 32, w: width / 32, keep, vlm_keep }
}

pub fn prune_video(frames: &[u8], count: usize, width: usize, height: usize, drop: Option<f32>) -> PruneMasks {
    let sig = signals::analyze_video(frames, count, width, height);
    let groups = frame_groups(count);
    let (motion, res) = aggregate_tokens(&sig, count, width, height, &groups);
    let floor = threshold_mask(&motion, &res, VIDEO_MOTION_PX, VIDEO_RESIDUAL, None, width, height, 1.0);
    let floor_drop = 1.0 - floor.iter().filter(|&&b| b).count() as f32 / floor.len().max(1) as f32;
    let drop_share = drop.unwrap_or(VIDEO_DEFAULT_DROP);
    let mut keep = if count > 1 && drop_share > 0.0 && drop_share < 1.0 && floor_drop < drop_share {
        priority_drop(&motion, &res, drop_share)
    } else {
        floor
    };
    if !keep.is_empty() && !keep.iter().any(|&b| b) {
        keep[0] = true;
    }
    let vlm_keep = keep.clone();
    PruneMasks { t: groups.len(), h: height / 32, w: width / 32, keep, vlm_keep }
}

pub fn prune_ref_media(media: &[RefMedia]) -> Vec<Option<PruneMasks>> {
    std::thread::scope(|s| {
        let handles: Vec<_> = media
            .iter()
            .map(|m| {
                s.spawn(move || match m {
                    RefMedia::Image(img) => Some(prune_image(&img.rgb, img.width, img.height)),
                    RefMedia::Video(v) => {
                        let total = crate::refs::snap_ref_frames(v.count).min(v.count);
                        Some(prune_video(&v.frames, total, v.width, v.height, Some(VIDEO_DEFAULT_DROP)))
                    }
                    RefMedia::Audio(_) => None,
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("codec_pruning thread")).collect()
    })
}

fn or_resize_2d(src: &[bool], in_h: usize, in_w: usize, out_h: usize, out_w: usize) -> Vec<bool> {
    let span = |i: usize, n_out: usize, n_in: usize| -> (usize, usize) {
        let lo = i * n_in / n_out;
        let hi = (((i + 1) * n_in).div_ceil(n_out)).max(lo + 1).min(n_in);
        (lo, hi)
    };
    let mut out = vec![false; out_h * out_w];
    for oy in 0..out_h {
        let (ylo, yhi) = span(oy, out_h, in_h);
        for ox in 0..out_w {
            let (xlo, xhi) = span(ox, out_w, in_w);
            let mut any = false;
            'outer: for iy in ylo..yhi {
                for ix in xlo..xhi {
                    if src[iy * in_w + ix] {
                        any = true;
                        break 'outer;
                    }
                }
            }
            out[oy * out_w + ox] = any;
        }
    }
    out
}

pub fn vision_token_keep(
    media: &[RefMedia],
    masks: &[Option<PruneMasks>],
    items: &[RefItem],
    merge: usize,
    temporal_patch_size: usize,
) -> Vec<bool> {
    let mut out = Vec::new();
    let pairs = temporal_patch_size.max(1);
    for ((m, mask_opt), item) in media.iter().zip(masks.iter()).zip(items.iter()) {
        match (m, mask_opt, item) {
            (RefMedia::Image(_), Some(mask), RefItem::Image { grid }) => {
                let oh = grid.h / merge;
                let ow = grid.w / merge;
                out.extend(or_resize_2d(&mask.vlm_keep, mask.h, mask.w, oh, ow));
            }
            (RefMedia::Video(v), Some(mask), RefItem::Video { blocks, .. }) => {
                let total = crate::refs::snap_ref_frames(v.count).min(v.count);
                let starts = frame_groups(total);
                let token_frame: Vec<usize> = (0..v.count)
                    .map(|f| {
                        let mut tf = 0;
                        for (idx, &st) in starts.iter().enumerate() {
                            if st <= f {
                                tf = idx;
                            }
                        }
                        tf.min(mask.t.saturating_sub(1))
                    })
                    .collect();
                let picked = encoder_sample_indices(v.count);
                let plane = mask.h * mask.w;
                for (b, blk) in blocks.iter().enumerate() {
                    let first = if b == 0 { 0 } else { picked[(b * pairs - 1).min(picked.len() - 1)] + 1 };
                    let last = picked[((b + 1) * pairs).min(picked.len()) - 1];
                    let mut combined = vec![false; plane];
                    for f in first..=last.min(v.count - 1) {
                        let tf = token_frame[f];
                        let slice = &mask.vlm_keep[tf * plane..(tf + 1) * plane];
                        for i in 0..plane {
                            combined[i] |= slice[i];
                        }
                    }
                    let oh = blk.grid.h / merge;
                    let ow = blk.grid.w / merge;
                    out.extend(or_resize_2d(&combined, mask.h, mask.w, oh, ow));
                }
            }
            _ => {}
        }
    }
    out
}
