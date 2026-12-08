const QSTEP_IMAGE: f32 = 24.0;
const QSTEP_VIDEO: f32 = 22.0;
const DEADZONE_INTRA: f32 = 0.33;
const DEADZONE_INTER: f32 = 0.17;
const ME_RADIUS: isize = 16;

const CF: [[f32; 4]; 4] = [
    [1.0, 1.0, 1.0, 1.0],
    [2.0, 1.0, -1.0, -2.0],
    [1.0, -1.0, -1.0, 1.0],
    [1.0, -2.0, 2.0, -1.0],
];

const CI: [[f32; 4]; 4] = [
    [1.0, 1.0, 1.0, 0.5],
    [1.0, 0.5, -1.0, -1.0],
    [1.0, -0.5, -1.0, 1.0],
    [1.0, -1.0, 1.0, -0.5],
];

const NORM: [f32; 4] = [2.0, 3.1622777, 2.0, 3.1622777];

pub struct MbSignals {
    pub motion_sq: Vec<f32>,
    pub residual_sum: Vec<f32>,
    pub skip: Vec<bool>,
}

pub fn rgb_to_luma(rgb: &[u8], width: usize, height: usize) -> Vec<f32> {
    let n = width * height;
    let mut y = vec![0.0f32; n];
    for (i, px) in rgb.chunks_exact(3).take(n).enumerate() {
        y[i] = (66.0 * px[0] as f32 + 129.0 * px[1] as f32 + 25.0 * px[2] as f32 + 128.0) / 256.0 + 16.0;
    }
    y
}

fn dct4x4_quant_idct_abs_sum(block: &mut [f32; 16], qstep: f32, deadzone: f32) -> (f32, bool) {
    let mut tmp = [0.0f32; 16];
    for r in 0..4 {
        let a0 = block[r * 4];
        let a1 = block[r * 4 + 1];
        let a2 = block[r * 4 + 2];
        let a3 = block[r * 4 + 3];
        for c in 0..4 {
            tmp[r * 4 + c] = CF[c][0] * a0 + CF[c][1] * a1 + CF[c][2] * a2 + CF[c][3] * a3;
        }
    }
    let mut coeff = [0.0f32; 16];
    let mut any_nz = false;
    for r in 0..4 {
        for c in 0..4 {
            let v = CF[r][0] * tmp[c] + CF[r][1] * tmp[4 + c] + CF[r][2] * tmp[8 + c] + CF[r][3] * tmp[12 + c];
            let scale = NORM[r] * NORM[c];
            let vn = v / scale;
            let q = (vn.abs() / qstep + deadzone).floor();
            if q > 0.0 {
                any_nz = true;
                coeff[r * 4 + c] = vn.signum() * q * qstep / scale;
            }
        }
    }
    if !any_nz {
        return (0.0, false);
    }
    for r in 0..4 {
        let a0 = coeff[r * 4];
        let a1 = coeff[r * 4 + 1];
        let a2 = coeff[r * 4 + 2];
        let a3 = coeff[r * 4 + 3];
        for c in 0..4 {
            tmp[r * 4 + c] = a0 * CI[c][0] + a1 * CI[c][1] + a2 * CI[c][2] + a3 * CI[c][3];
        }
    }
    let mut sum = 0.0f32;
    for r in 0..4 {
        for c in 0..4 {
            let v = CI[r][0] * tmp[c] + CI[r][1] * tmp[4 + c] + CI[r][2] * tmp[8 + c] + CI[r][3] * tmp[12 + c];
            sum += v.abs().min(128.0);
        }
    }
    (sum, true)
}

fn mb_dct_residual(res: &[f32; 256], qstep: f32, deadzone: f32) -> (f32, bool) {
    let mut total = 0.0f32;
    let mut coded = false;
    let mut blk = [0.0f32; 16];
    for by in 0..4 {
        for bx in 0..4 {
            for r in 0..4 {
                let row = (by * 4 + r) * 16 + bx * 4;
                blk[r * 4..r * 4 + 4].copy_from_slice(&res[row..row + 4]);
            }
            let (s, nz) = dct4x4_quant_idct_abs_sum(&mut blk, qstep, deadzone);
            total += s;
            coded |= nz;
        }
    }
    (total, coded)
}

fn intra_mb_residual(y: &[f32], w: usize, mx: usize, my: usize) -> [f32; 256] {
    let x0 = mx * 16;
    let y0 = my * 16;
    let mut cur = [0.0f32; 256];
    for r in 0..16 {
        let src = (y0 + r) * w + x0;
        cur[r * 16..r * 16 + 16].copy_from_slice(&y[src..src + 16]);
    }
    let dc = if my > 0 && mx > 0 {
        let top: f32 = y[(y0 - 1) * w + x0..(y0 - 1) * w + x0 + 16].iter().sum();
        let left: f32 = (0..16).map(|r| y[(y0 + r) * w + x0 - 1]).sum();
        (top + left) / 32.0
    } else if my > 0 {
        y[(y0 - 1) * w + x0..(y0 - 1) * w + x0 + 16].iter().sum::<f32>() / 16.0
    } else if mx > 0 {
        (0..16).map(|r| y[(y0 + r) * w + x0 - 1]).sum::<f32>() / 16.0
    } else {
        128.0
    };
    let mut best_sad = f32::MAX;
    let mut best_res = [0.0f32; 256];
    let mut cand = [0.0f32; 256];

    let mut sad_dc = 0.0f32;
    for i in 0..256 {
        let d = cur[i] - dc;
        cand[i] = d;
        sad_dc += d.abs();
    }
    if sad_dc < best_sad {
        best_sad = sad_dc;
        best_res = cand;
    }

    if my > 0 {
        let top = &y[(y0 - 1) * w + x0..(y0 - 1) * w + x0 + 16];
        let mut sad_v = 0.0f32;
        for r in 0..16 {
            for c in 0..16 {
                let d = cur[r * 16 + c] - top[c];
                cand[r * 16 + c] = d;
                sad_v += d.abs();
            }
        }
        if sad_v < best_sad {
            best_sad = sad_v;
            best_res = cand;
        }
    }

    if mx > 0 {
        let mut sad_h = 0.0f32;
        for r in 0..16 {
            let lv = y[(y0 + r) * w + x0 - 1];
            for c in 0..16 {
                let d = cur[r * 16 + c] - lv;
                cand[r * 16 + c] = d;
                sad_h += d.abs();
            }
        }
        if sad_h < best_sad {
            best_res = cand;
        }
    }

    best_res
}

fn sad_16x16(cur: &[f32], prev: &[f32], w: usize, h: usize, x0: usize, y0: usize, dx: isize, dy: isize) -> f32 {
    let rx = x0 as isize + dx;
    let ry = y0 as isize + dy;
    if rx < 0 || ry < 0 || (rx as usize + 16) > w || (ry as usize + 16) > h {
        return f32::MAX;
    }
    let rx = rx as usize;
    let ry = ry as usize;
    let mut sad = 0.0f32;
    for r in 0..16 {
        let cs = (y0 + r) * w + x0;
        let ps = (ry + r) * w + rx;
        for c in 0..16 {
            sad += (cur[cs + c] - prev[ps + c]).abs();
        }
    }
    sad
}

fn diamond_me(cur: &[f32], prev: &[f32], w: usize, h: usize, mx: usize, my: usize) -> (isize, isize, f32) {
    let x0 = mx * 16;
    let y0 = my * 16;
    let mut bx = 0isize;
    let mut by = 0isize;
    let mut best = sad_16x16(cur, prev, w, h, x0, y0, 0, 0);
    if best < 128.0 {
        return (0, 0, best);
    }
    let mut step = 4isize;
    while step >= 1 {
        loop {
            let mut improved = false;
            let cx = bx;
            let cy = by;
            for (ox, oy) in [(step, 0), (-step, 0), (0, step), (0, -step)] {
                let nx = cx + ox;
                let ny = cy + oy;
                if nx.abs() > ME_RADIUS || ny.abs() > ME_RADIUS {
                    continue;
                }
                let cost = sad_16x16(cur, prev, w, h, x0, y0, nx, ny) + ((nx.abs() + ny.abs()) as f32) * 4.0;
                if cost < best {
                    best = cost;
                    bx = nx;
                    by = ny;
                    improved = true;
                }
            }
            if !improved {
                break;
            }
        }
        step /= 2;
    }
    (bx, by, best)
}

pub fn analyze_image(rgb: &[u8], width: usize, height: usize) -> MbSignals {
    let y = rgb_to_luma(rgb, width, height);
    let mb_w = width / 16;
    let mb_h = height / 16;
    let total = mb_w * mb_h;
    let mut residual_sum = vec![0.0f32; total];
    for my in 0..mb_h {
        for mx in 0..mb_w {
            let res = intra_mb_residual(&y, width, mx, my);
            let (sum, _) = mb_dct_residual(&res, QSTEP_IMAGE, DEADZONE_INTRA);
            residual_sum[my * mb_w + mx] = sum;
        }
    }
    MbSignals {
        motion_sq: vec![0.0; total],
        residual_sum,
        skip: vec![false; total],
    }
}

pub fn analyze_video(frames: &[u8], count: usize, width: usize, height: usize) -> MbSignals {
    let frame_bytes = width * height * 3;
    let mb_w = width / 16;
    let mb_h = height / 16;
    let mb_per_frame = mb_w * mb_h;
    let total = count * mb_per_frame;
    let mut motion_sq = vec![0.0f32; total];
    let mut residual_sum = vec![0.0f32; total];
    let mut skip = vec![false; total];

    let lumas: Vec<Vec<f32>> = (0..count)
        .map(|t| rgb_to_luma(&frames[t * frame_bytes..(t + 1) * frame_bytes], width, height))
        .collect();

    for t in 0..count {
        let base = t * mb_per_frame;
        if t % 250 == 0 {
            let y = &lumas[t];
            for my in 0..mb_h {
                for mx in 0..mb_w {
                    let res = intra_mb_residual(y, width, mx, my);
                    let (sum, _) = mb_dct_residual(&res, QSTEP_VIDEO, DEADZONE_INTRA);
                    residual_sum[base + my * mb_w + mx] = sum;
                }
            }
        } else {
            let cur = &lumas[t];
            let prev = &lumas[t - 1];
            for my in 0..mb_h {
                for mx in 0..mb_w {
                    let (dx, dy, _) = diamond_me(cur, prev, width, height, mx, my);
                    let x0 = mx * 16;
                    let y0 = my * 16;
                    let rx = (x0 as isize + dx) as usize;
                    let ry = (y0 as isize + dy) as usize;
                    let mut res = [0.0f32; 256];
                    for r in 0..16 {
                        let cs = (y0 + r) * width + x0;
                        let ps = (ry + r) * width + rx;
                        for c in 0..16 {
                            res[r * 16 + c] = cur[cs + c] - prev[ps + c];
                        }
                    }
                    let (sum, coded) = mb_dct_residual(&res, QSTEP_VIDEO, DEADZONE_INTER);
                    let idx = base + my * mb_w + mx;
                    if !coded && dx == 0 && dy == 0 {
                        skip[idx] = true;
                    } else {
                        motion_sq[idx] = (dx * dx + dy * dy) as f32;
                        residual_sum[idx] = sum;
                    }
                }
            }
        }
    }

    MbSignals { motion_sq, residual_sum, skip }
}
