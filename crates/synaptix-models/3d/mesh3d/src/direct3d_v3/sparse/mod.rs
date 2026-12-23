use crate::error::Result;
use crate::mesh::{build_surface_nets_mesh, surface_net_cell_pos, Mesh3dData};
use rayon::prelude::*;
use std::collections::HashSet;
use synaptix_core::device::Device;
use synaptix_core::tensor::Tensor;

pub struct WindowPartition {
    pub fwd: Vec<u32>,
    pub bwd: Vec<u32>,
    pub seq_lens: Vec<usize>,
    pub fwd_t: Tensor,
    pub bwd_t: Tensor,
    pub tile_meta: Tensor,
}

pub fn calc_window_partition(
    coords: &[[i32; 3]],
    window_size: i32,
    shift_window: i32,
    dev: Device,
) -> Result<WindowPartition> {
    let n = coords.len();
    let mut max_c = [0i32; 3];
    let mut shifted = Vec::with_capacity(n);
    for &[x, y, z] in coords {
        let sx = x + shift_window;
        let sy = y + shift_window;
        let sz = z + shift_window;
        max_c[0] = max_c[0].max(sx);
        max_c[1] = max_c[1].max(sy);
        max_c[2] = max_c[2].max(sz);
        shifted.push([sx, sy, sz]);
    }
    let nw_y = ((max_c[1] + 1) + window_size - 1) / window_size;
    let nw_z = ((max_c[2] + 1) + window_size - 1) / window_size;
    let mut keys: Vec<(i64, usize)> = Vec::with_capacity(n);
    for (i, &[sx, sy, sz]) in shifted.iter().enumerate() {
        let wx = (sx / window_size) as i64;
        let wy = (sy / window_size) as i64;
        let wz = (sz / window_size) as i64;
        let key = (wx * nw_y as i64 + wy) * nw_z as i64 + wz;
        keys.push((key, i));
    }
    keys.sort_unstable_by_key(|&(k, i)| (k, i));

    let mut fwd = Vec::with_capacity(n);
    let mut bwd = vec![0u32; n];
    let mut seq_lens = Vec::new();
    let mut cur_key = i64::MIN;
    for (pos, &(k, orig_idx)) in keys.iter().enumerate() {
        fwd.push(orig_idx as u32);
        bwd[orig_idx] = pos as u32;
        if k != cur_key {
            seq_lens.push(1usize);
            cur_key = k;
        } else if let Some(last) = seq_lens.last_mut() {
            *last += 1;
        }
    }

    let mut meta_v: Vec<u32> = Vec::with_capacity(seq_lens.len() * 6);
    let mut off = 0u32;
    for &sl in &seq_lens {
        let sl_u = sl as u32;
        let mut qb = 0u32;
        while qb < sl_u {
            meta_v.push(off);
            meta_v.push(sl_u);
            meta_v.push(qb);
            qb += 64;
        }
        off += sl_u;
    }
    let num_tiles = meta_v.len() / 3;
    let fwd_t = Tensor::from_slice(&fwd, [n], dev)?;
    let bwd_t = Tensor::from_slice(&bwd, [n], dev)?;
    let tile_meta = Tensor::from_slice(&meta_v, [num_tiles, 3], dev)?;
    Ok(WindowPartition {
        fwd,
        bwd,
        seq_lens,
        fwd_t,
        bwd_t,
        tile_meta,
    })
}

pub struct SparseRope3D {
    pub cos: Tensor,
    pub sin: Tensor,
}

impl SparseRope3D {
    pub fn build(coords: &[[i32; 3]], head_dim: usize, dev: Device) -> Result<Self> {
        let n = coords.len();
        let half = head_dim / 2;
        let freq_dim = half / 3;
        let freqs: Vec<f32> = (0..freq_dim)
            .map(|i| 1.0f32 / 10000.0f32.powf(i as f32 / freq_dim as f32))
            .collect();
        let mut cos_v = vec![1.0f32; n * head_dim];
        let mut sin_v = vec![0.0f32; n * head_dim];
        cos_v
            .par_chunks_exact_mut(head_dim)
            .zip(sin_v.par_chunks_exact_mut(head_dim))
            .zip(coords.par_iter())
            .for_each(|((c_row, s_row), &[x, y, z])| {
                for (axis, &c_val) in [x as f32, y as f32, z as f32].iter().enumerate() {
                    let pair_off = axis * freq_dim;
                    for (fi, &fr) in freqs.iter().enumerate() {
                        let ang = c_val * fr;
                        let (sv, cv) = ang.sin_cos();
                        let j = (pair_off + fi) * 2;
                        c_row[j] = cv;
                        c_row[j + 1] = cv;
                        s_row[j] = sv;
                        s_row[j + 1] = sv;
                    }
                }
            });
        let cos = Tensor::from_slice(&cos_v, [n, head_dim], dev)?;
        let sin = Tensor::from_slice(&sin_v, [n, head_dim], dev)?;
        Ok(Self { cos, sin })
    }

    pub fn apply(&self, x: &Tensor) -> Result<Tensor> {
        let d = x.dims();
        let (n, h, hd) = (d[0], d[1], d[2]);
        Ok(x.reshape([1, n, h, hd])?
            .rope_interleaved_fused(&self.cos, &self.sin)?
            .reshape([n, h, hd])?)
    }
}

pub fn pad_head_dim_for_fa4(x: &Tensor) -> Result<(Tensor, usize)> {
    let dims = x.dims();
    let hd = *dims.last().unwrap_or(&0);
    let target = if hd == 64 || hd == 128 || hd == 256 || hd == 0 {
        hd
    } else if hd < 64 {
        64
    } else if hd < 128 {
        128
    } else if hd < 256 {
        256
    } else {
        hd
    };
    if target == hd {
        return Ok((x.clone(), hd));
    }
    let mut z_dims = dims.to_vec();
    let last = z_dims.len() - 1;
    z_dims[last] = target - hd;
    let zeros = Tensor::zeros(z_dims.as_slice(), x.dtype(), x.device())?;
    Ok((Tensor::cat(&[x, &zeros], last)?.contiguous()?, target))
}

pub fn windowed_flash_attn(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    part: &WindowPartition,
) -> Result<Tensor> {
    let d = q.dims();
    let (n, h, hd) = (d[0], d[1], d[2]);
    let scale = (hd as f32).powf(-0.5);
    let q_ord = q.reshape([n, h * hd])?.embed_gather(&part.fwd_t)?.reshape([n, h, hd])?;
    let k_ord = k.reshape([n, h * hd])?.embed_gather(&part.fwd_t)?.reshape([n, h, hd])?;
    let v_ord = v.reshape([n, h * hd])?.embed_gather(&part.fwd_t)?.reshape([n, h, hd])?;

    let (qp, phd) = pad_head_dim_for_fa4(&q_ord)?;
    drop(q_ord);
    let (kp, _) = pad_head_dim_for_fa4(&k_ord)?;
    drop(k_ord);
    let (vp, _) = pad_head_dim_for_fa4(&v_ord)?;
    drop(v_ord);

    let out_p = qp.flash_attention_varlen_bshd(&kp, &vp, &part.tile_meta, scale)?;
    drop(qp);
    drop(kp);
    drop(vp);

    let out_ord = if phd != hd {
        out_p.narrow(2, 0, hd)?.contiguous()?
    } else {
        out_p
    };
    Ok(out_ord
        .reshape([n, h * hd])?
        .embed_gather(&part.bwd_t)?
        .reshape([n, h, hd])?)
}

pub fn voxelize_mesh_patches(
    mesh: &Mesh3dData,
    resolution: usize,
    patch_size: usize,
    max_tokens: usize,
) -> Vec<[i32; 3]> {
    let grid = (resolution / patch_size) as i32;
    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    for p in &mesh.positions {
        for a in 0..3 {
            bmin[a] = bmin[a].min(p[a]);
            bmax[a] = bmax[a].max(p[a]);
        }
    }
    let ctr = [
        0.5 * (bmin[0] + bmax[0]),
        0.5 * (bmin[1] + bmax[1]),
        0.5 * (bmin[2] + bmax[2]),
    ];
    let ext = (bmax[0] - bmin[0])
        .max(bmax[1] - bmin[1])
        .max(bmax[2] - bmin[2])
        .max(1e-5);
    let base_scale = 1.9 / ext;
    let res_f = (resolution - 1) as f32;
    let res_max = resolution as i32 - 1;
    let ps = patch_size as i32;
    let dilate = 1i32;

    let mut scale = 1.0f32;
    loop {
        let norm_scale = base_scale * scale;
        let mut occupied: HashSet<[i32; 3]> = HashSet::new();
        let to_vox = |p: [f32; 3]| -> [f32; 3] {
            [
                (((p[0] - ctr[0]) * norm_scale) * 0.5 + 0.5) * res_f,
                (((p[1] - ctr[1]) * norm_scale) * 0.5 + 0.5) * res_f,
                (((p[2] - ctr[2]) * norm_scale) * 0.5 + 0.5) * res_f,
            ]
        };

        for tri in mesh.indices.chunks_exact(3) {
            let v0 = to_vox(mesh.positions[tri[0] as usize]);
            let v1 = to_vox(mesh.positions[tri[1] as usize]);
            let v2 = to_vox(mesh.positions[tri[2] as usize]);
            let tmin = [
                v0[0].min(v1[0]).min(v2[0]),
                v0[1].min(v1[1]).min(v2[1]),
                v0[2].min(v1[2]).min(v2[2]),
            ];
            let tmax = [
                v0[0].max(v1[0]).max(v2[0]),
                v0[1].max(v1[1]).max(v2[1]),
                v0[2].max(v1[2]).max(v2[2]),
            ];
            let px0 = (((tmin[0].floor() as i32 - dilate).clamp(0, res_max)) / ps).clamp(0, grid - 1);
            let px1 = (((tmax[0].ceil() as i32 + dilate).clamp(0, res_max)) / ps).clamp(0, grid - 1);
            let py0 = (((tmin[1].floor() as i32 - dilate).clamp(0, res_max)) / ps).clamp(0, grid - 1);
            let py1 = (((tmax[1].ceil() as i32 + dilate).clamp(0, res_max)) / ps).clamp(0, grid - 1);
            let pz0 = (((tmin[2].floor() as i32 - dilate).clamp(0, res_max)) / ps).clamp(0, grid - 1);
            let pz1 = (((tmax[2].ceil() as i32 + dilate).clamp(0, res_max)) / ps).clamp(0, grid - 1);
            for px in px0..=px1 {
                for py in py0..=py1 {
                    for pz in pz0..=pz1 {
                        occupied.insert([px, py, pz]);
                    }
                }
            }
        }

        if occupied.len() <= max_tokens || scale < 1.0 / (resolution as f32 - 1.0) {
            let mut coords: Vec<[i32; 3]> = occupied.into_iter().collect();
            coords.sort_unstable();
            if coords.len() > max_tokens {
                coords.truncate(max_tokens);
            }
            return coords;
        }
        scale *= 0.99;
    }
}

pub fn extract_sparse_sdf_surface_nets(
    sdf_patches: &[f32],
    coords: &[[i32; 3]],
    resolution: usize,
    patch_size: usize,
    iso: f32,
) -> Mesh3dData {
    let p3 = patch_size * patch_size * patch_size;
    let ps = patch_size as i32;
    let grid = (resolution / patch_size).max(1);
    let res_i = resolution as i32;
    let mut patch_lut = vec![u32::MAX; grid * grid * grid];
    for (pi, &[px, py, pz]) in coords.iter().enumerate() {
        if px >= 0 && py >= 0 && pz >= 0 && (px as usize) < grid && (py as usize) < grid && (pz as usize) < grid {
            patch_lut[(px as usize * grid + py as usize) * grid + pz as usize] = pi as u32;
        }
    }

    let get_sdf = |x: i32, y: i32, z: i32| -> Option<f32> {
        if x < 0 || y < 0 || z < 0 || x >= res_i || y >= res_i || z >= res_i {
            return None;
        }
        let px = (x / ps) as usize;
        let py = (y / ps) as usize;
        let pz = (z / ps) as usize;
        let pi = patch_lut[(px * grid + py) * grid + pz];
        if pi == u32::MAX {
            return None;
        }
        let lx = (x % ps) as usize;
        let ly = (y % ps) as usize;
        let lz = (z % ps) as usize;
        Some(sdf_patches[pi as usize * p3 + (lx * patch_size + ly) * patch_size + lz])
    };

    let inv_r = 1.0 / resolution as f32;
    let origin = [-0.5f32, -0.5, -0.5];

    let cells: Vec<((i32, i32, i32), [f32; 3])> = coords
        .par_iter()
        .flat_map_iter(|&[px, py, pz]| {
            let mut local = Vec::new();
            let bx = px * ps;
            let by = py * ps;
            let bz = pz * ps;
            for lx in 0..ps {
                for ly in 0..ps {
                    for lz in 0..ps {
                        let (x, y, z) = (bx + lx, by + ly, bz + lz);
                        if let Some(pos) = surface_net_cell_pos(x, y, z, &get_sdf, origin, inv_r, iso) {
                            local.push(((x, y, z), pos));
                        }
                    }
                }
            }
            local
        })
        .collect();

    build_surface_nets_mesh(cells, get_sdf, iso)
}
