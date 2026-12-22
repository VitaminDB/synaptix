use crate::error::{Mesh3dError, Result};
use crate::mesh::Mesh3dData;
use crate::ops::{linear_proj, load_st_req as load_req};
use crate::pbr::{synthesize_pbr_maps_gpu, MaterialProfile, PbrMapSet};
use image::{ImageBuffer, Rgb, RgbImage, Rgba};
use safetensors::SafeTensors;
use std::collections::HashMap;
use synaptix_bundle::Bundle;
use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;
use synaptix_ops::{activation::silu, norm::layer_norm};

struct NeighborCache {
    nbr_ids: Vec<Tensor>,
    has_any: [bool; 27],
}

impl NeighborCache {
    fn build(coords: &[[i32; 3]], dev: Device) -> Result<Self> {
        let n = coords.len();
        let mut map: HashMap<[i32; 3], u32> = HashMap::with_capacity(n * 2);
        for (i, &c) in coords.iter().enumerate() {
            map.insert(c, i as u32);
        }
        let mut nbr_ids = Vec::with_capacity(27);
        let mut has_any = [false; 27];
        for kx in 0..3i32 {
            for ky in 0..3i32 {
                for kz in 0..3i32 {
                    let k = ((kx * 3 + ky) * 3 + kz) as usize;
                    let mut ids = vec![u32::MAX; n];
                    let mut any = false;
                    let dx = kx - 1;
                    let dy = ky - 1;
                    let dz = kz - 1;
                    for (i, &[x, y, z]) in coords.iter().enumerate() {
                        if let Some(&src) = map.get(&[x + dx, y + dy, z + dz]) {
                            ids[i] = src;
                            any = true;
                        }
                    }
                    has_any[k] = any;
                    nbr_ids.push(Tensor::from_vec(ids, (n,), dev)?);
                }
            }
        }
        Ok(Self { nbr_ids, has_any })
    }
}

struct SubMConv3d {
    w_t: Vec<Tensor>,
    bias: Tensor,
    c_out: usize,
}

impl SubMConv3d {
    fn load(st: &SafeTensors<'_>, prefix: &str, dev: Device, dt: DType) -> Result<Self> {
        let w = load_req(st, &format!("{prefix}.weight"), dev, dt)?;
        let bias = load_req(st, &format!("{prefix}.bias"), dev, dt)?;
        let dims = w.dims();
        let (c_out, c_in) = (dims[0], dims[4]);
        let w_flat = w.reshape(&[c_out, 27, c_in])?;
        let mut w_t = Vec::with_capacity(27);
        for k in 0..27 {
            let wk = w_flat
                .narrow(1, k, 1)?
                .contiguous()?
                .reshape(&[c_out, c_in])?
                .transpose(0, 1)?
                .contiguous()?;
            w_t.push(wk);
        }
        Ok(Self { w_t, bias, c_out })
    }

    fn forward(&self, x: &Tensor, cache: &NeighborCache) -> Result<Tensor> {
        let b = self.bias.reshape(&[1, self.c_out])?;
        let mut out = x.matmul(&self.w_t[13])?.broadcast_add(&b)?;
        for k in 0..27 {
            if k == 13 || !cache.has_any[k] {
                continue;
            }
            let g = x.embed_gather(&cache.nbr_ids[k])?;
            out = out.add(&g.matmul(&self.w_t[k])?)?;
        }
        Ok(out)
    }
}

struct SparseConvNeXtBlock {
    conv: SubMConv3d,
    norm_w: Tensor,
    norm_b: Tensor,
    mlp0_w: Tensor,
    mlp0_b: Tensor,
    mlp2_w: Tensor,
    mlp2_b: Tensor,
}

impl SparseConvNeXtBlock {
    fn load(st: &SafeTensors<'_>, prefix: &str, dev: Device, dt: DType) -> Result<Self> {
        Ok(Self {
            conv: SubMConv3d::load(st, &format!("{prefix}.conv"), dev, dt)?,
            norm_w: load_req(st, &format!("{prefix}.norm.weight"), dev, DType::F32)?,
            norm_b: load_req(st, &format!("{prefix}.norm.bias"), dev, DType::F32)?,
            mlp0_w: load_req(st, &format!("{prefix}.mlp.0.weight"), dev, dt)?,
            mlp0_b: load_req(st, &format!("{prefix}.mlp.0.bias"), dev, dt)?,
            mlp2_w: load_req(st, &format!("{prefix}.mlp.2.weight"), dev, dt)?,
            mlp2_b: load_req(st, &format!("{prefix}.mlp.2.bias"), dev, dt)?,
        })
    }

    fn forward(&self, x: &Tensor, cache: &NeighborCache, dt: DType) -> Result<Tensor> {
        let h = self.conv.forward(x, cache)?;
        let h = layer_norm(&h.to_dtype(DType::F32)?, Some(&self.norm_w), Some(&self.norm_b), 1e-6)?
            .to_dtype(dt)?;
        let h = linear_proj(&h, &self.mlp0_w, Some(&self.mlp0_b))?;
        let h = silu(&h)?;
        let h = linear_proj(&h, &self.mlp2_w, Some(&self.mlp2_b))?;
        Ok(x.add(&h)?)
    }
}

pub struct SubdivMask {
    pub new_coords: Vec<[i32; 3]>,
    pub pick_ids: Tensor,
}

struct SparseResBlockC2S {
    norm1_w: Tensor,
    norm1_b: Tensor,
    conv1: SubMConv3d,
    conv2: SubMConv3d,
    to_subdiv_w: Option<Tensor>,
    to_subdiv_b: Option<Tensor>,
    c_in: usize,
    c_out: usize,
}

impl SparseResBlockC2S {
    fn load(
        st: &SafeTensors<'_>,
        prefix: &str,
        c_in: usize,
        c_out: usize,
        pred_subdiv: bool,
        dev: Device,
        dt: DType,
    ) -> Result<Self> {
        let (to_subdiv_w, to_subdiv_b) = if pred_subdiv {
            (
                Some(load_req(st, &format!("{prefix}.to_subdiv.weight"), dev, dt)?),
                Some(load_req(st, &format!("{prefix}.to_subdiv.bias"), dev, dt)?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            norm1_w: load_req(st, &format!("{prefix}.norm1.weight"), dev, DType::F32)?,
            norm1_b: load_req(st, &format!("{prefix}.norm1.bias"), dev, DType::F32)?,
            conv1: SubMConv3d::load(st, &format!("{prefix}.conv1"), dev, dt)?,
            conv2: SubMConv3d::load(st, &format!("{prefix}.conv2"), dev, dt)?,
            to_subdiv_w,
            to_subdiv_b,
            c_in,
            c_out,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        coords: &[[i32; 3]],
        cache: &NeighborCache,
        guide: Option<&SubdivMask>,
        dev: Device,
        dt: DType,
    ) -> Result<(Tensor, Vec<[i32; 3]>, Option<SubdivMask>, NeighborCache)> {
        let mut owned_mask: Option<SubdivMask> = None;
        if guide.is_none() {
            let sw = self
                .to_subdiv_w
                .as_ref()
                .ok_or_else(|| Mesh3dError::Safetensors("missing to_subdiv weights".into()))?;
            let sb = self.to_subdiv_b.as_ref();
            let logits = linear_proj(x, sw, sb)?
                .to_dtype(DType::F32)?
                .to_device(Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let n = coords.len();
            let mut new_coords = Vec::with_capacity(n * 4);
            let mut pick = Vec::with_capacity(n * 4);
            for i in 0..n {
                let [cx, cy, cz] = coords[i];
                let base = i * 8;
                for s in 0..8usize {
                    if logits[base + s] > 0.0 {
                        let ox = (s & 1) as i32;
                        let oy = ((s >> 1) & 1) as i32;
                        let oz = ((s >> 2) & 1) as i32;
                        new_coords.push([cx * 2 + ox, cy * 2 + oy, cz * 2 + oz]);
                        pick.push((base + s) as u32);
                    }
                }
            }
            if new_coords.is_empty() {
                let [cx, cy, cz] = coords[0];
                new_coords.push([cx * 2, cy * 2, cz * 2]);
                pick.push(0);
            }
            let pick_len = pick.len();
            let pick_ids = Tensor::from_vec(pick, (pick_len,), dev)?;
            owned_mask = Some(SubdivMask {
                new_coords,
                pick_ids,
            });
        }

        let mask_ref = guide.or(owned_mask.as_ref()).unwrap();
        let n = coords.len();

        let h = layer_norm(&x.to_dtype(DType::F32)?, Some(&self.norm1_w), Some(&self.norm1_b), 1e-6)?
            .to_dtype(dt)?;
        let h = silu(&h)?;
        let h = self.conv1.forward(&h, cache)?;
        let h = h.reshape(&[n * 8, self.c_out])?.embed_gather(&mask_ref.pick_ids)?;

        let x_sub = x
            .reshape(&[n * 8, self.c_in / 8])?
            .embed_gather(&mask_ref.pick_ids)?;
        let rep = self.c_out / (self.c_in / 8);
        let skip = if rep == 1 {
            x_sub
        } else {
            let m = x_sub.dims()[0];
            let sub_c = self.c_in / 8;
            let expanded = x_sub
                .reshape(&[m, sub_c, 1])?
                .broadcast_as(&[m, sub_c, rep])?
                .contiguous()?
                .reshape(&[m, self.c_out])?;
            expanded
        };

        let next_cache = NeighborCache::build(&mask_ref.new_coords, dev)?;
        let h = layer_norm(&h.to_dtype(DType::F32)?, None, None, 1e-6)?.to_dtype(dt)?;
        let h = silu(&h)?;
        let h = self.conv2.forward(&h, &next_cache)?;
        let out = h.add(&skip)?;

        let out_coords = mask_ref.new_coords.clone();
        Ok((out, out_coords, owned_mask, next_cache))
    }
}

pub struct SparseUnetVaeDecoder {
    from_latent_w: Tensor,
    from_latent_b: Tensor,
    output_w: Tensor,
    output_b: Tensor,
    stages: Vec<(Vec<SparseConvNeXtBlock>, Option<SparseResBlockC2S>)>,
    device: Device,
    dtype: DType,
}

impl SparseUnetVaeDecoder {
    pub fn load(
        bundle: &Bundle,
        comp: &str,
        pred_subdiv: bool,
        device: Device,
        dtype: DType,
    ) -> Result<Self> {
        let (slice, _) = bundle.tensors_slice_for(comp)?;
        let st = SafeTensors::deserialize(slice)
            .map_err(|e| Mesh3dError::Safetensors(e.to_string()))?;

        let from_latent_w = load_req(&st, "from_latent.weight", device, DType::F32)?;
        let from_latent_b = load_req(&st, "from_latent.bias", device, DType::F32)?;
        let output_w = load_req(&st, "output_layer.weight", device, DType::F32)?;
        let output_b = load_req(&st, "output_layer.bias", device, DType::F32)?;

        let channels = [1024usize, 512, 256, 128, 64];
        let num_blocks = [4usize, 16, 8, 4, 0];
        let mut stages = Vec::with_capacity(4);
        for s in 0..4 {
            let mut conv_blocks = Vec::with_capacity(num_blocks[s]);
            for b in 0..num_blocks[s] {
                conv_blocks.push(SparseConvNeXtBlock::load(
                    &st,
                    &format!("blocks.{s}.{b}"),
                    device,
                    dtype,
                )?);
            }
            let up = SparseResBlockC2S::load(
                &st,
                &format!("blocks.{s}.{}", num_blocks[s]),
                channels[s],
                channels[s + 1],
                pred_subdiv,
                device,
                dtype,
            )?;
            stages.push((conv_blocks, Some(up)));
        }

        Ok(Self {
            from_latent_w,
            from_latent_b,
            output_w,
            output_b,
            stages,
            device,
            dtype,
        })
    }

    pub fn decode(
        &self,
        slat_feats: &Tensor,
        init_coords: &[[i32; 3]],
        guide_subs: Option<&[SubdivMask]>,
    ) -> Result<(Tensor, Vec<[i32; 3]>, Vec<SubdivMask>)> {
        let x0 = slat_feats.to_dtype(DType::F32)?;
        let mut h = linear_proj(&x0, &self.from_latent_w, Some(&self.from_latent_b))?
            .to_dtype(self.dtype)?;
        let mut coords = init_coords.to_vec();
        let mut cache = NeighborCache::build(&coords, self.device)?;
        let mut subs_out = Vec::new();

        for (s_idx, (blocks, up_opt)) in self.stages.iter().enumerate() {
            for blk in blocks {
                h = blk.forward(&h, &cache, self.dtype)?;
            }
            if let Some(up) = up_opt {
                let g = guide_subs.and_then(|gs| gs.get(s_idx));
                let (next_h, next_coords, maybe_sub, next_cache) =
                    up.forward(&h, &coords, &cache, g, self.device, self.dtype)?;
                h = next_h;
                coords = next_coords;
                cache = next_cache;
                if let Some(sm) = maybe_sub {
                    subs_out.push(sm);
                }
            }
        }

        let h32 = h.to_dtype(DType::F32)?;
        let h_norm = layer_norm(&h32, None, None, 1e-5)?;
        let out = linear_proj(&h_norm, &self.output_w, Some(&self.output_b))?;
        Ok((out, coords, subs_out))
    }
}

fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

pub fn decode_flexi_dual_grid_mesh(
    shape_feats: &Tensor,
    coords: &[[i32; 3]],
    grid_size: usize,
) -> Result<(Mesh3dData, Vec<usize>)> {
    let n = coords.len();
    let vals = shape_feats
        .to_dtype(DType::F32)?
        .to_device(Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let voxel_size = 1.0 / (grid_size as f32);
    let mut positions = Vec::with_capacity(n);
    let mut split_w = Vec::with_capacity(n);
    let mut isect = Vec::with_capacity(n);

    for i in 0..n {
        let base = i * 7;
        let dx = 2.0 * sigmoid_f32(vals[base]) - 0.5;
        let dy = 2.0 * sigmoid_f32(vals[base + 1]) - 0.5;
        let dz = 2.0 * sigmoid_f32(vals[base + 2]) - 0.5;
        let [cx, cy, cz] = coords[i];
        positions.push([
            (cx as f32 + dx) * voxel_size - 0.5,
            (cy as f32 + dy) * voxel_size - 0.5,
            (cz as f32 + dz) * voxel_size - 0.5,
        ]);
        isect.push([
            vals[base + 3] > 0.0,
            vals[base + 4] > 0.0,
            vals[base + 5] > 0.0,
        ]);
        split_w.push(softplus_f32(vals[base + 6]));
    }

    let mut map: HashMap<[i32; 3], u32> = HashMap::with_capacity(n * 2);
    for (i, &c) in coords.iter().enumerate() {
        map.insert(c, i as u32);
    }

    let offsets: [[[i32; 3]; 4]; 3] = [
        [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],
        [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],
        [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]],
    ];

    let mut raw_indices = Vec::with_capacity(n * 6);
    for i in 0..n {
        let [cx, cy, cz] = coords[i];
        for axis in 0..3 {
            if !isect[i][axis] {
                continue;
            }
            let o = offsets[axis];
            if let (Some(&q0), Some(&q1), Some(&q2), Some(&q3)) = (
                map.get(&[cx + o[0][0], cy + o[0][1], cz + o[0][2]]),
                map.get(&[cx + o[1][0], cy + o[1][1], cz + o[1][2]]),
                map.get(&[cx + o[2][0], cy + o[2][1], cz + o[2][2]]),
                map.get(&[cx + o[3][0], cy + o[3][1], cz + o[3][2]]),
            ) {
                let w02 = split_w[q0 as usize] * split_w[q2 as usize];
                let w13 = split_w[q1 as usize] * split_w[q3 as usize];
                if w02 > w13 {
                    raw_indices.extend_from_slice(&[q0, q1, q2, q0, q2, q3]);
                } else {
                    raw_indices.extend_from_slice(&[q0, q1, q3, q3, q1, q2]);
                }
            }
        }
    }

    let mut remap = vec![u32::MAX; n];
    let mut used_pos = Vec::new();
    let mut used_vox = Vec::new();
    let mut indices = Vec::with_capacity(raw_indices.len());
    for idx in raw_indices {
        let u = idx as usize;
        if remap[u] == u32::MAX {
            remap[u] = used_pos.len() as u32;
            used_pos.push(positions[u]);
            used_vox.push(u);
        }
        indices.push(remap[u]);
    }

    let mut mesh = Mesh3dData {
        positions: used_pos,
        normals: Vec::new(),
        tangents: Vec::new(),
        uvs: Vec::new(),
        indices,
    };
    mesh.recompute_normals();
    Ok((mesh, used_vox))
}

pub fn bake_voxel_pbr_to_mesh(
    mesh: &mut Mesh3dData,
    vert_vox: &[usize],
    tex_feats: &Tensor,
    tex_size: u32,
    dev: Device,
) -> Result<PbrMapSet> {
    let raw = tex_feats
        .to_dtype(DType::F32)?
        .to_device(Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let n_vox = raw.len() / 6;

    let mut v_attr: Vec<[f32; 5]> = Vec::with_capacity(vert_vox.len());
    for &vi in vert_vox {
        let b = vi.min(n_vox.saturating_sub(1)) * 6;
        let r = (raw[b] * 0.5 + 0.5).clamp(0.0, 1.0);
        let g = (raw[b + 1] * 0.5 + 0.5).clamp(0.0, 1.0);
        let bl = (raw[b + 2] * 0.5 + 0.5).clamp(0.0, 1.0);
        let met = (raw[b + 3] * 0.5 + 0.5).clamp(0.0, 1.0);
        let rgh = (raw[b + 4] * 0.5 + 0.5).clamp(0.08, 0.96);
        v_attr.push([r, g, bl, met, rgh]);
    }

    if mesh.normals.len() != mesh.positions.len() {
        mesh.recompute_normals();
    }
    let orig_pos = mesh.positions.clone();
    let orig_norm = mesh.normals.clone();
    let orig_idx = mesh.indices.clone();

    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    for p in &orig_pos {
        for a in 0..3 {
            bmin[a] = bmin[a].min(p[a]);
            bmax[a] = bmax[a].max(p[a]);
        }
    }
    let ext = [
        (bmax[0] - bmin[0]).max(1e-4),
        (bmax[1] - bmin[1]).max(1e-4),
        (bmax[2] - bmin[2]).max(1e-4),
    ];

    let mut new_pos = Vec::with_capacity(orig_idx.len());
    let mut new_norm = Vec::with_capacity(orig_idx.len());
    let mut new_uv = Vec::with_capacity(orig_idx.len());
    let mut new_attr = Vec::with_capacity(orig_idx.len());
    let mut new_idx = Vec::with_capacity(orig_idx.len());
    let mut chart_dedup: HashMap<(u32, usize), u32> = HashMap::with_capacity(orig_pos.len() * 2);

    let cell_w = 1.0 / 3.0;
    let cell_h = 1.0 / 2.0;
    let pad = 0.015;

    for tri in orig_idx.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let p0 = orig_pos[i0];
        let p1 = orig_pos[i1];
        let p2 = orig_pos[i2];
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let fn_v = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let ax = fn_v[0].abs();
        let ay = fn_v[1].abs();
        let az = fn_v[2].abs();
        let (chart, axis) = if ax >= ay && ax >= az {
            (if fn_v[0] >= 0.0 { 0 } else { 1 }, 0)
        } else if ay >= ax && ay >= az {
            (if fn_v[1] >= 0.0 { 2 } else { 3 }, 1)
        } else {
            (if fn_v[2] >= 0.0 { 4 } else { 5 }, 2)
        };
        let cx = (chart % 3) as f32 * cell_w;
        let cy = (chart / 3) as f32 * cell_h;

        for &vi in &[tri[0], tri[1], tri[2]] {
            let key = (vi, chart);
            let out_i = if let Some(&existing) = chart_dedup.get(&key) {
                existing
            } else {
                let p = orig_pos[vi as usize];
                let (lu, lv) = match axis {
                    0 => ((p[2] - bmin[2]) / ext[2], (p[1] - bmin[1]) / ext[1]),
                    1 => ((p[0] - bmin[0]) / ext[0], (p[2] - bmin[2]) / ext[2]),
                    _ => ((p[0] - bmin[0]) / ext[0], (p[1] - bmin[1]) / ext[1]),
                };
                let u = cx + (pad + lu.clamp(0.0, 1.0) * (1.0 - 2.0 * pad)) * cell_w;
                let v = cy + (pad + lv.clamp(0.0, 1.0) * (1.0 - 2.0 * pad)) * cell_h;
                let id = new_pos.len() as u32;
                new_pos.push(p);
                new_norm.push(orig_norm[vi as usize]);
                new_uv.push([u, v]);
                new_attr.push(v_attr[vi as usize]);
                chart_dedup.insert(key, id);
                id
            };
            new_idx.push(out_i);
        }
    }

    mesh.positions = new_pos;
    mesh.normals = new_norm;
    mesh.uvs = new_uv;
    mesh.indices = new_idx;
    mesh.recompute_tangents();

    let n_px = (tex_size * tex_size) as usize;
    let mut sum_attr = vec![[0.0f32; 5]; n_px];
    let mut sum_w = vec![0.0f32; n_px];

    for tri in mesh.indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let uv0 = [mesh.uvs[i0][0] * tex_size as f32, mesh.uvs[i0][1] * tex_size as f32];
        let uv1 = [mesh.uvs[i1][0] * tex_size as f32, mesh.uvs[i1][1] * tex_size as f32];
        let uv2 = [mesh.uvs[i2][0] * tex_size as f32, mesh.uvs[i2][1] * tex_size as f32];

        let min_x = uv0[0].min(uv1[0]).min(uv2[0]).floor().clamp(0.0, (tex_size - 1) as f32) as u32;
        let max_x = uv0[0].max(uv1[0]).max(uv2[0]).ceil().clamp(0.0, (tex_size - 1) as f32) as u32;
        let min_y = uv0[1].min(uv1[1]).min(uv2[1]).floor().clamp(0.0, (tex_size - 1) as f32) as u32;
        let max_y = uv0[1].max(uv1[1]).max(uv2[1]).ceil().clamp(0.0, (tex_size - 1) as f32) as u32;
        let area = (uv1[0] - uv0[0]) * (uv2[1] - uv0[1]) - (uv2[0] - uv0[0]) * (uv1[1] - uv0[1]);
        if area.abs() < 1e-6 {
            continue;
        }
        let inv_a = 1.0 / area;
        let a0 = new_attr[i0];
        let a1 = new_attr[i1];
        let a2 = new_attr[i2];

        for y in min_y..=max_y {
            for x in min_x..=max_x {
                let px = x as f32 + 0.5;
                let py = y as f32 + 0.5;
                let w0 = ((uv1[0] - px) * (uv2[1] - py) - (uv2[0] - px) * (uv1[1] - py)) * inv_a;
                let w1 = ((uv2[0] - px) * (uv0[1] - py) - (uv0[0] - px) * (uv2[1] - py)) * inv_a;
                let w2 = 1.0 - w0 - w1;
                if w0 < -0.02 || w1 < -0.02 || w2 < -0.02 {
                    continue;
                }
                let idx = (y * tex_size + x) as usize;
                for c in 0..5 {
                    sum_attr[idx][c] += a0[c] * w0 + a1[c] * w1 + a2[c] * w2;
                }
                sum_w[idx] += 1.0;
            }
        }
    }

    let mut filled = vec![false; n_px];
    let mut vals = vec![[0.0f32; 5]; n_px];
    for i in 0..n_px {
        if sum_w[i] > 0.0 {
            filled[i] = true;
            let inv = 1.0 / sum_w[i];
            for c in 0..5 {
                vals[i][c] = (sum_attr[i][c] * inv).clamp(0.0, 1.0);
            }
        }
    }

    for _ in 0..16 {
        let prev_f = filled.clone();
        let prev_v = vals.clone();
        let mut changed = false;
        for y in 0..tex_size {
            for x in 0..tex_size {
                let i = (y * tex_size + x) as usize;
                if prev_f[i] {
                    continue;
                }
                let mut acc = [0.0f32; 5];
                let mut cnt = 0.0f32;
                for dy in -1i32..=1 {
                    let ny = y as i32 + dy;
                    if ny < 0 || ny >= tex_size as i32 {
                        continue;
                    }
                    for dx in -1i32..=1 {
                        let nx = x as i32 + dx;
                        if nx < 0 || nx >= tex_size as i32 {
                            continue;
                        }
                        let ni = (ny as u32 * tex_size + nx as u32) as usize;
                        if prev_f[ni] {
                            for c in 0..5 {
                                acc[c] += prev_v[ni][c];
                            }
                            cnt += 1.0;
                        }
                    }
                }
                if cnt > 0.0 {
                    for c in 0..5 {
                        vals[i][c] = acc[c] / cnt;
                    }
                    filled[i] = true;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut albedo: RgbImage = ImageBuffer::new(tex_size, tex_size);
    let mut metallic: RgbImage = ImageBuffer::new(tex_size, tex_size);
    let mut roughness: RgbImage = ImageBuffer::new(tex_size, tex_size);
    for y in 0..tex_size {
        for x in 0..tex_size {
            let v = vals[(y * tex_size + x) as usize];
            albedo.put_pixel(
                x,
                y,
                Rgb([
                    (v[0] * 255.0).round().clamp(0.0, 255.0) as u8,
                    (v[1] * 255.0).round().clamp(0.0, 255.0) as u8,
                    (v[2] * 255.0).round().clamp(0.0, 255.0) as u8,
                ]),
            );
            let mu = (v[3] * 255.0).round().clamp(0.0, 255.0) as u8;
            let ru = (v[4] * 255.0).round().clamp(0.0, 255.0) as u8;
            metallic.put_pixel(x, y, Rgb([mu, mu, mu]));
            roughness.put_pixel(x, y, Rgb([ru, ru, ru]));
        }
    }

    let mut pbr = synthesize_pbr_maps_gpu(&albedo, MaterialProfile::Gunmetal, dev)?;
    pbr.metallic = metallic;
    pbr.roughness = roughness;
    for y in 0..tex_size {
        for x in 0..tex_size {
            let ao = pbr.ao.get_pixel(x, y)[0];
            let r = pbr.roughness.get_pixel(x, y)[0];
            let m = pbr.metallic.get_pixel(x, y)[0];
            pbr.orm_packed.put_pixel(x, y, Rgba([ao, r, m, 255]));
        }
    }
    Ok(pbr)
}
