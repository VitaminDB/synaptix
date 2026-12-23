pub mod uv_unwrap;

use crate::error::Result;
use image::{ImageBuffer, Rgb, RgbImage};
use std::collections::HashMap;
use std::path::Path;

#[derive(Clone, Debug, Default)]
pub struct Mesh3dData {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub tangents: Vec<[f32; 4]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
}

#[derive(Clone, Debug)]
pub struct MeshLodSet {
    pub lod0: Mesh3dData,
    pub lod1: Mesh3dData,
    pub lod2: Mesh3dData,
}

impl Mesh3dData {
    pub fn recompute_normals(&mut self) {
        self.normals = vec![[0.0, 0.0, 0.0]; self.positions.len()];
        for tri in self.indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 >= self.positions.len() || i1 >= self.positions.len() || i2 >= self.positions.len()
            {
                continue;
            }
            let p0 = self.positions[i0];
            let p1 = self.positions[i1];
            let p2 = self.positions[i2];
            let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
            let n = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            for idx in [i0, i1, i2] {
                self.normals[idx][0] += n[0];
                self.normals[idx][1] += n[1];
                self.normals[idx][2] += n[2];
            }
        }
        for n in &mut self.normals {
            let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            if l > 1e-8 {
                n[0] /= l;
                n[1] /= l;
                n[2] /= l;
            } else {
                *n = [0.0, 1.0, 0.0];
            }
        }
    }

    pub fn unwrap_triplanar_atlas(&mut self) {
        uv_unwrap::unwrap_non_overlapping_atlas(self);
    }

    pub fn recompute_tangents(&mut self) {
        let n = self.positions.len();
        let mut t1 = vec![[0.0f32; 3]; n];
        let mut t2 = vec![[0.0f32; 3]; n];
        if self.uvs.len() != n {
            self.uvs = vec![[0.0, 0.0]; n];
        }
        if self.normals.len() != n {
            self.recompute_normals();
        }
        for tri in self.indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 >= n || i1 >= n || i2 >= n {
                continue;
            }
            let p0 = self.positions[i0];
            let p1 = self.positions[i1];
            let p2 = self.positions[i2];
            let uv0 = self.uvs[i0];
            let uv1 = self.uvs[i1];
            let uv2 = self.uvs[i2];
            let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
            let du1 = uv1[0] - uv0[0];
            let dv1 = uv1[1] - uv0[1];
            let du2 = uv2[0] - uv0[0];
            let dv2 = uv2[1] - uv0[1];
            let det = du1 * dv2 - du2 * dv1;
            if det.abs() < 1e-9 {
                continue;
            }
            let r = 1.0 / det;
            let sd = [
                (e1[0] * dv2 - e2[0] * dv1) * r,
                (e1[1] * dv2 - e2[1] * dv1) * r,
                (e1[2] * dv2 - e2[2] * dv1) * r,
            ];
            let td = [
                (e2[0] * du1 - e1[0] * du2) * r,
                (e2[1] * du1 - e1[1] * du2) * r,
                (e2[2] * du1 - e1[2] * du2) * r,
            ];
            for idx in [i0, i1, i2] {
                for a in 0..3 {
                    t1[idx][a] += sd[a];
                    t2[idx][a] += td[a];
                }
            }
        }
        self.tangents = Vec::with_capacity(n);
        for i in 0..n {
            let nm = self.normals[i];
            let tv = t1[i];
            let dot_nt = nm[0] * tv[0] + nm[1] * tv[1] + nm[2] * tv[2];
            let ox = tv[0] - nm[0] * dot_nt;
            let oy = tv[1] - nm[1] * dot_nt;
            let oz = tv[2] - nm[2] * dot_nt;
            let len = (ox * ox + oy * oy + oz * oz).sqrt();
            if len > 1e-6 {
                let (tx, ty, tz) = (ox / len, oy / len, oz / len);
                let cx = nm[1] * tz - nm[2] * ty;
                let cy = nm[2] * tx - nm[0] * tz;
                let cz = nm[0] * ty - nm[1] * tx;
                let w = if cx * t2[i][0] + cy * t2[i][1] + cz * t2[i][2] < 0.0 {
                    -1.0
                } else {
                    1.0
                };
                self.tangents.push([tx, ty, tz, w]);
            } else {
                let (ax, ay, az) = if nm[0].abs() < 0.9 {
                    (1.0f32, 0.0f32, 0.0f32)
                } else {
                    (0.0f32, 1.0f32, 0.0f32)
                };
                let tx = nm[1] * az - nm[2] * ay;
                let ty = nm[2] * ax - nm[0] * az;
                let tz = nm[0] * ay - nm[1] * ax;
                let l = (tx * tx + ty * ty + tz * tz).sqrt().max(1e-6);
                self.tangents.push([tx / l, ty / l, tz / l, 1.0]);
            }
        }
    }

    pub fn taubin_smooth(&mut self, iterations: usize, lambda: f32, mu: f32) {
        let n = self.positions.len();
        if n == 0 || iterations == 0 {
            return;
        }
        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n];
        for tri in self.indices.chunks_exact(3) {
            let (a, b, c) = (tri[0], tri[1], tri[2]);
            for &(u, v) in &[(a, b), (b, c), (c, a)] {
                let (ui, vi) = (u as usize, v as usize);
                if ui < n && vi < n {
                    if !adj[ui].contains(&v) {
                        adj[ui].push(v);
                    }
                    if !adj[vi].contains(&u) {
                        adj[vi].push(u);
                    }
                }
            }
        }
        let mut tmp = vec![[0.0f32; 3]; n];
        let step = |src: &[[f32; 3]], dst: &mut [[f32; 3]], adj: &[Vec<u32>], w: f32| {
            for i in 0..src.len() {
                let nb = &adj[i];
                if nb.is_empty() {
                    dst[i] = src[i];
                    continue;
                }
                let mut avg = [0.0f32; 3];
                for &j in nb {
                    let p = src[j as usize];
                    avg[0] += p[0];
                    avg[1] += p[1];
                    avg[2] += p[2];
                }
                let inv = 1.0 / nb.len() as f32;
                let p = src[i];
                dst[i] = [
                    p[0] + w * (avg[0] * inv - p[0]),
                    p[1] + w * (avg[1] * inv - p[1]),
                    p[2] + w * (avg[2] * inv - p[2]),
                ];
            }
        };
        for _ in 0..iterations {
            step(&self.positions, &mut tmp, &adj, lambda);
            step(&tmp, &mut self.positions, &adj, mu);
        }
    }

    pub fn fill_small_holes(&mut self, max_loop_len: usize) {
        if self.positions.is_empty() || self.indices.len() < 3 {
            return;
        }
        let mut directed: HashMap<(u32, u32), bool> = HashMap::new();
        let mut counts: HashMap<(u32, u32), u32> = HashMap::new();
        let mut existing_tris: std::collections::HashSet<[u32; 3]> =
            std::collections::HashSet::with_capacity(self.indices.len() / 3);
        for tri in self.indices.chunks_exact(3) {
            let mut key_tri = [tri[0], tri[1], tri[2]];
            key_tri.sort_unstable();
            existing_tris.insert(key_tri);
            for k in 0..3 {
                let a = tri[k];
                let b = tri[(k + 1) % 3];
                directed.insert((a, b), true);
                let ek = if a < b { (a, b) } else { (b, a) };
                *counts.entry(ek).or_insert(0) += 1;
            }
        }
        let mut next_map: HashMap<u32, Vec<u32>> = HashMap::new();
        for &(a, b) in directed.keys() {
            let ek = if a < b { (a, b) } else { (b, a) };
            if counts.get(&ek).copied().unwrap_or(0) == 1 {
                next_map.entry(b).or_default().push(a);
            }
        }
        let mut visited: HashMap<(u32, u32), bool> = HashMap::new();
        let starts: Vec<u32> = next_map.keys().copied().collect();
        let mut added = false;
        for start in starts {
            let Some(outs) = next_map.get(&start) else {
                continue;
            };
            for &first_next in outs {
                if visited.contains_key(&(start, first_next)) {
                    continue;
                }
                let mut loop_v = vec![start, first_next];
                let mut cur = first_next;
                let mut prev = start;
                let mut closed = false;
                visited.insert((start, first_next), true);
                for _ in 0..max_loop_len {
                    if cur == start {
                        closed = true;
                        break;
                    }
                    let Some(cands) = next_map.get(&cur) else {
                        break;
                    };
                    let pick = cands
                        .iter()
                        .copied()
                        .find(|&nx| nx != prev && !visited.contains_key(&(cur, nx)))
                        .or_else(|| cands.iter().copied().find(|&nx| nx == start));
                    let Some(nx) = pick else {
                        break;
                    };
                    visited.insert((cur, nx), true);
                    prev = cur;
                    cur = nx;
                    if cur == start {
                        closed = true;
                        break;
                    }
                    loop_v.push(cur);
                }
                if !closed || loop_v.len() < 3 || loop_v.len() > max_loop_len {
                    continue;
                }
                if loop_v.len() == 3 {
                    let mut kt = [loop_v[0], loop_v[1], loop_v[2]];
                    kt.sort_unstable();
                    if existing_tris.contains(&kt) {
                        continue;
                    }
                    existing_tris.insert(kt);
                    self.indices
                        .extend_from_slice(&[loop_v[0], loop_v[1], loop_v[2]]);
                    added = true;
                } else {
                    let mut c = [0.0f32; 3];
                    let inv = 1.0 / loop_v.len() as f32;
                    for &vid in &loop_v {
                        let p = self.positions[vid as usize];
                        c[0] += p[0] * inv;
                        c[1] += p[1] * inv;
                        c[2] += p[2] * inv;
                    }
                    let cid = self.positions.len() as u32;
                    self.positions.push(c);
                    if !self.normals.is_empty() {
                        self.normals.push([0.0, 1.0, 0.0]);
                    }
                    if !self.uvs.is_empty() {
                        self.uvs.push(self.uvs[loop_v[0] as usize]);
                    }
                    let n = loop_v.len();
                    for i in 0..n {
                        self.indices
                            .extend_from_slice(&[loop_v[i], loop_v[(i + 1) % n], cid]);
                    }
                    added = true;
                }
            }
        }
        if added {
            self.recompute_normals();
        }
    }

    pub fn decimate_vertex_cluster(&self, target_tris: usize) -> Self {
        let cur_tris = self.indices.len() / 3;
        if cur_tris <= target_tris || self.positions.is_empty() {
            return self.clone();
        }
        let mut bmin = [f32::INFINITY; 3];
        let mut bmax = [f32::NEG_INFINITY; 3];
        for p in &self.positions {
            for a in 0..3 {
                bmin[a] = bmin[a].min(p[a]);
                bmax[a] = bmax[a].max(p[a]);
            }
        }
        let max_ext = (bmax[0] - bmin[0])
            .max(bmax[1] - bmin[1])
            .max(bmax[2] - bmin[2])
            .max(1e-4);
        let ratio = (target_tris as f32 / cur_tris as f32).clamp(0.02, 1.0);
        let grid_res = ((self.positions.len() as f32 * ratio).cbrt() * 1.45).clamp(8.0, 256.0);
        let cell = max_ext / grid_res;

        let mut buckets: HashMap<(i32, i32, i32), (u32, [f64; 3], [f64; 2], u32)> = HashMap::new();
        let mut remap = vec![0u32; self.positions.len()];
        let mut next_id = 0u32;
        for (vi, p) in self.positions.iter().enumerate() {
            let key = (
                ((p[0] - bmin[0]) / cell).floor() as i32,
                ((p[1] - bmin[1]) / cell).floor() as i32,
                ((p[2] - bmin[2]) / cell).floor() as i32,
            );
            let uv = self.uvs.get(vi).copied().unwrap_or([0.0, 0.0]);
            let entry = buckets.entry(key).or_insert_with(|| {
                let id = next_id;
                next_id += 1;
                (id, [0.0; 3], [0.0; 2], 0)
            });
            remap[vi] = entry.0;
            entry.1[0] += p[0] as f64;
            entry.1[1] += p[1] as f64;
            entry.1[2] += p[2] as f64;
            entry.2[0] += uv[0] as f64;
            entry.2[1] += uv[1] as f64;
            entry.3 += 1;
        }

        let mut out_pos = vec![[0.0f32; 3]; next_id as usize];
        let mut out_uv = vec![[0.0f32; 2]; next_id as usize];
        for (_, (id, sum_p, sum_uv, cnt)) in buckets {
            let inv = 1.0 / cnt.max(1) as f64;
            out_pos[id as usize] = [
                (sum_p[0] * inv) as f32,
                (sum_p[1] * inv) as f32,
                (sum_p[2] * inv) as f32,
            ];
            out_uv[id as usize] = [(sum_uv[0] * inv) as f32, (sum_uv[1] * inv) as f32];
        }

        let mut out_idx = Vec::with_capacity(self.indices.len());
        for tri in self.indices.chunks_exact(3) {
            let a = remap[tri[0] as usize];
            let b = remap[tri[1] as usize];
            let c = remap[tri[2] as usize];
            if a != b && b != c && a != c {
                out_idx.push(a);
                out_idx.push(b);
                out_idx.push(c);
            }
        }

        let mut mesh = Mesh3dData {
            positions: out_pos,
            normals: Vec::new(),
            tangents: Vec::new(),
            uvs: out_uv,
            indices: out_idx,
        };
        mesh.recompute_normals();
        mesh.recompute_tangents();
        mesh
    }

    pub fn build_lods(&self, lod0_tris: usize, lod1_tris: usize, lod2_tris: usize) -> MeshLodSet {
        let lod0 = self.decimate_vertex_cluster(lod0_tris);
        let lod1 = lod0.decimate_vertex_cluster(lod1_tris);
        let lod2 = lod1.decimate_vertex_cluster(lod2_tris);
        MeshLodSet { lod0, lod1, lod2 }
    }

    pub fn save_obj(&self, path: &Path) -> Result<()> {
        self.write_obj_internal(path, None)
    }

    pub fn save_obj_with_mtl(&self, path: &Path, stem: &str) -> Result<()> {
        use std::io::Write;
        if let Some(p) = path.parent() {
            std::fs::create_dir_all(p)?;
        }
        let mtl_path = path.with_extension("mtl");
        let mut mf = std::io::BufWriter::new(std::fs::File::create(&mtl_path)?);
        writeln!(mf, "newmtl {stem}_mat")?;
        writeln!(mf, "Kd 1.0 1.0 1.0")?;
        writeln!(mf, "map_Kd {stem}_albedo.png")?;
        writeln!(mf, "map_Bump -bm 1.0 {stem}_normal.png")?;
        writeln!(mf, "map_Pr {stem}_roughness.png")?;
        writeln!(mf, "map_Pm {stem}_metallic.png")?;
        self.write_obj_internal(path, Some(stem))
    }

    fn write_obj_internal(&self, path: &Path, mtl_stem: Option<&str>) -> Result<()> {
        use std::io::Write;
        if let Some(p) = path.parent() {
            std::fs::create_dir_all(p)?;
        }
        let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
        if let Some(stem) = mtl_stem {
            writeln!(f, "mtllib {stem}.mtl")?;
            writeln!(f, "o {stem}")?;
            writeln!(f, "usemtl {stem}_mat")?;
        }
        for p in &self.positions {
            writeln!(f, "v {:.6} {:.6} {:.6}", p[0], p[1], p[2])?;
        }
        for uv in &self.uvs {
            writeln!(f, "vt {:.6} {:.6}", uv[0], 1.0 - uv[1])?;
        }
        for n in &self.normals {
            writeln!(f, "vn {:.6} {:.6} {:.6}", n[0], n[1], n[2])?;
        }
        let has_uv = self.uvs.len() == self.positions.len();
        let has_n = self.normals.len() == self.positions.len();
        for tri in self.indices.chunks_exact(3) {
            let (a, b, c) = (tri[0] + 1, tri[1] + 1, tri[2] + 1);
            if has_uv && has_n {
                writeln!(f, "f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}")?;
            } else if has_n {
                writeln!(f, "f {a}//{a} {b}//{b} {c}//{c}")?;
            } else {
                writeln!(f, "f {a} {b} {c}")?;
            }
        }
        Ok(())
    }

    pub fn load_obj(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)?;
        let mut raw_pos = Vec::<[f32; 3]>::new();
        let mut raw_uv = Vec::<[f32; 2]>::new();
        let mut raw_n = Vec::<[f32; 3]>::new();
        let mut positions = Vec::<[f32; 3]>::new();
        let mut uvs = Vec::<[f32; 2]>::new();
        let mut normals = Vec::<[f32; 3]>::new();
        let mut indices = Vec::<u32>::new();
        let mut dedup: HashMap<(usize, usize, usize), u32> = HashMap::new();

        for line in text.lines() {
            let t = line.trim();
            if let Some(rest) = t.strip_prefix("v ") {
                let mut it = rest.split_whitespace().filter_map(|s| s.parse::<f32>().ok());
                if let (Some(x), Some(y), Some(z)) = (it.next(), it.next(), it.next()) {
                    raw_pos.push([x, y, z]);
                }
            } else if let Some(rest) = t.strip_prefix("vt ") {
                let mut it = rest.split_whitespace().filter_map(|s| s.parse::<f32>().ok());
                if let (Some(u), Some(v)) = (it.next(), it.next()) {
                    raw_uv.push([u, 1.0 - v]);
                }
            } else if let Some(rest) = t.strip_prefix("vn ") {
                let mut it = rest.split_whitespace().filter_map(|s| s.parse::<f32>().ok());
                if let (Some(x), Some(y), Some(z)) = (it.next(), it.next(), it.next()) {
                    raw_n.push([x, y, z]);
                }
            } else if let Some(rest) = t.strip_prefix("f ") {
                let mut fv = Vec::new();
                for tok in rest.split_whitespace() {
                    let mut sp = tok.split('/');
                    let Some(vi) = sp.next().and_then(|s| s.parse::<usize>().ok()) else {
                        continue;
                    };
                    let ti = sp.next().and_then(|s| s.parse::<usize>().ok()).unwrap_or(0);
                    let ni = sp.next().and_then(|s| s.parse::<usize>().ok()).unwrap_or(0);
                    let key = (vi, ti, ni);
                    let id = if let Some(&idx) = dedup.get(&key) {
                        idx
                    } else {
                        let Some(&p) = raw_pos.get(vi.saturating_sub(1)) else {
                            continue;
                        };
                        let uv = if ti > 0 {
                            raw_uv.get(ti - 1).copied().unwrap_or([0.0, 0.0])
                        } else {
                            [0.0, 0.0]
                        };
                        let n = if ni > 0 {
                            raw_n.get(ni - 1).copied().unwrap_or([0.0, 1.0, 0.0])
                        } else {
                            [0.0, 1.0, 0.0]
                        };
                        let idx = positions.len() as u32;
                        positions.push(p);
                        uvs.push(uv);
                        normals.push(n);
                        dedup.insert(key, idx);
                        idx
                    };
                    fv.push(id);
                }
                for k in 1..fv.len().saturating_sub(1) {
                    indices.extend_from_slice(&[fv[0], fv[k], fv[k + 1]]);
                }
            }
        }

        let mut mesh = Mesh3dData {
            positions,
            normals,
            tangents: Vec::new(),
            uvs: if raw_uv.is_empty() { Vec::new() } else { uvs },
            indices,
        };
        if raw_n.is_empty() {
            mesh.recompute_normals();
        }
        mesh.recompute_tangents();
        Ok(mesh)
    }
}

fn catmull_rom(p0: f32, p1: f32, p2: f32, p3: f32, t: f32) -> f32 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
}

pub fn upsample_field_tricubic(
    field: &[f32],
    dims: [usize; 3],
    factor: usize,
) -> (Vec<f32>, [usize; 3]) {
    let [nx, ny, nz] = dims;
    let f = factor.max(1);
    if f == 1 || nx < 2 || ny < 2 || nz < 2 || field.len() < nx * ny * nz {
        return (field.to_vec(), dims);
    }
    let ox = (nx - 1) * f + 1;
    let oy = (ny - 1) * f + 1;
    let oz = (nz - 1) * f + 1;
    let sample = |x: isize, y: isize, z: isize| -> f32 {
        let cx = x.clamp(0, (nx - 1) as isize) as usize;
        let cy = y.clamp(0, (ny - 1) as isize) as usize;
        let cz = z.clamp(0, (nz - 1) as isize) as usize;
        field[(cz * ny + cy) * nx + cx]
    };
    let mut out = vec![0.0f32; ox * oy * oz];
    let inv_f = 1.0 / f as f32;
    for kz in 0..oz {
        let gz = kz as f32 * inv_f;
        let iz = gz.floor() as isize;
        let tz = gz - iz as f32;
        for ky in 0..oy {
            let gy = ky as f32 * inv_f;
            let iy = gy.floor() as isize;
            let ty = gy - iy as f32;
            let row_off = (kz * oy + ky) * ox;
            for kx in 0..ox {
                let gx = kx as f32 * inv_f;
                let ix = gx.floor() as isize;
                let tx = gx - ix as f32;
                let c0 = sample(ix, iy, iz);
                if c0.abs() > 4.0
                    && sample(ix + 1, iy, iz).signum() == c0.signum()
                    && sample(ix, iy + 1, iz).signum() == c0.signum()
                    && sample(ix, iy, iz + 1).signum() == c0.signum()
                {
                    out[row_off + kx] = c0;
                    continue;
                }
                let mut z_vals = [0.0f32; 4];
                for dz in 0..4isize {
                    let mut y_vals = [0.0f32; 4];
                    for dy in 0..4isize {
                        let v0 = sample(ix - 1, iy + dy - 1, iz + dz - 1);
                        let v1 = sample(ix, iy + dy - 1, iz + dz - 1);
                        let v2 = sample(ix + 1, iy + dy - 1, iz + dz - 1);
                        let v3 = sample(ix + 2, iy + dy - 1, iz + dz - 1);
                        y_vals[dy as usize] = catmull_rom(v0, v1, v2, v3, tx);
                    }
                    z_vals[dz as usize] = catmull_rom(y_vals[0], y_vals[1], y_vals[2], y_vals[3], ty);
                }
                out[row_off + kx] = catmull_rom(z_vals[0], z_vals[1], z_vals[2], z_vals[3], tz);
            }
        }
    }
    (out, [ox, oy, oz])
}

pub fn extract_isosurface_surface_nets_welded(
    sdf: &[f32],
    dims: [usize; 3],
    iso: f32,
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
) -> Mesh3dData {
    let [nx, ny, nz] = dims;
    if nx < 2 || ny < 2 || nz < 2 || sdf.len() < nx * ny * nz {
        return Mesh3dData::default();
    }
    let idx3 = |x: usize, y: usize, z: usize| -> usize { (z * ny + y) * nx + x };
    let dx = (bounds_max[0] - bounds_min[0]) / (nx - 1) as f32;
    let dy = (bounds_max[1] - bounds_min[1]) / (ny - 1) as f32;
    let dz = (bounds_max[2] - bounds_min[2]) / (nz - 1) as f32;

    let mut cell_vert: HashMap<(usize, usize, usize), u32> = HashMap::new();
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();

    let edges: [(usize, usize); 12] = [
        (0, 1), (2, 3), (4, 5), (6, 7),
        (0, 2), (1, 3), (4, 6), (5, 7),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ];
    let corners: [[usize; 3]; 8] = [
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
        [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
    ];

    for z in 0..(nz - 1) {
        for y in 0..(ny - 1) {
            for x in 0..(nx - 1) {
                let mut vals = [0.0f32; 8];
                let mut mask = 0u8;
                for c in 0..8 {
                    let v = sdf[idx3(x + corners[c][0], y + corners[c][1], z + corners[c][2])] - iso;
                    vals[c] = v;
                    if v < 0.0 {
                        mask |= 1 << c;
                    }
                }
                if mask == 0 || mask == 255 {
                    continue;
                }
                let mut sum = [0.0f32; 3];
                let mut cnt = 0.0f32;
                for &(a, b) in &edges {
                    let va = vals[a];
                    let vb = vals[b];
                    if (va < 0.0) != (vb < 0.0) {
                        let t = (va / (va - vb)).clamp(0.0, 1.0);
                        let ca = corners[a];
                        let cb = corners[b];
                        sum[0] += ca[0] as f32 + (cb[0] as f32 - ca[0] as f32) * t;
                        sum[1] += ca[1] as f32 + (cb[1] as f32 - ca[1] as f32) * t;
                        sum[2] += ca[2] as f32 + (cb[2] as f32 - ca[2] as f32) * t;
                        cnt += 1.0;
                    }
                }
                if cnt > 0.0 {
                    let px = bounds_min[0] + (x as f32 + sum[0] / cnt) * dx;
                    let py = bounds_min[1] + (y as f32 + sum[1] / cnt) * dy;
                    let pz = bounds_min[2] + (z as f32 + sum[2] / cnt) * dz;
                    let vi = positions.len() as u32;
                    positions.push([px, py, pz]);
                    cell_vert.insert((x, y, z), vi);
                }
            }
        }
    }

    let push_quad = |indices: &mut Vec<u32>, a: u32, b: u32, c: u32, d: u32, flip: bool| {
        if flip {
            indices.extend_from_slice(&[a, c, b, a, d, c]);
        } else {
            indices.extend_from_slice(&[a, b, c, a, c, d]);
        }
    };

    for (&(x, y, z), &v0) in &cell_vert {
        if y > 0 && z > 0 {
            let va = sdf[idx3(x, y, z)] - iso;
            let vb = sdf[idx3(x + 1, y, z)] - iso;
            if (va < 0.0) != (vb < 0.0) {
                if let (Some(&v1), Some(&v2), Some(&v3)) = (
                    cell_vert.get(&(x, y - 1, z)),
                    cell_vert.get(&(x, y - 1, z - 1)),
                    cell_vert.get(&(x, y, z - 1)),
                ) {
                    push_quad(&mut indices, v0, v1, v2, v3, va < 0.0);
                }
            }
        }
        if x > 0 && z > 0 {
            let va = sdf[idx3(x, y, z)] - iso;
            let vb = sdf[idx3(x, y + 1, z)] - iso;
            if (va < 0.0) != (vb < 0.0) {
                if let (Some(&v1), Some(&v2), Some(&v3)) = (
                    cell_vert.get(&(x, y, z - 1)),
                    cell_vert.get(&(x - 1, y, z - 1)),
                    cell_vert.get(&(x - 1, y, z)),
                ) {
                    push_quad(&mut indices, v0, v1, v2, v3, va < 0.0);
                }
            }
        }
        if x > 0 && y > 0 {
            let va = sdf[idx3(x, y, z)] - iso;
            let vb = sdf[idx3(x, y, z + 1)] - iso;
            if (va < 0.0) != (vb < 0.0) {
                if let (Some(&v1), Some(&v2), Some(&v3)) = (
                    cell_vert.get(&(x - 1, y, z)),
                    cell_vert.get(&(x - 1, y - 1, z)),
                    cell_vert.get(&(x, y - 1, z)),
                ) {
                    push_quad(&mut indices, v0, v1, v2, v3, va < 0.0);
                }
            }
        }
    }

    let mut mesh = Mesh3dData {
        positions,
        normals: Vec::new(),
        tangents: Vec::new(),
        uvs: Vec::new(),
        indices,
    };
    mesh.recompute_normals();
    mesh
}

pub fn extract_isosurface_surface_nets(
    sdf: &[f32],
    dims: [usize; 3],
    iso: f32,
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
) -> Mesh3dData {
    let mut mesh = extract_isosurface_surface_nets_welded(sdf, dims, iso, bounds_min, bounds_max);
    mesh.unwrap_triplanar_atlas();
    mesh
}

pub fn render_orthographic_normal_pos(
    mesh: &Mesh3dData,
    azim_deg: f32,
    elev_deg: f32,
    size: u32,
) -> (RgbImage, RgbImage) {
    let mut norm_img: RgbImage = ImageBuffer::from_pixel(size, size, Rgb([128, 128, 255]));
    let mut pos_img: RgbImage = ImageBuffer::from_pixel(size, size, Rgb([255, 255, 255]));
    let mut zbuf = vec![f32::INFINITY; (size * size) as usize];

    let az = azim_deg.to_radians();
    let el = elev_deg.to_radians();
    let fwd = [el.cos() * az.sin(), el.sin(), el.cos() * az.cos()];
    let right = [az.cos(), 0.0, -az.sin()];
    let up = [
        fwd[1] * right[2] - fwd[2] * right[1],
        fwd[2] * right[0] - fwd[0] * right[2],
        fwd[0] * right[1] - fwd[1] * right[0],
    ];

    let dot3 = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let project = |p: [f32; 3]| -> [f32; 3] {
        let sx = (dot3(p, right) * 0.45 + 0.5) * size as f32;
        let sy = (0.5 - dot3(p, up) * 0.45) * size as f32;
        let sz = -dot3(p, fwd);
        [sx, sy, sz]
    };

    for tri in mesh.indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let p0 = mesh.positions[i0];
        let p1 = mesh.positions[i1];
        let p2 = mesh.positions[i2];
        let n0 = mesh.normals[i0];
        let n1 = mesh.normals[i1];
        let n2 = mesh.normals[i2];
        let s0 = project(p0);
        let s1 = project(p1);
        let s2 = project(p2);

        let min_x = s0[0].min(s1[0]).min(s2[0]).floor().clamp(0.0, (size - 1) as f32) as u32;
        let max_x = s0[0].max(s1[0]).max(s2[0]).ceil().clamp(0.0, (size - 1) as f32) as u32;
        let min_y = s0[1].min(s1[1]).min(s2[1]).floor().clamp(0.0, (size - 1) as f32) as u32;
        let max_y = s0[1].max(s1[1]).max(s2[1]).ceil().clamp(0.0, (size - 1) as f32) as u32;

        let area = (s1[0] - s0[0]) * (s2[1] - s0[1]) - (s2[0] - s0[0]) * (s1[1] - s0[1]);
        if area.abs() < 1e-5 {
            continue;
        }
        let inv_a = 1.0 / area;

        for y in min_y..=max_y {
            for x in min_x..=max_x {
                let px = x as f32 + 0.5;
                let py = y as f32 + 0.5;
                let w0 = ((s1[0] - px) * (s2[1] - py) - (s2[0] - px) * (s1[1] - py)) * inv_a;
                let w1 = ((s2[0] - px) * (s0[1] - py) - (s0[0] - px) * (s2[1] - py)) * inv_a;
                let w2 = 1.0 - w0 - w1;
                if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 {
                    continue;
                }
                let z = s0[2] * w0 + s1[2] * w1 + s2[2] * w2;
                let zi = (y * size + x) as usize;
                if z < zbuf[zi] {
                    zbuf[zi] = z;
                    let nx = n0[0] * w0 + n1[0] * w1 + n2[0] * w2;
                    let ny = n0[1] * w0 + n1[1] * w1 + n2[1] * w2;
                    let nz = n0[2] * w0 + n1[2] * w1 + n2[2] * w2;
                    let nl = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
                    norm_img.put_pixel(
                        x,
                        y,
                        Rgb([
                            ((nx / nl * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8,
                            ((ny / nl * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8,
                            ((nz / nl * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8,
                        ]),
                    );
                    let wx = p0[0] * w0 + p1[0] * w1 + p2[0] * w2;
                    let wy = p0[1] * w0 + p1[1] * w1 + p2[1] * w2;
                    let wz = p0[2] * w0 + p1[2] * w1 + p2[2] * w2;
                    pos_img.put_pixel(
                        x,
                        y,
                        Rgb([
                            ((wx * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8,
                            ((wy * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8,
                            ((wz * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8,
                        ]),
                    );
                }
            }
        }
    }
    (norm_img, pos_img)
}

pub fn bake_multiview_to_uv(
    mesh: &Mesh3dData,
    views: &[(f32, f32, f32, &RgbImage)],
    tex_size: u32,
) -> RgbImage {
    let n_px = (tex_size * tex_size) as usize;
    let mut sum_rgb = vec![[0.0f32; 3]; n_px];
    let mut sum_w = vec![0.0f32; n_px];

    let dot3 = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

    for tri in mesh.indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let uv0 = [mesh.uvs[i0][0] * tex_size as f32, mesh.uvs[i0][1] * tex_size as f32];
        let uv1 = [mesh.uvs[i1][0] * tex_size as f32, mesh.uvs[i1][1] * tex_size as f32];
        let uv2 = [mesh.uvs[i2][0] * tex_size as f32, mesh.uvs[i2][1] * tex_size as f32];
        let p0 = mesh.positions[i0];
        let p1 = mesh.positions[i1];
        let p2 = mesh.positions[i2];
        let n0 = mesh.normals[i0];
        let n1 = mesh.normals[i1];
        let n2 = mesh.normals[i2];

        let min_x = uv0[0].min(uv1[0]).min(uv2[0]).floor().clamp(0.0, (tex_size - 1) as f32) as u32;
        let max_x = uv0[0].max(uv1[0]).max(uv2[0]).ceil().clamp(0.0, (tex_size - 1) as f32) as u32;
        let min_y = uv0[1].min(uv1[1]).min(uv2[1]).floor().clamp(0.0, (tex_size - 1) as f32) as u32;
        let max_y = uv0[1].max(uv1[1]).max(uv2[1]).ceil().clamp(0.0, (tex_size - 1) as f32) as u32;
        let area = (uv1[0] - uv0[0]) * (uv2[1] - uv0[1]) - (uv2[0] - uv0[0]) * (uv1[1] - uv0[1]);
        if area.abs() < 1e-5 {
            continue;
        }
        let inv_a = 1.0 / area;

        for y in min_y..=max_y {
            for x in min_x..=max_x {
                let px = x as f32 + 0.5;
                let py = y as f32 + 0.5;
                let w0 = ((uv1[0] - px) * (uv2[1] - py) - (uv2[0] - px) * (uv1[1] - py)) * inv_a;
                let w1 = ((uv2[0] - px) * (uv0[1] - py) - (uv0[0] - px) * (uv2[1] - py)) * inv_a;
                let w2 = 1.0 - w0 - w1;
                if w0 < -1e-3 || w1 < -1e-3 || w2 < -1e-3 {
                    continue;
                }
                let p = [
                    p0[0] * w0 + p1[0] * w1 + p2[0] * w2,
                    p0[1] * w0 + p1[1] * w1 + p2[1] * w2,
                    p0[2] * w0 + p1[2] * w1 + p2[2] * w2,
                ];
                let mut n = [
                    n0[0] * w0 + n1[0] * w1 + n2[0] * w2,
                    n0[1] * w0 + n1[1] * w1 + n2[1] * w2,
                    n0[2] * w0 + n1[2] * w1 + n2[2] * w2,
                ];
                let nl = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-6);
                n[0] /= nl;
                n[1] /= nl;
                n[2] /= nl;

                let idx = (y * tex_size + x) as usize;
                for &(az_deg, el_deg, vw, img) in views {
                    let az = az_deg.to_radians();
                    let el = el_deg.to_radians();
                    let fwd = [el.cos() * az.sin(), el.sin(), el.cos() * az.cos()];
                    let facing = dot3(n, fwd);
                    if facing <= 0.05 {
                        continue;
                    }
                    let right = [az.cos(), 0.0, -az.sin()];
                    let up = [
                        fwd[1] * right[2] - fwd[2] * right[1],
                        fwd[2] * right[0] - fwd[0] * right[2],
                        fwd[0] * right[1] - fwd[1] * right[0],
                    ];
                    let (iw, ih) = img.dimensions();
                    let sx = ((dot3(p, right) * 0.45 + 0.5) * iw as f32).clamp(0.0, (iw - 1) as f32) as u32;
                    let sy = ((0.5 - dot3(p, up) * 0.45) * ih as f32).clamp(0.0, (ih - 1) as f32) as u32;
                    let c = img.get_pixel(sx, sy);
                    let weight = facing.powi(4) * vw;
                    sum_rgb[idx][0] += c[0] as f32 * weight;
                    sum_rgb[idx][1] += c[1] as f32 * weight;
                    sum_rgb[idx][2] += c[2] as f32 * weight;
                    sum_w[idx] += weight;
                }
            }
        }
    }

    let mut out: RgbImage = ImageBuffer::new(tex_size, tex_size);
    let mut filled = vec![false; n_px];
    for y in 0..tex_size {
        for x in 0..tex_size {
            let i = (y * tex_size + x) as usize;
            if sum_w[i] > 1e-5 {
                filled[i] = true;
                out.put_pixel(
                    x,
                    y,
                    Rgb([
                        (sum_rgb[i][0] / sum_w[i]).clamp(0.0, 255.0) as u8,
                        (sum_rgb[i][1] / sum_w[i]).clamp(0.0, 255.0) as u8,
                        (sum_rgb[i][2] / sum_w[i]).clamp(0.0, 255.0) as u8,
                    ]),
                );
            }
        }
    }

    for _ in 0..8 {
        let prev = out.clone();
        let prev_f = filled.clone();
        let mut changed = false;
        for y in 0..tex_size {
            for x in 0..tex_size {
                let i = (y * tex_size + x) as usize;
                if prev_f[i] {
                    continue;
                }
                let mut acc = [0u32; 3];
                let mut cnt = 0u32;
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let nx = x as i32 + dx;
                        let ny = y as i32 + dy;
                        if nx >= 0 && nx < tex_size as i32 && ny >= 0 && ny < tex_size as i32 {
                            let ni = (ny as u32 * tex_size + nx as u32) as usize;
                            if prev_f[ni] {
                                let p = prev.get_pixel(nx as u32, ny as u32);
                                acc[0] += p[0] as u32;
                                acc[1] += p[1] as u32;
                                acc[2] += p[2] as u32;
                                cnt += 1;
                            }
                        }
                    }
                }
                if cnt > 0 {
                    out.put_pixel(
                        x,
                        y,
                        Rgb([(acc[0] / cnt) as u8, (acc[1] / cnt) as u8, (acc[2] / cnt) as u8]),
                    );
                    filled[i] = true;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    out
}

pub fn extract_grid_surface_nets(
    grid: &HashMap<(i32, i32, i32), f32>,
    origin: [f32; 3],
    step: f32,
    iso: f32,
) -> Mesh3dData {
    let corners = [
        (0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0),
        (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1),
    ];
    let edges = [
        (0, 1), (2, 3), (4, 5), (6, 7),
        (0, 2), (1, 3), (4, 6), (5, 7),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ];

    let mut cell_vert: HashMap<(i32, i32, i32), u32> = HashMap::new();
    let mut positions: Vec<[f32; 3]> = Vec::new();
    for (&(x, y, z), _) in grid {
        let mut vals = [0.0f32; 8];
        let mut neg = 0u32;
        let mut ok = true;
        for (ci, &(dx, dy, dz)) in corners.iter().enumerate() {
            let Some(&raw_v) = grid.get(&(x + dx, y + dy, z + dz)) else {
                ok = false;
                break;
            };
            let v = raw_v - iso;
            vals[ci] = v;
            if v < 0.0 {
                neg += 1;
            }
        }
        if !ok || neg == 0 || neg == 8 {
            continue;
        }
        let mut acc = [0.0f32; 3];
        let mut cnt = 0.0f32;
        for &(a, b) in &edges {
            let va = vals[a];
            let vb = vals[b];
            if (va < 0.0) != (vb < 0.0) {
                let t = (va / (va - vb)).clamp(0.0, 1.0);
                let ca = corners[a];
                let cb = corners[b];
                acc[0] += (x + ca.0) as f32 + t * (cb.0 - ca.0) as f32;
                acc[1] += (y + ca.1) as f32 + t * (cb.1 - ca.1) as f32;
                acc[2] += (z + ca.2) as f32 + t * (cb.2 - ca.2) as f32;
                cnt += 1.0;
            }
        }
        if cnt > 0.0 {
            let id = positions.len() as u32;
            positions.push([
                origin[0] + (acc[0] / cnt) * step,
                origin[1] + (acc[1] / cnt) * step,
                origin[2] + (acc[2] / cnt) * step,
            ]);
            cell_vert.insert((x, y, z), id);
        }
    }

    let mut indices = Vec::with_capacity(positions.len() * 6);
    let push_quad = |inds: &mut Vec<u32>, a: u32, b: u32, c: u32, d: u32, flip: bool| {
        if flip {
            inds.extend_from_slice(&[a, c, b, a, d, c]);
        } else {
            inds.extend_from_slice(&[a, b, c, a, c, d]);
        }
    };

    for (&(x, y, z), &v0) in &cell_vert {
        let Some(&ra) = grid.get(&(x, y, z)) else { continue };
        let va = ra - iso;
        if let Some(&rb) = grid.get(&(x + 1, y, z)) {
            if (va < 0.0) != (rb - iso < 0.0) {
                if let (Some(&v1), Some(&v2), Some(&v3)) = (
                    cell_vert.get(&(x, y - 1, z)),
                    cell_vert.get(&(x, y - 1, z - 1)),
                    cell_vert.get(&(x, y, z - 1)),
                ) {
                    push_quad(&mut indices, v0, v1, v2, v3, va < 0.0);
                }
            }
        }
        if let Some(&rb) = grid.get(&(x, y + 1, z)) {
            if (va < 0.0) != (rb - iso < 0.0) {
                if let (Some(&v1), Some(&v2), Some(&v3)) = (
                    cell_vert.get(&(x, y, z - 1)),
                    cell_vert.get(&(x - 1, y, z - 1)),
                    cell_vert.get(&(x - 1, y, z)),
                ) {
                    push_quad(&mut indices, v0, v1, v2, v3, va < 0.0);
                }
            }
        }
        if let Some(&rb) = grid.get(&(x, y, z + 1)) {
            if (va < 0.0) != (rb - iso < 0.0) {
                if let (Some(&v1), Some(&v2), Some(&v3)) = (
                    cell_vert.get(&(x - 1, y, z)),
                    cell_vert.get(&(x - 1, y - 1, z)),
                    cell_vert.get(&(x, y - 1, z)),
                ) {
                    push_quad(&mut indices, v0, v1, v2, v3, va < 0.0);
                }
            }
        }
    }

    let mut mesh = Mesh3dData {
        positions,
        normals: Vec::new(),
        tangents: Vec::new(),
        uvs: Vec::new(),
        indices,
    };
    mesh.fill_small_holes(32);
    mesh.recompute_normals();
    mesh
}

pub fn surface_net_cell_pos<F>(
    x: i32,
    y: i32,
    z: i32,
    get: &F,
    origin: [f32; 3],
    step: f32,
    iso: f32,
) -> Option<[f32; 3]>
where
    F: Fn(i32, i32, i32) -> Option<f32>,
{
    const CORNERS: [(i32, i32, i32); 8] = [
        (0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0),
        (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1),
    ];
    const EDGES: [(usize, usize); 12] = [
        (0, 1), (2, 3), (4, 5), (6, 7),
        (0, 2), (1, 3), (4, 6), (5, 7),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ];
    let mut vals = [0.0f32; 8];
    let mut neg = 0u32;
    for (ci, &(dx, dy, dz)) in CORNERS.iter().enumerate() {
        let v = get(x + dx, y + dy, z + dz)? - iso;
        vals[ci] = v;
        if v < 0.0 {
            neg += 1;
        }
    }
    if neg == 0 || neg == 8 {
        return None;
    }
    let mut acc = [0.0f32; 3];
    let mut cnt = 0.0f32;
    for &(a, b) in &EDGES {
        let va = vals[a];
        let vb = vals[b];
        if (va < 0.0) != (vb < 0.0) {
            let t = (va / (va - vb)).clamp(0.0, 1.0);
            let ca = CORNERS[a];
            let cb = CORNERS[b];
            acc[0] += (x + ca.0) as f32 + t * (cb.0 - ca.0) as f32;
            acc[1] += (y + ca.1) as f32 + t * (cb.1 - ca.1) as f32;
            acc[2] += (z + ca.2) as f32 + t * (cb.2 - ca.2) as f32;
            cnt += 1.0;
        }
    }
    if cnt > 0.0 {
        Some([
            origin[0] + (acc[0] / cnt) * step,
            origin[1] + (acc[1] / cnt) * step,
            origin[2] + (acc[2] / cnt) * step,
        ])
    } else {
        None
    }
}

pub fn build_surface_nets_mesh<F>(
    cells: Vec<((i32, i32, i32), [f32; 3])>,
    get: F,
    iso: f32,
) -> Mesh3dData
where
    F: Fn(i32, i32, i32) -> Option<f32>,
{
    let mut cell_vert: HashMap<(i32, i32, i32), u32> = HashMap::with_capacity(cells.len());
    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(cells.len());
    for (k, p) in cells {
        let id = positions.len() as u32;
        positions.push(p);
        cell_vert.insert(k, id);
    }

    let mut indices = Vec::with_capacity(positions.len() * 6);
    let push_quad = |inds: &mut Vec<u32>, a: u32, b: u32, c: u32, d: u32, flip: bool| {
        if flip {
            inds.extend_from_slice(&[a, c, b, a, d, c]);
        } else {
            inds.extend_from_slice(&[a, b, c, a, c, d]);
        }
    };

    for (&(x, y, z), &v0) in &cell_vert {
        let Some(ra) = get(x, y, z) else { continue };
        let va = ra - iso;
        if let Some(rb) = get(x + 1, y, z) {
            if (va < 0.0) != (rb - iso < 0.0) {
                if let (Some(&v1), Some(&v2), Some(&v3)) = (
                    cell_vert.get(&(x, y - 1, z)),
                    cell_vert.get(&(x, y - 1, z - 1)),
                    cell_vert.get(&(x, y, z - 1)),
                ) {
                    push_quad(&mut indices, v0, v1, v2, v3, va < 0.0);
                }
            }
        }
        if let Some(rb) = get(x, y + 1, z) {
            if (va < 0.0) != (rb - iso < 0.0) {
                if let (Some(&v1), Some(&v2), Some(&v3)) = (
                    cell_vert.get(&(x, y, z - 1)),
                    cell_vert.get(&(x - 1, y, z - 1)),
                    cell_vert.get(&(x - 1, y, z)),
                ) {
                    push_quad(&mut indices, v0, v1, v2, v3, va < 0.0);
                }
            }
        }
        if let Some(rb) = get(x, y, z + 1) {
            if (va < 0.0) != (rb - iso < 0.0) {
                if let (Some(&v1), Some(&v2), Some(&v3)) = (
                    cell_vert.get(&(x - 1, y, z)),
                    cell_vert.get(&(x - 1, y - 1, z)),
                    cell_vert.get(&(x, y - 1, z)),
                ) {
                    push_quad(&mut indices, v0, v1, v2, v3, va < 0.0);
                }
            }
        }
    }

    let mut mesh = Mesh3dData {
        positions,
        normals: Vec::new(),
        tangents: Vec::new(),
        uvs: Vec::new(),
        indices,
    };
    mesh.fill_small_holes(32);
    mesh.recompute_normals();
    mesh
}
