use super::Mesh3dData;
use std::collections::{HashMap, VecDeque};

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn norm3(a: [f32; 3]) -> [f32; 3] {
    let l = dot3(a, a).sqrt();
    if l > 1e-8 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        [0.0, 1.0, 0.0]
    }
}

#[inline]
fn dir_vec(dir: u8) -> [f32; 3] {
    match dir {
        0 => [1.0, 0.0, 0.0],
        1 => [-1.0, 0.0, 0.0],
        2 => [0.0, 1.0, 0.0],
        3 => [0.0, -1.0, 0.0],
        4 => [0.0, 0.0, 1.0],
        _ => [0.0, 0.0, -1.0],
    }
}

#[inline]
fn proj_2d_depth(p: [f32; 3], dir: u8) -> (f32, f32, f32) {
    match dir / 2 {
        0 => (p[2], p[1], p[0]),
        1 => (p[0], p[2], p[1]),
        _ => (p[0], p[1], p[2]),
    }
}

fn split_if_overlapping(
    tris: Vec<u32>,
    dir: u8,
    w_pos: &[[f32; 3]],
    w_tris: &[[u32; 3]],
    max_ext: f32,
    depth_rem: u8,
    out_islands: &mut Vec<(u8, Vec<u32>)>,
) {
    if tris.len() < 48 || depth_rem == 0 {
        if !tris.is_empty() {
            out_islands.push((dir, tris));
        }
        return;
    }
    let mut u_min = f32::INFINITY;
    let mut u_max = f32::NEG_INFINITY;
    let mut v_min = f32::INFINITY;
    let mut v_max = f32::NEG_INFINITY;
    let mut depths: Vec<f32> = Vec::with_capacity(tris.len());

    for &ti in &tris {
        let t = w_tris[ti as usize];
        let c = [
            (w_pos[t[0] as usize][0] + w_pos[t[1] as usize][0] + w_pos[t[2] as usize][0]) / 3.0,
            (w_pos[t[0] as usize][1] + w_pos[t[1] as usize][1] + w_pos[t[2] as usize][1]) / 3.0,
            (w_pos[t[0] as usize][2] + w_pos[t[1] as usize][2] + w_pos[t[2] as usize][2]) / 3.0,
        ];
        let (u, v, d) = proj_2d_depth(c, dir);
        u_min = u_min.min(u);
        u_max = u_max.max(u);
        v_min = v_min.min(v);
        v_max = v_max.max(v);
        depths.push(d);
    }

    let du = (u_max - u_min).max(1e-5);
    let dv = (v_max - v_min).max(1e-5);
    const G: usize = 48;
    let mut g_min = [f32::INFINITY; G * G];
    let mut g_max = [f32::NEG_INFINITY; G * G];
    let mut overlap = false;
    let thresh = max_ext * 0.055;

    for (idx, &ti) in tris.iter().enumerate() {
        let t = w_tris[ti as usize];
        let c = [
            (w_pos[t[0] as usize][0] + w_pos[t[1] as usize][0] + w_pos[t[2] as usize][0]) / 3.0,
            (w_pos[t[0] as usize][1] + w_pos[t[1] as usize][1] + w_pos[t[2] as usize][1]) / 3.0,
            (w_pos[t[0] as usize][2] + w_pos[t[1] as usize][2] + w_pos[t[2] as usize][2]) / 3.0,
        ];
        let (u, v, d) = proj_2d_depth(c, dir);
        let ix = (((u - u_min) / du) * (G - 1) as f32).clamp(0.0, (G - 1) as f32) as usize;
        let iy = (((v - v_min) / dv) * (G - 1) as f32).clamp(0.0, (G - 1) as f32) as usize;
        let cell = iy * G + ix;
        if d < g_min[cell] {
            g_min[cell] = d;
        }
        if d > g_max[cell] {
            g_max[cell] = d;
        }
        if g_max[cell] - g_min[cell] > thresh {
            overlap = true;
            break;
        }
        let _ = idx;
    }

    if !overlap {
        out_islands.push((dir, tris));
        return;
    }

    let mut sorted_d = depths.clone();
    let mid = sorted_d.len() / 2;
    sorted_d.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let med = sorted_d[mid];

    let mut lo = Vec::with_capacity(tris.len() / 2 + 1);
    let mut hi = Vec::with_capacity(tris.len() / 2 + 1);
    for (i, &ti) in tris.iter().enumerate() {
        if depths[i] <= med {
            lo.push(ti);
        } else {
            hi.push(ti);
        }
    }
    if lo.is_empty() || hi.is_empty() {
        out_islands.push((dir, tris));
        return;
    }
    split_if_overlapping(lo, dir, w_pos, w_tris, max_ext, depth_rem - 1, out_islands);
    split_if_overlapping(hi, dir, w_pos, w_tris, max_ext, depth_rem - 1, out_islands);
}

struct IslandRect {
    dir: u8,
    tris: Vec<u32>,
    u_min: f32,
    v_min: f32,
    w: f32,
    h: f32,
    rot90: bool,
}

fn try_pack_shelves(rects: &[IslandRect], scale: f32, pad: f32) -> Option<Vec<(f32, f32)>> {
    let mut placements = vec![(0.0f32, 0.0f32); rects.len()];
    let mut x = pad;
    let mut y = pad;
    let mut row_h = 0.0f32;
    for (i, r) in rects.iter().enumerate() {
        let rw = (r.w * scale).max(1e-4);
        let rh = (r.h * scale).max(1e-4);
        if rw + pad * 2.0 > 1.0 || rh + pad * 2.0 > 1.0 {
            return None;
        }
        if x + rw + pad > 1.0 {
            y += row_h + pad;
            x = pad;
            row_h = 0.0;
        }
        if y + rh + pad > 1.0 {
            return None;
        }
        placements[i] = (x, y);
        x += rw + pad;
        if rh > row_h {
            row_h = rh;
        }
    }
    Some(placements)
}

pub fn unwrap_non_overlapping_atlas(mesh: &mut Mesh3dData) {
    if mesh.positions.is_empty() || mesh.indices.len() < 3 {
        return;
    }

    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    for p in &mesh.positions {
        for a in 0..3 {
            bmin[a] = bmin[a].min(p[a]);
            bmax[a] = bmax[a].max(p[a]);
        }
    }
    let max_ext = (bmax[0] - bmin[0])
        .max(bmax[1] - bmin[1])
        .max(bmax[2] - bmin[2])
        .max(1e-4);
    let inv_eps = 1.0 / (max_ext * 1e-5);

    let mut weld_map: HashMap<(i64, i64, i64), u32> = HashMap::with_capacity(mesh.positions.len());
    let mut v_remap = vec![0u32; mesh.positions.len()];
    let mut w_pos: Vec<[f32; 3]> = Vec::with_capacity(mesh.positions.len());
    for (vi, p) in mesh.positions.iter().enumerate() {
        let key = (
            ((p[0] - bmin[0]) * inv_eps).round() as i64,
            ((p[1] - bmin[1]) * inv_eps).round() as i64,
            ((p[2] - bmin[2]) * inv_eps).round() as i64,
        );
        let id = *weld_map.entry(key).or_insert_with(|| {
            let nid = w_pos.len() as u32;
            w_pos.push(*p);
            nid
        });
        v_remap[vi] = id;
    }
    drop(weld_map);

    let mut w_tris: Vec<[u32; 3]> = Vec::with_capacity(mesh.indices.len() / 3);
    for tri in mesh.indices.chunks_exact(3) {
        let a = v_remap[tri[0] as usize];
        let b = v_remap[tri[1] as usize];
        let c = v_remap[tri[2] as usize];
        if a != b && b != c && a != c {
            w_tris.push([a, b, c]);
        }
    }
    if w_tris.is_empty() {
        return;
    }

    let nv = w_pos.len();
    let nt = w_tris.len();

    let mut vn = vec![[0.0f32; 3]; nv];
    let mut fnrms = vec![[0.0f32; 3]; nt];
    for (ti, t) in w_tris.iter().enumerate() {
        let p0 = w_pos[t[0] as usize];
        let p1 = w_pos[t[1] as usize];
        let p2 = w_pos[t[2] as usize];
        let c = cross3(sub3(p1, p0), sub3(p2, p0));
        fnrms[ti] = norm3(c);
        for &vi in t {
            vn[vi as usize][0] += c[0];
            vn[vi as usize][1] += c[1];
            vn[vi as usize][2] += c[2];
        }
    }
    for n in &mut vn {
        *n = norm3(*n);
    }

    let mut vn_next = vec![[0.0f32; 3]; nv];
    for _ in 0..3 {
        for n in &mut vn_next {
            *n = [0.0; 3];
        }
        for t in &w_tris {
            let a = t[0] as usize;
            let b = t[1] as usize;
            let c = t[2] as usize;
            for k in 0..3 {
                let s = vn[a][k] + vn[b][k] + vn[c][k];
                vn_next[a][k] += s;
                vn_next[b][k] += s;
                vn_next[c][k] += s;
            }
        }
        for i in 0..nv {
            vn[i] = norm3([
                vn[i][0] * 0.35 + vn_next[i][0],
                vn[i][1] * 0.35 + vn_next[i][1],
                vn[i][2] * 0.35 + vn_next[i][2],
            ]);
        }
    }

    let mut tri_dir = vec![0u8; nt];
    for (ti, t) in w_tris.iter().enumerate() {
        let a = vn[t[0] as usize];
        let b = vn[t[1] as usize];
        let c = vn[t[2] as usize];
        let n = [a[0] + b[0] + c[0], a[1] + b[1] + c[1], a[2] + b[2] + c[2]];
        let ax = n[0].abs();
        let ay = n[1].abs();
        let az = n[2].abs();
        tri_dir[ti] = if ax >= ay && ax >= az {
            if n[0] >= 0.0 { 0 } else { 1 }
        } else if ay >= ax && ay >= az {
            if n[1] >= 0.0 { 2 } else { 3 }
        } else if n[2] >= 0.0 {
            4
        } else {
            5
        };
    }

    let mut edge_map: HashMap<(u32, u32), u32> = HashMap::with_capacity(nt * 3 / 2);
    let mut tri_adj = vec![[u32::MAX; 3]; nt];
    for (ti, t) in w_tris.iter().enumerate() {
        for k in 0..3 {
            let u = t[k];
            let v = t[(k + 1) % 3];
            let key = if u < v { (u, v) } else { (v, u) };
            if let Some(&other) = edge_map.get(&key) {
                tri_adj[ti][k] = other;
                let ot = w_tris[other as usize];
                for ok in 0..3 {
                    let ou = ot[ok];
                    let ov = ot[(ok + 1) % 3];
                    let okey = if ou < ov { (ou, ov) } else { (ov, ou) };
                    if okey == key {
                        tri_adj[other as usize][ok] = ti as u32;
                        break;
                    }
                }
            } else {
                edge_map.insert(key, ti as u32);
            }
        }
    }
    drop(edge_map);

    let mut next_dir = tri_dir.clone();
    for _ in 0..2 {
        for ti in 0..nt {
            let mut n_dirs = [u8::MAX; 3];
            let mut cnt = 0usize;
            for &nb in &tri_adj[ti] {
                if nb != u32::MAX {
                    n_dirs[cnt] = tri_dir[nb as usize];
                    cnt += 1;
                }
            }
            let cand = if cnt >= 2 && n_dirs[0] == n_dirs[1] {
                Some(n_dirs[0])
            } else if cnt == 3 && (n_dirs[0] == n_dirs[2] || n_dirs[1] == n_dirs[2]) {
                Some(n_dirs[2])
            } else {
                None
            };
            if let Some(d) = cand {
                if d != tri_dir[ti] && dot3(fnrms[ti], dir_vec(d)) > 0.15 {
                    next_dir[ti] = d;
                }
            }
        }
        tri_dir.copy_from_slice(&next_dir);
    }

    let mut visited = vec![false; nt];
    let mut raw_islands: Vec<(u8, Vec<u32>)> = Vec::new();
    let mut queue = VecDeque::new();
    for start in 0..nt {
        if visited[start] {
            continue;
        }
        let d = tri_dir[start];
        visited[start] = true;
        queue.push_back(start as u32);
        let mut comp = Vec::new();
        while let Some(cur) = queue.pop_front() {
            comp.push(cur);
            for &nb in &tri_adj[cur as usize] {
                if nb != u32::MAX && !visited[nb as usize] && tri_dir[nb as usize] == d {
                    visited[nb as usize] = true;
                    queue.push_back(nb);
                }
            }
        }
        raw_islands.push((d, comp));
    }

    let mut tri_island = vec![0u32; nt];
    for (iid, (_, comp)) in raw_islands.iter().enumerate() {
        for &ti in comp {
            tri_island[ti as usize] = iid as u32;
        }
    }
    let mut merged_into: Vec<Option<usize>> = vec![None; raw_islands.len()];
    let min_keep = (nt / 4000).clamp(6, 48);
    for iid in 0..raw_islands.len() {
        if raw_islands[iid].1.len() >= min_keep {
            continue;
        }
        let mut best_nb: Option<(usize, usize)> = None;
        for &ti in &raw_islands[iid].1 {
            for &nb in &tri_adj[ti as usize] {
                if nb == u32::MAX {
                    continue;
                }
                let nbi = tri_island[nb as usize] as usize;
                if nbi != iid && merged_into[nbi].is_none() {
                    let sz = raw_islands[nbi].1.len();
                    if sz >= min_keep && best_nb.map_or(true, |b| sz > b.1) {
                        best_nb = Some((nbi, sz));
                    }
                }
            }
        }
        if let Some((target, _)) = best_nb {
            merged_into[iid] = Some(target);
        }
    }

    let mut consolidated: Vec<(u8, Vec<u32>)> = Vec::new();
    let mut id_remap = vec![usize::MAX; raw_islands.len()];
    for iid in 0..raw_islands.len() {
        if merged_into[iid].is_none() {
            id_remap[iid] = consolidated.len();
            consolidated.push((raw_islands[iid].0, Vec::new()));
        }
    }
    for (iid, (_, comp)) in raw_islands.into_iter().enumerate() {
        let mut dst = iid;
        while let Some(next) = merged_into[dst] {
            dst = next;
        }
        let out_i = id_remap[dst];
        consolidated[out_i].1.extend(comp);
    }

    let mut split_islands: Vec<(u8, Vec<u32>)> = Vec::with_capacity(consolidated.len() * 2);
    for (dir, comp) in consolidated {
        split_if_overlapping(comp, dir, &w_pos, &w_tris, max_ext, 3, &mut split_islands);
    }

    let mut rects: Vec<IslandRect> = Vec::with_capacity(split_islands.len());
    for (dir, tris) in split_islands {
        if tris.is_empty() {
            continue;
        }
        let mut u_min = f32::INFINITY;
        let mut u_max = f32::NEG_INFINITY;
        let mut v_min = f32::INFINITY;
        let mut v_max = f32::NEG_INFINITY;
        for &ti in &tris {
            for &vi in &w_tris[ti as usize] {
                let (u, v, _) = proj_2d_depth(w_pos[vi as usize], dir);
                u_min = u_min.min(u);
                u_max = u_max.max(u);
                v_min = v_min.min(v);
                v_max = v_max.max(v);
            }
        }
        let du = (u_max - u_min).max(1e-5);
        let dv = (v_max - v_min).max(1e-5);
        let rot90 = dv > du;
        let (w, h) = if rot90 { (dv, du) } else { (du, dv) };
        rects.push(IslandRect {
            dir,
            tris,
            u_min,
            v_min,
            w,
            h,
            rot90,
        });
    }

    rects.sort_by(|a, b| b.h.total_cmp(&a.h).then_with(|| b.w.total_cmp(&a.w)));

    let pad = if rects.len() > 256 {
        2.0 / 2048.0
    } else {
        3.5 / 2048.0
    };
    let total_area: f32 = rects.iter().map(|r| r.w * r.h).sum::<f32>().max(1e-6);
    let max_dim = rects
        .iter()
        .map(|r| r.w.max(r.h))
        .fold(1e-5f32, f32::max);
    let mut hi = ((0.96 / total_area).sqrt()).min((1.0 - 2.0 * pad) / max_dim);
    let mut lo = hi * 0.05;
    let mut best_scale = lo;
    let mut best_pos = try_pack_shelves(&rects, lo, pad);
    while best_pos.is_none() && lo > 1e-6 {
        lo *= 0.5;
        best_scale = lo;
        best_pos = try_pack_shelves(&rects, lo, pad);
    }
    for _ in 0..16 {
        let mid = 0.5 * (lo + hi);
        if let Some(pl) = try_pack_shelves(&rects, mid, pad) {
            best_scale = mid;
            best_pos = Some(pl);
            lo = mid;
        } else {
            hi = mid;
        }
    }

    let placements = best_pos.unwrap_or_else(|| vec![(0.0, 0.0); rects.len()]);

    let mut new_pos: Vec<[f32; 3]> = Vec::with_capacity(nv + nv / 4);
    let mut new_norm: Vec<[f32; 3]> = Vec::with_capacity(nv + nv / 4);
    let mut new_uv: Vec<[f32; 2]> = Vec::with_capacity(nv + nv / 4);
    let mut new_idx: Vec<u32> = Vec::with_capacity(nt * 3);
    let mut v_map: HashMap<u32, u32> = HashMap::new();

    for (ri, r) in rects.iter().enumerate() {
        let (ox, oy) = placements[ri];
        v_map.clear();
        for &ti in &r.tris {
            let t = w_tris[ti as usize];
            for &vi in &t {
                let out_i = *v_map.entry(vi).or_insert_with(|| {
                    let p = w_pos[vi as usize];
                    let (lu, lv, _) = proj_2d_depth(p, r.dir);
                    let du = lu - r.u_min;
                    let dv = lv - r.v_min;
                    let (px, py) = if r.rot90 { (dv, du) } else { (du, dv) };
                    let u = (ox + px * best_scale).clamp(0.0005, 0.9995);
                    let v = (oy + py * best_scale).clamp(0.0005, 0.9995);
                    let id = new_pos.len() as u32;
                    new_pos.push(p);
                    new_norm.push(vn[vi as usize]);
                    new_uv.push([u, v]);
                    id
                });
                new_idx.push(out_i);
            }
        }
    }

    mesh.positions = new_pos;
    mesh.normals = new_norm;
    mesh.uvs = new_uv;
    mesh.indices = new_idx;
    mesh.recompute_normals();
    mesh.recompute_tangents();
}
