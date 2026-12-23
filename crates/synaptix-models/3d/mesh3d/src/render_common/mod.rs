use crate::mesh::Mesh3dData;
use image::{ImageBuffer, Rgb, RgbImage};
use rayon::prelude::*;

pub struct NormalizedPaintMesh {
    pub positions: Vec<[f32; 3]>,
    pub vertex_normals: Vec<[f32; 3]>,
    pub face_normals: Vec<[f32; 3]>,
    pub scale_factor: f32,
}

pub fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn norm3(a: [f32; 3]) -> [f32; 3] {
    let l = dot3(a, a).sqrt().max(1e-8);
    [a[0] / l, a[1] / l, a[2] / l]
}

pub fn normalize_mesh_zup(
    mesh: &Mesh3dData,
    y_up: bool,
    scale_factor: f32,
    by_bbox_extent: bool,
) -> NormalizedPaintMesh {
    let mut rmin = [f32::INFINITY; 3];
    let mut rmax = [f32::NEG_INFINITY; 3];
    for p in &mesh.positions {
        for a in 0..3 {
            rmin[a] = rmin[a].min(p[a]);
            rmax[a] = rmax[a].max(p[a]);
        }
    }
    let span_x = rmax[0] - rmin[0];
    let span_y = rmax[1] - rmin[1];
    let span_z = rmax[2] - rmin[2];
    let mut pts: Vec<[f32; 3]> = if y_up {
        if span_z > span_x * 1.15 {
            mesh.positions.iter().map(|p| [p[2], p[0], p[1]]).collect()
        } else {
            mesh.positions.iter().map(|p| [p[0], -p[2], p[1]]).collect()
        }
    } else if span_y > span_x {
        mesh.positions.iter().map(|p| [p[1], -p[0], p[2]]).collect()
    } else {
        mesh.positions.clone()
    };

    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    for p in &pts {
        for a in 0..3 {
            bmin[a] = bmin[a].min(p[a]);
            bmax[a] = bmax[a].max(p[a]);
        }
    }
    let center = [
        0.5 * (bmin[0] + bmax[0]),
        0.5 * (bmin[1] + bmax[1]),
        0.5 * (bmin[2] + bmax[2]),
    ];
    let k = if by_bbox_extent {
        let max_ext = (bmax[0] - bmin[0])
            .max(bmax[1] - bmin[1])
            .max(bmax[2] - bmin[2])
            .max(1e-5);
        scale_factor / max_ext
    } else {
        let mut max_r = 1e-5f32;
        for p in &pts {
            let d = sub3(*p, center);
            max_r = max_r.max(dot3(d, d).sqrt());
        }
        scale_factor / (max_r * 2.0)
    };
    for p in &mut pts {
        p[0] = (p[0] - center[0]) * k;
        p[1] = (p[1] - center[1]) * k;
        p[2] = (p[2] - center[2]) * k;
    }

    let mut face_normals = Vec::with_capacity(mesh.indices.len() / 3);
    let mut vertex_normals = vec![[0.0f32; 3]; pts.len()];
    for tri in mesh.indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let c = cross3(sub3(pts[i1], pts[i0]), sub3(pts[i2], pts[i0]));
        for &i in &[i0, i1, i2] {
            vertex_normals[i][0] += c[0];
            vertex_normals[i][1] += c[1];
            vertex_normals[i][2] += c[2];
        }
        face_normals.push(norm3(c));
    }
    for vn in &mut vertex_normals {
        *vn = norm3(*vn);
    }

    NormalizedPaintMesh {
        positions: pts,
        vertex_normals,
        face_normals,
        scale_factor,
    }
}

pub fn sample_bilinear_rgb(img: &RgbImage, fx: f32, fy: f32) -> [f32; 3] {
    let w = img.width() as i32;
    let h = img.height() as i32;
    let x = fx.clamp(0.0, (w - 1) as f32);
    let y = fy.clamp(0.0, (h - 1) as f32);
    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let wx = x - x0 as f32;
    let wy = y - y0 as f32;
    let p00 = img.get_pixel(x0 as u32, y0 as u32);
    let p10 = img.get_pixel(x1 as u32, y0 as u32);
    let p01 = img.get_pixel(x0 as u32, y1 as u32);
    let p11 = img.get_pixel(x1 as u32, y1 as u32);
    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let t = p00[c] as f32 * (1.0 - wx) + p10[c] as f32 * wx;
        let b = p01[c] as f32 * (1.0 - wx) + p11[c] as f32 * wx;
        out[c] = (t * (1.0 - wy) + b * wy) / 255.0;
    }
    out
}

pub trait BakeCamera: Sync {
    fn project(&self, p: [f32; 3], size: f32) -> [f32; 3];
    fn view_dir(&self, p: [f32; 3]) -> [f32; 3];
    fn weight(&self) -> f32;
    fn is_pole(&self) -> bool;
    fn z_tol(&self) -> f32;
}

fn dilate_view_foreground(
    img: &RgbImage,
    depth: &[f32],
    erode_px: usize,
    dilate_iters: usize,
) -> RgbImage {
    let w = img.width() as usize;
    let h = img.height() as usize;
    let n = w * h;
    let mut valid: Vec<bool> = depth.iter().map(|z| z.is_finite()).collect();
    if erode_px > 0 {
        for _ in 0..erode_px {
            let prev = valid.clone();
            valid = (0..n)
                .into_par_iter()
                .map(|idx| {
                    if !prev[idx] {
                        return false;
                    }
                    let y = idx / w;
                    let x = idx % w;
                    if x == 0 || y == 0 || x + 1 >= w || y + 1 >= h {
                        return false;
                    }
                    prev[(y - 1) * w + x]
                        && prev[(y + 1) * w + x]
                        && prev[y * w + (x - 1)]
                        && prev[y * w + (x + 1)]
                })
                .collect();
        }
        if !valid.iter().any(|&v| v) {
            valid = depth.iter().map(|z| z.is_finite()).collect();
        }
    }
    let mut cur: Vec<[u8; 3]> = img.pixels().map(|p| p.0).collect();
    let mut nxt = cur.clone();
    let mut nxt_v = valid.clone();
    for _ in 0..dilate_iters {
        let changed: usize = (0..h)
            .into_par_iter()
            .zip(nxt.par_chunks_exact_mut(w))
            .zip(nxt_v.par_chunks_exact_mut(w))
            .map(|((y, row_c), row_v)| {
                let mut cnt_local = 0usize;
                for x in 0..w {
                    let idx = y * w + x;
                    if valid[idx] {
                        row_c[x] = cur[idx];
                        row_v[x] = true;
                        continue;
                    }
                    let mut sr = 0u32;
                    let mut sg = 0u32;
                    let mut sb = 0u32;
                    let mut c = 0u32;
                    for dy in -1isize..=1 {
                        let ny = y as isize + dy;
                        if ny < 0 || ny >= h as isize {
                            continue;
                        }
                        for dx in -1isize..=1 {
                            let nx = x as isize + dx;
                            if nx < 0 || nx >= w as isize {
                                continue;
                            }
                            let ni = ny as usize * w + nx as usize;
                            if valid[ni] {
                                sr += cur[ni][0] as u32;
                                sg += cur[ni][1] as u32;
                                sb += cur[ni][2] as u32;
                                c += 1;
                            }
                        }
                    }
                    if c > 0 {
                        row_c[x] = [(sr / c) as u8, (sg / c) as u8, (sb / c) as u8];
                        row_v[x] = true;
                        cnt_local += 1;
                    } else {
                        row_c[x] = cur[idx];
                        row_v[x] = false;
                    }
                }
                cnt_local
            })
            .sum();
        std::mem::swap(&mut cur, &mut nxt);
        std::mem::swap(&mut valid, &mut nxt_v);
        if changed == 0 {
            break;
        }
    }
    let mut out: RgbImage = ImageBuffer::new(w as u32, h as u32);
    for (y, row) in cur.chunks_exact(w).enumerate() {
        for (x, &rgb) in row.iter().enumerate() {
            out.put_pixel(x as u32, y as u32, Rgb(rgb));
        }
    }
    out
}

pub fn bake_multiview_pbr<C: BakeCamera>(
    mesh: &Mesh3dData,
    nmesh: &NormalizedPaintMesh,
    cameras: &[C],
    albedo_views: &[RgbImage],
    mr_views: &[RgbImage],
    depth_views: &[Vec<f32>],
    tex_size: u32,
) -> (RgbImage, RgbImage) {
    let clean_albedo: Vec<RgbImage> = albedo_views
        .iter()
        .zip(depth_views.iter())
        .map(|(img, dep)| dilate_view_foreground(img, dep, 2, 8))
        .collect();
    let clean_mr: Vec<RgbImage> = mr_views
        .iter()
        .zip(depth_views.iter())
        .map(|(img, dep)| dilate_view_foreground(img, dep, 2, 8))
        .collect();
    let albedo_views = clean_albedo.as_slice();
    let mr_views = clean_mr.as_slice();
    let n_px = (tex_size * tex_size) as usize;
    let mut pos_uv = vec![[0.0f32; 3]; n_px];
    let mut nrm_uv = vec![[0.0f32; 3]; n_px];
    let mut covered = vec![false; n_px];

    let ts = tex_size as f32;
    for (fi, tri) in mesh.indices.chunks_exact(3).enumerate() {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let uv0 = [mesh.uvs[i0][0] * ts, mesh.uvs[i0][1] * ts];
        let uv1 = [mesh.uvs[i1][0] * ts, mesh.uvs[i1][1] * ts];
        let uv2 = [mesh.uvs[i2][0] * ts, mesh.uvs[i2][1] * ts];
        let p0 = nmesh.positions[i0];
        let p1 = nmesh.positions[i1];
        let p2 = nmesh.positions[i2];
        let fnrm = nmesh.face_normals[fi];

        let min_x = uv0[0].min(uv1[0]).min(uv2[0]).floor().clamp(0.0, ts - 1.0) as u32;
        let max_x = uv0[0].max(uv1[0]).max(uv2[0]).ceil().clamp(0.0, ts - 1.0) as u32;
        let min_y = uv0[1].min(uv1[1]).min(uv2[1]).floor().clamp(0.0, ts - 1.0) as u32;
        let max_y = uv0[1].max(uv1[1]).max(uv2[1]).ceil().clamp(0.0, ts - 1.0) as u32;
        let area = (uv1[0] - uv0[0]) * (uv2[1] - uv0[1]) - (uv2[0] - uv0[0]) * (uv1[1] - uv0[1]);
        if area.abs() < 1e-5 {
            continue;
        }
        let inv_a = 1.0 / area;
        for y in min_y..=max_y {
            let py = y as f32 + 0.5;
            for x in min_x..=max_x {
                let px = x as f32 + 0.5;
                let w0 = ((uv1[0] - px) * (uv2[1] - py) - (uv2[0] - px) * (uv1[1] - py)) * inv_a;
                let w1 = ((uv2[0] - px) * (uv0[1] - py) - (uv0[0] - px) * (uv2[1] - py)) * inv_a;
                let w2 = 1.0 - w0 - w1;
                if w0 < -0.002 || w1 < -0.002 || w2 < -0.002 {
                    continue;
                }
                let pi = (y * tex_size + x) as usize;
                pos_uv[pi] = [
                    p0[0] * w0 + p1[0] * w1 + p2[0] * w2,
                    p0[1] * w0 + p1[1] * w1 + p2[1] * w2,
                    p0[2] * w0 + p1[2] * w1 + p2[2] * w2,
                ];
                nrm_uv[pi] = fnrm;
                covered[pi] = true;
            }
        }
    }

    let v_sz = albedo_views[0].width() as usize;
    let v_sz_f = v_sz as f32;

    let baked: Vec<([f32; 3], [f32; 3], bool)> = (0..n_px)
        .into_par_iter()
        .map(|pi| {
            if !covered[pi] {
                return ([0.0; 3], [0.0; 3], false);
            }
            let p = pos_uv[pi];
            let n = nrm_uv[pi];
            let mut sum_a = [0.0f32; 3];
            let mut sum_m = [0.0f32; 3];
            let mut sum_w = 0.0f32;

            for pass in 0..2u8 {
                for (vi, cam) in cameras.iter().enumerate() {
                    let view_dir = cam.view_dir(p);
                    let raw_dot = dot3(n, view_dir);
                    let ndotv = if pass == 0 {
                        raw_dot.max(0.0)
                    } else {
                        raw_dot.abs()
                    };
                    if ndotv <= 0.08 {
                        continue;
                    }
                    let pole_pen = if cam.is_pole() && n[2].abs() < 0.55 {
                        0.05
                    } else {
                        1.0
                    };
                    let sp = cam.project(p, v_sz_f);
                    let ix = sp[0].floor() as i32;
                    let iy = sp[1].floor() as i32;
                    if ix < 1 || iy < 1 || ix >= v_sz as i32 - 1 || iy >= v_sz as i32 - 1 {
                        continue;
                    }
                    let mut z_max = f32::NEG_INFINITY;
                    let mut all_inside = true;
                    for dy in -1i32..=1 {
                        for dx in -1i32..=1 {
                            let zv = depth_views[vi][(iy + dy) as usize * v_sz + (ix + dx) as usize];
                            if !zv.is_finite() {
                                all_inside = false;
                            } else if zv > z_max {
                                z_max = zv;
                            }
                        }
                    }
                    let z_center = depth_views[vi][iy as usize * v_sz + ix as usize];
                    if !z_center.is_finite() || sp[2] > z_max.max(z_center) + cam.z_tol() {
                        continue;
                    }
                    if pass == 0 && !all_inside {
                        continue;
                    }
                    let alb = sample_bilinear_rgb(&albedo_views[vi], sp[0] - 0.5, sp[1] - 0.5);
                    let mr = sample_bilinear_rgb(&mr_views[vi], sp[0] - 0.5, sp[1] - 0.5);
                    let edge_w = if all_inside { 1.0 } else { 0.25 };
                    let w = cam.weight() * pole_pen * edge_w * ndotv.powi(4);
                    for c in 0..3 {
                        sum_a[c] += alb[c] * w;
                        sum_m[c] += mr[c] * w;
                    }
                    sum_w += w;
                }
                if sum_w > 1e-6 {
                    break;
                }
            }

            if sum_w > 1e-6 {
                let inv = 1.0 / sum_w;
                (
                    [sum_a[0] * inv, sum_a[1] * inv, sum_a[2] * inv],
                    [sum_m[0] * inv, sum_m[1] * inv, sum_m[2] * inv],
                    true,
                )
            } else {
                ([0.0; 3], [0.0; 3], false)
            }
        })
        .collect();

    let mut alb_buf = vec![[0.0f32; 3]; n_px];
    let mut mr_buf = vec![[0.0f32; 3]; n_px];
    let mut valid = vec![false; n_px];
    for (i, (a, m, ok)) in baked.into_iter().enumerate() {
        alb_buf[i] = a;
        mr_buf[i] = m;
        valid[i] = ok;
    }

    let sz = tex_size as usize;
    let mut next_a = alb_buf.clone();
    let mut next_m = mr_buf.clone();
    let mut next_v = valid.clone();
    for _ in 0..48 {
        let filled: usize = (0..sz)
            .into_par_iter()
            .zip(next_a.par_chunks_exact_mut(sz))
            .zip(next_m.par_chunks_exact_mut(sz))
            .zip(next_v.par_chunks_exact_mut(sz))
            .map(|(((y, row_a), row_m), row_v)| {
                let mut local_filled = 0usize;
                for x in 0..sz {
                    let idx = y * sz + x;
                    if valid[idx] {
                        row_a[x] = alb_buf[idx];
                        row_m[x] = mr_buf[idx];
                        row_v[x] = true;
                        continue;
                    }
                    let mut sa = [0.0f32; 3];
                    let mut sm = [0.0f32; 3];
                    let mut cnt = 0.0f32;
                    for dy in -1isize..=1 {
                        let ny = y as isize + dy;
                        if ny < 0 || ny >= sz as isize {
                            continue;
                        }
                        for dx in -1isize..=1 {
                            let nx = x as isize + dx;
                            if nx < 0 || nx >= sz as isize {
                                continue;
                            }
                            let ni = ny as usize * sz + nx as usize;
                            if valid[ni] {
                                for c in 0..3 {
                                    sa[c] += alb_buf[ni][c];
                                    sm[c] += mr_buf[ni][c];
                                }
                                cnt += 1.0;
                            }
                        }
                    }
                    if cnt > 0.0 {
                        let inv = 1.0 / cnt;
                        row_a[x] = [sa[0] * inv, sa[1] * inv, sa[2] * inv];
                        row_m[x] = [sm[0] * inv, sm[1] * inv, sm[2] * inv];
                        row_v[x] = true;
                        local_filled += 1;
                    } else {
                        row_a[x] = [0.0; 3];
                        row_m[x] = [0.0; 3];
                        row_v[x] = false;
                    }
                }
                local_filled
            })
            .sum();
        std::mem::swap(&mut alb_buf, &mut next_a);
        std::mem::swap(&mut mr_buf, &mut next_m);
        std::mem::swap(&mut valid, &mut next_v);
        if filled == 0 {
            break;
        }
    }

    let mut alb_img: RgbImage = ImageBuffer::new(tex_size, tex_size);
    let mut mr_img: RgbImage = ImageBuffer::new(tex_size, tex_size);
    for y in 0..tex_size {
        for x in 0..tex_size {
            let i = (y * tex_size + x) as usize;
            let a = alb_buf[i];
            let m = mr_buf[i];
            alb_img.put_pixel(
                x,
                y,
                Rgb([
                    (a[0] * 255.0).clamp(0.0, 255.0) as u8,
                    (a[1] * 255.0).clamp(0.0, 255.0) as u8,
                    (a[2] * 255.0).clamp(0.0, 255.0) as u8,
                ]),
            );
            mr_img.put_pixel(
                x,
                y,
                Rgb([
                    (m[0] * 255.0).clamp(0.0, 255.0) as u8,
                    (m[1] * 255.0).clamp(0.0, 255.0) as u8,
                    (m[2] * 255.0).clamp(0.0, 255.0) as u8,
                ]),
            );
        }
    }
    (alb_img, mr_img)
}
