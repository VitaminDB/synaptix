use crate::mesh::Mesh3dData;
use image::{ImageBuffer, Rgb, RgbImage};
use rayon::prelude::*;

pub struct PaintCamera {
    pub elev: f32,
    pub azim: f32,
    pub weight: f32,
}

pub fn default_six_views() -> Vec<PaintCamera> {
    vec![
        PaintCamera { elev: 0.0, azim: 0.0, weight: 1.0 },
        PaintCamera { elev: 0.0, azim: 90.0, weight: 0.35 },
        PaintCamera { elev: 0.0, azim: 180.0, weight: 0.75 },
        PaintCamera { elev: 0.0, azim: 270.0, weight: 0.35 },
        PaintCamera { elev: 89.5, azim: 0.0, weight: 0.20 },
        PaintCamera { elev: -89.5, azim: 180.0, weight: 0.20 },
    ]
}

pub struct NormalizedPaintMesh {
    pub positions: Vec<[f32; 3]>,
    pub vertex_normals: Vec<[f32; 3]>,
    pub face_normals: Vec<[f32; 3]>,
    pub scale_factor: f32,
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm3(a: [f32; 3]) -> [f32; 3] {
    let l = dot3(a, a).sqrt().max(1e-8);
    [a[0] / l, a[1] / l, a[2] / l]
}

pub fn normalize_mesh_for_paint(mesh: &Mesh3dData, y_up: bool) -> NormalizedPaintMesh {
    let scale_factor = 1.15f32;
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
    let mut max_r = 1e-5f32;
    for p in &pts {
        let d = sub3(*p, center);
        max_r = max_r.max(dot3(d, d).sqrt());
    }
    let k = scale_factor / (max_r * 2.0);
    for p in &mut pts {
        p[0] = (p[0] - center[0]) * k;
        p[1] = (p[1] - center[1]) * k;
        p[2] = (p[2] - center[2]) * k;
    }

    let mut face_normals = Vec::with_capacity(mesh.indices.len() / 3);
    let mut vertex_normals = vec![[0.0f32; 3]; pts.len()];
    for tri in mesh.indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let p0 = pts[i0];
        let p1 = pts[i1];
        let p2 = pts[i2];
        let c = cross3(sub3(p1, p0), sub3(p2, p0));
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

pub struct ViewBasis {
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub lookat: [f32; 3],
    pub cam_pos: [f32; 3],
    pub ortho_scale: f32,
}

impl ViewBasis {
    pub fn from_angles(elev_deg: f32, azim_deg: f32) -> Self {
        let elev = (-elev_deg).to_radians();
        let azim = (azim_deg + 90.0).to_radians();
        let dist = 1.45f32;
        let cam_pos = [
            dist * elev.cos() * azim.cos(),
            dist * elev.cos() * azim.sin(),
            dist * elev.sin(),
        ];
        let lookat = norm3([-cam_pos[0], -cam_pos[1], -cam_pos[2]]);
        let world_up = if lookat[2].abs() > 0.995 {
            [0.0, 1.0, 0.0]
        } else {
            [0.0, 0.0, 1.0]
        };
        let right = norm3(cross3(lookat, world_up));
        let up = norm3(cross3(right, lookat));
        Self {
            right,
            up,
            lookat,
            cam_pos,
            ortho_scale: 1.2,
        }
    }

    pub fn project(&self, p: [f32; 3], size: f32) -> [f32; 3] {
        let rel = sub3(p, self.cam_pos);
        let cx = dot3(rel, self.right);
        let cy = dot3(rel, self.up);
        let cz = dot3(rel, self.lookat);
        let half = self.ortho_scale * 0.5;
        let sx = (cx / half * 0.5 + 0.5) * size;
        let sy = (0.5 - cy / half * 0.5) * size;
        [sx, sy, cz]
    }
}

pub fn render_view_normal_pos_depth(
    nmesh: &NormalizedPaintMesh,
    indices: &[u32],
    elev: f32,
    azim: f32,
    size: u32,
) -> (RgbImage, RgbImage, Vec<f32>) {
    let basis = ViewBasis::from_angles(elev, azim);
    let sz_f = size as f32;
    let n_px = (size * size) as usize;
    let mut zbuf = vec![f32::INFINITY; n_px];
    let mut norm_img: RgbImage = ImageBuffer::from_pixel(size, size, Rgb([255, 255, 255]));
    let mut pos_img: RgbImage = ImageBuffer::from_pixel(size, size, Rgb([255, 255, 255]));

    for (fi, tri) in indices.chunks_exact(3).enumerate() {
        let p0 = nmesh.positions[tri[0] as usize];
        let p1 = nmesh.positions[tri[1] as usize];
        let p2 = nmesh.positions[tri[2] as usize];
        let mut fnrm = nmesh.face_normals[fi];
        let view_dir = [-basis.lookat[0], -basis.lookat[1], -basis.lookat[2]];
        if dot3(fnrm, view_dir) < 0.0 {
            fnrm = [-fnrm[0], -fnrm[1], -fnrm[2]];
        }

        let s0 = basis.project(p0, sz_f);
        let s1 = basis.project(p1, sz_f);
        let s2 = basis.project(p2, sz_f);

        let min_x = s0[0].min(s1[0]).min(s2[0]).floor().clamp(0.0, sz_f - 1.0) as u32;
        let max_x = s0[0].max(s1[0]).max(s2[0]).ceil().clamp(0.0, sz_f - 1.0) as u32;
        let min_y = s0[1].min(s1[1]).min(s2[1]).floor().clamp(0.0, sz_f - 1.0) as u32;
        let max_y = s0[1].max(s1[1]).max(s2[1]).ceil().clamp(0.0, sz_f - 1.0) as u32;

        let area = (s1[0] - s0[0]) * (s2[1] - s0[1]) - (s2[0] - s0[0]) * (s1[1] - s0[1]);
        if area.abs() < 1e-5 {
            continue;
        }
        let inv_a = 1.0 / area;

        let nr = ((fnrm[0] * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8;
        let ng = ((fnrm[1] * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8;
        let nb = ((fnrm[2] * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8;

        for y in min_y..=max_y {
            let py = y as f32 + 0.5;
            for x in min_x..=max_x {
                let px = x as f32 + 0.5;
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
                    norm_img.put_pixel(x, y, Rgb([nr, ng, nb]));
                    let wx = p0[0] * w0 + p1[0] * w1 + p2[0] * w2;
                    let wy = p0[1] * w0 + p1[1] * w1 + p2[1] * w2;
                    let wz = p0[2] * w0 + p1[2] * w1 + p2[2] * w2;
                    let pr = ((0.5 - wx / nmesh.scale_factor) * 255.0).clamp(0.0, 255.0) as u8;
                    let pg = ((0.5 - wy / nmesh.scale_factor) * 255.0).clamp(0.0, 255.0) as u8;
                    let pb = ((0.5 - wz / nmesh.scale_factor) * 255.0).clamp(0.0, 255.0) as u8;
                    pos_img.put_pixel(x, y, Rgb([pr, pg, pb]));
                }
            }
        }
    }
    (norm_img, pos_img, zbuf)
}

fn sample_bilinear_rgb(img: &RgbImage, fx: f32, fy: f32) -> [f32; 3] {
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

pub fn bake_multiview_albedo_mr(
    mesh: &Mesh3dData,
    nmesh: &NormalizedPaintMesh,
    cameras: &[PaintCamera],
    albedo_views: &[RgbImage],
    mr_views: &[RgbImage],
    depth_views: &[Vec<f32>],
    tex_size: u32,
) -> (RgbImage, RgbImage) {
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

    let bases: Vec<ViewBasis> = cameras
        .iter()
        .map(|c| ViewBasis::from_angles(c.elev, c.azim))
        .collect();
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
                    let b = &bases[vi];
                    let view_dir = [-b.lookat[0], -b.lookat[1], -b.lookat[2]];
                    let raw_dot = dot3(n, view_dir);
                    let ndotv = if pass == 0 {
                        raw_dot.max(0.0)
                    } else {
                        raw_dot.abs()
                    };
                    if ndotv <= 0.08 {
                        continue;
                    }
                    let pole_pen = if cam.elev.abs() > 60.0 && n[2].abs() < 0.55 {
                        0.05
                    } else {
                        1.0
                    };
                    let sp = b.project(p, v_sz_f);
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
                    if !z_center.is_finite() || sp[2] > z_max.max(z_center) + 0.010 {
                        continue;
                    }
                    let alb = sample_bilinear_rgb(&albedo_views[vi], sp[0] - 0.5, sp[1] - 0.5);
                    let mr = sample_bilinear_rgb(&mr_views[vi], sp[0] - 0.5, sp[1] - 0.5);
                    let edge_w = if all_inside { 1.0 } else { 0.15 };
                    let w = cam.weight * pole_pen * edge_w * ndotv.powi(4);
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
        let mut filled = 0usize;
        for y in 0..sz {
            for x in 0..sz {
                let idx = y * sz + x;
                if valid[idx] {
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
                    next_a[idx] = [sa[0] * inv, sa[1] * inv, sa[2] * inv];
                    next_m[idx] = [sm[0] * inv, sm[1] * inv, sm[2] * inv];
                    next_v[idx] = true;
                    filled += 1;
                }
            }
        }
        alb_buf.copy_from_slice(&next_a);
        mr_buf.copy_from_slice(&next_m);
        valid.copy_from_slice(&next_v);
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
