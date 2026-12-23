use crate::mesh::Mesh3dData;
use crate::render_common::{
    bake_multiview_pbr, dot3, norm3, normalize_mesh_zup, sub3, BakeCamera, NormalizedPaintMesh,
};
use image::{imageops::FilterType, ImageBuffer, Rgb, RgbImage};
use rayon::prelude::*;
use std::collections::VecDeque;

pub const ATLAS_ORDER: [usize; 6] = [0, 1, 3, 2, 4, 5];

#[derive(Clone, Copy, Debug)]
pub struct UltraTexCamera {
    pub pos: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub look: [f32; 3],
    pub focal_ratio: f32,
    pub weight: f32,
    pub is_pole: bool,
}

impl BakeCamera for UltraTexCamera {
    fn project(&self, p: [f32; 3], size: f32) -> [f32; 3] {
        let rel = sub3(p, self.pos);
        let cx = dot3(rel, self.right);
        let cy = dot3(rel, self.up);
        let cz = dot3(rel, self.look).max(1e-4);
        let f = self.focal_ratio * size;
        let sx = size * 0.5 + (cx / cz) * f;
        let sy = size * 0.5 - (cy / cz) * f;
        [sx, sy, cz]
    }

    fn view_dir(&self, p: [f32; 3]) -> [f32; 3] {
        norm3(sub3(self.pos, p))
    }

    fn weight(&self) -> f32 {
        self.weight
    }

    fn is_pole(&self) -> bool {
        self.is_pole
    }

    fn z_tol(&self) -> f32 {
        0.012
    }
}

pub fn canonical_six_cameras() -> [UltraTexCamera; 6] {
    let d = 1.67f32;
    let f = 1.5625f32;
    [
        UltraTexCamera {
            pos: [0.0, -d, 0.0],
            right: [1.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            look: [0.0, 1.0, 0.0],
            focal_ratio: f,
            weight: 1.0,
            is_pole: false,
        },
        UltraTexCamera {
            pos: [-d, 0.0, 0.0],
            right: [0.0, -1.0, 0.0],
            up: [0.0, 0.0, 1.0],
            look: [1.0, 0.0, 0.0],
            focal_ratio: f,
            weight: 0.55,
            is_pole: false,
        },
        UltraTexCamera {
            pos: [0.0, d, 0.0],
            right: [-1.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            look: [0.0, -1.0, 0.0],
            focal_ratio: f,
            weight: 0.85,
            is_pole: false,
        },
        UltraTexCamera {
            pos: [d, 0.0, 0.0],
            right: [0.0, 1.0, 0.0],
            up: [0.0, 0.0, 1.0],
            look: [-1.0, 0.0, 0.0],
            focal_ratio: f,
            weight: 0.55,
            is_pole: false,
        },
        UltraTexCamera {
            pos: [0.0, 0.0, d],
            right: [1.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            look: [0.0, 0.0, -1.0],
            focal_ratio: f,
            weight: 0.25,
            is_pole: true,
        },
        UltraTexCamera {
            pos: [0.0, 0.0, -d],
            right: [1.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            look: [0.0, 0.0, 1.0],
            focal_ratio: f,
            weight: 0.25,
            is_pole: true,
        },
    ]
}

pub fn normalize_mesh_ultratex(mesh: &Mesh3dData, y_up: bool) -> NormalizedPaintMesh {
    normalize_mesh_zup(mesh, y_up, 0.96, true)
}

pub struct RenderedUltraView {
    pub normal_world: RgbImage,
    pub mask: Vec<u8>,
    pub depth: Vec<f32>,
}

pub fn render_six_canonical_views(
    nmesh: &NormalizedPaintMesh,
    indices: &[u32],
    cameras: &[UltraTexCamera; 6],
    size: u32,
) -> Vec<RenderedUltraView> {
    cameras
        .par_iter()
        .map(|cam| render_persp_normal_mask(nmesh, indices, cam, size))
        .collect()
}

fn render_persp_normal_mask(
    nmesh: &NormalizedPaintMesh,
    indices: &[u32],
    cam: &UltraTexCamera,
    size: u32,
) -> RenderedUltraView {
    let sz_f = size as f32;
    let n_px = (size * size) as usize;
    let mut zbuf = vec![f32::INFINITY; n_px];
    let mut mask = vec![0u8; n_px];
    let mut norm_img: RgbImage = ImageBuffer::from_pixel(size, size, Rgb([255, 255, 255]));
    let view_dir = [-cam.look[0], -cam.look[1], -cam.look[2]];

    for (fi, tri) in indices.chunks_exact(3).enumerate() {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let s0 = cam.project(nmesh.positions[i0], sz_f);
        let s1 = cam.project(nmesh.positions[i1], sz_f);
        let s2 = cam.project(nmesh.positions[i2], sz_f);

        let area = (s1[0] - s0[0]) * (s2[1] - s0[1]) - (s2[0] - s0[0]) * (s1[1] - s0[1]);
        if area.abs() < 1e-5 {
            continue;
        }
        let inv_a = 1.0 / area;

        let min_x = s0[0].min(s1[0]).min(s2[0]).floor().clamp(0.0, sz_f - 1.0) as u32;
        let max_x = s0[0].max(s1[0]).max(s2[0]).ceil().clamp(0.0, sz_f - 1.0) as u32;
        let min_y = s0[1].min(s1[1]).min(s2[1]).floor().clamp(0.0, sz_f - 1.0) as u32;
        let max_y = s0[1].max(s1[1]).max(s2[1]).ceil().clamp(0.0, sz_f - 1.0) as u32;

        let flip = if dot3(nmesh.face_normals[fi], view_dir) < 0.0 {
            -1.0f32
        } else {
            1.0f32
        };
        let n0 = nmesh.vertex_normals[i0];
        let n1 = nmesh.vertex_normals[i1];
        let n2 = nmesh.vertex_normals[i2];
        let inv_z0 = 1.0 / s0[2];
        let inv_z1 = 1.0 / s1[2];
        let inv_z2 = 1.0 / s2[2];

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
                let inv_z = w0 * inv_z0 + w1 * inv_z1 + w2 * inv_z2;
                let z = 1.0 / inv_z.max(1e-6);
                let zi = (y * size + x) as usize;
                if z < zbuf[zi] {
                    zbuf[zi] = z;
                    mask[zi] = 255;
                    let c0 = w0 * inv_z0 * z;
                    let c1 = w1 * inv_z1 * z;
                    let c2 = w2 * inv_z2 * z;
                    let nn = norm3([
                        (n0[0] * c0 + n1[0] * c1 + n2[0] * c2) * flip,
                        (n0[1] * c0 + n1[1] * c1 + n2[1] * c2) * flip,
                        (n0[2] * c0 + n1[2] * c1 + n2[2] * c2) * flip,
                    ]);
                    norm_img.put_pixel(
                        x,
                        y,
                        Rgb([
                            ((nn[0] * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8,
                            ((nn[1] * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8,
                            ((nn[2] * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8,
                        ]),
                    );
                }
            }
        }
    }

    RenderedUltraView {
        normal_world: norm_img,
        mask,
        depth: zbuf,
    }
}

pub fn prepare_reference_square(reference: &RgbImage, size: u32) -> (RgbImage, Vec<u8>) {
    let (rw, rh) = reference.dimensions();
    let max_dim = rw.max(rh).max(1);
    let inner = (size as f32 * 0.92).round() as u32;
    let nw = ((rw as f32 * inner as f32 / max_dim as f32).round() as u32).clamp(1, size);
    let nh = ((rh as f32 * inner as f32 / max_dim as f32).round() as u32).clamp(1, size);
    let resized = image::imageops::resize(reference, nw, nh, FilterType::Lanczos3);

    let bg = estimate_border_color(&resized);
    let mut canvas: RgbImage = ImageBuffer::from_pixel(size, size, Rgb([255, 255, 255]));
    let ox = (size - nw) / 2;
    let oy = (size - nh) / 2;

    let fg_inner = flood_fill_foreground(&resized, bg);
    let mut mask = vec![0u8; (size * size) as usize];
    for y in 0..nh {
        for x in 0..nw {
            if fg_inner[(y * nw + x) as usize] > 0 {
                canvas.put_pixel(ox + x, oy + y, *resized.get_pixel(x, y));
                mask[((oy + y) * size + (ox + x)) as usize] = 255;
            }
        }
    }
    let fg_count: usize = mask.iter().filter(|&&m| m > 0).count();
    if fg_count < (size * size) as usize / 200 {
        for y in 0..nh {
            for x in 0..nw {
                canvas.put_pixel(ox + x, oy + y, *resized.get_pixel(x, y));
                mask[((oy + y) * size + (ox + x)) as usize] = 255;
            }
        }
    }
    (canvas, mask)
}

fn estimate_border_color(img: &RgbImage) -> [f32; 3] {
    let (w, h) = img.dimensions();
    let corners = [
        *img.get_pixel(0, 0),
        *img.get_pixel(w - 1, 0),
        *img.get_pixel(0, h - 1),
        *img.get_pixel(w - 1, h - 1),
    ];
    let mut s = [0.0f32; 3];
    for c in corners {
        s[0] += c[0] as f32;
        s[1] += c[1] as f32;
        s[2] += c[2] as f32;
    }
    [s[0] * 0.25, s[1] * 0.25, s[2] * 0.25]
}

fn flood_fill_foreground(img: &RgbImage, bg: [f32; 3]) -> Vec<u8> {
    let (w, h) = img.dimensions();
    let (wu, hu) = (w as usize, h as usize);
    let mut is_bg = vec![false; wu * hu];
    let mut q = VecDeque::new();
    let thr2 = 26.0f32 * 26.0f32;

    let close_bg = |p: Rgb<u8>| -> bool {
        let dr = p[0] as f32 - bg[0];
        let dg = p[1] as f32 - bg[1];
        let db = p[2] as f32 - bg[2];
        dr * dr + dg * dg + db * db <= thr2
    };

    for x in 0..wu {
        for &y in &[0, hu - 1] {
            let i = y * wu + x;
            if !is_bg[i] && close_bg(*img.get_pixel(x as u32, y as u32)) {
                is_bg[i] = true;
                q.push_back((x, y));
            }
        }
    }
    for y in 0..hu {
        for &x in &[0, wu - 1] {
            let i = y * wu + x;
            if !is_bg[i] && close_bg(*img.get_pixel(x as u32, y as u32)) {
                is_bg[i] = true;
                q.push_back((x, y));
            }
        }
    }

    while let Some((x, y)) = q.pop_front() {
        for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
            let nx = x as isize + dx;
            let ny = y as isize + dy;
            if nx < 0 || ny < 0 || nx >= wu as isize || ny >= hu as isize {
                continue;
            }
            let (nxu, nyu) = (nx as usize, ny as usize);
            let ni = nyu * wu + nxu;
            if !is_bg[ni] && close_bg(*img.get_pixel(nxu as u32, nyu as u32)) {
                is_bg[ni] = true;
                q.push_back((nxu, nyu));
            }
        }
    }

    is_bg.into_iter().map(|b| if b { 0 } else { 255 }).collect()
}

pub fn downsample_and_dilate_mask(mask: &[u8], w: usize, h: usize, factor: usize) -> Vec<bool> {
    let lw = w / factor;
    let lh = h / factor;
    let mut small = vec![false; lw * lh];
    for ly in 0..lh {
        for lx in 0..lw {
            let mut any = false;
            for dy in 0..factor {
                let row = (ly * factor + dy) * w + lx * factor;
                for dx in 0..factor {
                    if mask[row + dx] > 0 {
                        any = true;
                        break;
                    }
                }
                if any {
                    break;
                }
            }
            small[ly * lw + lx] = any;
        }
    }
    let mut dilated = small.clone();
    for y in 0..lh {
        for x in 0..lw {
            if !small[y * lw + x] {
                continue;
            }
            for dy in 0..=1usize {
                for dx in 0..=1usize {
                    let ny = (y + dy).min(lh - 1);
                    let nx = (x + dx).min(lw - 1);
                    dilated[ny * lw + nx] = true;
                }
            }
        }
    }
    dilated
}

pub fn stitch_atlas_mask(view_masks: &[Vec<u8>], tile_sz: usize, factor: usize) -> Vec<bool> {
    let lt = tile_sz / factor;
    let gw = lt * 3;
    let gh = lt * 2;
    let mut grid = vec![false; gw * gh];
    for (slot, &vi) in ATLAS_ORDER.iter().enumerate() {
        let r = slot / 3;
        let c = slot % 3;
        let m = downsample_and_dilate_mask(&view_masks[vi], tile_sz, tile_sz, factor);
        for y in 0..lt {
            for x in 0..lt {
                grid[(r * lt + y) * gw + (c * lt + x)] = m[y * lt + x];
            }
        }
    }
    grid
}

pub fn bake_ultratex_views(
    mesh: &Mesh3dData,
    nmesh: &NormalizedPaintMesh,
    cameras: &[UltraTexCamera; 6],
    albedo_views: &[RgbImage],
    mr_views: &[RgbImage],
    depth_views: &[Vec<f32>],
    tex_size: u32,
) -> (RgbImage, RgbImage) {
    bake_multiview_pbr(
        mesh,
        nmesh,
        cameras,
        albedo_views,
        mr_views,
        depth_views,
        tex_size,
    )
}
