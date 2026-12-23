use crate::mesh::Mesh3dData;
use crate::render_common::{
    bake_multiview_pbr, cross3, dot3, norm3, normalize_mesh_zup, sub3, BakeCamera,
};
pub use crate::render_common::NormalizedPaintMesh;
use image::{ImageBuffer, Rgb, RgbImage};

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

pub fn normalize_mesh_for_paint(mesh: &Mesh3dData, y_up: bool) -> NormalizedPaintMesh {
    normalize_mesh_zup(mesh, y_up, 1.15, false)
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

struct OrthoBakeCam {
    basis: ViewBasis,
    weight: f32,
    is_pole: bool,
}

impl BakeCamera for OrthoBakeCam {
    fn project(&self, p: [f32; 3], size: f32) -> [f32; 3] {
        self.basis.project(p, size)
    }
    fn view_dir(&self, _p: [f32; 3]) -> [f32; 3] {
        [-self.basis.lookat[0], -self.basis.lookat[1], -self.basis.lookat[2]]
    }
    fn weight(&self) -> f32 {
        self.weight
    }
    fn is_pole(&self) -> bool {
        self.is_pole
    }
    fn z_tol(&self) -> f32 {
        0.010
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

pub fn bake_multiview_albedo_mr(
    mesh: &Mesh3dData,
    nmesh: &NormalizedPaintMesh,
    cameras: &[PaintCamera],
    albedo_views: &[RgbImage],
    mr_views: &[RgbImage],
    depth_views: &[Vec<f32>],
    tex_size: u32,
) -> (RgbImage, RgbImage) {
    let bake_cams: Vec<OrthoBakeCam> = cameras
        .iter()
        .map(|c| OrthoBakeCam {
            basis: ViewBasis::from_angles(c.elev, c.azim),
            weight: c.weight,
            is_pole: c.elev.abs() > 60.0,
        })
        .collect();
    bake_multiview_pbr(
        mesh,
        nmesh,
        &bake_cams,
        albedo_views,
        mr_views,
        depth_views,
        tex_size,
    )
}
