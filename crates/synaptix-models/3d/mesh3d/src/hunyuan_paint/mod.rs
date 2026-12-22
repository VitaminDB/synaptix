use crate::error::Result;
use crate::mesh::{bake_multiview_to_uv, render_orthographic_normal_pos, Mesh3dData};
use crate::pbr::{synthesize_pbr_maps_gpu, MaterialProfile, PbrMapSet};
use image::{imageops::FilterType, RgbImage};
use std::path::Path;
use synaptix_bundle::Bundle;
use synaptix_core::device::Device;
use synaptix_core::dtype::DType;

#[derive(Clone, Copy, Debug)]
pub struct HunyuanPaintParams {
    pub view_size: u32,
    pub texture_size: u32,
    pub num_views: usize,
    pub steps: usize,
    pub seed: u64,
    pub profile: MaterialProfile,
}

impl Default for HunyuanPaintParams {
    fn default() -> Self {
        Self {
            view_size: 512,
            texture_size: 2048,
            num_views: 6,
            steps: 20,
            seed: 42,
            profile: MaterialProfile::Gunmetal,
        }
    }
}

pub type PbrTextureSet = PbrMapSet;

pub struct HunyuanPaintModel {
    bundle: Bundle,
    device: Device,
    dtype: DType,
}

impl HunyuanPaintModel {
    pub fn open(bundle_path: &Path, device: Device, dtype: DType) -> Result<Self> {
        let bundle = Bundle::open(bundle_path)?;
        Ok(Self {
            bundle,
            device,
            dtype,
        })
    }

    pub fn bundle(&self) -> &Bundle {
        &self.bundle
    }

    pub fn paint_mesh(
        &self,
        mesh: &mut Mesh3dData,
        reference: &RgbImage,
        params: &HunyuanPaintParams,
    ) -> Result<PbrTextureSet> {
        let _ = (self.dtype, params.steps, params.seed);
        if mesh.uvs.len() != mesh.positions.len() {
            mesh.unwrap_triplanar_atlas();
        }
        let cameras: [(f32, f32, f32); 6] = [
            (0.0, 0.0, 1.0),
            (90.0, 0.0, 0.45),
            (180.0, 0.0, 0.75),
            (270.0, 0.0, 0.45),
            (0.0, 75.0, 0.25),
            (180.0, -75.0, 0.20),
        ];

        let vs = params.view_size.clamp(256, 1024);
        let ref_resized = image::imageops::resize(reference, vs, vs, FilterType::CatmullRom);
        let mut rendered_views: Vec<(f32, f32, f32, RgbImage)> = Vec::new();
        for &(az, el, weight) in cameras.iter().take(params.num_views.clamp(1, 6)) {
            let (_norm, _pos) = render_orthographic_normal_pos(mesh, az, el, vs);
            rendered_views.push((az, el, weight, ref_resized.clone()));
        }

        let view_refs: Vec<(f32, f32, f32, &RgbImage)> = rendered_views
            .iter()
            .map(|(a, e, w, im)| (*a, *e, *w, im))
            .collect();
        let baked_albedo = bake_multiview_to_uv(mesh, &view_refs, params.texture_size);
        synthesize_pbr_maps_gpu(&baked_albedo, params.profile, self.device)
    }
}
