use crate::error::{Mesh3dError, Result};
use image::{ImageBuffer, Rgb, RgbImage, Rgba, RgbaImage};
use std::path::Path;
use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::tensor::Tensor;
use synaptix_ops::conv::conv2d;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaterialProfile {
    Concrete,
    Brick,
    Plaster,
    Asphalt,
    WetAsphalt,
    Tile,
    Wood,
    PaintedMetal,
    Gunmetal,
}

impl MaterialProfile {
    pub fn from_name(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "brick" => Self::Brick,
            "plaster" | "stucco" => Self::Plaster,
            "asphalt" => Self::Asphalt,
            "wet_asphalt" | "wetasphalt" => Self::WetAsphalt,
            "tile" | "stone" => Self::Tile,
            "wood" | "crate" => Self::Wood,
            "metal" | "painted_metal" | "steel" => Self::PaintedMetal,
            "gunmetal" | "weapon" => Self::Gunmetal,
            _ => Self::Concrete,
        }
    }

    pub fn params(self) -> (f32, f32, f32, f32, f32) {
        match self {
            Self::Concrete => (0.78, 0.94, 0.0, 2.4, 0.55),
            Self::Brick => (0.74, 0.95, 0.0, 3.2, 0.72),
            Self::Plaster => (0.68, 0.88, 0.0, 1.8, 0.45),
            Self::Asphalt => (0.65, 0.92, 0.0, 2.6, 0.62),
            Self::WetAsphalt => (0.12, 0.72, 0.0, 2.2, 0.50),
            Self::Tile => (0.28, 0.58, 0.0, 2.4, 0.60),
            Self::Wood => (0.58, 0.84, 0.0, 2.2, 0.52),
            Self::PaintedMetal => (0.26, 0.52, 0.82, 1.6, 0.40),
            Self::Gunmetal => (0.22, 0.44, 0.92, 1.8, 0.45),
        }
    }
}

#[derive(Clone, Debug)]
pub struct PbrMapSet {
    pub width: u32,
    pub height: u32,
    pub albedo: RgbImage,
    pub normal: RgbImage,
    pub roughness: RgbImage,
    pub metallic: RgbImage,
    pub ao: RgbImage,
    pub height_map: RgbImage,
    pub orm_packed: RgbaImage,
}

impl PbrMapSet {
    pub fn save_dir(&self, dir: &Path, stem: &str) -> Result<()> {
        std::fs::create_dir_all(dir)?;
        self.albedo.save(dir.join(format!("{stem}_albedo.png")))?;
        self.normal.save(dir.join(format!("{stem}_normal.png")))?;
        self.roughness.save(dir.join(format!("{stem}_roughness.png")))?;
        self.metallic.save(dir.join(format!("{stem}_metallic.png")))?;
        self.ao.save(dir.join(format!("{stem}_ao.png")))?;
        self.height_map.save(dir.join(format!("{stem}_height.png")))?;
        self.orm_packed.save(dir.join(format!("{stem}_orm.png")))?;
        Ok(())
    }
}

fn circular_pad_2d(x: &Tensor, pad: usize) -> Result<Tensor> {
    if pad == 0 {
        return Ok(x.contiguous()?);
    }
    let dims = x.dims();
    let h = dims[2];
    let w = dims[3];
    let p_h = pad.min(h);
    let p_w = pad.min(w);
    let xc = x.contiguous()?;
    let top = xc.narrow(2, h - p_h, p_h)?.contiguous()?;
    let bot = xc.narrow(2, 0, p_h)?.contiguous()?;
    let y = Tensor::cat(&[&top, &xc, &bot], 2)?.contiguous()?;
    let left = y.narrow(3, w - p_w, p_w)?.contiguous()?;
    let right = y.narrow(3, 0, p_w)?.contiguous()?;
    Ok(Tensor::cat(&[&left, &y, &right], 3)?.contiguous()?)
}

fn gaussian_kernel_1d(radius: usize, sigma: f32) -> Vec<f32> {
    let size = radius * 2 + 1;
    let mut k = vec![0.0f32; size];
    let mut sum = 0.0f32;
    for i in 0..size {
        let d = i as f32 - radius as f32;
        let v = (-0.5 * (d * d) / (sigma * sigma).max(1e-4)).exp();
        k[i] = v;
        sum += v;
    }
    for v in &mut k {
        *v /= sum.max(1e-6);
    }
    k
}

fn gpu_blur_circular(x: &Tensor, radius: usize, sigma: f32, dev: Device) -> Result<Tensor> {
    let k = gaussian_kernel_1d(radius, sigma);
    let len = k.len();
    let kh = Tensor::from_vec(k.clone(), (1, 1, 1, len), dev)?;
    let kv = Tensor::from_vec(k, (1, 1, len, 1), dev)?;
    let p1 = circular_pad_2d(x, radius)?;
    let h_dims = p1.dims();
    let p_h = p1.narrow(2, radius, h_dims[2] - 2 * radius)?.contiguous()?;
    let blur_x = conv2d(&p_h, &kh, None, (1, 1), (0, 0), (1, 1))?;
    let p2 = circular_pad_2d(&blur_x, radius)?;
    let w_dims = p2.dims();
    let p_w = p2.narrow(3, radius, w_dims[3] - 2 * radius)?.contiguous()?;
    Ok(conv2d(&p_w, &kv, None, (1, 1), (0, 0), (1, 1))?)
}

pub fn load_rgb_file(path: &Path) -> Result<RgbImage> {
    Ok(image::open(path)?.to_rgb8())
}

pub fn synthesize_pbr_maps_gpu(
    albedo: &RgbImage,
    profile: MaterialProfile,
    device: Device,
) -> Result<PbrMapSet> {
    let _ng = synaptix_core::grad::NoGradGuard::new();
    let (w, h) = albedo.dimensions();
    let wu = w as usize;
    let hu = h as usize;
    let n = wu * hu;

    let mut r_vec = Vec::with_capacity(n);
    let mut g_vec = Vec::with_capacity(n);
    let mut b_vec = Vec::with_capacity(n);
    let mut lum_vec = Vec::with_capacity(n);
    let mut sat_vec = Vec::with_capacity(n);

    for p in albedo.pixels() {
        let r = p[0] as f32 / 255.0;
        let g = p[1] as f32 / 255.0;
        let b = p[2] as f32 / 255.0;
        let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        let mx = r.max(g).max(b);
        let mn = r.min(g).min(b);
        let sat = if mx > 1e-4 { (mx - mn) / mx } else { 0.0 };
        r_vec.push(r);
        g_vec.push(g);
        b_vec.push(b);
        lum_vec.push(lum);
        sat_vec.push(sat);
    }

    let lum_t = Tensor::from_vec(lum_vec, (1, 1, hu, wu), device)?.to_dtype(DType::F32)?;
    let sat_t = Tensor::from_vec(sat_vec, (1, 1, hu, wu), device)?.to_dtype(DType::F32)?;

    let blur_fine = gpu_blur_circular(&lum_t, 2, 1.2, device)?;
    let blur_mid = gpu_blur_circular(&lum_t, 6, 3.5, device)?;
    let blur_broad = gpu_blur_circular(&lum_t, 16, 10.0, device)?;

    let detail_fine = lum_t.sub(&blur_fine)?;
    let detail_mid = blur_fine.sub(&blur_mid)?;
    let detail_broad = blur_mid.sub(&blur_broad)?;

    let height_raw = detail_fine
        .mul_scalar(0.32)?
        .add(&detail_mid.mul_scalar(0.45)?)?
        .add(&detail_broad.mul_scalar(0.42)?)?
        .add(&lum_t.mul_scalar(0.35)?)?;

    let h_cpu: Vec<f32> = height_raw.to_device(Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
    let mut h_min = f32::INFINITY;
    let mut h_max = f32::NEG_INFINITY;
    for &v in &h_cpu {
        h_min = h_min.min(v);
        h_max = h_max.max(v);
    }
    let h_span = (h_max - h_min).max(1e-5);
    let h_norm: Vec<f32> = h_cpu
        .iter()
        .map(|&v| ((v - h_min) / h_span).clamp(0.0, 1.0))
        .collect();
    let height_t = Tensor::from_vec(h_norm.clone(), (1, 1, hu, wu), device)?;

    let scharr_x = Tensor::from_vec(
        vec![-3.0f32, 0.0, 3.0, -10.0, 0.0, 10.0, -3.0, 0.0, 3.0],
        (1, 1, 3, 3),
        device,
    )?
    .mul_scalar(1.0 / 16.0)?;
    let scharr_y = Tensor::from_vec(
        vec![-3.0f32, -10.0, -3.0, 0.0, 0.0, 0.0, 3.0, 10.0, 3.0],
        (1, 1, 3, 3),
        device,
    )?
    .mul_scalar(1.0 / 16.0)?;

    let h_pad = circular_pad_2d(&height_t, 1)?;
    let gx_t = conv2d(&h_pad, &scharr_x, None, (1, 1), (0, 0), (1, 1))?;
    let gy_t = conv2d(&h_pad, &scharr_y, None, (1, 1), (0, 0), (1, 1))?;
    let h_blur_ao = gpu_blur_circular(&height_t, 10, 6.0, device)?;

    let gx = gx_t.to_device(Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
    let gy = gy_t.to_device(Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
    let h_ao_ref = h_blur_ao.to_device(Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
    let sat_cpu = sat_t.to_device(Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
    let lum_cpu = lum_t.to_device(Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;

    let (r_min, r_max, base_metal, normal_strength, ao_strength) = profile.params();

    let mut normal_img: RgbImage = ImageBuffer::new(w, h);
    let mut rough_img: RgbImage = ImageBuffer::new(w, h);
    let mut metal_img: RgbImage = ImageBuffer::new(w, h);
    let mut ao_img: RgbImage = ImageBuffer::new(w, h);
    let mut height_img: RgbImage = ImageBuffer::new(w, h);
    let mut orm_img: RgbaImage = ImageBuffer::new(w, h);

    for y in 0..h {
        for x in 0..w {
            let idx = y as usize * wu + x as usize;
            let dx = -gx[idx] * normal_strength;
            let dy = -gy[idx] * normal_strength;
            let dz = 1.0f32;
            let inv_l = 1.0 / (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
            let nx = ((dx * inv_l * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8;
            let ny = ((dy * inv_l * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8;
            let nz = ((dz * inv_l * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8;
            normal_img.put_pixel(x, y, Rgb([nx, ny, nz]));

            let hv = h_norm[idx];
            let cavity = (h_ao_ref[idx] - hv).max(0.0);
            let ao = (1.0 - cavity * 2.4 * ao_strength - (1.0 - hv) * 0.18 * ao_strength)
                .clamp(0.15, 1.0);
            let ao_u8 = (ao * 255.0).clamp(0.0, 255.0) as u8;
            ao_img.put_pixel(x, y, Rgb([ao_u8, ao_u8, ao_u8]));

            let hv_u8 = (hv * 255.0).clamp(0.0, 255.0) as u8;
            height_img.put_pixel(x, y, Rgb([hv_u8, hv_u8, hv_u8]));

            let slope = (gx[idx] * gx[idx] + gy[idx] * gy[idx]).sqrt().clamp(0.0, 1.0);
            let rough = if matches!(profile, MaterialProfile::WetAsphalt) {
                let puddle = ((0.44f32 - hv) * 4.5f32).clamp(0.0, 1.0);
                let dry_r = r_max - 0.15 * (1.0 - slope);
                (dry_r * (1.0 - puddle) + r_min * puddle).clamp(0.05, 0.98)
            } else {
                let t = (1.0 - lum_cpu[idx] * 0.5 + slope * 0.45 + cavity * 0.6).clamp(0.0, 1.0);
                (r_min + (r_max - r_min) * t).clamp(0.04, 0.98)
            };
            let rough_u8 = (rough * 255.0).clamp(0.0, 255.0) as u8;
            rough_img.put_pixel(x, y, Rgb([rough_u8, rough_u8, rough_u8]));

            let metal = if base_metal > 0.05 {
                let rust_or_paint = (sat_cpu[idx] * 1.4).clamp(0.0, 1.0);
                (base_metal * (1.0 - rust_or_paint * 0.65) * (0.65 + 0.35 * hv)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let metal_u8 = (metal * 255.0).clamp(0.0, 255.0) as u8;
            metal_img.put_pixel(x, y, Rgb([metal_u8, metal_u8, metal_u8]));

            let clearcoat_u8 = if matches!(profile, MaterialProfile::WetAsphalt) {
                (((0.44f32 - hv) * 4.5f32).clamp(0.0, 1.0) * 240.0) as u8
            } else {
                0
            };
            orm_img.put_pixel(x, y, Rgba([rough_u8, metal_u8, clearcoat_u8, 255]));
        }
    }

    let _ = (r_vec.len(), g_vec.len(), b_vec.len());
    let _ = Mesh3dError::Config;

    Ok(PbrMapSet {
        width: w,
        height: h,
        albedo: albedo.clone(),
        normal: normal_img,
        roughness: rough_img,
        metallic: metal_img,
        ao: ao_img,
        height_map: height_img,
        orm_packed: orm_img,
    })
}
