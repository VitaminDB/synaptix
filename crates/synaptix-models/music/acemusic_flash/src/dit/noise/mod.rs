use synaptix_core::{device::Device, tensor::Tensor};

use crate::{config::LATENT_CHANNELS, R};

fn erfinv_f32(x: f32) -> f32 {
    let x = x.clamp(-0.99999994, 0.99999994) as f64;
    let w = -((1.0 - x) * (1.0 + x)).ln();
    let p = if w < 5.0 {
        let w = w - 2.5;
        let mut p = 2.81022636e-08;
        p = 3.43273939e-07 + p * w;
        p = -3.5233877e-06 + p * w;
        p = -4.39150654e-06 + p * w;
        p = 0.00021858087 + p * w;
        p = -0.00125372503 + p * w;
        p = -0.00417768164 + p * w;
        p = 0.246640727 + p * w;
        1.50140941 + p * w
    } else {
        let w = w.sqrt() - 3.0;
        let mut p = -0.000200214257;
        p = 0.000100950558 + p * w;
        p = 0.00134934322 + p * w;
        p = -0.00367342844 + p * w;
        p = 0.00573950773 + p * w;
        p = -0.0076224613 + p * w;
        p = 0.00943887047 + p * w;
        p = 1.00167406 + p * w;
        2.83297682 + p * w
    };
    (p * x) as f32
}

pub fn seeded_noise(frames: usize, seed: u64, device: Device) -> R<Tensor> {
    let total = frames * LATENT_CHANNELS;
    let half = total / 2;
    let key_hi = ((seed >> 32) & 0xFFFF_FFFF) as u32;
    let key_lo = (seed & 0xFFFF_FFFF) as u32;
    let keys = [key_hi, key_lo, key_hi ^ key_lo ^ 0x1BD1_1BDA];
    let rotations: [[u32; 4]; 2] = [[13, 15, 26, 6], [17, 29, 16, 24]];

    let mut left = vec![0u32; half];
    let mut right = vec![0u32; half];
    for i in 0..half {
        let mut l = (i as u32).wrapping_add(key_hi);
        let mut r = ((half + i) as u32).wrapping_add(key_lo);
        for block in 0..5usize {
            for &shift in &rotations[block % 2] {
                l = l.wrapping_add(r);
                r = l ^ r.rotate_left(shift);
            }
            l = l.wrapping_add(keys[(block + 1) % 3]);
            r = r.wrapping_add(keys[(block + 2) % 3].wrapping_add((block + 1) as u32));
        }
        left[i] = l;
        right[i] = r;
    }

    let scale = 2.0f32.powi(-32);
    let upper = f32::from_bits(1.0f32.to_bits() - 1);
    let sqrt2 = std::f32::consts::SQRT_2;
    let mut out = Vec::with_capacity(total);
    for &v in left.iter().chain(right.iter()) {
        let mut u = (v as f32) * scale;
        if u > upper {
            u = upper;
        }
        u = u * 2.0 - upper;
        out.push(erfinv_f32(u) * sqrt2);
    }
    Ok(Tensor::from_vec(out, vec![frames, LATENT_CHANNELS], device)?)
}
