use synaptix_core::backend::Nvfp4EncodeArgs;
use synaptix_core::device::Device;
use synaptix_core::dtype::DType;
use synaptix_core::quant::gptq;
use synaptix_core::tensor::ops::nvfp4_encode_rows;
use synaptix_core::tensor::Tensor;
use synaptix_kernels_cpu::quant::dequant::nvfp4_scale_index;

pub struct GpuTransfers {
    t: Vec<Option<Tensor>>,
    layer_imp: Vec<f32>,
    u: Vec<Vec<f32>>,
}

pub fn build_transfers(h: &[f32], k: usize, damp: f64, device: Device) -> Result<GpuTransfers, String> {
    let f = gptq::block_factors(h, k, 128, damp)?;
    let mut dev = Vec::with_capacity(f.transfers.len());
    for (b, m) in f.transfers.into_iter().enumerate() {
        let rest = k - 128 * (b + 1);
        dev.push(if rest == 0 {
            None
        } else {
            Some(Tensor::from_vec(m, vec![128, rest], device).map_err(|e| e.to_string())?)
        });
    }
    let layer_imp = (0..k).map(|i| h[i * k + i]).collect();
    Ok(GpuTransfers { t: dev, layer_imp, u: f.diag })
}

pub fn nvfp4_tile_scales(rows: &[u8], n: usize, k: usize) -> Vec<u8> {
    let sf = k.div_ceil(64) * 4;
    let ng = k / 16;
    let mut out = vec![0u8; sf * n.div_ceil(128) * 128];
    for r in 0..n {
        for g in 0..ng {
            out[nvfp4_scale_index(r, g, sf)] = rows[r * ng + g];
        }
    }
    out
}

pub fn gptq_nvfp4_gpu(
    w_f32: &[f32],
    n: usize,
    k: usize,
    imp: Option<&[f32]>,
    tr: &GpuTransfers,
    device: Device,
) -> Result<(Vec<u8>, Vec<u8>), String> {
    let ng = k / 16;
    let mut packed = vec![0u8; n * k / 2];
    let mut srows = vec![0u8; n * ng];
    let d: Option<Vec<f32>> = imp.map(|e| {
        e.iter()
            .zip(&tr.layer_imp)
            .map(|(a, b)| if *b > 0.0 && *a > 0.0 { (a / b).sqrt().clamp(0.25, 4.0) } else { 1.0 })
            .collect()
    });
    let wimp: &[f32] = imp.unwrap_or(&tr.layer_imp);
    let mut rest = Tensor::from_slice(w_f32, &[n, k], device).map_err(|e| e.to_string())?;
    for b in 0..k / 128 {
        let width = k - 128 * b;
        let wb = if width == 128 {
            rest.clone()
        } else {
            rest.narrow(1, 0, 128)
                .and_then(|t| t.contiguous())
                .map_err(|e| e.to_string())?
        };
        let cols = 128 * b..128 * (b + 1);
        let dcols = d.as_deref().map(|v| &v[cols.clone()]);
        let args = Nvfp4EncodeArgs {
            n,
            width: 128,
            u: Some(&tr.u[b]),
            d: dcols,
            wimp: Some(&wimp[cols]),
            search: true,
            noclip: false,
        };
        let (p, s, deq) = nvfp4_encode_rows(&wb, &args).map_err(|e| e.to_string())?;
        for r in 0..n {
            packed[r * k / 2 + b * 64..r * k / 2 + (b + 1) * 64].copy_from_slice(&p[r * 64..(r + 1) * 64]);
            srows[r * ng + b * 8..r * ng + (b + 1) * 8].copy_from_slice(&s[r * 8..(r + 1) * 8]);
        }
        if width == 128 {
            break;
        }
        let next = rest
            .narrow(1, 128, width - 128)
            .and_then(|t| t.contiguous())
            .map_err(|e| e.to_string())?;
        rest = match &tr.t[b] {
            None => next,
            Some(t) => {
                let err = wb.sub(&deq).map_err(|e| e.to_string())?;
                let err = match &d {
                    Some(dv) => {
                        let dt = Tensor::from_vec(dv[128 * b..128 * (b + 1)].to_vec(), vec![1, 128], device)
                            .map_err(|e| e.to_string())?;
                        err.broadcast_mul(&dt).map_err(|e| e.to_string())?
                    }
                    None => err,
                };
                let upd = err.matmul(t).map_err(|e| e.to_string())?;
                let upd = match &d {
                    Some(dv) => {
                        let dt = Tensor::from_vec(dv[128 * (b + 1)..].to_vec(), vec![1, width - 128], device)
                            .map_err(|e| e.to_string())?;
                        upd.broadcast_div(&dt).map_err(|e| e.to_string())?
                    }
                    None => upd,
                };
                next.sub(&upd).map_err(|e| e.to_string())?
            }
        };
    }
    Ok((packed, nvfp4_tile_scales(&srows, n, k)))
}

pub fn search_nvfp4_gpu(
    w_f32: &[f32],
    n: usize,
    k: usize,
    imp: Option<&[f32]>,
    device: Device,
) -> Result<(Vec<u8>, Vec<u8>), String> {
    let w = Tensor::from_slice(w_f32, &[n, k], device).map_err(|e| e.to_string())?;
    let args = Nvfp4EncodeArgs {
        n,
        width: k,
        u: None,
        d: None,
        wimp: imp,
        search: true,
        noclip: true,
    };
    let (p, s, _) = nvfp4_encode_rows(&w, &args).map_err(|e| e.to_string())?;
    Ok((p, nvfp4_tile_scales(&s, n, k)))
}

pub fn quantize_mxfp6_gpu(
    w_f32: &[f32],
    n: usize,
    k: usize,
    device: Device,
) -> Result<(Vec<u8>, Vec<u8>), String> {
    let w = Tensor::from_slice(w_f32, &[n, k], device)
        .and_then(|t| t.to_dtype(DType::BF16))
        .map_err(|e| e.to_string())?;
    let qw = w.quantize_to_mxfp6().map_err(|e| e.to_string())?;
    let cpu = qw.to_device(Device::Cpu).map_err(|e| e.to_string())?;
    let p_arc = cpu.packed_arc().ok_or_else(|| "mxfp6: packed freed".to_string())?;
    let packed = p_arc
        .as_cpu()
        .ok_or_else(|| "mxfp6: packed non-cpu".to_string())?
        .as_bytes()
        .to_vec();
    let scales = cpu
        .scales_opt()
        .ok_or_else(|| "mxfp6: missing scales".to_string())?
        .as_cpu()
        .ok_or_else(|| "mxfp6: scales non-cpu".to_string())?
        .as_bytes()
        .to_vec();
    Ok((packed, scales))
}
