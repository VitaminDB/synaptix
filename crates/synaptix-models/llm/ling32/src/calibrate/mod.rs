use std::path::Path;

use synaptix_core::device::Device;
use synaptix_core::quant::calib;

pub use calib::{TextCalibOpts as CalibOpts, TextCalibReport as CalibReport};

use crate::{Ling32Pipeline, ModelCache};

pub fn calibrate_experts(
    bundle: &Path,
    text: &str,
    out: &Path,
    device: Device,
    opts: &CalibOpts,
    progress: &dyn Fn(usize, usize),
) -> Result<CalibReport, Box<dyn std::error::Error>> {
    let pipeline = Ling32Pipeline::load(bundle, device, Some(opts.window + 64))?;
    let ids = pipeline.encode(text)?;
    let mut cache = None;
    calib::calibrate_text(
        &ids,
        out,
        opts,
        |part, window| -> Result<(), Box<dyn std::error::Error>> {
            if let Some(len) = window {
                cache = Some(ModelCache::new(&pipeline.model.config, len + 8, device)?);
            }
            pipeline.model.forward(part, cache.as_mut().expect("window open"))?;
            Ok(())
        },
        progress,
    )
}
