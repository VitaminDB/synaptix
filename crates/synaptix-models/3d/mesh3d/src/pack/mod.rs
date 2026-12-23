use crate::error::{Mesh3dError, Result};
use std::path::{Path, PathBuf};
use synaptix_bundle::{BundleBuilder, FileTag};

fn collect_safetensors(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    if dir.is_file() {
        files.push(dir.to_path_buf());
        return Ok(files);
    }
    for entry in std::fs::read_dir(dir)? {
        let p = entry?.path();
        if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
            files.push(p);
        }
    }
    files.sort();
    if files.is_empty() {
        return Err(Mesh3dError::Config(format!(
            "no safetensors found in {}",
            dir.display()
        )));
    }
    Ok(files)
}

pub fn pack_direct3d_v3(
    raw_dir: &Path,
    dinov3_dir: &Path,
    out_syn: &Path,
) -> Result<()> {
    let mut b = BundleBuilder::new("direct3d-v3-1.1", "1.1.0")
        .arch("direct3d-v3")
        .purpose("img2mesh-3d")
        .with_blake3(true);

    for cfg in ["model_index.json", "config.json"] {
        let p = raw_dir.join(cfg);
        if p.exists() {
            b = b.add_file_path(cfg, &p, FileTag::Inference)?;
        }
    }

    for stage in ["shape_transformers_512", "shape_transformers_1024", "shape_transformers_1536"] {
        let sdir = raw_dir.join(stage);
        if !sdir.exists() {
            continue;
        }
        let cfg = sdir.join("config.json");
        if cfg.exists() {
            b = b.add_file_path(&format!("{stage}/config.json"), &cfg, FileTag::Inference)?;
        }
        let shards = collect_safetensors(&sdir)?;
        b = b.add_safetensors_component(stage, shards, None);
    }

    if dinov3_dir.exists() {
        let dcfg = dinov3_dir.join("config.json");
        if dcfg.exists() {
            b = b.add_file_path("dinov3/config.json", &dcfg, FileTag::Inference)?;
        }
        let shards = collect_safetensors(dinov3_dir)?;
        b = b.add_safetensors_component("dinov3", shards, None);
    }

    b.write(out_syn)?;
    Ok(())
}

pub fn pack_trellis2(
    raw_dir: &Path,
    dinov3_dir: &Path,
    out_syn: &Path,
) -> Result<()> {
    let mut b = BundleBuilder::new("trellis2-4b", "2.0.0")
        .arch("trellis2")
        .purpose("img2mesh-pbr-3d")
        .with_blake3(true);

    for meta in ["pipeline.json", "texturing_pipeline.json"] {
        let p = raw_dir.join(meta);
        if p.exists() {
            b = b.add_file_path(meta, &p, FileTag::Inference)?;
        }
    }

    let ckpts = raw_dir.join("ckpts");
    let components = [
        ("ss_flow", "ss_flow_img_dit_1_3B_64_bf16"),
        ("ss_dec", "ss_dec_conv3d_16l8_fp16"),
        ("shape_flow_512", "slat_flow_img2shape_dit_1_3B_512_bf16"),
        ("shape_flow_1024", "slat_flow_img2shape_dit_1_3B_1024_bf16"),
        ("shape_dec", "shape_dec_next_dc_f16c32_fp16"),
        ("tex_flow_512", "slat_flow_imgshape2tex_dit_1_3B_512_bf16"),
        ("tex_flow_1024", "slat_flow_imgshape2tex_dit_1_3B_1024_bf16"),
        ("tex_dec", "tex_dec_next_dc_f16c32_fp16"),
    ];

    for (comp, stem) in components {
        let j = ckpts.join(format!("{stem}.json"));
        if j.exists() {
            b = b.add_file_path(&format!("ckpts/{stem}.json"), &j, FileTag::Inference)?;
        }
        let sf = ckpts.join(format!("{stem}.safetensors"));
        if sf.exists() {
            b = b.add_safetensors_component(comp, vec![sf], None);
        }
    }

    if dinov3_dir.exists() {
        let dcfg = dinov3_dir.join("config.json");
        if dcfg.exists() {
            b = b.add_file_path("dinov3/config.json", &dcfg, FileTag::Inference)?;
        }
        let shards = collect_safetensors(dinov3_dir)?;
        b = b.add_safetensors_component("dinov3", shards, None);
    }

    b.write(out_syn)?;
    Ok(())
}

pub fn pack_hunyuan_paint(
    raw_dir: &Path,
    out_syn: &Path,
) -> Result<()> {
    let paint_root = raw_dir.join("hunyuan3d-paintpbr-v2-1");
    let root = if paint_root.exists() {
        paint_root.as_path()
    } else {
        raw_dir
    };

    let mut b = BundleBuilder::new("hunyuan3d-paint-2.1", "2.1.0")
        .arch("hunyuan3d-paint-pbr")
        .purpose("mesh2pbr-3d")
        .with_blake3(true);

    let cfgs = [
        "model_index.json",
        "unet/config.json",
        "vae/config.json",
        "image_encoder/config.json",
        "text_encoder/config.json",
        "scheduler/scheduler_config.json",
    ];
    for cfg in cfgs {
        let p = root.join(cfg);
        if p.exists() {
            b = b.add_file_path(cfg, &p, FileTag::Inference)?;
        }
    }

    let comps = [
        ("unet", root.join("unet")),
        ("vae", root.join("vae")),
        ("image_encoder", root.join("image_encoder")),
        ("text_encoder", root.join("text_encoder")),
    ];
    for (name, dir) in comps {
        if dir.exists() {
            if let Ok(shards) = collect_safetensors(&dir) {
                b = b.add_safetensors_component(name, shards, None);
            }
        }
    }

    let dino_candidates = [
        raw_dir.join("dinov2-giant"),
        raw_dir.parent().map(|p| p.join("dinov2-giant")).unwrap_or_default(),
    ];
    for dino_dir in dino_candidates {
        if dino_dir.exists() {
            let cfg = dino_dir.join("config.json");
            if cfg.exists() {
                b = b.add_file_path("dinov2/config.json", &cfg, FileTag::Inference)?;
            }
            if let Ok(shards) = collect_safetensors(&dino_dir) {
                b = b.add_safetensors_component("dinov2", shards, None);
                break;
            }
        }
    }

    b.write(out_syn)?;
    Ok(())
}

pub fn pack_hunyuan_shape(
    raw_dir: &Path,
    out_syn: &Path,
) -> Result<()> {
    let mut b = BundleBuilder::new("hunyuan3d-shape-2.1", "2.1.0")
        .arch("hunyuan3d-shape")
        .purpose("img2mesh-3d")
        .with_blake3(true);

    for (name, rel) in [
        ("dit/config.yaml", "hunyuan3d-dit-v2-1/config.yaml"),
        ("vae/config.yaml", "hunyuan3d-vae-v2-1/config.yaml"),
    ] {
        let p = raw_dir.join(rel);
        if p.exists() {
            b = b.add_file_path(name, &p, FileTag::Inference)?;
        }
    }

    for comp in ["dit", "conditioner", "vae"] {
        let dir = raw_dir.join(comp);
        if dir.exists() {
            let shards = collect_safetensors(&dir)?;
            b = b.add_safetensors_component(comp, shards, None);
        }
    }

    b.write(out_syn)?;
    Ok(())
}

pub fn pack_vecshape(
    raw_dir: &Path,
    dino_dir: &Path,
    out_syn: &Path,
) -> Result<()> {
    let mut b = BundleBuilder::new("vecshape", "1.0.0")
        .arch("vecshape")
        .purpose("img2mesh-3d")
        .with_blake3(true);

    for (dst, rel) in [
        ("model_index.json", "model_index.json"),
        ("dit/config.json", "dit/config.json"),
        ("vae/config.json", "vae_decoder/config.json"),
    ] {
        let p = raw_dir.join(rel);
        if p.exists() {
            b = b.add_file_path(dst, &p, FileTag::Inference)?;
        }
    }

    for (comp, rel) in [("dit", "dit"), ("vae", "vae_decoder")] {
        let dir = raw_dir.join(rel);
        if dir.exists() {
            let shards = collect_safetensors(&dir)?;
            b = b.add_safetensors_component(comp, shards, None);
        }
    }

    if dino_dir.exists() {
        let cfg = dino_dir.join("config.json");
        if cfg.exists() {
            b = b.add_file_path("conditioner/config.json", &cfg, FileTag::Inference)?;
        }
        let shards = collect_safetensors(dino_dir)?;
        b = b.add_safetensors_component("conditioner", shards, None);
    }

    b.write(out_syn)?;
    Ok(())
}
