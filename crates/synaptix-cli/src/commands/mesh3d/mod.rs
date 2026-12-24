use crate::commands::device;
use std::path::{Path, PathBuf};
use synaptix_3d::{
    load_rgb_file, pack_direct3d_v3, pack_hunyuan_paint, pack_hunyuan_shape, pack_trellis2,
    pack_ultratex, pack_vecshape, synthesize_pbr_maps_gpu, Direct3dV3Model, Direct3dV3Params,
    HunyuanPaintModel, HunyuanPaintParams, HunyuanShapeModel, HunyuanShapeParams, MaterialProfile,
    Mesh3dData, PbrTextureSet, Trellis2Model, Trellis2Params, UltraTexModel, UltraTexParams,
    rebake_ultratex_views_dir,
};
use synaptix_bundle::Bundle;
use synaptix_core::device::Device;
use synaptix_core::dtype::DType;

type R<T> = Result<T, Box<dyn std::error::Error>>;

pub struct Pack3dArgs {
    pub kind: String,
    pub raw_dir: PathBuf,
    pub dinov3_dir: Option<PathBuf>,
    pub output: PathBuf,
}

pub struct Mesh3dArgs {
    pub model: PathBuf,
    pub image: PathBuf,
    pub out_dir: PathBuf,
    pub stem: String,
    pub branch: String,
    pub refine_model: Option<PathBuf>,
    pub paint_model: Option<PathBuf>,
    pub no_paint: bool,
    pub mesh: Option<PathBuf>,
    pub resolution: usize,
    pub steps: usize,
    pub view_size: u32,
    pub mr_view_size: u32,
    pub texture_size: u32,
    pub paint_steps: usize,
    pub mr_steps: usize,
    pub max_tokens: usize,
    pub sparse_keep: f32,
    pub seed: u64,
    pub device: String,
}

fn resolve_sibling_syn(base: &Path, filename: &str) -> Option<PathBuf> {
    let dir = if base.is_dir() {
        base
    } else {
        base.parent()?
    };
    let candidate = dir.join(filename);
    if candidate.is_file() {
        Some(candidate)
    } else {
        None
    }
}

pub struct PbrArgs {
    pub input: PathBuf,
    pub out_dir: PathBuf,
    pub stem: String,
    pub profile: String,
    pub device: String,
}

fn is_ultratex_bundle(path: &Path) -> bool {
    let Ok(b) = Bundle::open(path) else {
        return false;
    };
    b.cdir().find_alive("tensors:lora_albedo").is_some()
}

fn paint_mesh_dispatch(
    paint_path: &Path,
    mesh: &mut Mesh3dData,
    img: &synaptix_3d::RgbImage,
    args: &Mesh3dArgs,
    y_up: bool,
    dev: Device,
) -> R<PbrTextureSet> {
    if is_ultratex_bundle(paint_path) {
        let model = UltraTexModel::open(paint_path, dev)?;
        Ok(model.paint_mesh(
            mesh,
            img,
            &UltraTexParams {
                view_size: args.view_size,
                mr_view_size: args.mr_view_size,
                texture_size: args.texture_size,
                steps: args.paint_steps,
                mr_steps: args.mr_steps,
                max_tokens: args.max_tokens,
                seed: args.seed,
                sparse_keep: args.sparse_keep,
                y_up,
                ..Default::default()
            },
        )?)
    } else {
        let paint = HunyuanPaintModel::open(paint_path, dev, DType::BF16)?;
        Ok(paint.paint_mesh(
            mesh,
            img,
            &HunyuanPaintParams {
                seed: args.seed,
                y_up,
                ..Default::default()
            },
        )?)
    }
}

pub fn run_pack(args: Pack3dArgs) -> R<()> {
    if let Some(p) = args.output.parent() {
        std::fs::create_dir_all(p)?;
    }
    let dino = args.dinov3_dir.unwrap_or_else(|| args.raw_dir.join("dinov3"));
    match args.kind.to_ascii_lowercase().as_str() {
        "direct3d-v3" | "direct3d" => pack_direct3d_v3(&args.raw_dir, &dino, &args.output)?,
        "trellis2" | "trellis" => pack_trellis2(&args.raw_dir, &dino, &args.output)?,
        "hunyuan-paint" | "paint" => pack_hunyuan_paint(&args.raw_dir, &args.output)?,
        "hunyuan-shape" | "hunyuan21" => pack_hunyuan_shape(&args.raw_dir, &args.output)?,
        "vecshape" => pack_vecshape(&args.raw_dir, &dino, &args.output)?,
        "ultratex" | "ultratex-2k" => pack_ultratex(&args.raw_dir, &dino, &args.output)?,
        other => return Err(format!("unknown 3d pack kind: {other}").into()),
    }
    eprintln!("synaptix pack-3d: wrote {}", args.output.display());
    Ok(())
}

pub fn run_pbr(args: PbrArgs) -> R<()> {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let dev = device::resolve(&args.device);
    let img = load_rgb_file(&args.input)?;
    let profile = MaterialProfile::from_name(&args.profile);
    let maps = synthesize_pbr_maps_gpu(&img, profile, dev)?;
    maps.save_dir(&args.out_dir, &args.stem)?;
    eprintln!(
        "synaptix pbr: {} ({}x{}, {:?}) -> {}",
        args.input.display(),
        maps.width,
        maps.height,
        profile,
        args.out_dir.display()
    );
    Ok(())
}

pub fn run_mesh3d(args: Mesh3dArgs) -> R<()> {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let dev = device::resolve(&args.device);
    let img = load_rgb_file(&args.image)?;
    std::fs::create_dir_all(&args.out_dir)?;

    match args.branch.to_ascii_lowercase().as_str() {
        "hunyuan-d3dv3" => {
            let shape_path = if args.model.is_file() {
                args.model.clone()
            } else {
                resolve_sibling_syn(&args.model, "hunyuan3d-shape-2.1.syn")
                    .ok_or("hunyuan3d-shape-2.1.syn not found")?
            };
            let refine_path = args
                .refine_model
                .clone()
                .or_else(|| resolve_sibling_syn(&shape_path, "direct3d-v3-1.1.syn"))
                .ok_or("direct3d-v3-1.1.syn not found next to model; pass --refine-model")?;
            let paint_path = if args.no_paint {
                None
            } else {
                args.paint_model
                    .clone()
                    .or_else(|| resolve_sibling_syn(&shape_path, "hunyuan3d-paint-2.1.syn"))
            };

            let coarse = if let Some(coarse_path) = &args.mesh {
                Mesh3dData::load_obj(coarse_path)?
            } else {
                let shape_model = HunyuanShapeModel::open(&shape_path, dev, DType::BF16)?;
                let shape_params = HunyuanShapeParams {
                    steps: args.steps.max(25),
                    octree_resolution: 384,
                    seed: args.seed,
                    ..Default::default()
                };
                let m = shape_model.generate_mesh(&img, &shape_params)?;
                drop(shape_model);
                m
            };

            let refiner = Direct3dV3Model::open(&refine_path, dev, DType::BF16)?;
            let d3d_params = Direct3dV3Params {
                resolution: args.resolution,
                steps: args.steps,
                seed: args.seed,
                ..Default::default()
            };
            let mut mesh = refiner.refine_mesh(&coarse, &img, &d3d_params)?;
            drop(refiner);

            let obj_path = args.out_dir.join(format!("{}.obj", args.stem));
            if let Some(p_path) = paint_path {
                let paint = HunyuanPaintModel::open(&p_path, dev, DType::BF16)?;
                let pbr = paint.paint_mesh(
                    &mut mesh,
                    &img,
                    &HunyuanPaintParams {
                        seed: args.seed,
                        ..Default::default()
                    },
                )?;
                pbr.save_dir(&args.out_dir, &args.stem)?;
                mesh.save_obj_with_mtl(&obj_path, &args.stem)?;
            } else {
                mesh.save_obj(&obj_path)?;
            }
            eprintln!(
                "synaptix mesh3d [Hunyuan3D-2.1 -> Direct3D-V3 {} + Paint 2.1]: {} verts, {} tris -> {}",
                args.resolution,
                mesh.positions.len(),
                mesh.indices.len() / 3,
                args.out_dir.display()
            );
        }
        "direct3d-v3" | "direct3d" => {
            let model = Direct3dV3Model::open(&args.model, dev, DType::BF16)?;
            let params = Direct3dV3Params {
                resolution: args.resolution,
                steps: args.steps,
                seed: args.seed,
                ..Default::default()
            };
            let mut mesh = if let Some(coarse_path) = &args.mesh {
                let coarse = Mesh3dData::load_obj(coarse_path)?;
                model.refine_mesh(&coarse, &img, &params)?
            } else {
                model.generate_mesh(&img, &params)?
            };
            let obj_path = args.out_dir.join(format!("{}.obj", args.stem));
            if let Some(paint_path) = &args.paint_model {
                let paint = HunyuanPaintModel::open(paint_path, dev, DType::BF16)?;
                let pbr = paint.paint_mesh(&mut mesh, &img, &HunyuanPaintParams::default())?;
                pbr.save_dir(&args.out_dir, &args.stem)?;
                mesh.save_obj_with_mtl(&obj_path, &args.stem)?;
            } else {
                mesh.save_obj(&obj_path)?;
            }
            eprintln!(
                "synaptix mesh3d [Direct3D-V3]: {} verts, {} tris -> {}",
                mesh.positions.len(),
                mesh.indices.len() / 3,
                args.out_dir.display()
            );
        }
        "trellis2" | "trellis" => {
            let model = Trellis2Model::open(&args.model, dev, DType::BF16)?;
            let params = Trellis2Params {
                resolution: args.resolution,
                steps: args.steps,
                seed: args.seed,
                ..Default::default()
            };
            let mut res = model.generate(&img, &params)?;
            let obj_path = args.out_dir.join(format!("{}.obj", args.stem));
            if let Some(paint_path) = &args.paint_model {
                let paint = HunyuanPaintModel::open(paint_path, dev, DType::BF16)?;
                let pbr = paint.paint_mesh(
                    &mut res.mesh,
                    &img,
                    &HunyuanPaintParams {
                        steps: args.steps.max(15),
                        seed: args.seed,
                        y_up: false,
                        ..Default::default()
                    },
                )?;
                pbr.save_dir(&args.out_dir, &args.stem)?;
            } else {
                res.pbr.save_dir(&args.out_dir, &args.stem)?;
            }
            res.mesh.save_obj_with_mtl(&obj_path, &args.stem)?;
            eprintln!(
                "synaptix mesh3d [TRELLIS.2]: {} verts, {} tris -> {}",
                res.mesh.positions.len(),
                res.mesh.indices.len() / 3,
                args.out_dir.display()
            );
        }
        "vecshape" => {
            let model = HunyuanShapeModel::open(&args.model, dev, DType::BF16)?;
            let params = HunyuanShapeParams {
                steps: args.steps.max(50),
                guidance_scale: 5.0,
                octree_resolution: args.resolution.clamp(128, 512),
                seed: args.seed,
                ..Default::default()
            };
            let mut mesh = model.generate_mesh(&img, &params)?;
            let obj_path = args.out_dir.join(format!("{}.obj", args.stem));
            if let Some(paint_path) = &args.paint_model {
                let paint = HunyuanPaintModel::open(paint_path, dev, DType::BF16)?;
                let pbr = paint.paint_mesh(
                    &mut mesh,
                    &img,
                    &HunyuanPaintParams {
                        seed: args.seed,
                        ..Default::default()
                    },
                )?;
                pbr.save_dir(&args.out_dir, &args.stem)?;
                mesh.save_obj_with_mtl(&obj_path, &args.stem)?;
            } else {
                mesh.save_obj(&obj_path)?;
            }
            eprintln!(
                "synaptix mesh3d [VecShape]: {} verts, {} tris -> {}",
                mesh.positions.len(),
                mesh.indices.len() / 3,
                args.out_dir.display()
            );
        }
        "vecshape-d3dv3" | "default" | "hq" => {
            let shape_path = if args.model.is_file() {
                args.model.clone()
            } else {
                resolve_sibling_syn(&args.model, "vecshape.syn")
                    .ok_or("vecshape.syn not found")?
            };
            let refine_path = args
                .refine_model
                .clone()
                .or_else(|| resolve_sibling_syn(&shape_path, "direct3d-v3-1.1.syn"))
                .ok_or("direct3d-v3-1.1.syn not found next to model; pass --refine-model")?;
            let paint_path = if args.no_paint {
                None
            } else {
                args.paint_model
                    .clone()
                    .or_else(|| resolve_sibling_syn(&shape_path, "ultratex-2k.syn"))
            };

            let shape_model = HunyuanShapeModel::open(&shape_path, dev, DType::BF16)?;
            let coarse = shape_model.generate_mesh(
                &img,
                &HunyuanShapeParams {
                    steps: args.steps.max(50),
                    guidance_scale: 5.0,
                    octree_resolution: 512,
                    seed: args.seed,
                    ..Default::default()
                },
            )?;
            drop(shape_model);

            let refiner = Direct3dV3Model::open(&refine_path, dev, DType::BF16)?;
            let mut mesh = refiner.refine_mesh(
                &coarse,
                &img,
                &Direct3dV3Params {
                    resolution: args.resolution,
                    steps: args.steps,
                    seed: args.seed,
                    ..Default::default()
                },
            )?;
            drop(refiner);

            let obj_path = args.out_dir.join(format!("{}.obj", args.stem));
            if let Some(p_path) = paint_path {
                let pbr = paint_mesh_dispatch(&p_path, &mut mesh, &img, &args, true, dev)?;
                pbr.save_dir(&args.out_dir, &args.stem)?;
                mesh.save_obj_with_mtl(&obj_path, &args.stem)?;
            } else {
                mesh.save_obj(&obj_path)?;
            }
            eprintln!(
                "synaptix mesh3d [VecShape -> Direct3D-V3 {}]: {} verts, {} tris -> {}",
                args.resolution,
                mesh.positions.len(),
                mesh.indices.len() / 3,
                args.out_dir.display()
            );
        }
        "hunyuan-shape" | "hunyuan21" => {
            let model = HunyuanShapeModel::open(&args.model, dev, DType::BF16)?;
            let params = HunyuanShapeParams {
                steps: args.steps.max(25),
                octree_resolution: args.resolution.clamp(128, 512),
                seed: args.seed,
                ..Default::default()
            };
            let mut mesh = model.generate_mesh(&img, &params)?;
            let obj_path = args.out_dir.join(format!("{}.obj", args.stem));
            if let Some(paint_path) = &args.paint_model {
                let paint = HunyuanPaintModel::open(paint_path, dev, DType::BF16)?;
                let pbr = paint.paint_mesh(
                    &mut mesh,
                    &img,
                    &HunyuanPaintParams {
                        seed: args.seed,
                        ..Default::default()
                    },
                )?;
                pbr.save_dir(&args.out_dir, &args.stem)?;
                mesh.save_obj_with_mtl(&obj_path, &args.stem)?;
            } else {
                mesh.save_obj(&obj_path)?;
            }
            eprintln!(
                "synaptix mesh3d [Hunyuan3D-2.1 Shape]: {} verts, {} tris -> {}",
                mesh.positions.len(),
                mesh.indices.len() / 3,
                args.out_dir.display()
            );
        }
        "hunyuan-paint" | "paint" => {
            let mesh_path = args
                .mesh
                .as_ref()
                .ok_or("branch 'paint' requires --mesh <path.obj>")?;
            let mut mesh = Mesh3dData::load_obj(mesh_path)?;
            let paint = HunyuanPaintModel::open(&args.model, dev, DType::BF16)?;
            let params = HunyuanPaintParams {
                view_size: (args.resolution as u32).clamp(256, 768),
                steps: args.steps.max(20),
                seed: args.seed,
                ..Default::default()
            };
            let pbr = paint.paint_mesh(&mut mesh, &img, &params)?;
            pbr.save_dir(&args.out_dir, &args.stem)?;
            mesh.save_obj_with_mtl(&args.out_dir.join(format!("{}.obj", args.stem)), &args.stem)?;
            eprintln!(
                "synaptix mesh3d [Hunyuan3D-Paint 2.1]: {} verts, {} tris -> {}",
                mesh.positions.len(),
                mesh.indices.len() / 3,
                args.out_dir.display()
            );
        }
        "ultratex" | "ultratex-paint" | "ultratex-views" => {
            let mesh_path = args
                .mesh
                .as_ref()
                .ok_or("branch 'ultratex' requires --mesh <path.obj>")?;
            let mut mesh = Mesh3dData::load_obj(mesh_path)?;
            let model = UltraTexModel::open(&args.model, dev)?;
            let view_size = args.view_size.clamp(512, 2048);
            let tex_size = args.texture_size.clamp(1024, 4096);
            let save_views_dir = if args.branch.eq_ignore_ascii_case("ultratex-views") {
                Some(args.out_dir.join(format!("{}_views", args.stem)))
            } else {
                None
            };
            let params = UltraTexParams {
                view_size,
                mr_view_size: args.mr_view_size,
                texture_size: tex_size,
                steps: args.paint_steps.max(10),
                mr_steps: args.mr_steps,
                max_tokens: args.max_tokens,
                seed: args.seed,
                sparse_keep: args.sparse_keep,
                save_views_dir,
                ..Default::default()
            };
            let pbr = model.paint_mesh(&mut mesh, &img, &params)?;
            pbr.save_dir(&args.out_dir, &args.stem)?;
            mesh.save_obj_with_mtl(&args.out_dir.join(format!("{}.obj", args.stem)), &args.stem)?;
            eprintln!(
                "synaptix mesh3d [UltraTex {}px -> {}px PBR]: {} verts, {} tris -> {}",
                view_size,
                tex_size,
                mesh.positions.len(),
                mesh.indices.len() / 3,
                args.out_dir.display()
            );
        }
        "ultratex-rebake" => {
            let mesh_path = args
                .mesh
                .as_ref()
                .ok_or("branch 'ultratex-rebake' requires --mesh <path.obj>")?;
            let mut mesh = Mesh3dData::load_obj(mesh_path)?;
            let tex_size = (args.resolution as u32).clamp(1024, 4096);
            let pbr = rebake_ultratex_views_dir(
                &mut mesh,
                &args.model,
                tex_size,
                MaterialProfile::Gunmetal,
                true,
                dev,
            )?;
            pbr.save_dir(&args.out_dir, &args.stem)?;
            mesh.save_obj_with_mtl(&args.out_dir.join(format!("{}.obj", args.stem)), &args.stem)?;
            eprintln!(
                "synaptix mesh3d [UltraTex rebake {}px PBR]: {} verts, {} tris -> {}",
                tex_size,
                mesh.positions.len(),
                mesh.indices.len() / 3,
                args.out_dir.display()
            );
        }
        other => return Err(format!("unknown 3d branch: {other}").into()),
    }
    Ok(())
}
