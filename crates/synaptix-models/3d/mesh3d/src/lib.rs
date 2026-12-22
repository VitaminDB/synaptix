pub mod dinov3;
pub mod direct3d_v3;
pub mod error;
pub mod hunyuan_paint;
pub mod mesh;
pub mod ops;
pub mod pack;
pub mod pbr;
pub mod trellis2;

pub use dinov3::{DinoV3Config, DinoV3Encoder};
pub use direct3d_v3::{Direct3dV3Config, Direct3dV3Model, Direct3dV3Params};
pub use error::{Mesh3dError, Result};
pub use hunyuan_paint::{HunyuanPaintModel, HunyuanPaintParams, PbrTextureSet};
pub use mesh::{Mesh3dData, MeshLodSet};
pub use pack::{pack_direct3d_v3, pack_hunyuan_paint, pack_trellis2};
pub use pbr::{load_rgb_file, MaterialProfile, PbrMapSet, synthesize_pbr_maps_gpu};
pub use trellis2::{Trellis2Model, Trellis2Params, Trellis2Result};
