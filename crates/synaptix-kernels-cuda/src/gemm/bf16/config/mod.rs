use std::sync::{Arc, OnceLock};

use cudarc::driver::sys::CUfunction_attribute_enum;
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, LaunchConfig,
};
use parking_lot::Mutex;
use synaptix_core::error::{Result, SynaptixError};

use crate::runtime::compile::{compile_module_with_opts, load_fn};

const BM: u32 = 128;
const BN: u32 = 128;
const BK: u32 = 16;
const WARP_TILE_K: u32 = 2;
const THREADS: u32 = 256;
const SWIZZLE_STRIDE: u32 = 2048;

pub(crate) static BF16_CFG_OVERRIDE: Mutex<Option<String>> = Mutex::new(None);

pub fn set_bf16_cfg_override(cfg: Option<&str>) {
    *BF16_CFG_OVERRIDE.lock() = cfg.map(|s| s.to_string());
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bf16Config {
    pub stages: u32,
    pub bm: u32,
    pub bn: u32,
    suffix: &'static str,
}

impl Bf16Config {
    pub const S2: Self = Self {
        stages: 2,
        bm: 128,
        bn: 128,
        suffix: "s2",
    };
    pub const S3: Self = Self {
        stages: 3,
        bm: 128,
        bn: 128,
        suffix: "s3",
    };
    pub const S4: Self = Self {
        stages: 4,
        bm: 128,
        bn: 128,
        suffix: "s4",
    };
    pub const S5: Self = Self {
        stages: 5,
        bm: 128,
        bn: 128,
        suffix: "s5",
    };
    pub const S6: Self = Self {
        stages: 6,
        bm: 128,
        bn: 128,
        suffix: "s6",
    };
    pub const B256S3: Self = Self {
        stages: 3,
        bm: 256,
        bn: 128,
        suffix: "b256s3",
    };
    pub const B256S4: Self = Self {
        stages: 4,
        bm: 256,
        bn: 128,
        suffix: "b256s4",
    };
    pub const S64S3: Self = Self {
        stages: 3,
        bm: 64,
        bn: 64,
        suffix: "s64s3",
    };
    pub const S64S4: Self = Self {
        stages: 4,
        bm: 64,
        bn: 64,
        suffix: "s64s4",
    };
    pub const S64S6: Self = Self {
        stages: 6,
        bm: 64,
        bn: 64,
        suffix: "s64s6",
    };
    pub const S64S8: Self = Self {
        stages: 8,
        bm: 64,
        bn: 64,
        suffix: "s64s8",
    };
    pub const B256TS3: Self = Self {
        stages: 3,
        bm: 128,
        bn: 256,
        suffix: "b256ts3",
    };
    pub const B256TS4: Self = Self {
        stages: 4,
        bm: 128,
        bn: 256,
        suffix: "b256ts4",
    };
    const ALL: [Self; 13] = [
        Self::S2,
        Self::S3,
        Self::S4,
        Self::S5,
        Self::S6,
        Self::B256S3,
        Self::B256S4,
        Self::B256TS3,
        Self::B256TS4,
        Self::S64S3,
        Self::S64S4,
        Self::S64S6,
        Self::S64S8,
    ];

    pub(crate) fn from_override() -> Option<Self> {
        let g = BF16_CFG_OVERRIDE.lock();
        let v = g.as_deref()?;
        Self::ALL.iter().copied().find(|c| c.suffix == v)
    }

    pub(crate) fn idx(&self) -> Option<usize> {
        Self::ALL.iter().position(|c| c.suffix == self.suffix)
    }
    pub(crate) fn smem_bytes(&self) -> u32 {
        self.stages * (self.bm + self.bn) * BK * WARP_TILE_K * 2
    }
}

pub struct BestGemmBf16Kernels {
    pub(crate) _module: Arc<CudaModule>,
    pub(crate) fns: [Option<CudaFunction>; 13],
    pub(crate) parts: [Option<CudaFunction>; 13],
    pub(crate) f16_fns: [Option<CudaFunction>; 13],
    pub(crate) f16_parts: [Option<CudaFunction>; 13],
    pub(crate) splitk: Option<CudaFunction>,
    pub(crate) splitk_reduce: Option<CudaFunction>,
    pub(crate) f16_splitk: Option<CudaFunction>,
    pub(crate) f16_splitk_reduce: Option<CudaFunction>,
    pub(crate) splitk_b256: Option<CudaFunction>,
    pub(crate) f16_splitk_b256: Option<CudaFunction>,
    pub(crate) splitk_cfg: Bf16Config,
    pub(crate) splitk_align: u32,
    pub(crate) k128: Option<CudaFunction>,
    pub(crate) f16_k128: Option<CudaFunction>,
    pub(crate) k64: Option<CudaFunction>,
    pub(crate) f16_k64: Option<CudaFunction>,
    pub(crate) k128m32l2: Option<CudaFunction>,
    pub(crate) f16_k128m32l2: Option<CudaFunction>,
    pub(crate) tma_s3: Option<CudaFunction>,
    pub(crate) tma_s5: Option<CudaFunction>,
    pub(crate) tma_s5d: Option<CudaFunction>,
    pub(crate) f16_tma_s3: Option<CudaFunction>,
    pub(crate) f16_tma_s5: Option<CudaFunction>,
    pub(crate) f16_tma_s5d: Option<CudaFunction>,
    pub(crate) tma_b64x128_s3d: Option<CudaFunction>,
    pub(crate) f16_tma_b64x128_s3d: Option<CudaFunction>,

    pub(crate) tma_descs: Mutex<std::collections::HashMap<(u64, u32, u32), Arc<crate::runtime::tma::TmaDesc>>>,
}

pub(crate) static CACHE: OnceLock<Mutex<Vec<(usize, Arc<BestGemmBf16Kernels>)>>> = OnceLock::new();

pub(crate) fn load_tn_set(
    module: &Arc<CudaModule>,
    prefix: &str,
) -> Result<([Option<CudaFunction>; 13], [Option<CudaFunction>; 13])> {
    let mut fns: [Option<CudaFunction>; 13] = std::array::from_fn(|_| None);
    let mut parts: [Option<CudaFunction>; 13] = std::array::from_fn(|_| None);
    for (ci, cfg) in Bf16Config::ALL.iter().enumerate() {
        let name = format!("{prefix}_swz_{}", cfg.suffix);
        let f = load_fn(module, &name)?;
        f.set_attribute(
            CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            cfg.smem_bytes() as i32,
        )
        .map_err(|e| SynaptixError::Cuda(format!("set smem {name}: {e:?}")))?;
        let _ = f.set_attribute(
            CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
            100,
        );
        fns[ci] = Some(f);
        let part_name = match cfg.suffix {
            "s3" => format!("{prefix}_part"),
            s => format!("{prefix}_part_{s}"),
        };
        if let Ok(pf) = load_fn(module, &part_name) {
            pf.set_attribute(
                CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                cfg.smem_bytes() as i32,
            )
            .map_err(|e| SynaptixError::Cuda(format!("set smem {part_name}: {e:?}")))?;
            parts[ci] = Some(pf);
        }
    }
    Ok((fns, parts))
}

impl BestGemmBf16Kernels {
    pub fn for_context(ctx: &Arc<CudaContext>) -> Result<Arc<Self>> {
        let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
        let key = Arc::as_ptr(ctx) as usize;
        {
            let g = cache.lock();
            for (k, v) in g.iter() {
                if *k == key {
                    return Ok(v.clone());
                }
            }
        }
        let module = {
            let src = concat!(include_str!("../mma_base.cuh"), "\n", include_str!("../mma_sub.cuh"), "\n", include_str!("../mma_wrappers.cu"), "\n", include_str!("../tma.cu"));
            compile_module_with_opts(ctx, src, "gemm_bf16.cu", &[], None)?
        };
        let (fns, parts) = load_tn_set(&module, "gemm_bf16")?;
        let (f16_fns, f16_parts) = load_tn_set(&module, "gemm_f16tn")?;
        let load_opt = |name: &str| -> Option<CudaFunction> {
            let f = load_fn(&module, name).ok()?;
            let smem = if name.ends_with("k64") {
                Bf16Config::S64S4.smem_bytes()
            } else {
                Bf16Config::S64S8.smem_bytes()
            };
            let _ = f.set_attribute(
                CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                smem as i32,
            );
            Some(f)
        };
        let load_b256sk = |name: &str| -> Option<CudaFunction> {
            let f = load_fn(&module, name).ok()?;
            let _ = f.set_attribute(
                CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                Bf16Config::B256S3.smem_bytes() as i32,
            );
            Some(f)
        };

        let tma_smem = |stages: u32| stages * (64 + 64) * 128 + 2 * stages * 8;
        let load_tma = |name: &str, stages: u32| -> Option<CudaFunction> {
            let f = load_fn(&module, name).ok()?;
            let _ = f.set_attribute(
                CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                tma_smem(stages) as i32,
            );
            Some(f)
        };

        let load_tma_g = |name: &str, bm: u32, bn: u32, stages: u32| -> Option<CudaFunction> {
            let f = load_fn(&module, name).ok()?;
            let _ = f.set_attribute(
                CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                (stages * (bm + bn) * 128 + 2 * stages * 8) as i32,
            );
            Some(f)
        };
        let new = Arc::new(Self {
            fns,
            parts,
            f16_fns,
            f16_parts,
            tma_s3: load_tma("gn_bf16_tma_64x64_s3", 3),
            tma_s5: load_tma("gn_bf16_tma_64x64_s5", 5),
            tma_s5d: load_tma("gn_bf16_tma_64x64_s5d", 5),
            f16_tma_s3: load_tma("gn_f16_tma_64x64_s3", 3),
            f16_tma_s5: load_tma("gn_f16_tma_64x64_s5", 5),
            f16_tma_s5d: load_tma("gn_f16_tma_64x64_s5d", 5),
            tma_b64x128_s3d: load_tma_g("gn_bf16_tma_64x128_s3d", 64, 128, 3),
            f16_tma_b64x128_s3d: load_tma_g("gn_f16_tma_64x128_s3d", 64, 128, 3),
            tma_descs: Mutex::new(std::collections::HashMap::new()),
            splitk: load_opt("gemm_bf16_splitk_k128"),
            splitk_reduce: load_opt("gemm_bf16_splitk_reduce"),
            f16_splitk: load_opt("gemm_f16tn_splitk_k128"),
            f16_splitk_reduce: load_opt("gemm_f16tn_splitk_reduce"),
            splitk_b256: load_b256sk("gemm_bf16_splitk_b256s3"),
            f16_splitk_b256: load_b256sk("gemm_f16tn_splitk_b256s3"),
            splitk_cfg: Bf16Config::S64S8,
            splitk_align: 128,
            k128: load_opt("gemm_bf16_k128"),
            f16_k128: load_opt("gemm_f16tn_k128"),
            k64: load_opt("gemm_bf16_k64"),
            f16_k64: load_opt("gemm_f16tn_k64"),
            k128m32l2: load_opt("gemm_bf16_k128m32l2"),
            f16_k128m32l2: load_opt("gemm_f16tn_k128m32l2"),
            _module: module,
        });
        cache.lock().push((key, new.clone()));
        Ok(new)
    }

    pub(crate) fn fnref(&self, cfg: Bf16Config) -> Option<&CudaFunction> {
        Some(self.fns[cfg.idx()?].as_ref()?)
    }
    pub(crate) fn fnref_part_cfg(&self, cfg: Bf16Config) -> Option<&CudaFunction> {
        Some(self.parts[cfg.idx()?].as_ref()?)
    }
    pub(crate) fn fnref_part(&self) -> Option<&CudaFunction> {
        self.fnref_part_cfg(Bf16Config::S3)
    }
    pub(crate) fn fnref_f16(&self, cfg: Bf16Config) -> Option<&CudaFunction> {
        Some(self.f16_fns[cfg.idx()?].as_ref()?)
    }
    pub(crate) fn fnref_f16_part_cfg(&self, cfg: Bf16Config) -> Option<&CudaFunction> {
        Some(self.f16_parts[cfg.idx()?].as_ref()?)
    }
}

pub(crate) fn launch_for(m: u32, n: u32, _partial: bool, smem: u32, bm: u32, bn: u32) -> LaunchConfig {
    let n_swz = n.div_ceil(SWIZZLE_STRIDE).max(1);
    LaunchConfig {
        grid_dim: (n.div_ceil(bn).div_ceil(n_swz), m.div_ceil(bm), n_swz),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: smem,
    }
}
