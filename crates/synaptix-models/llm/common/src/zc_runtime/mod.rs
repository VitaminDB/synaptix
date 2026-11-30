use std::sync::Arc;

use synaptix_core::device::cuda::OffloadPinCacheGuard;
use synaptix_core::device::Device;

use crate::expert_mirror as em;
use crate::moe::ExpertSource;
use crate::moe_zc::ZcPool;
use crate::placement::PlacementProbe;

pub struct ZeroCopyMirror {
    _host_mirror: Option<OffloadPinCacheGuard>,
    zc_pool: Option<Arc<ZcPool>>,
    placement: Option<PlacementProbe>,
    mirror_budget: Option<u64>,
    tag: &'static str,
    device: Device,
}

impl ZeroCopyMirror {
    pub fn empty(device: Device, tag: &'static str) -> Self {
        Self {
            _host_mirror: None,
            zc_pool: None,
            placement: None,
            mirror_budget: None,
            tag,
            device,
        }
    }

    pub fn open<S: em::BundleStacks + 'static>(
        stacks: S,
        device: Device,
        tag: &'static str,
        n_moe_layers: usize,
        num_experts: usize,
        min_slots: usize,
    ) -> (Self, Arc<dyn ExpertSource>) {
        Self::open_arc(
            Arc::new(stacks),
            device,
            tag,
            n_moe_layers,
            num_experts,
            min_slots,
            true,
            true,
        )
    }

    pub fn open_arc<S: em::BundleStacks + 'static>(
        stacks: Arc<S>,
        device: Device,
        tag: &'static str,
        n_moe_layers: usize,
        num_experts: usize,
        min_slots: usize,
        natural_layout: bool,
        enable_zc: bool,
    ) -> (Self, Arc<dyn ExpertSource>) {
        let ranges = if natural_layout {
            em::mirror_ranges_natural(&*stacks, device)
        } else {
            em::mirror_ranges(&*stacks, device)
        };
        let experts_bytes: u64 = ranges.iter().map(|r| r.bytes.len() as u64).sum();
        let (host_mirror, mirror_budget) = if device.is_cuda() {
            match em::host_mirror(&ranges, tag) {
                Some((g, b)) => (Some(g), Some(b as u64)),
                None => (None, None),
            }
        } else {
            (None, None)
        };
        let expert_source: Arc<dyn ExpertSource> = Arc::new(em::BundleExperts::new(stacks));
        let zc_pool = (enable_zc && device.is_cuda() && host_mirror.is_some()).then(|| {
            let pool = ZcPool::new(device);
            pool.set_min_slots(min_slots);
            pool
        });
        let placement = (n_moe_layers > 0 && num_experts > 0).then(|| {
            PlacementProbe::for_zc(
                n_moe_layers,
                num_experts,
                experts_bytes,
                zc_pool.clone(),
                mirror_budget,
            )
        });
        (
            Self {
                _host_mirror: host_mirror,
                zc_pool,
                placement,
                mirror_budget,
                tag,
                device,
            },
            expert_source,
        )
    }

    pub fn open_mirror_only<S: em::BundleStacks>(
        stacks: &S,
        device: Device,
        tag: &'static str,
        natural_layout: bool,
    ) -> Self {
        let ranges = if natural_layout {
            em::mirror_ranges_natural(stacks, device)
        } else {
            em::mirror_ranges(stacks, device)
        };
        let (host_mirror, mirror_budget) = if device.is_cuda() {
            match em::host_mirror(&ranges, tag) {
                Some((g, b)) => (Some(g), Some(b as u64)),
                None => (None, None),
            }
        } else {
            (None, None)
        };
        Self {
            _host_mirror: host_mirror,
            zc_pool: None,
            placement: None,
            mirror_budget,
            tag,
            device,
        }
    }

    pub fn configure_vram_slots(
        &self,
        n_moe_layers: usize,
        num_experts: usize,
        slot_bytes: usize,
        kv_reserve_bytes: usize,
        vram_reserve_bytes: usize,
        min_slots: usize,
    ) -> Option<usize> {
        let (Some(pool), Device::Cuda(ord)) = (&self.zc_pool, self.device) else {
            return None;
        };
        let Ok((free, _)) = synaptix_core::device::cuda::mem_info(ord) else {
            return None;
        };
        let avail = free.saturating_sub(kv_reserve_bytes.saturating_add(vram_reserve_bytes));
        let denom = n_moe_layers.max(1).saturating_mul(slot_bytes.max(1));
        let per_layer = (avail / denom).min(num_experts);
        if per_layer >= min_slots {
            pool.set_slots_per_layer(per_layer);
            eprintln!(
                "[{}] VRAM-slots/layer: {per_layer}/{num_experts} (free {:.1} GB, slot {:.2} MB)",
                self.tag,
                free as f64 / 1e9,
                slot_bytes as f64 / (1024.0 * 1024.0),
            );
            Some(per_layer)
        } else {
            None
        }
    }

    pub fn resume(&self) {
        if let Some(m) = &self._host_mirror {
            m.resume();
        }
    }

    pub fn top_up(&self) {
        if let Some(m) = &self._host_mirror {
            em::host_mirror_top_up(m, self.tag);
        }
    }

    pub fn pool(&self) -> Option<Arc<ZcPool>> {
        self.zc_pool.clone()
    }

    pub fn placement(&self) -> Option<PlacementProbe> {
        self.placement.clone()
    }

    pub fn guard(&self) -> Option<&OffloadPinCacheGuard> {
        self._host_mirror.as_ref()
    }

    pub fn progress(&self) -> Option<(usize, usize)> {
        self._host_mirror.as_ref().map(|m| m.progress())
    }

    pub fn mirror_budget(&self) -> Option<u64> {
        self.mirror_budget
    }

    pub fn has_mirror(&self) -> bool {
        self._host_mirror.is_some()
    }

    pub fn device(&self) -> Device {
        self.device
    }
}

pub trait MoeZeroCopyModel {
    fn zc_mirror(&self) -> &ZeroCopyMirror;

    fn placement_probe(&self) -> Option<PlacementProbe> {
        self.zc_mirror().placement()
    }

    fn resume_zc_mirror(&self) {
        self.zc_mirror().resume();
    }

    fn top_up_zc_mirror(&self) {
        self.zc_mirror().top_up();
    }
}
