use synaptix_core::device::Device;

use crate::model::{GdpSnapshot, ModelCache};

use super::PipelineError;

pub struct Mistral5Session {
    pub cache: ModelCache,
    pub(crate) resume_at: Option<usize>,
    pub(crate) parked: bool,
    pub(crate) images: Vec<(usize, usize, u64)>,
    pub(crate) snap: Option<GdpSnapshot>,
}

impl Mistral5Session {
    pub(crate) fn new(cache: ModelCache) -> Self {
        Self { cache, resume_at: None, parked: false, images: Vec::new(), snap: None }
    }

    pub fn set_resume_at(&mut self, at: Option<usize>) {
        self.resume_at = at;
    }

    pub fn resume_at(&self) -> Option<usize> {
        self.resume_at
    }

    pub fn invalidate(&mut self) {
        self.cache.ids.clear();
        self.images.clear();
        self.snap = None;
    }

    pub fn is_parked(&self) -> bool {
        self.parked
    }

    pub fn park_to_host(&mut self) -> Result<usize, PipelineError> {
        if self.parked {
            return Ok(0);
        }
        let n = self.cache.device_bytes();
        self.cache.move_to(Device::Cpu)?;
        self.parked = true;
        Ok(n)
    }

    pub fn unpark_to(&mut self, device: Device) -> Result<usize, PipelineError> {
        if !self.parked {
            return Ok(0);
        }
        self.cache.move_to(device)?;
        self.parked = false;
        Ok(self.cache.device_bytes())
    }

    pub fn ctx_tokens(&self) -> usize {
        self.cache.max_seq
    }

    pub fn cached_tokens(&self) -> usize {
        self.cache.seq_len()
    }

    pub fn device_bytes(&self) -> usize {
        if self.parked { 0 } else { self.cache.device_bytes() }
    }

    pub fn reusable(&self, prompt_ids: &[u32]) -> usize {
        let ids = &self.cache.ids;
        if !ids.is_empty() && ids.len() < prompt_ids.len() && prompt_ids[..ids.len()] == ids[..] {
            return ids.len();
        }
        match &self.snap {
            Some(sn) if sn.len > 0 && sn.len <= ids.len() && sn.len < prompt_ids.len() && prompt_ids[..sn.len] == ids[..sn.len] => sn.len,
            _ => 0,
        }
    }
}
