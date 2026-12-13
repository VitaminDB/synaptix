use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use synaptix_core::{device::Device, dtype::DType, tensor::Tensor};

use crate::{
    config::{
        FlashConfig, FlowSampler, StageSampling, CONTEXT_FRAMES, HOP_FRAMES, SAMPLES_PER_FRAME,
        SAMPLE_RATE, WINDOW_FRAMES,
    },
    decoder::FlashAudioDecoder,
    dit::FlashDit,
    lm::{LmRequest, LoopedLm},
    loader::{read_file, Comp},
    prompt::PlanMetadata,
    FlashError, R,
};

pub struct FlashRequest {
    pub caption: String,
    pub lyrics: String,
    pub duration: Option<f64>,
    pub max_duration: Option<f64>,
    pub bpm: Option<f64>,
    pub keyscale: Option<String>,
    pub timesignature: Option<String>,
    pub use_abc: bool,
    pub seed: u64,
    pub steps: usize,
    pub sampler: FlowSampler,
    pub redo: usize,
    pub loop_depth: Option<usize>,
    pub full_context: bool,
    pub sampling: StageSampling,
}

impl Default for FlashRequest {
    fn default() -> Self {
        Self {
            caption: String::new(),
            lyrics: String::new(),
            duration: None,
            max_duration: None,
            bpm: None,
            keyscale: None,
            timesignature: None,
            use_abc: true,
            seed: 42,
            steps: 15,
            sampler: FlowSampler::Ab3,
            redo: 16,
            loop_depth: None,
            full_context: false,
            sampling: StageSampling::default(),
        }
    }
}

pub struct FlashOutput {
    pub pcm: Vec<f32>,
    pub sample_rate: u32,
    pub channels: u16,
    pub frames: usize,
    pub plan: String,
    pub metadata: PlanMetadata,
    pub abc: Option<String>,
    pub lm_seconds: f64,
    pub dit_seconds: f64,
    pub decode_seconds: f64,
}

struct LoadedModules {
    lm: LoopedLm,
    lm_depth: Option<usize>,
    dit: FlashDit,
    decoder: FlashAudioDecoder,
}

pub struct AceMusicFlash {
    bundle: PathBuf,
    device: Device,
    config: FlashConfig,
    compute_dtype: DType,
    loaded: Mutex<Option<LoadedModules>>,
}

impl AceMusicFlash {
    pub fn open(bundle: impl AsRef<Path>, device: Device) -> R<Self> {
        let bundle = bundle.as_ref().to_path_buf();
        let lm_json = read_file(&bundle, "lm/config.json")?;
        let loop_json = read_file(&bundle, "lm/loop/config.json")?;
        let drafter_json = read_file(&bundle, "drafter/config.json").ok();
        let dit_json = read_file(&bundle, "dit/config.json")?;
        let dec_json = read_file(&bundle, "decoder/config.json")?;
        let config = FlashConfig::parse(
            &lm_json,
            &loop_json,
            drafter_json.as_deref(),
            &dit_json,
            &dec_json,
        )?;
        let compute_dtype = if device.is_cuda() {
            DType::BF16
        } else {
            DType::F32
        };
        Ok(Self {
            bundle,
            device,
            config,
            compute_dtype,
            loaded: Mutex::new(None),
        })
    }

    pub fn config(&self) -> &FlashConfig {
        &self.config
    }

    fn load_lm(&self, depth_override: Option<usize>) -> R<LoopedLm> {
        let lm_tok = read_file(&self.bundle, "lm/tokenizer.json")?;
        let lm_comp = Comp::open(&self.bundle, "lm", self.device)?;
        let loop_comp = Comp::open(&self.bundle, "loop", self.device)?;
        let drafter_comp = self
            .config
            .drafter
            .as_ref()
            .and_then(|_| Comp::open(&self.bundle, "drafter", self.device).ok())
            .filter(|c| c.has("fc.weight"));
        let drafter_arg = drafter_comp
            .as_ref()
            .zip(self.config.drafter.as_ref());
        LoopedLm::load(
            &lm_comp,
            &loop_comp,
            drafter_arg,
            &self.config.lm,
            &self.config.loop_cfg,
            &lm_tok,
            depth_override,
            self.compute_dtype,
        )
    }

    pub fn generate(
        &self,
        req: &FlashRequest,
        on_progress: &mut dyn FnMut(&str, usize, usize) -> bool,
    ) -> R<FlashOutput> {
        let mut guard = self
            .loaded
            .lock()
            .map_err(|_| FlashError::Load("pipeline lock poisoned".into()))?;
        if guard.is_none() {
            let lm = self.load_lm(req.loop_depth)?;
            let dit_tok = read_file(&self.bundle, "dit/tokenizer/tokenizer.json")?;
            let dit_comp = Comp::open(&self.bundle, "dit", self.device)?;
            let dit = FlashDit::load(&dit_comp, &self.config.dit, &dit_tok, self.compute_dtype)?;
            let dec_dtype = if self.device.is_cuda() {
                DType::F16
            } else {
                DType::F32
            };
            let dec_comp = Comp::open(&self.bundle, "decoder", self.device)?;
            let decoder = FlashAudioDecoder::load(&dec_comp, &self.config.decoder, dec_dtype)?;
            *guard = Some(LoadedModules {
                lm,
                lm_depth: req.loop_depth,
                dit,
                decoder,
            });
        }
        let mods = guard.as_mut().unwrap();
        if mods.lm_depth != req.loop_depth {
            mods.lm = self.load_lm(req.loop_depth)?;
            mods.lm_depth = req.loop_depth;
        }

        let t0 = Instant::now();
        let lm_req = LmRequest {
            caption: req.caption.clone(),
            lyrics: req.lyrics.clone(),
            duration: req.duration,
            max_duration: req.max_duration,
            bpm: req.bpm,
            keyscale: req.keyscale.clone(),
            timesignature: req.timesignature.clone(),
            use_abc: req.use_abc,
            seed: req.seed,
            sampling: req.sampling.clone(),
        };
        let lm_out = mods.lm.generate(&lm_req, on_progress)?;
        let lm_seconds = t0.elapsed().as_secs_f64();

        let total_frames = lm_out.music_tokens.len();
        let t1 = Instant::now();
        let windows_latents: Vec<(usize, usize, usize, Tensor)> = {
            let dit = &mut mods.dit;
            let encoded = dit.encode_condition(&lm_out.condition)?;
            if req.full_context || total_frames <= WINDOW_FRAMES {
                let lat = dit.generate_window(
                    &lm_out.music_tokens,
                    &encoded,
                    None,
                    0,
                    req.steps,
                    req.sampler,
                    req.seed,
                    req.full_context,
                    &mut |i, n| on_progress("dit", i, n),
                )?;
                vec![(0, total_frames, 0, lat.to_device(Device::Cpu)?)]
            } else {
                let mut results = Vec::new();
                let mut prev_latent: Option<Tensor> = None;
                let mut produced = 0usize;
                let mut win_idx = 0usize;
                let total_wins = total_frames.div_ceil(HOP_FRAMES).max(1);
                while produced < total_frames {
                    let overlap = produced.min(CONTEXT_FRAMES);
                    let start = produced - overlap;
                    let target = if produced == 0 {
                        WINDOW_FRAMES
                    } else {
                        produced + HOP_FRAMES
                    };
                    let end = total_frames.min(target);
                    let redo = overlap.min(req.redo);
                    let ref_t = prev_latent.as_ref().map(|p| {
                        let plen = p.dims()[0];
                        p.narrow(0, plen - overlap, overlap)
                            .unwrap()
                            .contiguous()
                            .unwrap()
                            .to_device(self.device)
                            .unwrap()
                    });
                    let lat = dit.generate_window(
                        &lm_out.music_tokens[start..end],
                        &encoded,
                        ref_t.as_ref(),
                        redo,
                        req.steps,
                        req.sampler,
                        req.seed.wrapping_add(win_idx as u64),
                        false,
                        &mut |i, n| on_progress("dit", win_idx * n + i, total_wins * n),
                    )?;
                    let lat_cpu = lat.to_device(Device::Cpu)?;
                    prev_latent = Some(lat_cpu.clone());
                    results.push((start, end, overlap, lat_cpu));
                    produced = end;
                    win_idx += 1;
                }
                results
            }
        };
        let dit_seconds = t1.elapsed().as_secs_f64();

        let t2 = Instant::now();
        let decoder = &mods.decoder;

        let mut committed: Vec<[f32; 2]> = Vec::with_capacity(total_frames * SAMPLES_PER_FRAME);
        let mut pending: Vec<[f32; 2]> = Vec::new();
        let num_win = windows_latents.len();
        for (wi, (start, end, _overlap, lat)) in windows_latents.iter().enumerate() {
            let is_final = wi + 1 == num_win;
            let committed_len = committed.len();
            let win_origin = start * SAMPLES_PER_FRAME;
            let win_start_sample = committed_len.saturating_sub(win_origin);
            let mut cont = decoder.decode(lat, win_start_sample, &mut |c, n| {
                on_progress("decode", wi * n + c, num_win * n)
            })?;
            let fade = pending.len().min(cont.len());
            if fade > 0 {
                let denom = (fade.saturating_sub(1)).max(1) as f32;
                for i in 0..fade {
                    let w = (i as f32) / denom;
                    cont[i][0] = (1.0 - w) * pending[i][0] + w * cont[i][0];
                    cont[i][1] = (1.0 - w) * pending[i][1] + w * cont[i][1];
                }
            }
            let stable_frames = if is_final {
                *end
            } else {
                end.saturating_sub(CONTEXT_FRAMES)
            };
            let stable_end = stable_frames * SAMPLES_PER_FRAME;
            let count = cont.len().min(stable_end.saturating_sub(committed_len));
            committed.extend_from_slice(&cont[..count]);
            pending = cont[count..].to_vec();
        }
        committed.extend_from_slice(&pending);
        let decode_seconds = t2.elapsed().as_secs_f64();

        let mut interleaved = Vec::with_capacity(committed.len() * 2);
        for [l, r] in committed {
            interleaved.push(l);
            interleaved.push(r);
        }

        let _ = FlashError::Cancelled;
        Ok(FlashOutput {
            pcm: interleaved,
            sample_rate: SAMPLE_RATE,
            channels: 2,
            frames: total_frames,
            plan: lm_out.plan,
            metadata: lm_out.metadata,
            abc: lm_out.abc,
            lm_seconds,
            dit_seconds,
            decode_seconds,
        })
    }
}

pub fn wav_bytes(samples: &[f32], sample_rate: u32, channels: u16) -> Vec<u8> {
    let data_len = (samples.len() * 2) as u32;
    let mut w = Vec::with_capacity(44 + samples.len() * 2);
    w.extend_from_slice(b"RIFF");
    w.extend_from_slice(&(36 + data_len).to_le_bytes());
    w.extend_from_slice(b"WAVEfmt ");
    w.extend_from_slice(&16u32.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes());
    w.extend_from_slice(&channels.to_le_bytes());
    w.extend_from_slice(&sample_rate.to_le_bytes());
    w.extend_from_slice(&(sample_rate * channels as u32 * 2).to_le_bytes());
    w.extend_from_slice(&(channels * 2).to_le_bytes());
    w.extend_from_slice(&16u16.to_le_bytes());
    w.extend_from_slice(b"data");
    w.extend_from_slice(&data_len.to_le_bytes());
    for &x in samples {
        w.extend_from_slice(&((x.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    w
}
