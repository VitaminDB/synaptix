use std::sync::{Arc, Mutex};

use once_cell::sync::OnceCell;

use crate::device::Device;
use crate::dtype::DType;
use crate::error::{Result, SynaptixError};
use crate::tensor::Tensor;
use crate::tensor::storage::Storage;

pub struct QuantWeight {
    packed: Mutex<Option<Arc<Storage>>>,
    /// Отдельный тензор масштабов — только у NVFP4/MXFP8. У одноблобных
    /// форматов (`DType::Sq`, `DType::Ggml`) шкалы лежат внутри блоков и
    /// здесь `None`.
    scales: Option<Arc<Storage>>,
    dtype: DType,
    n: usize,
    k: usize,
    device: Device,
    shuffled: OnceCell<Arc<Storage>>,
    /// Вес живёт в кэше экспертов MoE: его перемешанная копия должна лечь в
    /// пул экспертов, а не в default'ный рядом с резидентными весами — иначе
    /// вытеснение эксперта не возвращает драйверу ничего (см.
    /// `synaptix_core::device::cuda::experts_pool`).
    expert_pool: std::sync::atomic::AtomicBool,
    /// Общий множитель тензора (ModelOpt NVFP4 `weight_scale_2`): настоящий
    /// вес = деквант кодов · `global`. Коды и блочные шкалы лежат как в
    /// чекпойнте, множитель применяется к выходу умножения. 1 — нет множителя.
    global: f32,
}

impl QuantWeight {
    pub fn new(
        packed: Arc<Storage>,
        scales: Arc<Storage>,
        dtype: DType,
        n: usize,
        k: usize,
    ) -> Result<Self> {
        if !matches!(dtype, DType::NVFP4 | DType::MXFP6 | DType::MXFP8 | DType::Q8Row) {
            return Err(SynaptixError::Unsupported(
                "QuantWeight::new: с отдельными масштабами только NVFP4/MXFP8/Q8Row; одноблобные — new_block",
            ));
        }
        if packed.device() != scales.device() {
            return Err(SynaptixError::device_mismatch(
                packed.device(),
                scales.device(),
            ));
        }
        let device = packed.device();
        Ok(Self {
            packed: Mutex::new(Some(packed)),
            scales: Some(scales),
            dtype,
            n,
            k,
            device,
            shuffled: OnceCell::new(),
            expert_pool: std::sync::atomic::AtomicBool::new(false),
            global: 1.0,
        })
    }

    /// Одноблобный вес `[n, k]` (`DType::Sq`/`DType::Ggml`): `packed` —
    /// `n · row_bytes` байт подряд, байт в байт как в файле. Шкалы внутри
    /// блоков, отдельного тензора нет.
    pub fn new_block(packed: Arc<Storage>, dtype: DType, n: usize, k: usize) -> Result<Self> {
        if !dtype.is_block_quant() {
            return Err(SynaptixError::Unsupported(
                "QuantWeight::new_block: dtype должен быть одноблобным (Sq/Ggml)",
            ));
        }
        let rb = crate::quant::block_row_bytes(dtype, k)
            .ok_or(SynaptixError::Unsupported("QuantWeight::new_block: K не кратен блоку формата"))?;
        if packed.byte_len() != n * rb {
            return Err(SynaptixError::Unsupported(
                "QuantWeight::new_block: размер блоба не равен n · row_bytes",
            ));
        }
        let device = packed.device();
        Ok(Self {
            packed: Mutex::new(Some(packed)),
            scales: None,
            dtype,
            n,
            k,
            device,
            shuffled: OnceCell::new(),
            expert_pool: std::sync::atomic::AtomicBool::new(false),
            global: 1.0,
        })
    }

    /// Байт на строку `[k]` одноблобного веса.
    pub fn block_row_bytes(&self) -> Option<usize> {
        crate::quant::block_row_bytes(self.dtype, self.k)
    }

    /// Деквант в плотный тензор `[n, k]` типа `out_dt` (F16/BF16) на устройстве
    /// веса. Одноблобные форматы — через `Backend::block_dequant`; MXFP8 —
    /// через `mxfp8_dequant` (только F16); NVFP4 — через `nvfp4_dequant`
    /// (линейный packed, до перемешивания). Путь перекодировки форматов.
    pub fn dequantize(&self, out_dt: DType) -> Result<Tensor> {
        use crate::backend::registry;
        use crate::stream::Stream;
        use crate::tensor::layout::Layout;
        use crate::tensor::shape::Shape;

        if !matches!(out_dt, DType::F16 | DType::BF16) {
            return Err(SynaptixError::Unsupported("QuantWeight::dequantize: out_dt только F16/BF16"));
        }
        let packed = self
            .packed_arc()
            .ok_or(SynaptixError::Unsupported("QuantWeight::dequantize: packed освобождён"))?;
        let backend = registry::backend_for(self.device)?;
        let stream = Stream::default_for(self.device)?;
        let out_layout = Layout::contiguous(Shape::new(vec![self.n, self.k]), out_dt);
        let mut out = backend.alloc_uninit(out_dt.bytes_for_numel(self.n * self.k), self.device)?;
        match self.dtype {
            DType::Sq { .. } | DType::Ggml(_) => {
                backend.block_dequant(&packed, self.dtype, (&mut out, &out_layout), self.n, self.k, &stream)?;
            }
            DType::MXFP6 => {
                let scales = self.scales();
                let p_layout = Layout::contiguous(Shape::new(vec![self.n, self.k * 3 / 4]), DType::U8);
                let s_layout = Layout::contiguous(Shape::new(vec![self.n, self.k / 32]), DType::U8);
                backend.mxfp6_dequant((&packed, &p_layout), (scales, &s_layout), (&mut out, &out_layout), &stream)?;
            }
            DType::MXFP8 => {
                let scales = self.scales();
                let p_layout = Layout::contiguous(Shape::new(vec![self.n, self.k]), DType::MXFP8);
                let s_layout = Layout::contiguous(Shape::new(vec![self.n, self.k / 32]), DType::U8);
                backend.mxfp8_dequant((&packed, &p_layout), (scales, &s_layout), (&mut out, &out_layout), &stream)?;
            }
            DType::Q8Row => {
                let host = self.dequantize_host_f32()?;
                let bytes: Vec<u8> = if out_dt == DType::F16 {
                    host.iter().flat_map(|v| half::f16::from_f32(*v).to_le_bytes()).collect()
                } else {
                    host.iter().flat_map(|v| half::bf16::from_f32(*v).to_le_bytes()).collect()
                };
                out = backend.upload(&bytes, self.device)?;
            }
            DType::NVFP4 => {
                backend.nvfp4_dequant(&packed, self.scales(), (&mut out, &out_layout), self.n, self.k, &stream)?;
            }
            _ => return Err(SynaptixError::Unsupported("QuantWeight::dequantize: формат без пути деквантования")),
        }
        let t = Tensor::from_parts(Arc::new(out), out_layout);
        if self.has_global() {
            // Коды × множитель в F32: F16 без множителя мог насытиться.
            return t.to_dtype(DType::F32)?.mul_scalar(self.global)?.to_dtype(out_dt);
        }
        Ok(t)
    }

    /// Перемешанная раскладка NVFP4-веса (`[n, k/2]` байт) на хосте — та же,
    /// что строит ядро `nvfp4_w_repack`: тайлы 16 строк × 64 значения кладутся
    /// подряд (512 байт), внутри тайла — строка за строкой по 32 байта. Так
    /// эксперт можно держать в pinned-зеркале уже готовым к GEMV/GEMM и
    /// поднимать на карту одной DMA, без перепаковки на устройстве.
    /// Требует `n % 16 == 0`, `k % 64 == 0`, `dst.len() == src.len() == n·k/2`.
    pub fn q8row_host(&self) -> Result<(Vec<u8>, Vec<f32>)> {
        use crate::backend::registry;
        if self.dtype != DType::Q8Row {
            return Err(SynaptixError::Unsupported("q8row_host: формат не Q8Row"));
        }
        let packed = self.packed_arc().ok_or(SynaptixError::Unsupported("q8row_host: packed освобождён"))?;
        let backend = registry::backend_for(self.device)?;
        let p = backend.download(&packed)?;
        let s = backend.download(self.scales())?;
        Ok((p, crate::quant::q8row::scales_from_bytes(&s)))
    }

    pub fn dequantize_host_f32(&self) -> Result<Vec<f32>> {
        let (p, s) = self.q8row_host()?;
        let mut out = vec![0f32; self.n * self.k];
        for (r, (dst, src)) in out.chunks_mut(self.k).zip(p.chunks(self.k)).enumerate() {
            crate::quant::q8row::dequant_row(src, s[r], dst);
        }
        Ok(out)
    }

    pub fn nvfp4_repack_host(src: &[u8], dst: &mut [u8], n: usize, k: usize) -> Result<()> {
        if n % 16 != 0 || k % 64 != 0 || src.len() != n * k / 2 || dst.len() != src.len() {
            return Err(SynaptixError::Unsupported("nvfp4_repack_host: форма"));
        }
        let row_bytes = k / 2;
        let k_chunks = k / 64;
        for m_block in 0..n / 16 {
            for k_chunk in 0..k_chunks {
                let dst_base = m_block * k_chunks * 512 + k_chunk * 512;
                for row_in_block in 0..16 {
                    let row = m_block * 16 + row_in_block;
                    let s = row * row_bytes + k_chunk * 32;
                    let d = dst_base + row_in_block * 32;
                    dst[d..d + 32].copy_from_slice(&src[s..s + 32]);
                }
            }
        }
        Ok(())
    }

    /// Вес, от которого остались только перемешанные байты: так выглядит
    /// NVFP4 после первого умножения — `shuffled` построен, сырой packed
    /// освобождён. Устройство берём по scales: packed'а больше нет.
    pub fn from_shuffled(
        shuffled: Arc<Storage>,
        scales: Arc<Storage>,
        dtype: DType,
        n: usize,
        k: usize,
    ) -> Result<Self> {
        if dtype != DType::NVFP4 {
            return Err(SynaptixError::Unsupported(
                "QuantWeight::from_shuffled: перемешанная раскладка есть только у NVFP4",
            ));
        }
        if shuffled.device() != scales.device() {
            return Err(SynaptixError::device_mismatch(
                shuffled.device(),
                scales.device(),
            ));
        }
        let device = scales.device();
        let cell = OnceCell::new();
        let _ = cell.set(shuffled);
        Ok(Self {
            packed: Mutex::new(None),
            scales: Some(scales),
            dtype,
            n,
            k,
            device,
            shuffled: cell,
            expert_pool: std::sync::atomic::AtomicBool::new(false),
            global: 1.0,
        })
    }

    /// Пометить вес как эксперта MoE — см. поле `expert_pool`.
    /// Адрес весов на устройстве — по масштабам: они есть у любой схемы и
    /// живут рядом с `packed`, в том же slab'е арены экспертов.
    pub fn device_address(&self) -> Option<u64> {
        match &self.scales {
            Some(s) => s.device_address(),
            None => self.packed_arc().and_then(|p| p.device_address()),
        }
    }

    pub fn mark_expert_pool(&self) {
        self.expert_pool.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn is_expert_pool(&self) -> bool {
        self.expert_pool.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Гард пула под аллокации, которые принадлежат этому весу (перемешанная
    /// копия). `None` — вес не из кэша экспертов, пул выбирается как раньше.
    pub fn alloc_guard(&self) -> Option<crate::device::cuda::ExpertsAllocGuard> {
        self.is_expert_pool()
            .then(|| crate::device::cuda::ExpertsAllocGuard::for_device(self.device))
            .flatten()
    }

    pub fn from_tensors(packed: &Tensor, scales: &Tensor, n: usize, k: usize) -> Result<Self> {
        Self::new(
            packed.storage_arc(),
            scales.storage_arc(),
            packed.dtype(),
            n,
            k,
        )
    }

    pub fn packed_arc(&self) -> Option<Arc<Storage>> {
        self.packed.lock().unwrap().clone()
    }

    /// Вторая ручка на те же упакованные данные (Arc'ы разделяются, копий в
    /// памяти нет). Нужна связанной голове `lm_head`, когда эмбеддинг уже
    /// упакован (GGUF, бандл с квантованным `embed_tokens`): gather и
    /// проекция читают один и тот же блоб. Перемешанная копия у каждой ручки
    /// своя (`ensure_shuffled`).
    pub fn share(&self) -> Result<Self> {
        let packed = self
            .packed_arc()
            .ok_or(SynaptixError::Unsupported("QuantWeight::share: упакованные данные уже освобождены"))?;
        Ok(Self {
            packed: Mutex::new(Some(packed)),
            scales: self.scales.clone(),
            dtype: self.dtype,
            n: self.n,
            k: self.k,
            device: self.device,
            shuffled: OnceCell::new(),
            expert_pool: std::sync::atomic::AtomicBool::new(self.expert_pool.load(std::sync::atomic::Ordering::Relaxed)),
            global: self.global,
        })
    }

    /// Вес с общим множителем выхода (см. поле `global`).
    pub fn with_global(mut self, global: f32) -> Self {
        self.global = global;
        self
    }

    /// Общий множитель выхода; 1 — нет.
    pub fn global(&self) -> f32 {
        self.global
    }

    /// Есть ли множитель, который умножение обязано применить.
    pub fn has_global(&self) -> bool {
        self.global != 1.0
    }

    pub fn release_packed(&self) {
        *self.packed.lock().unwrap() = None;
    }

    /// Тензор масштабов NVFP4/MXFP8. У одноблобных форматов масштабов нет —
    /// вызывать только в ветках `NVFP4`/`MXFP8` (см. [`Self::scales_opt`]).
    pub fn scales(&self) -> &Storage {
        self.scales
            .as_deref()
            .expect("QuantWeight::scales: у одноблобного формата нет отдельных масштабов")
    }

    pub fn scales_opt(&self) -> Option<&Storage> {
        self.scales.as_deref()
    }

    pub fn embed_gather(&self, ids: &Tensor) -> Result<Tensor> {
        use crate::backend::registry;
        use crate::stream::Stream;
        use crate::tensor::layout::Layout;
        use crate::tensor::shape::Shape;

        // NVFP4 может прийти уже перемешанным (зеркало бандла в pinned-RAM):
        // тогда gather читает тайловую раскладку `shuffled`.
        let shuffled_only = self.dtype == DType::NVFP4 && self.packed_arc().is_none() && self.shuffled.get().is_some();
        let packed = match self.packed_arc() {
            Some(p) => p,
            None if shuffled_only => self.shuffled_arc().expect("проверено выше"),
            None => return Err(SynaptixError::Unsupported("QuantWeight::embed_gather: packed освобождён")),
        };
        let ids_c = if ids.is_contiguous() { ids.clone() } else { ids.contiguous()? };
        let n = ids_c.numel();
        if self.dtype == DType::Q8Row {
            let idx: Vec<u32> = ids_c.to_dtype(DType::U32)?.to_device(Device::Cpu)?.flatten_all()?.to_vec1::<u32>()?;
            let k = self.k;
            let mut out = vec![half::f16::ZERO; n * k];
            let mut row = vec![0f32; k];
            let mut fill = |p: &[u8], sc: &[u8]| {
                for (i, &id) in idx.iter().enumerate() {
                    let r = (id as usize).min(self.n.saturating_sub(1));
                    let scale = f32::from_le_bytes([sc[r * 4], sc[r * 4 + 1], sc[r * 4 + 2], sc[r * 4 + 3]]);
                    crate::quant::q8row::dequant_row(&p[r * k..(r + 1) * k], scale, &mut row);
                    for (d, v) in out[i * k..(i + 1) * k].iter_mut().zip(&row) {
                        *d = half::f16::from_f32(*v);
                    }
                }
            };
            match (packed.as_cpu(), self.scales().as_cpu()) {
                (Some(p), Some(sc)) => fill(p.as_bytes(), sc.as_bytes()),
                _ => {
                    let (p, sc) = self.q8row_host()?;
                    fill(&p, &crate::quant::q8row::scales_to_bytes(&sc));
                }
            }
            return Tensor::from_vec(out, vec![n, k], self.device);
        }
        let out_layout = Layout::contiguous(Shape::new(vec![n, self.k]), DType::F16);
        let backend = registry::backend_for(self.device)?;
        let mut storage =
            backend.alloc_uninit(DType::F16.bytes_for_numel(n * self.k), self.device)?;
        let stream = Stream::default_for(self.device)?;
        if matches!(self.dtype, DType::Sq { .. } | DType::Ggml(_)) {
            // Одноблобный формат (GGUF / SQ): одно ядро читает строки
            // таблицы по индексам и деквантует их в F16 `[n, k]`.
            backend.block_gather_dequant(
                &packed,
                self.dtype,
                (&ids_c.storage, &ids_c.layout),
                (&mut storage, &out_layout),
                self.n,
                self.k,
                &stream,
            )?;
            return Ok(Tensor::from_parts(Arc::new(storage), out_layout));
        }
        if self.dtype == DType::NVFP4 {
            let ids_u = if ids_c.dtype() == DType::U32 { ids_c } else { ids_c.to_dtype(DType::U32)? };
            backend.embed_gather_nvfp4(
                &packed,
                self.scales(),
                (&ids_u.storage, &ids_u.layout),
                (&mut storage, &out_layout),
                self.n,
                self.k,
                self.global,
                shuffled_only,
                &stream,
            )?;
            return Ok(Tensor::from_parts(Arc::new(storage), out_layout));
        }
        if self.dtype != DType::MXFP8 {
            return Err(SynaptixError::Unsupported(
                "QuantWeight::embed_gather: поддержаны NVFP4, MXFP8 и одноблобные форматы",
            ));
        }
        if self.has_global() {
            return Err(SynaptixError::Unsupported("QuantWeight::embed_gather: MXFP8 с общим множителем"));
        }
        backend.embed_gather_mxfp8(
            &packed,
            self.scales(),
            (&ids_c.storage, &ids_c.layout),
            (&mut storage, &out_layout),
            self.n,
            self.k,
            &stream,
        )?;
        Ok(Tensor::from_parts(Arc::new(storage), out_layout))
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn n(&self) -> usize {
        self.n
    }

    pub fn k(&self) -> usize {
        self.k
    }

    pub fn device(&self) -> Device {
        self.device
    }

    /// Перенос веса на `dev` (host-stream квант-весов: квантуем 1× на GPU →
    /// храним на CPU → стримим обратно по требованию). Байты не меняются →
    /// bit-identical с резидентным квантом.
    ///
    /// Везём ту копию, которая у веса осталась. У NVFP4 первое же умножение
    /// строит перемешанную копию и освобождает сырой packed
    /// ([`Self::release_packed`]) — с этого момента вес это и есть `shuffled`,
    /// и переносить надо его: раскладка перемешивания от устройства не
    /// зависит, а обратный repack из неё не собрать. Пока packed на месте,
    /// едет packed, а перемешанная копия пере-строится на новом устройстве
    /// первым умножением.
    pub fn to_device(&self, dev: Device) -> Result<Self> {
        let same_device = self.device == dev;
        self.preshuffle_host_for(dev)?;
        let moved = |s: &Arc<Storage>| -> Result<Arc<Storage>> {
            if same_device {
                if crate::memory::host_mapped::vram_copy_enabled() {
                    if let Some(c) = crate::tensor::conversion::vram_copy_of_mapped(s)? {
                        return Ok(Arc::new(c));
                    }
                }
                Ok(s.clone())
            } else {
                Ok(Arc::new(crate::tensor::conversion::storage_to_device(s, dev)?))
            }
        };
        let scales = self.scales.as_ref().map(moved).transpose()?;
        let out = match (self.packed_arc(), self.shuffled.get(), scales) {
            (Some(packed), _, Some(scales)) => Self::new(moved(&packed)?, scales, self.dtype, self.n, self.k)?,
            (Some(packed), _, None) => Self::new_block(moved(&packed)?, self.dtype, self.n, self.k)?,
            (None, Some(shuffled), Some(scales)) => {
                Self::from_shuffled(moved(shuffled)?, scales, self.dtype, self.n, self.k)?
            }
            (None, Some(_), None) => {
                return Err(SynaptixError::Unsupported(
                    "QuantWeight::to_device: перемешанная копия без масштабов",
                ));
            }
            (None, None, _) => {
                return Err(SynaptixError::Unsupported(
                    "QuantWeight::to_device: у веса нет ни packed, ни shuffled",
                ));
            }
        };
        if self.is_expert_pool() {
            out.mark_expert_pool();
        }
        Ok(out)
    }

    /// Хостовый NVFP4-вес в линейной раскладке едет на карту с FP4-MMA:
    /// перемешать его один раз здесь, на хосте, и дальше хранить так. Иначе
    /// стримящийся блок (оффлоад модели) на КАЖДОМ подвозе выделял бы на
    /// карте вторую копию под перемешивание и гонял repack — лишняя память
    /// посреди хода и лишнее время на каждом токене.
    fn preshuffle_host_for(&self, dev: Device) -> Result<()> {
        if self.dtype != DType::NVFP4
            || !self.device.is_cpu()
            || !matches!(dev, Device::Cuda(_))
            || self.shuffled.get().is_some()
            || self.n % 16 != 0
            || self.k % 64 != 0
        {
            return Ok(());
        }
        if !crate::backend::registry::backend_for(dev).is_ok_and(|b| b.quant_native(DType::NVFP4, dev)) {
            return Ok(());
        }
        let Some(packed) = self.packed_arc() else { return Ok(()) };
        let Some(src) = packed.as_cpu() else { return Ok(()) };
        let mut dst = vec![0u8; src.byte_len()];
        Self::nvfp4_repack_host(src.as_bytes(), &mut dst, self.n, self.k)?;
        let _ = self.shuffled.set(Arc::new(Storage::Cpu(crate::tensor::storage::CpuBuf::from_vec(dst))));
        self.release_packed();
        Ok(())
    }

    /// Посчитать сразу несколько NVFP4-GEMV одним запуском: `out[e]` = `W_e ·
    /// x_e`. Веса обязаны быть одной формы и уже иметь перемешанную копию —
    /// её строит первое обычное умножение, поэтому первый вызов эксперта
    /// идёт привычным путём, а батч подхватывает готовое.
    /// Построить перемешанную копию заранее и освободить исходную. Без этого
    /// её строит первое умножение — и до тех пор вес не годится для батча.
    pub fn ensure_shuffled(&self) -> Result<()> {
        use crate::backend::registry;
        use crate::stream::Stream;

        if self.dtype != DType::NVFP4 {
            return Err(SynaptixError::Unsupported("ensure_shuffled: только NVFP4"));
        }
        if self.shuffled.get().is_some() {
            return Ok(());
        }
        let backend = registry::backend_for(self.device)?;
        // Перемешанная раскладка нужна только FP4-MMA ядрам; без них вес
        // читает деквант-обход из линейного `packed` — копию не строим и
        // исходник не освобождаем. `shuffled()` остаётся `None`, батчевые
        // пути MoE это проверяют.
        if !backend.quant_native(DType::NVFP4, self.device) {
            return Ok(());
        }
        let packed = self
            .packed_arc()
            .ok_or(SynaptixError::Unsupported("ensure_shuffled: packed освобождён"))?;
        let stream = Stream::default_for(self.device)?;
        // Только данные: repack пишет N·K/2 байт, масштабы остаются в
        // `scales`. `bytes_for_numel` считает и их — лишняя девятая часть
        // каждого NVFP4-веса (1 ГБ у Qwen3.8-27B) лежала на карте пустой.
        let bytes = self.n * self.k / 2;
        // Перемешанная копия — это вес, а не активация: в общем пуле она дробит
        // free-list, из которого потом нечем выделить крупный буфер. У эксперта
        // MoE пул свой — он вытесняется вместе с ним.
        let _expert_pool = self.alloc_guard();
        let _weights_pool = crate::device::cuda::WeightsAllocGuard::new();
        let mut out = backend.alloc_zeros(bytes, self.device)?;
        backend.nvfp4_repack(&packed, &mut out, self.n, self.k, &stream)?;
        let _ = self.shuffled.set(std::sync::Arc::new(out));
        self.release_packed();
        Ok(())
    }

    /// Групповой GEMM экспертов на префилле: `x_packed`/`x_scales` — один
    /// квантованный буфер `[rows_total, k]` (см. `nvfp4_quantize_act`), строки
    /// эксперта `weights[g]` — сегмент `[row_off[g], row_off[g]+rows[g])`,
    /// кратный 128. Выход `[rows_total, n]` в `out_dt`; строки вне сегментов
    /// не пишутся.
    pub fn gemm_grouped(
        weights: &[&QuantWeight],
        x_packed: &Tensor,
        x_scales: &Tensor,
        row_off: &[u32],
        rows: &[u32],
        rows_total: usize,
        out_dt: DType,
    ) -> Result<Tensor> {
        use crate::backend::registry;
        use crate::stream::Stream;
        use crate::tensor::layout::Layout;
        use crate::tensor::shape::Shape;

        reject_globals(weights, "gemm_grouped: вес с общим множителем не поддержан")?;
        if weights.is_empty() || weights.len() != row_off.len() || weights.len() != rows.len() {
            return Err(SynaptixError::Unsupported("gemm_grouped: пустой или неровный батч"));
        }
        let first = weights[0];
        if first.dtype != DType::NVFP4 {
            return Err(SynaptixError::Unsupported("gemm_grouped: только NVFP4"));
        }
        let (n, k, device) = (first.n, first.k, first.device);
        let mut w_shuf: Vec<&Storage> = Vec::with_capacity(weights.len());
        let mut w_scales: Vec<&Storage> = Vec::with_capacity(weights.len());
        for w in weights {
            if w.n != n || w.k != k || w.device != device || w.dtype != DType::NVFP4 {
                return Err(SynaptixError::Unsupported("gemm_grouped: разнородные веса"));
            }
            let Some(shuf) = w.shuffled() else {
                return Err(SynaptixError::Unsupported("gemm_grouped: нет перемешанной копии"));
            };
            w_shuf.push(shuf);
            w_scales.push(w.scales());
        }
        let out_layout = Layout::contiguous(Shape::new(vec![rows_total, n]), out_dt);
        let backend = registry::backend_for(device)?;
        let mut storage = backend.alloc_uninit(out_dt.bytes_for_numel(rows_total * n), device)?;
        let stream = Stream::default_for(device)?;
        backend.nvfp4_gemm_grouped(
            &w_shuf,
            &w_scales,
            &x_packed.storage,
            &x_scales.storage,
            row_off,
            rows,
            (&mut storage, &out_layout),
            n,
            k,
            &stream,
        )?;
        Ok(Tensor::from_parts(std::sync::Arc::new(storage), out_layout))
    }

    pub fn gemv_batched(
        weights: &[&QuantWeight],
        acts: &[(&Tensor, &Tensor)],
        x_rows: &[usize],
    ) -> Result<Tensor> {
        reject_globals(weights, "gemv_batched: вес с общим множителем не поддержан")?;
        use crate::backend::registry;
        use crate::stream::Stream;
        use crate::tensor::layout::Layout;
        use crate::tensor::shape::Shape;

        if weights.is_empty() || weights.len() != acts.len() || weights.len() != x_rows.len() {
            return Err(SynaptixError::Unsupported("gemv_batched: пустой или неровный батч"));
        }
        let first = weights[0];
        if first.dtype != DType::NVFP4 {
            return Err(SynaptixError::Unsupported("gemv_batched: только NVFP4"));
        }
        let (n, k, device) = (first.n, first.k, first.device);
        let mut w_shuf: Vec<&Storage> = Vec::with_capacity(weights.len());
        let mut w_scales: Vec<&Storage> = Vec::with_capacity(weights.len());
        for w in weights {
            if w.n != n || w.k != k || w.device != device || w.dtype != DType::NVFP4 {
                return Err(SynaptixError::Unsupported("gemv_batched: разнородные веса"));
            }
            let Some(shuf) = w.shuffled() else {
                return Err(SynaptixError::Unsupported("gemv_batched: нет перемешанной копии"));
            };
            w_shuf.push(shuf);
            w_scales.push(w.scales());
        }
        let x_packed: Vec<&Storage> = acts.iter().map(|(p, _)| &p.storage as &Storage).collect();
        let x_scales: Vec<&Storage> = acts.iter().map(|(_, s)| &s.storage as &Storage).collect();

        let out_layout = Layout::contiguous(Shape::new(vec![weights.len(), n]), DType::F16);
        let backend = registry::backend_for(device)?;
        let mut storage = backend.alloc_uninit(DType::F16.bytes_for_numel(weights.len() * n), device)?;
        let stream = Stream::default_for(device)?;
        backend.nvfp4_gemv_batched(
            &w_shuf,
            &w_scales,
            &x_packed,
            &x_scales,
            x_rows,
            (&mut storage, &out_layout),
            n,
            k,
            &stream,
        )?;
        Ok(Tensor::from_parts(std::sync::Arc::new(storage), out_layout))
    }

    /// Батч GEMV любого квант-формата с плотной активацией: `out[e] = W_e ·
    /// x[rows[e]]`, `x` — `[r, k]` (F16/BF16, contiguous), выход `[E, n]` в
    /// dtype `x`. Портируемый путь MoE (без перемешанных копий и
    /// пред-квантованных активаций); веса одной формы и формата.
    pub fn gemv_batched_dense(weights: &[&QuantWeight], x: &Tensor, rows: &[usize]) -> Result<Tensor> {
        reject_globals(weights, "gemv_batched_dense: вес с общим множителем не поддержан")?;
        use crate::backend::registry;
        use crate::stream::Stream;
        use crate::tensor::layout::Layout;
        use crate::tensor::shape::Shape;

        if weights.is_empty() || weights.len() != rows.len() {
            return Err(SynaptixError::Unsupported("gemv_batched_dense: пустой или неровный батч"));
        }
        let first = weights[0];
        let (n, k, device, dtype) = (first.n, first.k, first.device, first.dtype);
        if x.rank() != 2 || x.dims()[1] != k || !x.is_contiguous() || x.device() != device {
            return Err(SynaptixError::Unsupported("gemv_batched_dense: активация не [r, k] contiguous на устройстве веса"));
        }
        if !matches!(x.dtype(), DType::F16 | DType::BF16) {
            return Err(SynaptixError::Unsupported("gemv_batched_dense: активация только F16/BF16"));
        }
        if rows.iter().any(|r| *r >= x.dims()[0]) {
            return Err(SynaptixError::Unsupported("gemv_batched_dense: строка активации вне буфера"));
        }
        let mut packed: Vec<Arc<Storage>> = Vec::with_capacity(weights.len());
        for w in weights {
            if w.n != n || w.k != k || w.device != device || w.dtype != dtype {
                return Err(SynaptixError::Unsupported("gemv_batched_dense: разнородные веса"));
            }
            packed.push(w.packed_arc().ok_or(SynaptixError::Unsupported("gemv_batched_dense: packed освобождён"))?);
        }
        let w_packed: Vec<&Storage> = packed.iter().map(|p| p.as_ref()).collect();
        let w_scales: Vec<Option<&Storage>> = weights.iter().map(|w| w.scales_opt()).collect();
        let out_layout = Layout::contiguous(Shape::new(vec![weights.len(), n]), x.dtype());
        let backend = registry::backend_for(device)?;
        let mut storage = backend.alloc_uninit(x.dtype().bytes_for_numel(weights.len() * n), device)?;
        let stream = Stream::default_for(device)?;
        backend.quant_gemv_batched(
            &w_packed,
            &w_scales,
            dtype,
            &x.storage,
            rows,
            (&mut storage, &out_layout),
            n,
            k,
            &stream,
        )?;
        Ok(Tensor::from_parts(Arc::new(storage), out_layout))
    }

    /// Адрес перемешанной копии и её масштабов на карте — из них строится
    /// таблица [`ExpertTable`].
    /// Адреса блоба веса и его масштабов на карте для групповых GEMM
    /// обучения: исходный блоб, а если его уже нет (NVFP4 оставляет только
    /// перемешанную копию) — перемешанный; `true` — перемешанная раскладка.
    /// Адреса годны, пока жив вес.
    pub fn blob_addrs(&self) -> Option<(u64, u64, bool)> {
        if !self.device.is_cuda() {
            return None;
        }
        if let Some(packed) = self.packed_arc() {
            let wa = storage_addr(&packed)?;
            let sa = match self.scales_opt() {
                Some(sc) => storage_addr(sc)?,
                None if matches!(self.dtype, DType::NVFP4 | DType::MXFP8) => return None,
                None => wa,
            };
            return Some((wa, sa, false));
        }
        if self.dtype == DType::NVFP4 {
            let (w, sc) = self.shuffled_addr()?;
            return Some((w, sc, true));
        }
        None
    }

    /// `x [m ≤ 4, K] f16 → [m, N] f16` без кванта активации (W4A16): деквант
    /// NVFP4 в регистрах по перемешанной копии, вес читается один раз на все
    /// строки. `Unsupported` — не NVFP4/не CUDA/нет перемешанной копии.
    pub fn gemv_a16(&self, x: &Tensor) -> Result<Tensor> {
        use crate::backend::registry;
        if self.dtype != DType::NVFP4 || !self.device.is_cuda() || x.dtype() != DType::F16 || x.rank() != 2 || x.dims()[1] != self.k {
            return Err(SynaptixError::Unsupported("gemv_a16: NVFP4 на CUDA и активация f16 [m, K]"));
        }
        let m = x.dims()[0];
        if m == 0 || m > 4 || self.k % 64 != 0 || self.n % 16 != 0 || m * self.k * 4 > 44 * 1024 {
            return Err(SynaptixError::Unsupported("gemv_a16: форма"));
        }
        self.ensure_shuffled()?;
        let (w, s) = self.shuffled_addr().ok_or(SynaptixError::Unsupported("gemv_a16: нет перемешанной копии"))?;
        let xc = if x.is_contiguous() { x.clone() } else { x.contiguous()? };
        let out = Tensor::empty_uninit(vec![m, self.n], DType::F16, self.device)?;
        let (xa, oa) = (
            xc.device_address().ok_or(SynaptixError::Unsupported("gemv_a16: x не на карте"))?,
            out.device_address().ok_or(SynaptixError::Unsupported("gemv_a16: out не на карте"))?,
        );
        registry::backend_for(self.device)?.nvfp4_gemv_a16(self.device, w, s, xa, oa, self.n, self.k, m)?;
        Ok(out)
    }

    pub fn shuffled_addr(&self) -> Option<(u64, u64)> {
        let shuf = self.shuffled()?;
        Some((storage_addr(shuf)?, storage_addr(self.scales_opt()?)?))
    }

    pub fn shuffled(&self) -> Option<&Storage> {
        self.shuffled.get().map(|s| s.as_ref())
    }

    pub(crate) fn shuffled_arc(&self) -> Option<Arc<Storage>> {
        self.shuffled.get().cloned()
    }

    pub(crate) fn scales_arc(&self) -> Option<Arc<Storage>> {
        self.scales.clone()
    }

    pub fn shuffled_or_try_init(
        &self,
        init: impl FnOnce() -> Result<Arc<Storage>>,
    ) -> Result<&Storage> {
        self.shuffled.get_or_try_init(init).map(|s| s.as_ref())
    }
}


/// Общие множители весов на выходе умножения `y [.., ΣN]`: `segs` —
/// `(ширина, множитель)` блоков подряд по последней оси. Один множитель на
/// всё — одно умножение; разные — по блокам.
pub(crate) fn apply_globals(y: Tensor, segs: &[(usize, f32)]) -> Result<Tensor> {
    let Some(&(_, g0)) = segs.first() else { return Ok(y) };
    if segs.iter().all(|&(_, g)| g == g0) {
        return if g0 == 1.0 { Ok(y) } else { y.mul_scalar(g0) };
    }
    let last = y.rank() - 1;
    let mut parts = Vec::with_capacity(segs.len());
    let mut off = 0usize;
    for &(n, g) in segs {
        let part = y.narrow(last, off, n)?;
        parts.push(if g == 1.0 { part.contiguous()? } else { part.mul_scalar(g)? });
        off += n;
    }
    let refs: Vec<&Tensor> = parts.iter().collect();
    Tensor::cat(&refs, last)
}

/// Ошибка для путей, которые общий множитель веса (ModelOpt NVFP4) не
/// применяют: молча посчитать без него значило бы выдать неверный результат.
pub(crate) fn reject_globals(weights: &[&QuantWeight], what: &'static str) -> Result<()> {
    if weights.iter().any(|w| w.has_global()) {
        return Err(SynaptixError::Unsupported(what));
    }
    Ok(())
}

fn storage_addr(st: &Storage) -> Option<u64> {
    st.device_address()
}

/// Стопка NVFP4-экспертов, адресуемая индексом НА КАРТЕ.
///
/// Таблица адресов перемешанных весов строится один раз (адреса стабильны:
/// копии живут столько же, сколько сама модель), а какой эксперт считать —
/// решает тензор индексов на устройстве. Нужна графовому декоду MoE: под
/// захватом CUDA-графа выбор не может проходить через хост.
pub struct ExpertTable {
    /// I64[E] — адреса перемешанных весов.
    w_table: Tensor,
    /// I64[E] — адреса масштабов весов.
    s_table: Tensor,
    n: usize,
    k: usize,
    count: usize,
    device: Device,
    /// `None` — NVFP4 по перемешанным копиям с квантованной активацией
    /// (FP4 MMA); `Some(dtype)` — портируемая таблица: исходные блобы любого
    /// квант-формата и плотная F16/BF16-активация.
    dense: Option<DType>,
    /// Портируемой таблице — держит блобы, чьи адреса в ней записаны.
    _keep: Vec<Arc<Storage>>,
}

impl ExpertTable {
    /// `None` — веса не NVFP4, разной формы либо без перемешанной копии
    /// (её строит `ensure_shuffled` на загрузке).
    pub fn build(weights: &[&QuantWeight]) -> Option<Self> {
        let first = weights.first()?;
        if weights.iter().any(|w| w.has_global()) {
            return None;
        }
        if first.dtype != DType::NVFP4 || !first.device.is_cuda() {
            return None;
        }
        let (n, k, device) = (first.n, first.k, first.device);
        let mut w = Vec::with_capacity(weights.len());
        let mut sc = Vec::with_capacity(weights.len());
        for it in weights {
            if it.n != n || it.k != k || it.device != device || it.dtype != DType::NVFP4 {
                return None;
            }
            let (wa, sa) = it.shuffled_addr()?;
            w.push(wa as i64);
            sc.push(sa as i64);
        }
        let count = weights.len();
        let w_table = Tensor::from_vec::<_, i64>(w, vec![count], device).ok()?;
        let s_table = Tensor::from_vec::<_, i64>(sc, vec![count], device).ok()?;
        Some(Self { w_table, s_table, n, k, count, device, dense: None, _keep: Vec::new() })
    }

    /// Таблица NVFP4 по готовым адресам перемешанных копий и масштабов
    /// (`[E]`, записи не поднятых экспертов — 0: ядро читает только строки
    /// выбранных индексов). Для кэша экспертов в RAM: адреса резидентов
    /// меняются с вытеснением, таблицу перестраивает вызывающий.
    pub fn from_addrs(n: usize, k: usize, device: Device, w: Vec<i64>, s: Vec<i64>) -> Option<Self> {
        if w.len() != s.len() || w.is_empty() || !device.is_cuda() {
            return None;
        }
        let count = w.len();
        let w_table = Tensor::from_vec::<_, i64>(w, vec![count], device).ok()?;
        let s_table = Tensor::from_vec::<_, i64>(s, vec![count], device).ok()?;
        Some(Self { w_table, s_table, n, k, count, device, dense: None, _keep: Vec::new() })
    }

    /// Портируемая таблица из готовых адресов блобов (`w` — по эксперту;
    /// у одноблобных форматов масштабы внутри блоба). Адреса могут указывать
    /// и на закреплённую RAM (единая адресация): ядро читает вес оттуда.
    pub fn from_addrs_dense(n: usize, k: usize, device: Device, dtype: DType, w: Vec<i64>) -> Option<Self> {
        if w.is_empty() || !device.is_cuda() || matches!(dtype, DType::NVFP4 | DType::MXFP8) {
            return None;
        }
        let count = w.len();
        let w_table = Tensor::from_vec::<_, i64>(w.clone(), vec![count], device).ok()?;
        let s_table = Tensor::from_vec::<_, i64>(w, vec![count], device).ok()?;
        Some(Self { w_table, s_table, n, k, count, device, dense: Some(dtype), _keep: Vec::new() })
    }

    /// Как [`Self::from_addrs_dense`], но с раздельными масштабами (NVFP4 —
    /// packed натуральный + тайловые E4M3, MXFP8 — packed + E8M0): `w[e]` и
    /// `s[e]` — адреса блобов эксперта `e` (карта или закреплённая RAM).
    pub fn from_addrs_dense_split(n: usize, k: usize, device: Device, dtype: DType, w: Vec<i64>, s: Vec<i64>) -> Option<Self> {
        if w.is_empty() || w.len() != s.len() || !device.is_cuda() || !matches!(dtype, DType::NVFP4 | DType::MXFP8) {
            return None;
        }
        let count = w.len();
        let w_table = Tensor::from_vec::<_, i64>(w, vec![count], device).ok()?;
        let s_table = Tensor::from_vec::<_, i64>(s, vec![count], device).ok()?;
        Some(Self { w_table, s_table, n, k, count, device, dense: Some(dtype), _keep: Vec::new() })
    }

    /// Портируемая таблица поверх готового тензора адресов I64[count]
    /// (у одноблобных форматов масштабы внутри блоба: s_table = w_table).
    pub fn from_tensor_dense(n: usize, k: usize, dtype: DType, table: Tensor) -> Option<Self> {
        if table.dtype() != DType::I64 || !table.device().is_cuda() {
            return None;
        }
        let count = table.numel();
        let device = table.device();
        Some(Self { w_table: table.clone(), s_table: table, n, k, count, device, dense: Some(dtype), _keep: Vec::new() })
    }

    /// Портируемая таблица поверх готовых тензоров адресов I64[count] с
    /// раздельными масштабами (NVFP4, MXFP8): `w` — packed в натуральной
    /// раскладке (выровнен на 16), `s` — масштабы своего эксперта (NVFP4 —
    /// тайловые E4M3, MXFP8 — E8M0 `[N, K/32]`). Адреса могут указывать и на
    /// закреплённую RAM. Для одноблобных форматов `s` игнорируется
    /// (= [`Self::from_tensor_dense`]).
    pub fn from_tensors_dense(n: usize, k: usize, dtype: DType, w: Tensor, s: Tensor) -> Option<Self> {
        if !matches!(dtype, DType::NVFP4 | DType::MXFP8) {
            return Self::from_tensor_dense(n, k, dtype, w);
        }
        if w.dtype() != DType::I64 || s.dtype() != DType::I64 || !w.device().is_cuda() || s.device() != w.device() || s.numel() != w.numel() {
            return None;
        }
        let count = w.numel();
        let device = w.device();
        Some(Self { w_table: w, s_table: s, n, k, count, device, dense: Some(dtype), _keep: Vec::new() })
    }

    /// Таблица NVFP4 из готовых тензоров адресов перемешанных весов и масштабов
    /// (`I64[E]`) — для zero-copy с нативным FP4 Tensor Core GEMV (`gemv_indexed`).
    pub fn from_tensors_nvfp4(n: usize, k: usize, w: Tensor, s: Tensor) -> Option<Self> {
        if w.dtype() != DType::I64 || s.dtype() != DType::I64 || !w.device().is_cuda() || s.device() != w.device() || s.numel() != w.numel() {
            return None;
        }
        let count = w.numel();
        let device = w.device();
        Some(Self { w_table: w, s_table: s, n, k, count, device, dense: None, _keep: Vec::new() })
    }

    /// Переписать адрес эксперта `i` в порядке default-стрима (ядра,
    /// поставленные раньше, видят прежний адрес).
    pub fn set_entry(&self, i: usize, addr: u64) -> Result<()> {
        if i >= self.count {
            return Err(SynaptixError::Unsupported("ExpertTable::set_entry: индекс вне таблицы"));
        }
        let Device::Cuda(ord) = self.device else {
            return Err(SynaptixError::Unsupported("ExpertTable::set_entry: не CUDA"));
        };
        for t in [&self.w_table, &self.s_table] {
            let base = t.storage.device_address().ok_or(SynaptixError::Unsupported("ExpertTable: нет адреса таблицы"))?;
            crate::device::cuda::write_u64_ordered(ord, base + 8 * i as u64, addr)?;
        }
        Ok(())
    }

    /// Портируемая таблица: веса любого квант-формата, который умеет    /// Портируемая таблица: веса любого квант-формата, который умеет
    /// `quant_gemv_indexed` (SQ, типы ggml, NVFP4/MXFP8 движка), считаются по
    /// исходным блобам с плотной активацией. Путь графового декода MoE на
    /// картах без FP4 MMA. `None` — формы/форматы разные или вес не на карте.
    pub fn build_dense(weights: &[&QuantWeight]) -> Option<Self> {
        let first = weights.first()?;
        if weights.iter().any(|w| w.has_global()) {
            return None;
        }
        if !first.device.is_cuda() || first.k % 32 != 0 {
            return None;
        }
        let (n, k, device, dtype) = (first.n, first.k, first.device, first.dtype);
        let mut w = Vec::with_capacity(weights.len());
        let mut sc = Vec::with_capacity(weights.len());
        let mut keep = Vec::with_capacity(weights.len());
        for it in weights {
            if it.n != n || it.k != k || it.device != device || it.dtype != dtype {
                return None;
            }
            let packed = it.packed_arc()?;
            let wa = storage_addr(&packed)?;
            let sa = match it.scales_opt() {
                Some(s) => storage_addr(s)?,
                None if matches!(dtype, DType::NVFP4 | DType::MXFP8) => return None,
                None => wa,
            };
            w.push(wa as i64);
            sc.push(sa as i64);
            keep.push(packed);
        }
        let count = weights.len();
        let w_table = Tensor::from_vec::<_, i64>(w, vec![count], device).ok()?;
        let s_table = Tensor::from_vec::<_, i64>(sc, vec![count], device).ok()?;
        Some(Self { w_table, s_table, n, k, count, device, dense: Some(dtype), _keep: keep })
    }

    /// Таблица плотных (неквантованных) экспертов: матрицы `[N, K]` в BF16
    /// или F16, у каждой своё хранилище со смещением 0. Индексный GEMV по
    /// ней — `gemv_indexed_dense(_acc)` (активация того же типа, что веса);
    /// группового GEMM у неё нет. `None` — формы/типы разные, не на карте,
    /// `K` не кратно 8 или вес — вид со смещением.
    pub fn build_plain(weights: &[&Tensor]) -> Option<Self> {
        let first = weights.first()?;
        let dtype = first.dtype();
        if !matches!(dtype, DType::BF16 | DType::F16) || !first.device().is_cuda() || first.rank() != 2 {
            return None;
        }
        let (n, k, device) = (first.dims()[0], first.dims()[1], first.device());
        if k % 8 != 0 {
            return None;
        }
        let mut w = Vec::with_capacity(weights.len());
        let mut keep = Vec::with_capacity(weights.len());
        for t in weights {
            if t.dtype() != dtype || t.dims() != [n, k] || t.device() != device || !t.is_contiguous() {
                return None;
            }
            let st = t.storage_arc();
            w.push(storage_addr(&st)? as i64);
            keep.push(st);
        }
        let count = weights.len();
        let w_table = Tensor::from_vec::<_, i64>(w.clone(), vec![count], device).ok()?;
        let s_table = Tensor::from_vec::<_, i64>(w, vec![count], device).ok()?;
        Some(Self { w_table, s_table, n, k, count, device, dense: Some(dtype), _keep: keep })
    }

    /// Таблица плотных BF16/F16-экспертов ([`Self::build_plain`]).
    pub fn is_plain(&self) -> bool {
        matches!(self.dense, Some(DType::BF16 | DType::F16))
    }

    /// Групповой GEMM портируемой таблицы (префилл MoE): `x` — `[R, K]`
    /// F16/BF16, строки отсортированы по экспертам, `segments` — `(эксперт,
    /// начало, конец)`. Выход `[R, N]` в dtype `x`; строки вне сегментов не
    /// пишутся.
    pub fn gemm_grouped_dense(&self, x: &Tensor, segments: &[(u32, u32, u32)]) -> Result<Tensor> {
        self.gemm_grouped_dense_rows(x, None, segments, false)
    }

    /// Как [`Self::gemm_grouped_dense`], но строка `r` берётся из
    /// `x[rows[r]]` (`rows` — U32 `[R]` на карте): сбор строк токенов по
    /// парам прямо в загрузке тайла, без копии `[R, K]`. `prefer_fp8` — FP8
    /// MMA с MXFP8-активацией там, где карта умеет (sm_89+).
    pub fn gemm_grouped_dense_rows(
        &self,
        x: &Tensor,
        rows: Option<&Tensor>,
        segments: &[(u32, u32, u32)],
        prefer_fp8: bool,
    ) -> Result<Tensor> {
        use crate::backend::registry;
        use crate::stream::Stream;
        use crate::tensor::layout::Layout;
        use crate::tensor::shape::Shape;

        let Some(dtype) = self.dense else {
            return Err(SynaptixError::Unsupported("gemm_grouped_dense: таблица NVFP4"));
        };
        if self.is_plain() {
            return Err(SynaptixError::Unsupported("gemm_grouped_dense: таблица плотных экспертов"));
        }
        if !matches!(x.dtype(), DType::F16 | DType::BF16) || x.rank() != 2 || x.dims()[1] != self.k {
            return Err(SynaptixError::Unsupported("gemm_grouped_dense: активация [R, K] F16/BF16"));
        }
        let rows_c = match rows {
            Some(t) if t.dtype() != DType::U32 => {
                return Err(SynaptixError::Unsupported("gemm_grouped_dense: индексы строк U32"));
            }
            Some(t) if t.is_contiguous() => Some(t.clone()),
            Some(t) => Some(t.contiguous()?),
            None => None,
        };
        let r = rows_c.as_ref().map_or(x.dims()[0], |t| t.numel());
        if segments.iter().any(|(_, _, t)| *t as usize > r) {
            return Err(SynaptixError::Unsupported("gemm_grouped_dense: сегмент за концом активации"));
        }
        let x_c = if x.is_contiguous() { x.clone() } else { x.contiguous()? };
        let out_layout = Layout::contiguous(Shape::new(vec![r, self.n]), x.dtype());
        let backend = registry::backend_for(self.device)?;
        let mut storage = backend.alloc_uninit(x.dtype().bytes_for_numel(r * self.n), self.device)?;
        let stream = Stream::default_for(self.device)?;
        backend.quant_gemm_grouped(
            &self.w_table.storage,
            &self.s_table.storage,
            dtype,
            segments,
            &x_c.storage,
            x_c.dims()[0],
            rows_c.as_ref().map(|t| &*t.storage),
            (&mut storage, &out_layout),
            self.n,
            self.k,
            self.count,
            prefer_fp8,
            &stream,
        )?;
        Ok(Tensor::from_parts(Arc::new(storage), out_layout))
    }

    /// Индексный GEMV портируемой таблицы с накоплением: `acc[N] += Σ_p
    /// w[p] · W_{idx[p]} · x[r_p]` (f32; `acc` обнулён заранее — у декода это
    /// делает ядро top-k роутера). `x` — `[r, K]` F16|BF16, `r_p = p` при
    /// `rows_per_pair`, иначе 0.
    pub fn gemv_indexed_dense_acc(
        &self,
        idx: &Tensor,
        x: &Tensor,
        rows_per_pair: bool,
        w: &Tensor,
        acc: &mut Tensor,
    ) -> Result<()> {
        use crate::backend::registry;
        use crate::stream::Stream;

        let Some(dtype) = self.dense else {
            return Err(SynaptixError::Unsupported("gemv_indexed_dense_acc: таблица NVFP4"));
        };
        let pairs = idx.numel();
        if idx.dtype() != DType::U32 || w.dtype() != DType::F32 || w.numel() != pairs {
            return Err(SynaptixError::Unsupported("gemv_indexed_dense_acc: idx U32[k], w F32[k]"));
        }
        if acc.dtype() != DType::F32 || acc.numel() != self.n || !acc.is_contiguous() {
            return Err(SynaptixError::Unsupported("gemv_indexed_dense_acc: acc F32[N] подряд"));
        }
        if !matches!(x.dtype(), DType::F16 | DType::BF16) || x.dims().last() != Some(&self.k) {
            return Err(SynaptixError::Unsupported("gemv_indexed_dense_acc: активация [r, K] F16/BF16"));
        }
        if rows_per_pair && x.numel() / self.k < pairs {
            return Err(SynaptixError::Unsupported("gemv_indexed_dense_acc: строк активации меньше пар"));
        }
        let x_c = if x.is_contiguous() { x.clone() } else { x.contiguous()? };
        let idx_c = if idx.is_contiguous() { idx.clone() } else { idx.contiguous()? };
        let w_c = if w.is_contiguous() { w.clone() } else { w.contiguous()? };
        let backend = registry::backend_for(self.device)?;
        let stream = Stream::default_for(self.device)?;
        let acc_st = Arc::get_mut(&mut acc.storage)
            .ok_or(SynaptixError::Unsupported("gemv_indexed_dense_acc: acc разделён"))?;
        backend.quant_gemv_indexed_acc(
            &self.w_table.storage,
            &self.s_table.storage,
            dtype,
            &idx_c.storage,
            &w_c.storage,
            (&x_c.storage, x_c.dtype()),
            acc_st,
            self.n,
            self.k,
            self.count,
            pairs,
            rows_per_pair,
            &stream,
        )
    }

    /// Портируемая ли таблица (активация плотная, а не NVFP4-пара).
    pub fn is_dense(&self) -> bool {
        self.dense.is_some()
    }

    /// `out[p] = W[idx[p]] · x[r_p]` портируемой таблицы: `x` — `[r, K]`
    /// F16/BF16, `r_p = p` при `rows_per_pair`, иначе 0. Выход в dtype `x`.
    pub fn gemv_indexed_dense(&self, idx: &Tensor, x: &Tensor, rows_per_pair: bool) -> Result<Tensor> {
        use crate::backend::registry;
        use crate::stream::Stream;
        use crate::tensor::layout::Layout;
        use crate::tensor::shape::Shape;

        let Some(dtype) = self.dense else {
            return Err(SynaptixError::Unsupported("gemv_indexed_dense: таблица NVFP4, нужен gemv_indexed"));
        };
        if idx.dtype() != DType::U32 {
            return Err(SynaptixError::Unsupported("gemv_indexed_dense: idx должен быть U32"));
        }
        if !matches!(x.dtype(), DType::F16 | DType::BF16) || x.dims().last() != Some(&self.k) {
            return Err(SynaptixError::Unsupported("gemv_indexed_dense: активация [r, K] F16/BF16"));
        }
        let pairs = idx.numel();
        let x_rows = x.numel() / self.k;
        if rows_per_pair && x_rows < pairs {
            return Err(SynaptixError::Unsupported("gemv_indexed_dense: строк активации меньше пар"));
        }
        let x_c = if x.is_contiguous() { x.clone() } else { x.contiguous()? };
        let idx_c = if idx.is_contiguous() { idx.clone() } else { idx.contiguous()? };
        let out_layout = Layout::contiguous(Shape::new(vec![pairs, self.n]), x.dtype());
        let backend = registry::backend_for(self.device)?;
        let mut storage = backend.alloc_uninit(x.dtype().bytes_for_numel(pairs * self.n), self.device)?;
        let stream = Stream::default_for(self.device)?;
        backend.quant_gemv_indexed(
            &self.w_table.storage,
            &self.s_table.storage,
            dtype,
            (&idx_c.storage, &idx_c.layout),
            &x_c.storage,
            (&mut storage, &out_layout),
            self.n,
            self.k,
            self.count,
            pairs,
            rows_per_pair,
            &stream,
        )?;
        Ok(Tensor::from_parts(Arc::new(storage), out_layout))
    }

    /// Слитый `gate_up + SiLU(gate)*up` портируемой таблицы (`IQ3_S-128`):
    /// `self.n == 2 * inter`, выход `[pairs, inter]` в dtype `x`.
    pub fn gemv_indexed_dense_swiglu(&self, idx: &Tensor, x: &Tensor, rows_per_pair: bool) -> Result<Tensor> {
        use crate::backend::registry;
        use crate::stream::Stream;
        use crate::tensor::layout::Layout;
        use crate::tensor::shape::Shape;

        let Some(dtype) = self.dense else {
            return Err(SynaptixError::Unsupported("gemv_indexed_dense_swiglu: таблица NVFP4"));
        };
        if self.n % 2 != 0 {
            return Err(SynaptixError::Unsupported("gemv_indexed_dense_swiglu: N должно быть чётным"));
        }
        if idx.dtype() != DType::U32 {
            return Err(SynaptixError::Unsupported("gemv_indexed_dense_swiglu: idx должен быть U32"));
        }
        if !matches!(x.dtype(), DType::F16 | DType::BF16) || x.dims().last() != Some(&self.k) {
            return Err(SynaptixError::Unsupported("gemv_indexed_dense_swiglu: активация [r, K] F16/BF16"));
        }
        let pairs = idx.numel();
        let x_rows = x.numel() / self.k;
        if rows_per_pair && x_rows < pairs {
            return Err(SynaptixError::Unsupported("gemv_indexed_dense_swiglu: строк активации меньше пар"));
        }
        let inter = self.n / 2;
        let x_c = if x.is_contiguous() { x.clone() } else { x.contiguous()? };
        let idx_c = if idx.is_contiguous() { idx.clone() } else { idx.contiguous()? };
        let out_layout = Layout::contiguous(Shape::new(vec![pairs, inter]), x.dtype());
        let backend = registry::backend_for(self.device)?;
        let mut storage = backend.alloc_uninit(x.dtype().bytes_for_numel(pairs * inter), self.device)?;
        let stream = Stream::default_for(self.device)?;
        backend.quant_gemv_indexed_swiglu(
            &self.w_table.storage,
            &self.s_table.storage,
            dtype,
            (&idx_c.storage, &idx_c.layout),
            (&x_c.storage, x_c.dtype()),
            (&mut storage, &out_layout),
            inter,
            self.k,
            self.count,
            pairs,
            rows_per_pair,
            &stream,
        )?;
        Ok(Tensor::from_parts(Arc::new(storage), out_layout))
    }

    pub fn gemv_indexed_dense_relu2c(&self, idx: &Tensor, x: &Tensor, rows_per_pair: bool, lim: f32) -> Result<Tensor> {
        use crate::backend::registry;
        use crate::stream::Stream;
        use crate::tensor::layout::Layout;
        use crate::tensor::shape::Shape;

        let Some(dtype) = self.dense else {
            return Err(SynaptixError::Unsupported("gemv_indexed_dense_relu2c: таблица NVFP4"));
        };
        if idx.dtype() != DType::U32 {
            return Err(SynaptixError::Unsupported("gemv_indexed_dense_relu2c: idx должен быть U32"));
        }
        if !matches!(x.dtype(), DType::F16 | DType::BF16) || x.dims().last() != Some(&self.k) {
            return Err(SynaptixError::Unsupported("gemv_indexed_dense_relu2c: активация [r, K] F16/BF16"));
        }
        let pairs = idx.numel();
        let x_rows = x.numel() / self.k;
        if rows_per_pair && x_rows < pairs {
            return Err(SynaptixError::Unsupported("gemv_indexed_dense_relu2c: строк активации меньше пар"));
        }
        let x_c = if x.is_contiguous() { x.clone() } else { x.contiguous()? };
        let idx_c = if idx.is_contiguous() { idx.clone() } else { idx.contiguous()? };
        let out_layout = Layout::contiguous(Shape::new(vec![pairs, self.n]), x.dtype());
        let backend = registry::backend_for(self.device)?;
        let mut storage = backend.alloc_uninit(x.dtype().bytes_for_numel(pairs * self.n), self.device)?;
        let stream = Stream::default_for(self.device)?;
        backend.quant_gemv_indexed_relu2c(
            &self.w_table.storage,
            &self.s_table.storage,
            dtype,
            (&idx_c.storage, &idx_c.layout),
            (&x_c.storage, x_c.dtype()),
            (&mut storage, &out_layout),
            self.n,
            self.k,
            self.count,
            pairs,
            rows_per_pair,
            lim,
            &stream,
        )?;
        Ok(Tensor::from_parts(Arc::new(storage), out_layout))
    }

    pub fn n(&self) -> usize {
        self.n
    }

    pub fn k(&self) -> usize {
        self.k
    }

    pub fn count(&self) -> usize {
        self.count
    }

    pub fn device(&self) -> Device {
        self.device
    }

    /// I64[E] адресов перемешанных весов.
    pub fn w_table_storage(&self) -> &Storage {
        &self.w_table.storage
    }

    /// I64[E] адресов масштабов.
    pub fn s_table_storage(&self) -> &Storage {
        &self.s_table.storage
    }

    /// Один GEMV на пару: `out[p] = W[idx[p]] · x`. Активация — ОДНА строка
    /// (декод), квантованная заранее; `idx` — U32 на устройстве.
    /// `rows_per_pair = false` — все пары читают строку 0 активации (первая
    /// проекция эксперта); `true` — пара `p` читает строку `p` (вторая
    /// проекция, где активация уже своя на пару).
    pub fn gemv_indexed(
        &self,
        idx: &Tensor,
        packed: &Tensor,
        scales: &Tensor,
        rows_per_pair: bool,
    ) -> Result<Tensor> {
        if self.is_dense() {
            return Err(SynaptixError::Unsupported("gemv_indexed: портируемая таблица, нужен gemv_indexed_dense"));
        }
        use crate::backend::registry;
        use crate::stream::Stream;
        use crate::tensor::layout::Layout;
        use crate::tensor::shape::Shape;

        if idx.dtype() != DType::U32 {
            return Err(SynaptixError::Unsupported("gemv_indexed: idx должен быть U32"));
        }
        let pairs = idx.numel();
        let out_layout = Layout::contiguous(Shape::new(vec![pairs, self.n]), DType::F16);
        let backend = registry::backend_for(self.device)?;
        let mut storage =
            backend.alloc_uninit(DType::F16.bytes_for_numel(pairs * self.n), self.device)?;
        let stream = Stream::default_for(self.device)?;
        let idx_c = if idx.is_contiguous() { idx.clone() } else { idx.contiguous()? };
        backend.nvfp4_gemv_indexed(
            &self.w_table.storage,
            &self.s_table.storage,
            (&idx_c.storage, &idx_c.layout),
            &packed.storage,
            &scales.storage,
            (&mut storage, &out_layout),
            self.n,
            self.k,
            self.count,
            pairs,
            rows_per_pair,
            &stream,
        )?;
        Ok(Tensor::from_parts(std::sync::Arc::new(storage), out_layout))
    }
}
