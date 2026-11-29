//! Бесплатный N-граммный драфтер по контексту (suffix lookup, идея из Basalt / llama.cpp).
//!
//! Индексирует триграммы (3 токена) и длинные n-граммы (8 токенов) промпта и
//! сгенерированных токенов в хеш-таблице с 4 последними позициями на слот.
//! Когда хвост контекста совпадает с более ранним фрагментом (JSON-ключи, код,
//! повторяющиеся структуры, цитаты), предлагает до `max_k` следующих токенов
//! за ~0.01 мс на CPU без единого вызова GPU. Проверка основной моделью остаётся
//! математически точной (100 % без потерь качества).

const WAYS: usize = 4;
const LONG_ORDER: usize = 8;
const FIRST_CAP: usize = 1 << 14;
const MAX_CAP: usize = 1 << 18;

#[inline]
fn mix(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51afd7ed558ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ceb9fe1a85ec53);
    x ^ (x >> 33)
}

#[derive(Clone, Copy, Default)]
struct Slot {
    key: u64,
    pos: [u32; WAYS],
    n: u8,
}

impl Slot {
    #[inline]
    fn push(&mut self, end: u32) {
        for w in (1..WAYS).rev() {
            self.pos[w] = self.pos[w - 1];
        }
        self.pos[0] = end;
        if (self.n as usize) < WAYS {
            self.n += 1;
        }
    }
}

pub struct SuffixDrafter {
    min_match: usize,
    max_match: usize,
    hist: Vec<u32>,
    table: Vec<Slot>,
    long: Vec<Slot>,
    mask: usize,
    used: [usize; 2],
}

impl SuffixDrafter {
    pub fn new(min_match: usize, max_match: usize) -> Self {
        let min_match = min_match.max(3);
        let max_match = max_match.max(min_match);
        let cap = FIRST_CAP;
        Self {
            min_match,
            max_match,
            hist: Vec::with_capacity(4096),
            table: vec![Slot::default(); cap],
            long: vec![Slot::default(); cap],
            mask: cap - 1,
            used: [0, 0],
        }
    }

    pub fn from_prompt(prompt: &[u32]) -> Self {
        let mut d = Self::new(3, 32);
        // Индексируем хвост до 65536 токенов — этого хватает для повторов в
        // диалоге и занимает < 2 мс на CPU.
        let start = prompt.len().saturating_sub(65536);
        d.append(&prompt[start..]);
        d
    }

    #[inline]
    fn key_at(&self, end: usize) -> u64 {
        let a = self.hist[end - 2] as u64;
        let b = self.hist[end - 1] as u64;
        let c = self.hist[end] as u64;
        mix(a.wrapping_mul(0x9E3779B97F4A7C15) ^ mix(b.wrapping_add(0x632BE59BD9B4E019)) ^ (c << 1)) | 1
    }

    #[inline]
    fn long_key_at(&self, end: usize) -> u64 {
        let mut h = 0x9E3779B97F4A7C15u64;
        for i in 0..LONG_ORDER {
            h = mix(h ^ (self.hist[end - i] as u64)).wrapping_add(i as u64);
        }
        h | 1
    }

    fn grow(&mut self) {
        let next_cap = ((self.mask + 1) * 2).min(MAX_CAP);
        if next_cap == self.mask + 1 {
            return;
        }
        let old_t = std::mem::replace(&mut self.table, vec![Slot::default(); next_cap]);
        let old_l = std::mem::replace(&mut self.long, vec![Slot::default(); next_cap]);
        self.mask = next_cap - 1;
        self.used = [0, 0];
        for s in old_t {
            if s.key != 0 {
                if let Some(dst) = Self::find_slot(&mut self.table, self.mask, &mut self.used[0], s.key, true) {
                    *dst = s;
                }
            }
        }
        for s in old_l {
            if s.key != 0 {
                if let Some(dst) = Self::find_slot(&mut self.long, self.mask, &mut self.used[1], s.key, true) {
                    *dst = s;
                }
            }
        }
    }

    #[inline]
    fn find_slot<'a>(
        table: &'a mut [Slot],
        mask: usize,
        used: &mut usize,
        key: u64,
        insert: bool,
    ) -> Option<&'a mut Slot> {
        let mut i = (key as usize) & mask;
        for _ in 0..=mask {
            if table[i].key == key {
                return Some(&mut table[i]);
            }
            if table[i].key == 0 {
                if !insert {
                    return None;
                }
                table[i].key = key;
                *used += 1;
                return Some(&mut table[i]);
            }
            i = (i + 1) & mask;
        }
        None
    }

    #[inline]
    fn find_slot_ro<'a>(&self, table: &'a [Slot], key: u64) -> Option<&'a Slot> {
        let mut i = (key as usize) & self.mask;
        for _ in 0..=self.mask {
            let s = &table[i];
            if s.key == key {
                return Some(s);
            }
            if s.key == 0 {
                return None;
            }
            i = (i + 1) & self.mask;
        }
        None
    }

    pub fn append(&mut self, tokens: &[u32]) {
        for &tok in tokens {
            self.push(tok);
        }
    }

    pub fn push(&mut self, tok: u32) {
        self.hist.push(tok);
        let end = self.hist.len() - 1;
        if end < 2 {
            return;
        }
        if self.used[0].max(self.used[1]) * 2 >= self.mask + 1 && self.mask + 1 < MAX_CAP {
            self.grow();
        }
        let tk = self.key_at(end);
        if let Some(s) = Self::find_slot(&mut self.table, self.mask, &mut self.used[0], tk, true) {
            s.push(end as u32);
        }
        if end >= LONG_ORDER - 1 {
            let lk = self.long_key_at(end);
            if let Some(s) = Self::find_slot(&mut self.long, self.mask, &mut self.used[1], lk, true) {
                s.push(end as u32);
            }
        }
    }

    /// Предложить до `max_k` токенов продолжения и вернуть `(токены, длина_совпадения)`.
    pub fn propose(&self, max_k: usize) -> (Vec<u32>, usize) {
        let n = self.hist.len();
        if n < 4 || max_k == 0 {
            return (Vec::new(), 0);
        }
        let cur = n - 1;
        let long_slot = if n >= LONG_ORDER {
            self.find_slot_ro(&self.long, self.long_key_at(cur))
        } else {
            None
        };
        let tri_slot = self.find_slot_ro(&self.table, self.key_at(cur));

        let mut best_end = 0usize;
        let mut best_len = 0usize;
        for slot in [long_slot, tri_slot].into_iter().flatten() {
            for w in 0..(slot.n as usize) {
                let p = slot.pos[w] as usize;
                if p >= cur {
                    continue;
                }
                let mut len = 0usize;
                while len < self.max_match && len <= p && self.hist[p - len] == self.hist[cur - len] {
                    len += 1;
                }
                if len > best_len {
                    best_len = len;
                    best_end = p;
                }
            }
        }
        if best_len < self.min_match {
            return (Vec::new(), 0);
        }
        let mut out = Vec::with_capacity(max_k);
        let mut q = best_end + 1;
        while q <= cur && out.len() < max_k {
            out.push(self.hist[q]);
            q += 1;
        }
        (out, best_len)
    }
}
