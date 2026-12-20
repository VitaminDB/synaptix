use std::time::Instant;

use synaptix_core::device::Device;
use synaptix_llm_common::MoeZeroCopyModel;
use synaptix_llm_mistral5::{Mistral5LoadOptions, Mistral5ModelOptions, Mistral5Pipeline};

const SAMPLE_TEXT: &str = "<s>[INST]Explain how lock-free ring buffers work in Rust and show a compact Python prototype. Also explain in Russian why memory ordering Acquire/Release matters on ARM64.[/INST]A single-producer single-consumer ring buffer uses two atomic indices: head (written by the consumer) and tail (written by the producer).\n\n```python\nclass RingBuffer:\n    def __init__(self, cap: int):\n        self.buf = [None] * cap\n        self.head = 0\n        self.tail = 0\n\n    def push(self, x):\n        nxt = (self.tail + 1) % len(self.buf)\n        if nxt == self.head:\n            return False\n        self.buf[self.tail] = x\n        self.tail = nxt\n        return True\n```\n\nНа архитектуре ARM64 слабая модель памяти допускает переупорядочивание записей и чтений. Семантика Release при обновлении tail гарантирует, что запись элемента в буфер станет видима раньше нового индекса, а Acquire при чтении tail гарантирует, что потребитель увидит актуальные данные.";

fn log_softmax_f64(logits: &[f32]) -> (Vec<f64>, Vec<f64>) {
    let mut max_v = f64::NEG_INFINITY;
    for &x in logits {
        let v = x as f64;
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum = 0.0f64;
    for &x in logits {
        sum += ((x as f64) - max_v).exp();
    }
    let lse = max_v + sum.ln();
    let mut log_p = Vec::with_capacity(logits.len());
    let mut p = Vec::with_capacity(logits.len());
    for &x in logits {
        let lp = (x as f64) - lse;
        log_p.push(lp);
        p.push(lp.exp());
    }
    (log_p, p)
}

fn top_k_indices(logits: &[f32], k: usize) -> Vec<usize> {
    let mut best: Vec<(usize, f32)> = Vec::with_capacity(k + 1);
    for (i, &v) in logits.iter().enumerate() {
        if best.len() < k || v > best.last().unwrap().1 {
            best.push((i, v));
            best.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            if best.len() > k {
                best.pop();
            }
        }
    }
    best.into_iter().map(|(i, _)| i).collect()
}

fn collect_logits(
    model_path: &str,
    ids: &[u32],
    prefill_n: usize,
    decode_n: usize,
    quant_gdp_mxfp8: bool,
    quant_lm_head_mxfp8: bool,
) -> (Vec<Vec<f32>>, usize, f64) {
    let opts = Mistral5LoadOptions {
        max_seq: Some(4096),
        mtp_depth: Some(0),
        prefill_chunk: None,
        model: Mistral5ModelOptions {
            quant_gdp_mxfp8,
            quant_lm_head_mxfp8,
            dump_dir: None,
            topk_override: None,
        },
    };
    let pipe = Mistral5Pipeline::load_with_options(model_path, Device::Cuda(0), opts).expect("load");
    let mut sess = pipe.new_session(prefill_n + decode_n + 4).expect("session");
    let _ = pipe.prefill(&mut sess, &ids[..prefill_n], &mut |_| true).expect("prefill");
    let t0 = Instant::now();
    let mut out = Vec::with_capacity(decode_n);
    for &tok in &ids[prefill_n..prefill_n + decode_n] {
        let lg = pipe.model.decode_step_logits(tok, &mut sess.cache).expect("decode");
        let v = lg.flatten_all().and_then(|t| t.to_vec1::<f32>()).expect("to_vec1");
        out.push(v);
    }
    let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let zc_slots = pipe.zc_mirror().pool().map(|p| p.slots_per_layer()).unwrap_or(0);
    drop(sess);
    drop(pipe);
    let _ = synaptix_core::memory::cuda_pool::hard_trim_all_pools_device(0);
    (out, zc_slots, dt_ms)
}

fn compare_variant(name: &str, base: &[Vec<f32>], cand: &[Vec<f32>], zc_slots: usize, dt_ms: f64) {
    let n = base.len();
    let mut kl_sum = 0.0f64;
    let mut kl_max = 0.0f64;
    let mut top1_ok = 0usize;
    let mut top5_sum = 0.0f64;
    let mut max_top10_diff = 0.0f32;
    let mut worst: Vec<(usize, f64, usize, usize)> = Vec::new();
    for (step, (b, c)) in base.iter().zip(cand.iter()).enumerate() {
        let (lb, pb) = log_softmax_f64(b);
        let (lc, _) = log_softmax_f64(c);
        let mut kl = 0.0f64;
        for i in 0..b.len() {
            if pb[i] > 0.0 {
                kl += pb[i] * (lb[i] - lc[i]);
            }
        }
        kl_sum += kl;
        if kl > kl_max {
            kl_max = kl;
        }
        let tb = top_k_indices(b, 10);
        let tc = top_k_indices(c, 5);
        if tb[0] == tc[0] {
            top1_ok += 1;
        }
        worst.push((step, kl, tb[0], tc[0]));
        let overlap = tb[..5].iter().filter(|x| tc.contains(x)).count();
        top5_sum += overlap as f64 / 5.0;
        for &idx in &tb {
            let d = (b[idx] - c[idx]).abs();
            if d > max_top10_diff {
                max_top10_diff = d;
            }
        }
    }
    let mean_kl = kl_sum / n as f64;
    let top1_pct = 100.0 * top1_ok as f64 / n as f64;
    let top5_pct = 100.0 * top5_sum / n as f64;
    let pass = mean_kl <= 0.005 && top1_pct >= 97.0;
    println!(
        "{name:<18} | mean_kl={mean_kl:.6} max_kl={kl_max:.6} | top1={top1_pct:5.1}% ({top1_ok}/{n}) | top5={top5_pct:5.1}% | max_top10_d={max_top10_diff:.4} | slots={zc_slots} | decode={dt_ms:.0}ms | pass={pass}"
    );
    if !pass {
        worst.sort_by(|a, b| b.1.total_cmp(&a.1));
        for &(s, k, b0, c0) in worst.iter().take(3) {
            println!("  worst step {s:2}: kl={k:.6} base_top1={b0} cand_top1={c0}");
        }
    }
}

fn main() {
    synaptix_kernels_cpu::ensure_registered();
    synaptix_kernels_cuda::ensure_registered();
    let args: Vec<String> = std::env::args().collect();
    let model_path = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("/home/master/Storage/Нейросети/Модели/llm/mistral5-nano.syn");

    let tok_pipe = Mistral5Pipeline::load_with_options(
        model_path,
        Device::Cuda(0),
        Mistral5LoadOptions {
            max_seq: Some(4096),
            mtp_depth: Some(0),
            prefill_chunk: None,
            model: Mistral5ModelOptions {
                quant_gdp_mxfp8: false,
                quant_lm_head_mxfp8: false,
                dump_dir: None,
                topk_override: None,
            },
        },
    )
    .expect("load base");
    let ids = tok_pipe.encode(SAMPLE_TEXT).expect("encode");
    let prefill_n: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(16);
    let decode_n = 64usize.min(ids.len().saturating_sub(prefill_n));
    println!("prompt tokens={}, prefill={}, decode_steps={}", ids.len(), prefill_n, decode_n);

    let mut sess = tok_pipe.new_session(prefill_n + decode_n + 4).expect("session");
    let _ = tok_pipe.prefill(&mut sess, &ids[..prefill_n], &mut |_| true).expect("prefill");
    let t0 = Instant::now();
    let mut base = Vec::with_capacity(decode_n);
    for &tok in &ids[prefill_n..prefill_n + decode_n] {
        let lg = tok_pipe.model.decode_step_logits(tok, &mut sess.cache).expect("decode");
        let v = lg.flatten_all().and_then(|t| t.to_vec1::<f32>()).expect("to_vec1");
        base.push(v);
    }
    let base_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let base_slots = tok_pipe.zc_mirror().pool().map(|p| p.slots_per_layer()).unwrap_or(0);
    println!("baseline_bf16      | slots={base_slots} | decode={base_ms:.0}ms");
    drop(sess);
    drop(tok_pipe);
    let _ = synaptix_core::memory::cuda_pool::hard_trim_all_pools_device(0);

    for (name, q_gdp, q_lm) in [
        ("gdp_only", true, false),
        ("lm_head_only", false, true),
        ("gdp_and_lm_head", true, true),
    ] {
        let (cand, slots, ms) = collect_logits(model_path, &ids, prefill_n, decode_n, q_gdp, q_lm);
        compare_variant(name, &base, &cand, slots, ms);
    }
}
