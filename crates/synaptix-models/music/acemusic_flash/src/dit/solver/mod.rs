use synaptix_core::tensor::Tensor;

use crate::{config::FlowSampler, R};

pub fn euler_times(steps: usize, shift: f32) -> Vec<f32> {
    let mut times = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let u = 1.0 - (i as f32) / (steps as f32);
        let t = shift * u / (1.0 + (shift - 1.0) * u);
        times.push(t);
    }
    times
}

pub fn adams_bashforth_weights(nodes: &[f32], start: f32, end: f32) -> Vec<f32> {
    let middle = (start + end) * 0.5;
    let half = (start - end) * 0.5;
    let inv_sqrt3 = (3.0f32).sqrt().recip();
    let points = [middle - half * inv_sqrt3, middle + half * inv_sqrt3];

    let mut weights = Vec::with_capacity(nodes.len());
    for i in 0..nodes.len() {
        let mut acc = 0.0f32;
        for &x in &points {
            let mut val = 1.0f32;
            for (j, &node) in nodes.iter().enumerate() {
                if j != i {
                    val *= (x - node) / (nodes[i] - node);
                }
            }
            acc += val;
        }
        weights.push(acc * 0.5);
    }
    weights
}

pub fn flow_sample(
    sampler: FlowSampler,
    predict: &mut dyn FnMut(&Tensor, &Tensor, f32) -> R<Tensor>,
    noise: &Tensor,
    nfe: usize,
    shift: f32,
) -> R<Tensor> {
    match sampler {
        FlowSampler::Euler => euler_sample(predict, noise, &euler_times(nfe, shift)),
        FlowSampler::Ab3 => {
            let intervals = nfe.saturating_sub(1).max(1);
            ab3_sample(predict, noise, &euler_times(intervals, shift))
        }
    }
}

fn euler_sample(
    predict: &mut dyn FnMut(&Tensor, &Tensor, f32) -> R<Tensor>,
    noise: &Tensor,
    times: &[f32],
) -> R<Tensor> {
    let mut x0 = Tensor::zeros(noise.dims().to_vec(), noise.dtype(), noise.device())?;
    let mut eps = noise.clone();
    for i in 0..times.len() - 1 {
        let t = times[i];
        let v = predict(&x0, &eps, t)?;
        let state = x0.mul_scalar(1.0 - t)?.add(&eps.mul_scalar(t)?)?;
        x0 = state.sub(&v.mul_scalar(t)?)?;
        eps = state.add(&v.mul_scalar(1.0 - t)?)?;
    }
    Ok(x0)
}

fn ab3_sample(
    predict: &mut dyn FnMut(&Tensor, &Tensor, f32) -> R<Tensor>,
    noise: &Tensor,
    times: &[f32],
) -> R<Tensor> {
    let mut x0 = Tensor::zeros(noise.dims().to_vec(), noise.dtype(), noise.device())?;
    let mut eps = noise.clone();
    let mut history: Vec<(f32, Tensor)> = Vec::with_capacity(3);
    for i in 0..times.len() - 1 {
        let t = times[i];
        let step = t - times[i + 1];
        let state = x0.mul_scalar(1.0 - t)?.add(&eps.mul_scalar(t)?)?;
        let v = predict(&x0, &eps, t)?;
        history.insert(0, (t, v.clone()));
        if history.len() > 3 {
            history.truncate(3);
        }
        let increment = if i == 0 {
            let half_x0 = state.sub(&v.mul_scalar(t)?)?;
            let half_eps = state.add(&v.mul_scalar(1.0 - t)?)?;
            predict(&half_x0, &half_eps, t - step * 0.5)?
        } else {
            let nodes: Vec<f32> = history.iter().map(|(nt, _)| *nt).collect();
            let weights = adams_bashforth_weights(&nodes, t, t - step);
            let mut acc = history[0].1.mul_scalar(weights[0])?;
            for (w, (_, hv)) in weights.iter().zip(history.iter()).skip(1) {
                acc = acc.add(&hv.mul_scalar(*w)?)?;
            }
            acc
        };
        x0 = state.sub(&increment.mul_scalar(t)?)?;
        eps = state.add(&increment.mul_scalar(1.0 - t)?)?;
    }
    Ok(x0)
}
