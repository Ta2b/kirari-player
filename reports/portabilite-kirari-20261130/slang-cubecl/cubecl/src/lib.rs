//! Candidat CubeCL 0.11.4 : même ABI de données et même suite d'opérations que portable.slang.
#[cfg(feature = "cube")]
use cubecl::prelude::*;

#[cfg_attr(feature = "cube", cube)]
fn convolution(data: &[f32], shape: &[u32], i: usize) -> f32 {
    let width = shape[0] as usize;
    let height = shape[1] as usize;
    let channels = shape[2] as usize;
    let p = i / channels;
    let x = p % width;
    let y = p / width;
    let co = i % channels;
    let mut sum = data[shape[5] as usize + co];
    for ky in 0usize..3usize {
        let sy = y as i32 + ky as i32 - 1;
        if sy >= 0 && sy < height as i32 {
            for kx in 0usize..3usize {
                let sx = x as i32 + kx as i32 - 1;
                if sx >= 0 && sx < width as i32 {
                    for ci in 0usize..channels {
                        let w = ((co * channels + ci) * 3 + ky) * 3 + kx;
                        let j = (sy as usize * width + sx as usize) * channels + ci;
                        sum += data[j] * data[shape[4] as usize + w];
                    }
                }
            }
        }
    }
    sum
}

#[cfg_attr(feature = "cube", cube)]
fn bilinear(data: &[f32], shape: &[u32], i: usize) -> f32 {
    let width = shape[0] as usize;
    let height = shape[1] as usize;
    let channels = shape[2] as usize;
    let p = i / channels;
    let c = i % channels;
    let mut u = (p % width) as f32 + data[shape[3] as usize + 2 * p];
    let mut v = (p / width) as f32 + data[shape[3] as usize + 2 * p + 1];
    if u < 0.0 {
        u = 0.0;
    }
    if v < 0.0 {
        v = 0.0;
    }
    if u > (width - 1) as f32 {
        u = (width - 1) as f32;
    }
    if v > (height - 1) as f32 {
        v = (height - 1) as f32;
    }
    // Coordonnées positives après clamp : troncature = floor.
    let left = u as usize;
    let top = v as usize;
    let right = if left + 1 == width { left } else { left + 1 };
    let bottom = if top + 1 == height { top } else { top + 1 };
    let a = u - left as f32;
    let b = v - top as f32;
    let tl = data[(top * width + left) * channels + c];
    let tr = data[(top * width + right) * channels + c];
    let bl = data[(bottom * width + left) * channels + c];
    let br = data[(bottom * width + right) * channels + c];
    let t0 = tl + a * (tr - tl);
    let t1 = bl + a * (br - bl);
    t0 + b * (t1 - t0)
}

#[cfg_attr(feature = "cube", cube)]
fn fused_value(data: &[f32], shape: &[u32], i: usize) -> f32 {
    let a = convolution(data, shape, i);
    let w = bilinear(data, shape, i);
    let gate = data[shape[6] as usize + i / (shape[2] as usize)];
    let leaky = if a >= 0.0 { a } else { a * 0.125 };
    gate * w + (1.0 - gate) * leaky
}

#[cfg(not(feature = "cube"))]
pub fn evaluate_cpu(op: &str, data: &[f32], shape: &[u32]) -> Vec<f32> {
    let count = (shape[0] * shape[1] * shape[2]) as usize;
    let f = match op {
        "conv" => convolution,
        "warp" => bilinear,
        "fused" => fused_value,
        _ => panic!("Opérateur inconnu"),
    };
    (0..count).map(|i| f(data, shape, i)).collect()
}

#[cfg(feature = "cube")]
#[cube(launch)]
pub fn conv(data: &[f32], shape: &[u32], output: &mut [f32]) {
    let i = ABSOLUTE_POS;
    let count = (shape[0] * shape[1] * shape[2]) as usize;
    if i < count {
        output[i] = convolution(data, shape, i);
    }
}

#[cfg(feature = "cube")]
#[cube(launch)]
pub fn warp(data: &[f32], shape: &[u32], output: &mut [f32]) {
    let i = ABSOLUTE_POS;
    let count = (shape[0] * shape[1] * shape[2]) as usize;
    if i < count {
        output[i] = bilinear(data, shape, i);
    }
}

#[cfg(feature = "cube")]
#[cube(launch)]
pub fn fused(data: &[f32], shape: &[u32], output: &mut [f32]) {
    let i = ABSOLUTE_POS;
    let count = (shape[0] * shape[1] * shape[2]) as usize;
    if i < count {
        output[i] = fused_value(data, shape, i);
    }
}

#[cfg(feature = "cube")]
#[cube(launch)]
pub fn mix(data: &[f32], shape: &[u32], output: &mut [f32], conv: &[f32], warp: &[f32]) {
    let i = ABSOLUTE_POS;
    let count = (shape[0] * shape[1] * shape[2]) as usize;
    if i < count {
        let a = conv[i];
        let w = warp[i];
        let gate = data[shape[6] as usize + i / (shape[2] as usize)];
        let leaky = if a >= 0.0 { a } else { a * 0.125 };
        output[i] = gate * w + (1.0 - gate) * leaky;
    }
}
