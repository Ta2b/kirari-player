//! Contrôle scalaire du corps partagé avec CubeCL. HWC, OIHW, opérandes promus exactement en FP32.
#[cfg(feature = "cube")]
use cubecl::prelude::*;

#[cfg_attr(feature = "cube", cube)]
fn conv_element(input: &[f32], weights: &[f32], bias: &[f32], shape: &[u32], i: usize) -> f32 {
    let width = shape[0] as usize;
    let height = shape[1] as usize;
    let cin = shape[2] as usize;
    let cout = shape[3] as usize;
    let kernel = shape[4] as usize;
    let pad = (kernel / 2) as i32;
    let co = i % cout;
    let x = i / cout % width;
    let y = i / (cout * width);
    let mut sum = 0.0f32;
    for ky in 0..kernel {
        let sy = y as i32 + ky as i32 - pad;
        if sy >= 0 && sy < height as i32 {
            for kx in 0..kernel {
                let sx = x as i32 + kx as i32 - pad;
                if sx >= 0 && sx < width as i32 {
                    let start = (sy as usize * width + sx as usize) * cin;
                    for ci in 0..cin {
                        let wi = ((co * cin + ci) * kernel + ky) * kernel + kx;
                        sum += input[start + ci] * weights[wi];
                    }
                }
            }
        }
    }
    sum + bias[co]
}

#[cfg(feature = "cube")]
#[cube(launch)]
pub fn conv(input: &[f32], weights: &[f32], bias: &[f32], shape: &[u32], output: &mut [f32]) {
    let i = ABSOLUTE_POS;
    let count = (shape[0] * shape[1] * shape[3]) as usize;
    if i < count {
        output[i] = conv_element(input, weights, bias, shape, i);
    }
}

#[cfg(not(feature = "cube"))]
fn main() -> std::io::Result<()> {
    use std::io::{self, Read, Write};

    let mut payload = Vec::new();
    io::stdin().read_to_end(&mut payload)?;
    assert!(payload.len() >= 20 && payload.len() % 4 == 0);
    let shape: Vec<u32> = payload[..20]
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect();
    let (w, h) = (shape[0] as usize, shape[1] as usize);
    let (cin, cout, k) = (shape[2] as usize, shape[3] as usize, shape[4] as usize);
    let elements: Vec<f32> = payload[20..]
        .chunks_exact(4)
        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
        .collect();
    let (input, rest) = elements.split_at(w * h * cin);
    let (weights, bias) = rest.split_at(cin * cout * k * k);
    assert_eq!(bias.len(), cout);
    let mut output = io::BufWriter::new(io::stdout().lock());
    for i in 0..w * h * cout {
        output.write_all(&conv_element(input, weights, bias, &shape, i).to_le_bytes())?;
    }
    output.flush()
}
