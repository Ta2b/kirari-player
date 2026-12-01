mod kernel;

use cubecl::{Device, ir::features::MmaConfig, prelude::*};
use half::f16;
use std::{env, fs, path::Path};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [backend, input_path, weights_path, oracle_dir] = args.as_slice() else {
        return Err(
            "Usage : kirari-c64-cubecl cuda|rocm|vulkan|metal activations.f16 poids.bin sorties"
                .into(),
        );
    };
    let device = match backend.as_str() {
        "cuda" => Device::cuda(0),
        "rocm" => Device::rocm(0),
        "vulkan" => Device::vulkan(Default::default()),
        "metal" => Device::metal_msl(Default::default()),
        _ => return Err(format!("Moteur inconnu {backend}").into()),
    }?;
    let client = device.client();
    let elem = f16::cube_type();
    let supported = &client.features().matmul.cmma;
    let (m, n, k) = [(16, 16, 16), (16, 8, 16), (8, 16, 16), (8, 8, 8)]
        .into_iter()
        .find(|&(m, n, k)| {
            supported.contains(&MmaConfig {
                a_type: elem,
                b_type: elem,
                cd_type: elem,
                m,
                n,
                k,
            })
        })
        .ok_or_else(|| {
            format!("Aucune forme FP16 utilisable. Matrices déclarées : {supported:?}")
        })?;
    let lanes = client.properties().hardware.plane_size_max;
    println!(
        "Appareil {}. Forme {m}×{n}×{k}, sous-groupe {lanes}",
        client.name()
    );
    let image = fs::read(input_path)?;
    let weights = fs::read(weights_path)?;
    assert_eq!(image.len(), 960 * 540 * 64 * 2);
    assert_eq!(weights.len(), 64 * 576 * 2 + 64 * 4);
    let filters = client.create_from_slice(&weights[..64 * 576 * 2]);
    let bias = client.create_from_slice(&weights[64 * 576 * 2..]);
    for (width, height) in [(31u32, 17u32), (960, 540)] {
        let crop: Vec<u8> = image
            .chunks_exact(960 * 128)
            .take(height as usize)
            .flat_map(|row| row[..width as usize * 128].iter().copied())
            .collect();
        let pixels = crop.len() / 2;
        let input = client.create_from_slice(&crop);
        let output = client.create_from_slice(&vec![0xff; crop.len()]);
        let launch = || unsafe {
            kernel::convolution::launch(
                &client,
                CubeCount::Static(width.div_ceil(m), height, 64 / (4 * n)),
                CubeDim::new_1d(lanes * 4),
                BufferArg::from_raw_parts(input.clone(), pixels),
                BufferArg::from_raw_parts(filters.clone(), 64 * 576),
                BufferArg::from_raw_parts(bias.clone(), 64),
                BufferArg::from_raw_parts(output.clone(), pixels),
                width,
                height,
                m as usize,
                n as usize,
                k as usize,
            )
        };
        launch();
        let actual = client.read_one(output.clone())?;
        let expected =
            fs::read(Path::new(oracle_dir).join(format!("cuda-direct-{width}x{height}.f16")))?;
        assert_eq!(actual.len(), expected.len());
        let mismatch = actual
            .chunks_exact(2)
            .zip(expected.chunks_exact(2))
            .filter(|(a, b)| a != b)
            .count();
        println!("{width}×{height} : {mismatch}/{pixels} codes différents");
        if mismatch != 0 {
            return Err("Sortie différente du témoin CUDA".into());
        }
        if width == 31 {
            continue;
        }
        for _ in 0..12 {
            launch();
        }
        pollster::block_on(client.sync())?;
        for series in 1..=2 {
            let mut timings = Vec::new();
            for _ in 0..80 {
                let window = client.profile_start()?;
                launch();
                let result = client.profile_end(window)?;
                if timings.is_empty() {
                    println!("horloge {}", result.timing_method())
                }
                let ticks = pollster::block_on(result.resolve()).ok_or("Mesure vide")?;
                timings.push(ticks.duration().as_secs_f64() * 1e6);
            }
            timings.sort_by(f64::total_cmp);
            println!(
                "Série {series} médiane {:.2} µs, p95 {:.2} µs",
                (timings[39] + timings[40]) / 2.0,
                timings[75]
            );
        }
    }
    Ok(())
}
