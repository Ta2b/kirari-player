//! Mesure diagnostique du service hôte→synchro GPU, poids et données résidents.
use burn::tensor::{DType, Device, DeviceKind, FloatDType, IntDType, Tensor, TensorData};
use std::{env, fs, path::Path, time::Instant};

mod temporalfix {
    include!(concat!(env!("OUT_DIR"), "/model/temporalfix.rs"));
}
mod span {
    include!(concat!(env!("OUT_DIR"), "/model/span.rs"));
}
mod rife {
    include!(concat!(env!("OUT_DIR"), "/model/rife.rs"));
}

fn bytes(result: Tensor<4>, shape: [usize; 4], device: &Device) -> Vec<u8> {
    assert_eq!(result.shape().dims::<4>(), shape);
    assert_eq!(result.device(), *device, "sortie sur autre backend");
    device.sync().expect("fin du bloc");
    let data = result.into_data();
    assert_eq!(data.dtype(), DType::F16);
    assert_eq!(data.as_bytes().len(), shape.iter().product::<usize>() * 2);
    let raw = data.as_bytes().to_vec();
    assert!(raw.chunks_exact(2).all(|word| u16::from_le_bytes([word[0], word[1]]) & 0x7c00 != 0x7c00),
            "sortie non finie");
    raw
}

fn execute<F>(forward: F, input: Tensor<4>, shape: [usize; 4], device: &Device,
              expected: Option<&[u8]>, output: &Path, reps: usize)
where F: Fn(Tensor<4>) -> Tensor<4> {
    device.sync().expect("chargement des poids et entrée terminé");
    let first = bytes(forward(input.clone()), shape, device);
    if reps == 0 {
        fs::write(output, &first).expect("sortie qualification");
        return;
    }
    assert_eq!(Some(first.as_slice()), expected, "sortie différente du contrôle préalable");
    for _ in 0..3 {
        let result = forward(input.clone());
        device.sync().expect("warmup terminé");
        drop(result);
    }
    for i in 0..reps {
        let t0 = Instant::now();
        let result = forward(input.clone());
        device.sync().expect("fin effective");
        let us = t0.elapsed().as_secs_f64() * 1_000_000.0;
        println!("service_us,{i},{us:.6}");
        drop(result);
    }
    let after = bytes(forward(input), shape, device);
    assert_eq!(after, first, "sortie après série différente");
    fs::write(output, &after).expect("sortie après chronos");
}

fn main() {
    assert!(cfg!(target_endian = "little"));
    let args: Vec<_> = env::args().skip(1).collect();
    if args.len() == 1 && args[0] == "--help" {
        println!("CASE INPUT OUTPUT EXPECTED_OR_DASH REPS --execute-vulkan INDEX NAME PCI");
        return;
    }
    assert_eq!(args.len(), 9, "usage : CASE INPUT OUTPUT EXPECTED_OR_DASH REPS --execute-vulkan INDEX NAME PCI");
    assert_eq!(args[5], "--execute-vulkan", "autorisation GPU explicite requise");
    let reps: usize = args[4].parse().expect("répétitions");
    assert!(reps == 0 || reps == 10, "0 qualité, ou dix mesures exactes");
    assert_eq!(reps == 0, args[3] == "-", "contrôle préalable requis pour chrono");
    assert!(!Path::new(&args[2]).exists(), "sortie déjà présente");
    let (shape, output) = match args[0].as_str() {
        "temporalfix" => ([1, 26, 270, 480], [1, 11, 68, 120]),
        "span" => ([1, 64, 540, 960], [1, 64, 540, 960]),
        "rife" => ([1, 28, 384, 640], [1, 52, 192, 320]),
        _ => panic!("cas inconnu"),
    };
    let index = args[6].parse().expect("indice GPU explicite");
    let mut device = Device::vulkan(DeviceKind::DiscreteGpu(index));
    let identity = device.identity().expect("identité GPU requise");
    assert_eq!(identity.name, args[7], "GPU inattendu");
    let pci = identity.physical.as_ref().and_then(|p| p.pci_address)
        .expect("PCI physique requis").to_string();
    assert!(pci.eq_ignore_ascii_case(&args[8]), "PCI différent");
    eprintln!("device=vulkan name={} pci={} fingerprint={}", identity.name, pci, identity.fingerprint);
    assert!(device.supports_dtype(FloatDType::F16), "FP16 indisponible");
    device.configure((FloatDType::F16, IntDType::I32)).expect("dtypes session");
    let raw = fs::read(&args[1]).expect("entrée");
    assert_eq!(raw.len(), shape.iter().product::<usize>() * 2);
    let input = Tensor::<4>::from_data(TensorData::from_bytes_vec(raw, shape, DType::F16), &device);
    let expected = if reps == 0 { None } else { Some(fs::read(&args[3]).expect("contrôle préalable")) };
    let dst = Path::new(&args[2]);
    match args[0].as_str() {
        "temporalfix" => {
            let m = temporalfix::Model::from_file(concat!(env!("OUT_DIR"), "/model/temporalfix.bpk"), &device);
            execute(|x| m.forward(x), input, output, &device, expected.as_deref(), dst, reps);
        }
        "span" => {
            let m = span::Model::from_file(concat!(env!("OUT_DIR"), "/model/span.bpk"), &device);
            execute(|x| m.forward(x), input, output, &device, expected.as_deref(), dst, reps);
        }
        "rife" => {
            let m = rife::Model::from_file(concat!(env!("OUT_DIR"), "/model/rife.bpk"), &device);
            execute(|x| m.forward(x), input, output, &device, expected.as_deref(), dst, reps);
        }
        _ => unreachable!(),
    }
}
