#[cfg(feature = "vulkan")]
use burn::tensor::DeviceKind;
use burn::tensor::{DType, Device, FloatDType, IntDType, Tensor, TensorData};
use std::{env, fs, path::Path};

mod temporalfix {
    include!(concat!(env!("OUT_DIR"), "/model/temporalfix.rs"));
}
mod span {
    include!(concat!(env!("OUT_DIR"), "/model/span.rs"));
}
mod rife {
    include!(concat!(env!("OUT_DIR"), "/model/rife.rs"));
}

fn choose_device(backend: &str, physical: &[String]) -> Device {
    match backend {
        #[cfg(feature = "flex")]
        "flex" if physical.is_empty() => Device::flex(),
        #[cfg(feature = "vulkan")]
        "vulkan" if physical.len() == 4 && physical[0] == "--execute-vulkan" => {
            let index = physical[1].parse().expect("indice discret explicite");
            let device = Device::vulkan(DeviceKind::DiscreteGpu(index));
            let identity = device.identity().expect("identité GPU requise");
            assert!(
                identity
                    .name
                    .to_lowercase()
                    .contains(&physical[2].to_lowercase()),
                "GPU inattendu : {}",
                identity.name
            );
            let pci = identity
                .physical
                .as_ref()
                .and_then(|p| p.pci_address)
                .expect("PCI physique nécessaire, ne pas supposer l'identité GPU")
                .to_string();
            assert!(
                pci.eq_ignore_ascii_case(&physical[3]),
                "PCI inattendu : {pci}"
            );
            eprintln!(
                "device=vulkan name={} pci={} fingerprint={}",
                identity.name, pci, identity.fingerprint
            );
            device
        }
        _ => panic!("backend explicite, compilé, et identité physique requise pour Vulkan"),
    }
}

fn forward(case: &str, input: Tensor<4>, device: &Device) -> Tensor<4> {
    match case {
        "temporalfix" => temporalfix::Model::from_file(
            concat!(env!("OUT_DIR"), "/model/temporalfix.bpk"),
            device,
        )
        .forward(input),
        "span" => span::Model::from_file(concat!(env!("OUT_DIR"), "/model/span.bpk"), device)
            .forward(input),
        "rife" => rife::Model::from_file(concat!(env!("OUT_DIR"), "/model/rife.bpk"), device)
            .forward(input),
        _ => unreachable!(),
    }
}

fn main() {
    assert!(cfg!(target_endian = "little"), "ABI brute IEEE LE requise");
    let args: Vec<_> = env::args().skip(1).collect();
    assert!(
        args.len() >= 4,
        "usage : case backend input.f16 output.f16 [--execute-vulkan index name pci]"
    );
    let (input_shape, output_shape) = match args[0].as_str() {
        "temporalfix" => ([1, 26, 270, 480], [1, 11, 68, 120]),
        "span" => ([1, 64, 540, 960], [1, 64, 540, 960]),
        "rife" => ([1, 28, 384, 640], [1, 52, 192, 320]),
        _ => panic!("cas inconnu"),
    };
    let mut device = choose_device(&args[1], &args[4..]);
    assert!(
        device.supports_dtype(FloatDType::F16),
        "backend sans arithmétique FP16, aucun repli FP32"
    );
    device
        .configure((FloatDType::F16, IntDType::I32))
        .expect("dtypes de la session");
    let bytes = fs::read(Path::new(&args[2])).expect("entrée f16");
    assert_eq!(bytes.len(), input_shape.iter().product::<usize>() * 2);
    let data = TensorData::from_bytes_vec(bytes, input_shape, DType::F16);
    let tensor = Tensor::<4>::from_data(data, &device);
    let result = forward(&args[0], tensor, &device);
    assert_eq!(result.shape().dims::<4>(), output_shape);
    assert_eq!(result.device(), device, "sortie sur un autre backend");
    device.sync().expect("fin effective du bloc");
    let output = result.into_data();
    assert_eq!(output.dtype(), DType::F16, "sortie non FP16");
    assert_eq!(
        output.as_bytes().len(),
        output_shape.iter().product::<usize>() * 2
    );
    fs::write(Path::new(&args[3]), output.as_bytes()).expect("sortie f16");
    eprintln!(
        "case={} backend={} shape={:?} dtype=f16",
        args[0], args[1], output_shape
    );
}
