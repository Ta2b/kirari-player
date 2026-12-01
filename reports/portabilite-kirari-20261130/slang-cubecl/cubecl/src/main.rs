//! Exécutable de qualification CubeCL Vulkan. Aucun chemin WGSL ni CPU de repli.
use cubecl::future::block_on;
use cubecl::prelude::*;
use cubecl::profile::TimingMethod;
use cubecl::server::Handle;
use cubecl_runtime::runtime::Runtime;
use cubecl_wgpu::{SpirvCompiler, WgpuBackend, WgpuDevice, WgpuDeviceKind, WgpuRuntime};
use kirari_portable_kernel_probe::{conv, fused, mix, warp};
use std::{env, fs, path::Path};

const OPS: [&str; 4] = ["conv", "warp", "fused", "split"];
const CHANNELS_MAX: usize = 64;
const COUNT_MAX: usize = 16_000_000;
const THREADS: u32 = 64;
const USAGE: &str = "Usage : cubecl_probe FIXTURE OUTPUT check|ITERATIONS [INDEX_GPU_DISCRET] [NOM_GPU_EXACT] [BATCH] [OP]";

fn matches_device(actual: &str, expected: Option<&str>) -> bool {
    match expected {
        Some(name) => !name.is_empty() && actual == name,
        None => actual.starts_with("NVIDIA ") && actual.contains(" RTX "),
    }
}

struct Fixture {
    data: Vec<u8>,
    shape: Vec<u8>,
    count: usize,
}

fn bytes_u32(bytes: &[u8]) -> Vec<u32> {
    assert_eq!(bytes.len() % 4, 0, "taille u32 non multiple de quatre");
    bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

impl Fixture {
    fn read(path: &Path) -> Self {
        let data = fs::read(path.join("input.f32")).unwrap();
        let shape = fs::read(path.join("shape.u32")).unwrap();
        let fields = bytes_u32(&shape);
        assert_eq!(fields.len(), 7);
        let nums: Vec<usize> = fields.iter().map(|&x| x as usize).collect();
        let (w, h, c) = (nums[0], nums[1], nums[2]);
        assert!(w > 0 && h > 0 && c > 0 && w <= 4096 && h <= 4096 && c <= CHANNELS_MAX);
        let pixels = w * h;
        let count = pixels * c;
        assert!(count <= COUNT_MAX);
        assert_eq!(
            nums[3..],
            [
                count,
                count + 2 * pixels,
                count + 2 * pixels + 9 * c * c,
                count + 2 * pixels + 9 * c * c + c
            ]
        );
        assert_eq!(data.len(), (nums[6] + pixels) * 4);
        Self { data, shape, count }
    }
}

fn geometry(count: usize) -> CubeCount {
    let total = (count as u32).div_ceil(THREADS);
    let gx = total.min(32768);
    CubeCount::Static(gx, total.div_ceil(gx), 1)
}

fn launch(
    op: &str,
    client: &Client,
    input: &Handle,
    shape: &Handle,
    output: &Handle,
    fixture: &Fixture,
) {
    let groups = geometry(fixture.count);
    let dim = CubeDim::new_1d(THREADS);
    // Ces longueurs dépendent des fichiers contrôlés par Fixture::read et de l'allocation exacte.
    let input = unsafe { BufferArg::from_raw_parts(input.clone(), fixture.data.len() / 4) };
    let shape = unsafe { BufferArg::from_raw_parts(shape.clone(), fixture.shape.len() / 4) };
    let output = unsafe { BufferArg::from_raw_parts(output.clone(), fixture.count) };
    match op {
        "conv" => conv::launch(client, groups, dim, input, shape, output),
        "warp" => warp::launch(client, groups, dim, input, shape, output),
        "fused" => fused::launch(client, groups, dim, input, shape, output),
        _ => unreachable!(),
    }
}

fn launch_sequence(
    op: &str,
    client: &Client,
    input: &Handle,
    shape: &Handle,
    output: &Handle,
    fixture: &Fixture,
    scratch: Option<(&Handle, &Handle)>,
    batch: usize,
) {
    for _ in 0..batch {
        if op != "split" {
            launch(op, client, input, shape, output, fixture);
            continue;
        }
        let (c, w) = scratch.expect("intermédiaires du split");
        launch("conv", client, input, shape, c, fixture);
        launch("warp", client, input, shape, w, fixture);
        let input = unsafe { BufferArg::from_raw_parts(input.clone(), fixture.data.len() / 4) };
        let shape = unsafe { BufferArg::from_raw_parts(shape.clone(), fixture.shape.len() / 4) };
        let output = unsafe { BufferArg::from_raw_parts(output.clone(), fixture.count) };
        let c = unsafe { BufferArg::from_raw_parts(c.clone(), fixture.count) };
        let w = unsafe { BufferArg::from_raw_parts(w.clone(), fixture.count) };
        mix::launch(
            client,
            geometry(fixture.count),
            CubeDim::new_1d(THREADS),
            input,
            shape,
            output,
            c,
            w,
        );
    }
}

fn parity(op: &str, fixture_path: &Path, actual: &[u8], count: usize) {
    let reference = if op == "split" { "fused" } else { op };
    let expected = fs::read(fixture_path.join(format!("{reference}.ref.f32"))).unwrap();
    assert_eq!(actual.len(), count * 4);
    assert_eq!(expected.len(), actual.len());
    let mut max_abs = 0.0f64;
    let mut bad = 0usize;
    for (a, r) in actual.chunks_exact(4).zip(expected.chunks_exact(4)) {
        let a = f64::from(f32::from_le_bytes(a.try_into().unwrap()));
        let r = f64::from(f32::from_le_bytes(r.try_into().unwrap()));
        let err = (a - r).abs();
        if !a.is_finite() || !r.is_finite() || err > 1e-5 + 2e-5 * r.abs() {
            bad += 1;
        }
        if err.is_finite() {
            max_abs = max_abs.max(err);
        }
    }
    println!("parity\t{op}\tcount\t{count}\tbad\t{bad}\tmax_abs\t{max_abs:.9e}");
    assert_eq!(bad, 0, "échec de parité pour {op}");
}

fn main() {
    let args: Vec<_> = env::args().collect();
    if args.len() == 2 && args[1] == "--help" {
        println!("{USAGE}");
        println!("Sans nom exact, seuls les périphériques NVIDIA RTX sont acceptés.");
        return;
    }
    if args.len() == 2 && args[1] == "--self-test-device-guard" {
        assert!(matches_device("NVIDIA GeForce RTX 4070 Ti", None));
        assert!(!matches_device("AMD Radeon RX 7900", None));
        assert!(!matches_device("NVIDIA Tesla T4", None));
        assert!(matches_device(
            "NVIDIA GeForce RTX 4070 Ti",
            Some("NVIDIA GeForce RTX 4070 Ti")
        ));
        assert!(!matches_device(
            "NVIDIA GeForce RTX 4090",
            Some("NVIDIA GeForce RTX 4070 Ti")
        ));
        assert!(!matches_device("", Some("")));
        println!("device_guard\tPASS\t6 cas CPU");
        return;
    }
    assert!((4..=8).contains(&args.len()), "{USAGE}");
    let fixture_path = Path::new(&args[1]);
    let output_path = Path::new(&args[2]);
    let iterations = if args[3] == "check" {
        0
    } else {
        args[3].parse::<usize>().unwrap()
    };
    assert!(args[3] == "check" || (1..=200).contains(&iterations));
    let index = args.get(4).map(|x| x.parse().unwrap()).unwrap_or(0);
    let expected_name = args.get(5).map(String::as_str);
    let batch = args
        .get(6)
        .map(|x| x.parse::<usize>().unwrap())
        .unwrap_or(1);
    let chosen = args.get(7).map(String::as_str);
    assert!((1..=32).contains(&batch) && (iterations != 0 || batch == 1));
    assert!(chosen.is_none_or(|op| OPS.contains(&op)));
    let fixture = Fixture::read(fixture_path);
    fs::create_dir_all(output_path).unwrap();

    let device = WgpuDevice::new(WgpuDeviceKind::DiscreteGpu(index)).on(WgpuBackend::Vulkan);
    let client = <WgpuRuntime<SpirvCompiler>>::client(&device);
    let props = client.properties();
    assert!(props.identity.physical.is_some(), "repli logiciel refusé");
    assert!(
        matches_device(&props.identity.name, expected_name),
        "GPU sélectionné {:?}, attendu {:?} (NVIDIA RTX par défaut)",
        props.identity.name,
        expected_name
    );
    println!(
        "device\t{}\truntime\t{}\tfingerprint\t{}\ttiming\t{}",
        props.identity.name,
        client.name(),
        props.identity.fingerprint,
        props.timing_method
    );
    println!(
        "physical_device\t{:?}\tindex\t{index}",
        props.identity.physical
    );
    if iterations != 0 {
        assert_eq!(
            props.timing_method,
            TimingMethod::Device,
            "timestamps GPU indisponibles : pas de chiffre artificiel"
        );
    }
    let data = client.create_from_slice(&fixture.data);
    let shape = client.create_from_slice(&fixture.shape);
    let sentinels: Vec<u8> = std::iter::repeat_n(f32::NAN, fixture.count)
        .flat_map(f32::to_le_bytes)
        .collect();
    println!(
        "resident_payload_bytes\t{}",
        fixture.data.len() + fixture.shape.len() + sentinels.len()
    );

    for op in OPS {
        if chosen.is_some_and(|want| want != op)
            || (chosen.is_none() && iterations == 0 && op == "split")
        {
            continue;
        }
        let output = client.create_from_slice(&sentinels);
        let split = if op == "split" {
            Some((
                client.create_from_slice(&sentinels),
                client.create_from_slice(&sentinels),
            ))
        } else {
            None
        };
        let scratch = split.as_ref().map(|(c, w)| (c, w));
        launch_sequence(op, &client, &data, &shape, &output, &fixture, scratch, 1);
        let result = client.read_one_unchecked(output.clone());
        parity(op, fixture_path, &result, fixture.count);
        fs::write(output_path.join(format!("{op}.out.f32")), &*result).unwrap();
        if iterations == 0 {
            continue;
        }
        println!("measure\t{op}\tbatch\t{batch}");
        for pass in 1..=2 {
            for _ in 0..iterations.min(4) {
                launch_sequence(
                    op, &client, &data, &shape, &output, &fixture, scratch, batch,
                );
            }
            block_on(client.sync()).unwrap();
            let mut samples = Vec::with_capacity(iterations);
            for _ in 0..iterations {
                let token = client.profile_start().expect("début de timestamp GPU");
                launch_sequence(
                    op, &client, &data, &shape, &output, &fixture, scratch, batch,
                );
                let duration = client.profile_end(token).expect("fin de timestamp GPU");
                assert_eq!(duration.timing_method(), TimingMethod::Device);
                samples.push(duration);
            }
            block_on(client.sync()).unwrap();
            for sample in samples {
                let ticks = block_on(sample.resolve()).expect("timestamp GPU manquant");
                println!("gpu_us_{pass}\t{:.6}", ticks.duration().as_secs_f64() * 1e6);
            }
        }
        let result = client.read_one_unchecked(output);
        parity(op, fixture_path, &result, fixture.count);
        fs::write(output_path.join(format!("{op}.out.f32")), &*result).unwrap();
    }
}
