//! Exécute exclusivement les fonctions f32 Rust brutes, sans macro CubeCL ni runtime GPU.
#[path = "cubecl/src/lib.rs"]
mod kernels;
use std::{env, fs, path::Path};

fn main() {
    let args: Vec<_> = env::args().collect();
    assert_eq!(args.len(), 3, "cpu_probe FIXTURE OUTPUT_DIR");
    let fixture = Path::new(&args[1]);
    let output = Path::new(&args[2]);
    let data: Vec<f32> = fs::read(fixture.join("input.f32"))
        .unwrap()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let shape: Vec<u32> = fs::read(fixture.join("shape.u32"))
        .unwrap()
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    fs::create_dir_all(output).unwrap();
    for op in ["conv", "warp", "fused"] {
        let values = kernels::evaluate_cpu(op, &data, &shape);
        let bytes: Vec<u8> = values.into_iter().flat_map(f32::to_le_bytes).collect();
        fs::write(output.join(format!("{op}.out.f32")), bytes).unwrap();
    }
}
