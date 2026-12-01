use burn_onnx::{LoadStrategy, ModelGen};
use std::path::PathBuf;

fn main() {
    let models = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models");
    let mut builder = ModelGen::new();
    for name in ["temporalfix", "span", "rife"] {
        let path = models.join(format!("{name}.onnx"));
        println!("cargo:rerun-if-changed={}", path.display());
        assert!(path.is_file(), "préparer d'abord le modèle : {path:?}");
        builder.input(path.to_str().expect("chemin UTF-8"));
    }
    builder
        .out_dir("model/")
        .development(true)
        .simplify(false)
        .partition(false)
        .load_strategy(LoadStrategy::File)
        .run_from_script();
}
