use std::{env, fs, path::PathBuf};

fn main() {
    // L'import ONNX est déjà effectué et attesté par la sonde FP16 Flex.
    // Ne pas relancer le codegen ni construire les dépendances de l'importeur.
    let source = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../artifacts/burn-generated");
    let output = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR")).join("model");
    fs::create_dir_all(&output).expect("sortie codegen archivé");
    for name in ["temporalfix", "span", "rife"] {
        for ext in ["rs", "bpk"] {
            let filename = format!("{name}.{ext}");
            let path = source.join(&filename);
            println!("cargo:rerun-if-changed={}", path.display());
            fs::copy(&path, output.join(&filename)).expect("copie code et poids archivés");
        }
    }
}
