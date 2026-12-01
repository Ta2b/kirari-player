# Convolution C1 avec CubeCL

Le banc Rust compile une convolution NHWC avec les primitives `cmma` de CubeCL 0.11.4. Le client choisit une forme matérielle à accumulateur FP16 déclarée par le périphérique. Les quatre sous-groupes partagent un halo, puis appliquent le biais FP32 et la ReLU. Avant les deux séries de 80 mesures par horloge du périphérique, le programme compare tous les codes au CUDA direct pour le recadrage 31×17 et l'image 960×540. Les entrées et les poids restent sur le GPU.

Depuis la racine du dépôt, avec le SDK CUDA dans `/opt/cuda`, le dossier de capture contient `activations.f16` et `poids.bin`. Le dossier de référence contient les deux fichiers `cuda-direct-*.f16`.

```bash
export CUDA_PATH=/opt/cuda CUDA_ROOT=/opt/cuda
export CUDARC_CUDA_VERSION=13040
export PATH="$CUDA_PATH/bin:$PATH"
export CARGO_TARGET_DIR="$PWD/build/rd-cubecl-target"
cargo build --locked --manifest-path tools/bench/kernel_portable/cubecl/Cargo.toml
python3 tools/bench/zml/serie.py "$CARGO_TARGET_DIR/debug/kirari-c64-cubecl" \
    cuda "$capture/activations.f16" "$capture/poids.bin" "$oracles"
```

La version de cudarc verrouillée reconnaît les interfaces CUDA 13.4. Le pilote de la RTX utilisé pour le test est en 13.5. Le profil de compilation Rust règle le programme hôte, tandis que le client CubeCL compile le code périphérique à l'exécution. Les choix `rocm`, `vulkan` et `metal` sont présents dans le lanceur et demandent leur feature Cargo. La mesure archivée provient exclusivement du client CUDA sur la RTX 4070 Ti. [Journal](../../../../build/zml/mesures/portabilite-c64/cubecl/mesure.log)
