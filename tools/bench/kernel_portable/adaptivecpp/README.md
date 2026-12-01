# Convolution C64 en SYCL avec AdaptiveCpp

Le banc exécute la 3×3 + biais + ReLU de SPAN Balanced sur une activation HWC de 960×540×64 et les poids réels KRSC. La sortie et les entrées restent en USM GPU pendant la mesure. Le code forme des tuiles de 16 pixels et 32 canaux avec la mémoire locale de groupe, accumule les 16 produits de chaque tranche en FP32 et arrondit en FP16 entre les tranches. Cette formulation emploie les opérations SYCL communes. `matrix_probe.cpp` vérifie séparément si le compilateur installé fournit l’extension `joint_matrix`.

Avec AdaptiveCpp et son compilateur LLVM associé dans `$ACPP_INSTALL`, lancer depuis la racine du dépôt. Le vérificateur acquiert le verrou de la machine pour chaque géométrie, vérifie le SHA-256 de l’oracle natif et publie le temps de l’événement GPU, les codes différents, les valeurs non finies, le RMS et le maximum pour les bords et l’intérieur. Le premier lancement JIT précède les répétitions. Les ouvertures de fichiers et copies de qualification restent en dehors des événements noyau.

```sh
out=build/zml/mesures/portabilite-c64/adaptivecpp
ulimit -c 0
tools/bench/kernel_portable/adaptivecpp/build.sh "$ACPP_INSTALL" "$out"
SYCL_PROBE_MATRIX=1 python3 tools/bench/zml/serie.py \
  tools/bench/kernel_portable/adaptivecpp/build.sh "$ACPP_INSTALL" "$out"
ACPP_VISIBILITY_MASK=cuda python3 tools/bench/kernel_portable/adaptivecpp/qualify.py \
  --build "$out" --acpp-prefix "$ACPP_INSTALL" --fixture "$FIXTURE" --oracles "$ORACLES" --gpu 'RTX 4070 Ti'
```

La distribution CUDA 13.0 de conda-forge, `adaptivecpp-25.10.0-cuda130_llvm19_h34b3888_10`, utilise LLVM 19.1.7. Sur cette machine le pilote est 620.70.06 et le toolkit CUDA 13.5. Le préfixe local du banc contient les paquets AdaptiveCpp, Clang 19 et ses en-têtes, libclang-cpp19.1, libllvm19, llvm-openmp et les exécutables `opt`, `llc`, `llvm-as`, `llvm-dis`, `llvm-link` de la même version. Le runtime utilise le `libdevice` de CUDA. Sur Arch avec ces binaires conda et les bibliothèques GCC 14 de la machine, exporter `SYCL_GCC_INSTALL_DIR=/usr/lib/gcc/x86_64-pc-linux-gnu/14.3.1`. La machine de mesure n’a pas besoin d’une installation système d’AdaptiveCpp. [Installation officielle](https://adaptivecpp.github.io/AdaptiveCpp/installing/) · [Dépendances LLVM](https://github.com/AdaptiveCpp/AdaptiveCpp/blob/develop/doc/install-llvm.md) · [Paquets conda-forge](https://anaconda.org/channels/conda-forge/packages/adaptivecpp/files)

Le 21 novembre, la sonde matricielle échoue à la compilation sur l’en-tête de l’extension. Le chemin standard exécuté sur la 4070 Ti a produit du PTX `.target sm_89` avec `fma.rn.f32` dans son cache. Aucune instruction `mma` ou `wmma` ne figure dans ce noyau. Sur 16 événements chauds, la grande activation prend 13,723 ms en médiane et 15,199 ms au p95. L’écart RMS au direct natif vaut 0,00011134 aux bords et 0,00012586 à l’intérieur, avec 13 216 787 codes FP16 différents sur 33 177 600 et zéro valeur non finie. Le microbanc CuTe C++ de la même capture donne 0,351–0,374 ms avec l’instruction de matrice Ada et restitue tous les codes du direct. L’activation petite mesure 31×17 et vérifie les quatre bords, y compris le dernier groupe de largeur partielle. Les nombres détaillés et le chemin des caches JIT sont dans `build/zml/mesures/portabilite-c64/adaptivecpp/`.
