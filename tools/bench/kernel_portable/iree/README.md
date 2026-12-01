# C1 SPAN avec IREE

Le banc reprend l’opérateur de convolution 3×3 NHWC et les constantes du module StableHLO tracé par le SDK ZML. Il vérifie les octets de tous les poids OHWI et du biais FP32 contre la fixture CUDA. Deux fonctions séparent les résultats de la réduction en FP16 et en FP32. Dans les deux cas, les entrées et les poids sont FP16. L’épilogue commun convertit la somme en FP32 si nécessaire, remplace NaN par zéro, sature la somme, ajoute le biais, applique ReLU et sature avant de repasser en FP16. Le crop 31×17 et la pleine activation 960×540 ont chacun un halo nul à leurs bords.

La compilation est hors ligne. IREE génère un VMFB, puis son runtime C exécute la fonction. Chaque mesure emploie la file commune. Les sorties sont comparées code par code, réparties entre bords et intérieur. `iree-benchmark-module` rapporte le temps écoulé de la fonction complète avec entrée résidente. Le profil indépendant Nsight chronomètre l’intervalle entre le remplissage du halo et la fin de la convolution avec son épilogue. Ce second temps est la mesure pertinente pour un bilan GPU de cette couche.

## Reproduction

Utiliser un environnement isolé avec `iree-base-compiler==3.14.0`, `iree-base-runtime==3.14.0` et NumPy. Le compilateur distribué dans cette roue se présente comme `3.14.0rc20261115 @5332c68297a68fafd596277d7686f91009ebf1cb`. La RTX est testée sous pilote 620.70.06.

```bash
ulimit -c 0
wt=/home/ta2b/.codex/worktrees/kirari-165hz/Ultimate-Anime-VideoPlayer/build
iree_bin=/run/user/1000/kirari-c64-iree/venv/bin
fixture="$wt/span-zml.caeXaa/mesure-f2-gemm"
out=build/zml/mesures/portabilite-c64/iree
python3 tools/bench/kernel_portable/iree/prepare.py --bin "$iree_bin" --out "$out" --fixture "$fixture" \
  --source build/zml/mesures/couche-span-verticale-v2/direct.mlir --targets cuda vulkan rocm-hal metal vulkan-rdna3
python3 tools/bench/kernel_portable/iree/qualifier_iree.py --bin "$iree_bin" --out "$out" --fixture "$fixture" \
  --oracles "$wt/nvidia-specialise/reference-c64/sorties" --temp "${XDG_RUNTIME_DIR:-/tmp}"
iree_native=$("$iree_bin/python" -c 'from pathlib import Path; import iree._runtime_libs as rt; print(Path(rt.__file__).parent)')
python3 tools/bench/kernel_portable/iree/profiler.py --bin "$iree_native" --out "$out" --fixture "$fixture"
```

La sortie comprend les modules, les commandes, les journaux de compilation, les PTX/SPIR-V/MSL/HSACO, les mesures et les traces. `profiler.py --relire-sqlite` réanalyse les SQLite enregistrés. Pour reproduire le diagnostic du raccourci IREE `--iree-rocm-target=gfx1152`, employer `prepare.py --targets rocm` avec les mêmes arguments. `rocm-hal` est la configuration qui a produit le code objet ROCm qualifié par désassemblage.

## Géométrie AMD

Le raccourci du compilateur distribué refuse `gfx1152`, ainsi que `gfx11-generic`. Le descripteur HAL explicite dans `gfx1152.hal` indique l’architecture LLVM `gfx1152`, la wave32, deux primitives WMMA FP16, 256 threads au plus et 32 Kio de mémoire partagée par groupe. Il se passe de bibliothèque de microkernels. Les deux fichiers ELF indiquent `EM_AMDGPU`, `e_flags=0x55, gfx1152` et contiennent respectivement `v_wmma_f16_16x16x16_f16` et `v_wmma_f32_16x16x16_f16`. Le chargement sur la Radeon 860M, sa latence, les arrondis réels de son unité matricielle et l’interopération restent à mesurer. La cible de famille Vulkan `rdna3` a également produit du SPIR-V. Le MSL Metal émis sur Linux emploie une boucle arithmétique. Aucun chiffre pour Radeon ou Apple n’est déduit de ces compilations. [Description GPU d’IREE](https://github.com/iree-org/iree/blob/main/compiler/src/iree/compiler/Codegen/Dialect/GPU/IR/IREEGPUAttrs.td) · [Cibles AMDGPU LLVM](https://llvm.org/docs/AMDGPUUsage.html) · [Déploiement IREE](https://iree.dev/guides/deployment-configurations/)
