# C1 de SPAN Balanced sur Mojo 1.2.0 et MAX 26.7.0

Le noyau est écrit en Mojo. Il utilise `layout.tensor_core.TensorCore` pour les chargements, les multiplications et la restitution des fragments. Le pilote C++ charge uniquement le CUBIN issu de cette source. La capture HWC FP16, les poids et le biais FP32 proviennent du banc natif. Le lanceur transpose les poids en `(ky,kx,ic,oc)` une fois lors de leur chargement. Le crop prend le coin supérieur gauche de l’image avec un pas source de 960 pixels. Ses quatre bords ont leur propre halo nul.

La voie mesurée utilise une tuile 16×4, quatre groupes de 32 threads et la primitive 16×8×8 FP16 de MAX. Son ABI `store_d` accepte un fragment FP32 pour cette forme. Le noyau élargit donc les quatre résultats de chaque thread en FP32 avant de les stocker, puis applique la normalisation des valeurs non finies, la saturation à ±65504, le biais, ReLU et la conversion FP16. Le SDK 26.7 refuse l’accumulation FP16 pour une multiplication 16×8×16. L’erreur de compilation est conservée dans le dossier du rapport. [TensorCore MAX 26.7](https://github.com/modular/modular/blob/max/v26.7.0/max/kernels/src/layout/tensor_core.mojo) · [Formats MMA NVIDIA du SDK](https://github.com/modular/modular/blob/max/v26.7.0/max/mojo/max/gpu/compute/arch/mma_nvidia.mojo)

Depuis la racine du dépôt, disposer d’un venv isolé avec `mojo==1.2.0` et `max-core==26.7.0`, d’un pilote NVIDIA, du CUDA Toolkit pour les en-têtes et `ptxas`/`nvdisasm`, d’un compilateur C++20 et de Python avec NumPy. Le chemin temporaire peut être placé en RAM. La qualification prend elle-même le verrou Kirari avant chaque mesure GPU.

```bash
ulimit -c 0
out=build/zml/mesures/portabilite-c64/mojo
wt=/home/ta2b/.codex/worktrees/kirari-165hz/Ultimate-Anime-VideoPlayer/build
export MOJO=/run/user/1000/kirari-c64-mojo/venv/bin/mojo
tools/bench/kernel_portable/mojo/build.sh "$out"
python3 tools/bench/kernel_portable/mojo/qualifier_mojo.py --module "$out" \
    --fixture "$wt/span-zml.caeXaa/mesure-f2-gemm" \
    --oracles "$wt/nvidia-specialise/reference-c64/sorties" --temp "${XDG_RUNTIME_DIR:-/tmp}"
```

Sur la RTX 4070 Ti (pilote 620.70.06), `HMMA.1688.F16` puis `FADD` et `F2FP.F16.F32` figurent dans le SASS du binaire lancé. La sortie est bit à bit identique au stencil de référence sur 33 728 codes au crop 31×17 et 33 177 600 codes à 960×540. Les médianes de deux passages sont de 2,027 et 2,072 ms par lancement sur graphes de huit (p95 de 2,126 et 2,265 ms). Pour les lancements isolés, elles sont de 1,921 et 2,185 ms. La qualification couvre une couche isolée sur Ada. Le binaire est spécialisé pour `sm_89`. Les températures, fréquence et activité du compositeur n’ont pas été figées.
