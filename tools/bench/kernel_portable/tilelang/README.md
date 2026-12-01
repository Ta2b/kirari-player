# Convolution C1 de SPAN Balanced en TileLang

Le banc prend une activation HWC de 960×540×64, un filtre KRSC 3×3×64×64 et les 64 biais FP32 de la capture native. La tuile couvre 16×4 pixels et 64 canaux de sortie. Chacun des neuf taps utilise `T.gemm` sur les mêmes accumulateurs. Le biais, la saturation et la ReLU suivent la conversion des accumulateurs en FP32. Sur le rectangle 31×17 testé séparément, le remplissage nul s’applique aux limites du rectangle. Le téléchargement de la sortie et la comparaison de tous les codes suivent les événements GPU.

## Mesure sur RTX 4070 Ti

Wheel TileLang 0.1.15, mêmes activations et même oracle CUDA direct FP16. Le banc effectue un échauffement, puis quatre événements sur le rectangle et 32 sur la taille complète. Temps en microsecondes.

| Image | Somme | Médiane | p95 | Codes distincts | Écart maximal |
|---|---|---:|---:|---:|---:|
| 31×17 | FP16 | 35,74 | 49,86 | 0 / 33 728 | 0 |
| 960×540 | FP16 | 3 314,69 | 6 375,37 | 0 / 33 177 600 | 0 |
| 31×17 | FP32 | 31,02 | 47,42 | 14 236 / 33 728 | 0,00073242 |
| 960×540 | FP32 | 2 817,02 | 5 331,87 | 13 618 985 / 33 177 600 | 0,0058594 |

Les CUBIN embarqués dans les quatre exécutables Ada ont été appariés octet pour octet. Le désassemblage de la taille complète contient 32 `HMMA.16816.F16` ou 32 `HMMA.16816.F32` selon l’accumulateur. Le rectangle 31×17 en compte 288 dans chaque cas. Le stencil natif direct de cette couche a mesuré 390–453 µs et CuTe 351–374 µs dans les séries précédentes. Les fichiers `rapport-float16.json` et `rapport-float32.json` contiennent les événements individuels, les SHA des sorties et l’erreur séparée des bords et de l’intérieur.

```sh
ulimit -c 0
p=build/zml/mesures/portabilite-c64/tilelang
native=/home/ta2b/.codex/worktrees/kirari-165hz/Ultimate-Anime-VideoPlayer/build
export PYTHONPATH="$PWD/build/rd-tilelang"
export TILELANG_CACHE_DIR="$PWD/$p/cache"
py=/home/ta2b/.animejanai-tools/venv-gpu/bin/python
for a in float16 float32; do
  "$py" tools/bench/kernel_portable/tilelang/c64.py --out "$p" --target sm_89 --accum "$a" \
    --gpu 'RTX 4070 Ti' --fixture "$native/span-zml.caeXaa/mesure-f2-gemm" \
    --oracles "$native/nvidia-specialise/reference-c64/sorties"
done
"$py" tools/bench/kernel_portable/tilelang/c64.py --out "$p" --target gfx1152 --accum float32 --lower
```

## Compilation AMD hors ligne

Le même `T.gemm` accepte les entrées FP16 et l’accumulation FP32 en `gfx1152`. Le HIP exporté appelle `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32`. Pour l’accumulation FP16, la wheel s’arrête dans `wmma_macro_generator.py:72` avec `Unsupported accum_dtype: float16`. [Ajout du backend WMMA gfx11 dans TileLang](https://github.com/tile-ai/tilelang/pull/2044)

La compilation HIP native nécessite aussi les en-têtes ROCm. Le template `tl_templates/hip/common.h` de la wheel inclut `rocwmma/rocwmma.hpp`, qui apporte indirectement la déclaration `hip_bfloat16`. Le rocWMMA 7.1.0 refuse gfx1152. AMD a ajouté la cible au commit `6bf02d0c67a007de1526e4f8267a496a6cf76419`. Avec ce commit, notre installation partielle HIP 7.1 et Clang amont rencontrent encore 16 erreurs de conversion vectorielle dans les en-têtes de rocWMMA. [Prise en charge de gfx1152 par AMD](https://github.com/ROCm/rocm-libraries/pull/2850)

Dans une copie de banc du template TileLang, remplacer cette inclusion par `hip/hip_bfloat16.h` expose directement le seul type requis. Le fichier HIP complet exporté par TileLang est utilisé tel quel. Avec le bitcode `ockl.bc`, la chaîne ci-dessous produit `c64-float32-gfx1152.hsaco` de 17 472 octets (SHA-256 `3bee5073bd676c2c2465aa66208605879e12ba52bca2851239950862ee80bef9`). Le désassemblage de cet ELF pour gfx1152 compte 144 `v_wmma_f32_16x16x16_f16` avec 118 VGPR, 46 SGPR, aucun scratch et aucun symbole externe non résolu. Ni l’exécution ni la conformité numérique de cet objet n’ont été vérifiées sur un Ryzen.

```sh
amd=/home/ta2b/.animejanai-tools/venv-gpu/lib/python3.14/site-packages/triton/backends/amd
headers20=build/zml/mesures/portabilite-c64/scale/opt/scale/llvm/lib/clang/20
mkdir -p "$p/hip-templates/tl_templates"
cp -r build/rd-tilelang/tilelang/src/tl_templates/hip "$p/hip-templates/tl_templates/"
sed -i 's|^#include <rocwmma/rocwmma.hpp>$|#include <hip/hip_bfloat16.h>|' "$p/hip-templates/tl_templates/hip/common.h"
clang++ -resource-dir "$headers20" -O3 -std=c++17 -x hip --offload-arch=gfx1152 \
  --offload-device-only -nogpulib -nogpuinc -include __clang_hip_runtime_wrapper.h \
  -I"$p/hip-rocm-7.1.0/include" -I"$p/clr-rocm-7.1.0/hipamd/include" \
  -I"$amd/include" -I"$p/hip-templates" -Xclang -mlink-builtin-bitcode -Xclang "$amd/lib/ockl.bc" \
  -S "$p/c64-float32-gfx1152.cpp" -o "$p/c64-float32-gfx1152-linked.s"
clang -target amdgcn-amd-amdhsa -mcpu=gfx1152 -c "$p/c64-float32-gfx1152-linked.s" -o "$p/c64-float32-gfx1152-linked.o"
ld.lld --no-undefined -shared "$p/c64-float32-gfx1152-linked.o" -o "$p/c64-float32-gfx1152.hsaco"
llvm-objdump -d --mcpu=gfx1152 "$p/c64-float32-gfx1152.hsaco" | rg -c 'v_wmma_f32_16x16x16_f16'
```

Les répertoires `hip-rocm-7.1.0/include` et `clr-rocm-7.1.0/hipamd/include` correspondent aux archives GitHub officielles. La bibliothèque LLVM est celle du Clang système ; `-resource-dir` sélectionne les en-têtes Clang 20 compatibles avec HIP 7.1. [HIP 7.1.0](https://github.com/ROCm/HIP/releases/tag/rocm-7.1.0) · [CLR 7.1.0](https://github.com/ROCm/clr/releases/tag/rocm-7.1.0)
