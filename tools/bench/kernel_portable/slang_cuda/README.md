# Convolution C64 Slang sur CUDA natif

`build.sh` compile directement `../c64.slang` avec Slang 2026.18.2, en conservant la même convolution que le banc Vulkan. `-target cuda` produit une source CUDA lisible. `-target ptx` invoque NVRTC 13.5 pour SM89. `ptxas` assemble ce PTX, et le pilote charge le CUBIN qui est désassemblé et chronométré. Aucun noyau du lecteur n’est lié.

Slang place les quatre `StructuredBuffer` (adresse et nombre d’éléments chacun) et le pointeur sur `(width,height)` dans une structure de 72 octets nommée `SLANG_globalParams` dans l’espace constant du module. Le banc vérifie sa taille, envoie une fois les quatre vues dans l’ordre déclaré, puis appelle `main_0()` sur 16×4 pixels et 128 threads. Les poids OHWI d’origine sont utilisés directement par le shader. Les barrières `GroupMemoryBarrierWithGroupSync()` protègent le chargement du halo et la restitution des quatre fragments. L’hôte de mesure est partagé avec Mojo ; `--slang-globals` sélectionne l’ABI correspondant à Slang. En intégration multistream il faudrait protéger la période d’utilisation de ce bloc par les lancements simultanés du même module. [Paramètres CUDA dans Slang](https://shader-slang.org/slang/cuda-target)

```bash
ulimit -c 0
export SLANGC="$PWD/build/rd-slang/usr/bin/slangc"
export LD_LIBRARY_PATH="$PWD/build/zml-sdk-local/cuda/lib:$PWD/build/rd-slang/usr/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
wt=/home/ta2b/.codex/worktrees/kirari-165hz/Ultimate-Anime-VideoPlayer/build
for pad in 0 8; do
  out="build/zml/mesures/portabilite-c64/slang-cuda/pad$pad"
  CHANNEL_PAD=$pad tools/bench/kernel_portable/slang_cuda/build.sh "$out"
  python3 tools/bench/kernel_portable/mojo/qualifier_mojo.py --slang-globals --module "$out" \
    --fixture "$wt/span-zml.caeXaa/mesure-f2-gemm" --oracles "$wt/nvidia-specialise/reference-c64/sorties" \
    --temp "${XDG_RUNTIME_DIR:-/tmp}"
done
```

Les deux variantes sont des matrices 16×16×16 FP16, sans stockage préalable du filtre en mémoire partagée. Le banc contrôle les codes FP16 du bord et de l’intérieur, sur le crop 31×17 et les 33 177 600 composantes de l’activation complète. Les chronos en lots de huit et en lancements isolés sont séparés dans leurs `rapport.json`. Le désassemblage de chaque CUBIN contient 32 instructions statiques `HMMA.16816.F16` dans la boucle sur les positions du filtre. La variante sans padding utilise 56 registres et 22 016 octets partagés par bloc, celle avec padding de huit en utilise 61 et 23 744. Le CUBIN suffit ensuite au pilote pour lancer le calcul. Slang, le Toolkit et NVRTC servent à la construction.

## Entrées CUDA et cibles AMD

Les commandes suivantes distinguent le rôle des deux langages. La source `.cu` minimale du contrôle contient `extern "C" __global__ void controle_entree(float* sortie) { sortie[threadIdx.x] = 1.0f; }`. En mode `-lang cuda -pass-through nvrtc -entry controle_entree -stage compute -target ptx`, le compilateur produit un PTX contenant l’entrée demandée. En mode frontal normal, la même source est refusée par le parseur Slang pour les cibles PTX, SPIR-V et Metal. L’option transmet donc du CUDA au compilateur NVIDIA pour CUDA. Aucune conversion automatique générale de CUDA C++ en source Slang portable n’est documentée parmi les mécanismes officiels examinés. [Fonction pass-through](https://shader-slang.org/slang/design/overview.html) · [Interopération spécifique à une cible](https://docs.shader-slang.org/en/stable/external/slang/docs/user-guide/a1-04-interop.html)

Pour le shader `.slang`, `-target hip` et `-target rocm` déclenchent tous deux `E00013: unknown code generation target`. Le tableau officiel de cette famille de compilateurs donne Vulkan pour le chemin GPU sur Radeon. L’ISA `gfx1152` effectivement produite par IREE provient d’un autre compilateur et les performances de Slang sur la 860M doivent être mesurées sur le matériel. [Cibles de Slang](https://github.com/shader-slang/slang#target-support)

## Poids prépaquetés et tuile de 32×4

Pour le comparatif avec le meilleur shader Vulkan, le même fichier préparé une fois contient les poids dans l’ordre `[tap, bloc K, bloc N, K16, N16]` et le biais d’origine. Le vérificateur reconstruit cet ordre à partir des 36 864 poids de la fixture et exige l’égalité octet à octet avant tout lancement. La variante utilise 128 threads, une grille de 30×135 et le même oracle plein cadre. Le crop 31×17 emploie la grille 1×5 et garde son propre bord nul.

```bash
out=build/zml/mesures/portabilite-c64/slang-cuda/packed32x4
CHANNEL_PAD=8 PACKED_FILTER=1 TILE_WIDTH=32 tools/bench/kernel_portable/slang_cuda/build.sh "$out"
python3 tools/bench/kernel_portable/mojo/qualifier_mojo.py --slang-globals --module "$out" \
  --packed-filter build/zml/mesures/portabilite-c64/slang/packed/poids.bin \
  --fixture "$wt/span-zml.caeXaa/mesure-f2-gemm" --oracles "$wt/nvidia-specialise/reference-c64/sorties" \
  --temp "${XDG_RUNTIME_DIR:-/tmp}"
```
