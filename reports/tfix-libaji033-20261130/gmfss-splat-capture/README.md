# GMFSS — capture bornée de l'ordre stock

**Périmètre :** un vrai travail `source0_2` / `motion0_2` de la paire native GMFSS, côté 0 à `s=0,5`, sur sa grille 1/4 rembourrée **480×288**, sortie C8 côté 0. Le petit outil reprend le chargement cache-only et le rembourrage du [banc de paire](../../gmfss-reuse-same-route-20261129.md). Il soumet **la fonction de splat indexé stock** à ces deux tenseurs FP16 restés sur la carte. C'est un travail isolé du lecteur, pas une trace d'un lancement antérieur, une mesure du débit ou un test de la sélection du chemin par le lecteur. Aucune source de production modifiée.

Le témoin est lu juste après `launch_indexed_splats`, dans le même flux et sur le **même** index. Pas de recadrage des entrées : la ROI s'exprime sur la grille rembourrée, et chaque source de la grille peut l'atteindre. Le noyau de capture suit les slots `0…11`, puis la chaîne réelle `head→next` écrite par `atomicExch` (pas l'ordre des tickets ni un tri). Il relit le poids FP32 de l'entrée, y compris les poids nuls, et les mots FP16 de la source ; pour un slot, la projection stock ne sert qu'à retrouver le coin que l'index ne mémorise pas. La clé canonique est `4×source + 2×dy + dx`. Les mots FP16 stock sont lus dans leur disposition effective, sans reformat sur GPU.

**Garde :** au plus 16 destinations et 128 contributions par destination ; capture brute et NPZ de moins de 1 Mio chacun. Si une destination dépasse 128, le paquet garde son compte, mais le décodeur **refuse** le NPZ entier. L'index n'expose pas l'arbre d'addition de warp ni l'ordre des atomiques de la route dense. Un paquet invalide, une valeur non finie ou un seul mot FP16 divergent du rejeu stock entraîne aussi un refus. Garder le paquet pour diagnostiquer l'écart ; ne pas desserrer cette garde. Les quatre tableaux du [témoin CPU](../gmfss-ordered-splat/README.md) sont conservés, avec les destinations globales, les comptes, le témoin GPU et la géométrie en métadonnées. `dst` est compact et local à la ROI ; `global_dst[dst]` restitue l'indice dans la grille rembourrée.

## Vérifié sans GPU

```sh
python -B -m unittest discover -s reports/tfix-libaji033-20261130/gmfss-splat-capture -v
python -B -m unittest discover -s reports/tfix-libaji033-20261130/gmfss-ordered-splat -v
```

Tests sur des paquets construits sur CPU : ordre transmis pour 0/12/13/128, poids nul, refus 129, témoins discordants, paquets corrompus, ROI hors borne et ancrage au banc en cache seul. Syntaxe du lanceur généré vérifiée en C++23 ; syntaxe CUDA hôte/appareil vérifiée par Clang sur `sm_89` (avertissement : SDK plus récent que sa version prise en charge, 13.2). Ni NVCC/ptxas ni GPU exécutés à ce stade.

## Commande pour le prochain créneau GPU

Depuis la racine, reprendre les fichiers `A.f16` et `B.f16` **déjà extraits** du triplet SDR 1080p, avec son `inputs.json`, et le module Release **du même build** que l'empreinte ci-dessous. Aucun constructeur : module/manifeste/plans cache-only existants. Variables `frames` et `profile` à faire pointer vers les répertoires existants ; ne rien réextraire ni reconstruire en parallèle. Le dossier d'essai ne contient ni les plans ni les tenseurs pleine grille.

```bash
set -euo pipefail
probe="$PWD/reports/tfix-libaji033-20261130/gmfss-splat-capture"
build="$PWD/build/chantier-nvidia/release-nvidia"
module="$build/src/gpu/cuda/backend/kirari_backend_tensorrt.so"
frames=/chemin/vers/le/triplet-existant
profile=/chemin/vers/le/cache-kirari-existant
manifest="$profile/modeles/gmfss_fortuna_union_s05_pair-1920x1152-t2-7b8e76826304da62-natif1-576x960-3a97c5c7739732c7.gmfsspair"
gpu_lock=~/kirari-reports/gpu-bench.lock
sdk=/opt/cuda
sdk_sys="$sdk/targets/x86_64-linux"
trial=$(mktemp -d /tmp/kirari-gmfss-capture.XXXXXX)
read -r model_sha _ < <(sha256sum "$manifest")
boundary=$(jq -r '.[] | select(.file|endswith("/tensorrt_backend.cpp")) | .command' "$build/compile_commands.json" |
  rg -o -- '-DKIRARI_BOUNDARY_HASH=[A-Za-z0-9]+')
test -n "$boundary"
python -B "$probe/prepare_runner.py" tools/bench/gmfss_same_route.cpp "$trial/runner.cpp"
"$sdk/bin/nvcc" -O3 -DNDEBUG -std=c++20 -arch=sm_89 -lineinfo \
  --ptxas-options=--verbose,--warn-on-spills -Werror=all-warnings -Xcompiler=-Wall,-Wextra \
  -I "$PWD/src" -c "$probe/capture_job.cu" -o "$trial/capture_job.o" 2>&1 | tee "$trial/ptxas.log"
/usr/bin/c++ -O2 -DNDEBUG -std=c++23 "$boundary" -I "$PWD/src" -I "$probe" \
  -isystem "$sdk_sys/include" -isystem "$sdk_sys/include/cccl" \
  "$trial/runner.cpp" "$trial/capture_job.o" -o "$trial/capture" \
  -L "$sdk_sys/lib" -lcudart_static -ldl -lrt -pthread
git rev-parse HEAD > "$trial/commit.txt"
sha256sum "$trial/capture" "$module" "$manifest" "$frames/A.f16" "$frames/B.f16" \
  "$frames/inputs.json" src/gpu/cuda/backend/gmfss_splat_indexed.cu > "$trial/sources.sha256"
flock -n "$gpu_lock" "$trial/capture" "$module" "$profile/engines" "$manifest" "$model_sha" \
  "$frames/A.f16" "$frames/B.f16" 238 142 4 4 "$trial/roi.bin" 2>&1 | tee "$trial/run.log"
python -B "$probe/decode_capture.py" "$trial/roi.bin" "$trial/roi.npz" | tee "$trial/roi.json"
```

Pour la qualification, garder versions CUDA/ptxas, pilote et identité du GPU, le journal de route et les empreintes des plans réellement résolus. Faire une passe `compute-sanitizer --tool memcheck --error-exitcode 99` sous le même verrou et avec un autre nom de paquet. Examiner d'abord `gpu_stock_words_mismatch == 0` et les comptes slots/débordement. Cette ROI centrale ne garantit pas d'overflow : si le compteur vaut 0, rapporter cette limite et ne retenter que sur une zone de convergence identifiée, avec un autre fichier et les mêmes tenseurs, sans augmenter les bornes. Si une ROI dense est rencontrée, garder son paquet et rapporter le refus ; l'ordonner nécessite une expérience distincte. Ne tirer aucune conclusion de cadence de cette capture.

## Premier rejeu GPU — 30 novembre 2026

Le rejeu a utilisé le module historique `release-ca7-baseline-20261129` attesté par le banc de paire (SHA `a873f2df…`, empreinte de frontière `0x51401715dace21f2`, TensorRT 11.3), ses deux plans cache-only et les images du triplet existant `lot3-gmflow-m3.AEiSBV` (`first=13`). RTX 4070 Ti, SM89, pilote 620.70.06, `ptxas` CUDA 13.5. La compilation, le rejeu, le décodage et l'oracle sortent 0. `snapshot` utilise 40 registres, sans spill ni stack.

Sur **16 destinations × 8 canaux**, l'ordre stock se reproduit à l'identique sur CPU (0 mot différent). Le tri canonique ne change aucun de ces mots FP16 et coïncide avec la référence FP64 après arrondi. Les 16 destinations tiennent dans les slots : **aucun débordement, aucune destination dense**, donc aucun résultat sur la branche qui motivait l'essai. Ne pas promouvoir de variante ni relancer des zones au hasard. Reçus privés `build/chantier-nvidia/gmfss-real-splat-order-ca7-20261130/` (`proof.json`, `nvcc.log`, `gpu.log`, `decode.log` et `audit.log`). Pas de Compute Sanitizer ni de banc de cadence.
