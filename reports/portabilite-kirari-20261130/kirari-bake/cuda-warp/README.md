# Rejeu du warp CUDA par Slang et NCNN

Le shader porte la branche empruntée par la capture CUDA de `warp_blend<false, false>` et par son échantillonneur `Exact`. Le flot et le masque sont lus à l’instant demandé dans une fenêtre qui couvre l’image. Le shader borne les coordonnées aux bords, échantillonne les quatre voisins de chaque plan, mélange en FP32 et écrit les trois plans en FP16 avec arrondi au plus proche, pair en cas d’égalité. Une invocation traite un pixel, avec des groupes de 16×16×1. Les poses, le mouvement global, la surface du ring et les autres branches de `warp_pixel` sont hors du périmètre de la capture. Le CUDA utilise la contraction FMA et la compilation Slang présente emploie `-fp-mode precise`. La preuve bit à bit porte sur la fixture dyadique. [Capture et provenance CUDA](../../graph-recipe-probe/README.md)

`prepare.py` valide les nœuds, le symbole compilé, les paramètres de lancement et l’arête de la capture contre la recette originale. Il génère les liaisons pour `a → tmp → out` dans cet ordre. Le rejeu utilise six `VkMat` planaires FP16 pack1. Le shader lie `a`, `b`, `flow`, `mask` et la destination aux bindings 0 à 4 du set 0. Les constantes de spécialisation 0 à 3 sont la largeur, la hauteur, le `cstep` des images et le `cstep` du flot. Le masque occupe un seul plan.

Deux passes utilisent des motifs de préremplissage distincts. Chaque passe soumet un seul `VkCompute` contenant les deux opérations et leurs transferts aux frontières. `tmp` reste dans le même `VkMat` entre les deux dispatchs, et NCNN déduit la barrière de ses accès à ce tampon. Après soumission, le contrôle lit les 1 581 valeurs de chacune des deux sorties et le bourrage des plans. L’oracle encode directement les numérateurs dyadiques en bits FP16. Le contexte emprunté vérifie aussi que Kirari peut soumettre sur sa file après destruction du runtime NCNN.

## Construire et vérifier sans GPU

Se placer à la racine du dépôt. Le SPIR-V final requiert Vulkan 1.2 et `storageBuffer16BitAccess`. Le script réduit les déclarations de capacités du module Slang à `StorageBuffer16BitAccess` et `Shader`, puis valide le module réassemblé. L’arrondi `FPRoundingMode RTE` est attaché à la conversion qui alimente directement le stockage. [Règles SPIR-V de Vulkan](https://docs.vulkan.org/spec/latest/appendices/spirvenv.html)

```bash
root="$PWD/reports/portabilite-kirari-20261130"
p="$root/kirari-bake/cuda-warp"
graph="$root/graph-recipe-probe"
out=/tmp/kirari-cuda-warp-slang
sdk=/tmp/kirari-ncnn-adopt-src/span-install
deps=/home/ta2b/ajp-deps-main
kirari="$PWD/build/linux-prefix-cuda-release/src"

bash "$p/compile_shader.sh" "$PWD/build/rd-slang/usr/bin/slangc" "$out"
python3 -B "$p/prepare.py" --recipe "$graph/warp-recipe.json" \
  --capture build/chantier-nvidia/graph-recipe-probe/capture.json \
  --symbols "$graph/warp-symbols-sm89.json" --output "$out/warp_dispatches.inc"
c++ -std=c++23 -O2 -Wall -Wextra -Werror -I "$PWD/src" -isystem "$deps/include" \
  -DVK_NO_PROTOTYPES -DSPDLOG_COMPILED_LIB -DSPDLOG_USE_STD_FORMAT \
  -Wno-missing-field-initializers -c "$root/kirari-bake/kirari_context_probe.cpp" \
  -o "$out/kirari_context_probe.o"
c++ -std=c++23 -O2 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror \
  -I "$out" -I "$PWD/src" -isystem "$sdk/include" -DKIRARI_NCNN_ADOPT_CONTEXT "$p/replay.cpp" \
  "$out/kirari_context_probe.o" "$kirari/gpu/vulkan/compute/libkirari_vk_compute.a" \
  "$kirari/core/libkirari_core_log.a" "$kirari/core/libkirari_core_os.a" "$deps/lib/libspdlog.a" \
  -L "$sdk/lib" -Wl,-rpath,"$sdk/lib" -lncnn -ldl -pthread -o "$out/replay-borrowed"
"$out/replay-borrowed" "$out/warp_blend.spv" --verify-spv
```

Slang 2026.18.2, SPIRV-Tools 2026.4 et NCNN 20261020 ont passé ces vérifications CPU. La réflexion NCNN reconnaît cinq tampons, quatre spécialisations et aucune constante poussée. Générer les liaisons avec les nœuds CUDA énumérés dans l’ordre inverse donne le même résultat. Supprimer l’arête ou modifier le symbole ou la géométrie fait échouer la préparation.

## Exécuter sur le créneau GPU réservé

```bash
timeout -k 5s 45s "$out/replay-borrowed" "$out/warp_blend.spv" --borrowed
```

Le mode avec indice GPU ouvre le périphérique NCNN séparé comme témoin. Le même lanceur le permet, ou peut être compilé seul avec le SDK NCNN standard en retirant `-DKIRARI_NCNN_ADOPT_CONTEXT` et les objets Kirari du lien.

## Résultat sur RTX 4070 Ti

Sur le `VkDevice` emprunté de Kirari, les deux dispatchs concordent bit à bit avec l'oracle dyadique aux deux passes. Les 6 324 comparaisons couvrent `tmp` et `out`, avec 1 581 valeurs par sortie. Le bourrage de chaque plan reste intact et la file de Kirari accepte une soumission après l'arrêt de NCNN. Le journal atteste le pilote 620.73.04 et Vulkan 1.3. [Résultat](replay-borrowed-4070ti.txt) · [Journal](replay-borrowed-4070ti.log)
