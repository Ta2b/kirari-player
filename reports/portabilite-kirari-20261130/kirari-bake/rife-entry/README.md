# Entrée CUDA de RIFE 4.25 en Slang

Les captures 0 et 1 exécutent `fused_entry<false>` avec des encodages planaires. Les captures 2, 4, 5 et 6 exécutent `fused_entry<true>` avec des encodages HWC4. Les six lancent une grille 8×17×1 avec des groupes 32×8×1 pour réduire 1920×1088 vers 240×136. L’entrée du bloc B0 consomme les 15 canaux. Son premier noyau TensorRT travaille en NHWC, sans reformatage visible entre l'entrée et B0. Cela indique une sortie HWC16 dans les captures. La valeur de `x_pitch` reste déduite, car l’inventaire contient les lancements et les symboles. [Inventaire RIFE 4.25](../../graph-recipe-probe/rife-replay/rife-425-replay-v1.json)

Le shader reprend `FusedEntryParams`, `fused_entry` et `store_x<15,16>`. Il lit le carré 2×2 à l’origine `(8x + 3, 8y + 3)`, somme ses quatre valeurs en FP32, multiplie par ¼ et écrit en FP16 avec arrondi au plus proche et départage au pair. Les canaux 0–5 contiennent les images, 6–9 et 10–13 les encodages, et le canal 14 lit le premier élément du plan 6 d’entrée, pour toute la sortie. La disposition planaire écrit 15 canaux, la disposition HWC16 met aussi le dernier mot à +0. [Source CUDA](../../../../src/gpu/cuda/backend/rife_fused_kernels.cu) · [Paramètres CUDA](../../../../src/gpu/cuda/backend/rife_fused_kernels.h)

## Interface NCNN

| Shader | Tampons set 0 en ordre de liaison | Spécialisations dans l’ordre des identifiants | Dispatch |
| --- | --- | --- | --- |
| `rife_entry` | Entrée FP16 11 plans, E(A) FP16, E(B) FP16, X0 FP16 | w, h, réduction, cstep entrée, cstep encodages, cstep X0, encodages HWC4 (0 ou 1), pitch X0 (0 ou 16) | `8×17×1` groupes, `32×8×1` fils |
| `x0_to_f32` | X0 FP16, entrée B0 FP32 pack1 | w X0, h X0, cstep X0, pitch X0, cstep sortie | `8×17×15` groupes, `32×8×1` fils |

Les pas sont exprimés en éléments. Pour un `VkMat` planaire, le pas correspond à `cstep`. Les entrées HWC4 et la sortie HWC16 sont des suites contiguës, représentées par des `VkMat` 1D. Les deux encodages partagent le même format. B0 reçoit les 15 canaux sur CUDA en FP16. Le pont `x0_to_f32` élargit ces valeurs déjà arrondies afin de fournir le tenseur planaire attendu par un B0 NCNN FP32. Pour brancher le port après un encodeur NCNN intégralement FP32, les entrées de `rife_entry` demandent au préalable les mêmes limites FP16 que le CUDA. La sonde couvre l’entrée de B0, sans exécuter le réseau B0.

## Préparer et compiler sans GPU

À la racine du dépôt, avec Slang 2026.18.2, SPIRV-Tools 2026.4 et le SDK local NCNN 20261020 d’adoption déjà construit.

```bash
root="$PWD/reports/portabilite-kirari-20261130"
p="$root/kirari-bake/rife-entry"
out=/tmp/kirari-rife-entry-slang
sdk=/tmp/kirari-ncnn-adopt-src/span-install
deps=/home/ta2b/ajp-deps-main
kirari="$PWD/build/linux-prefix-cuda-release/src"

bash "$p/compile_shaders.sh" "$PWD/build/rd-slang/usr/bin/slangc" "$out"
python3 -B "$p/prepare.py" "$root/graph-recipe-probe/rife-replay/rife-425-replay-v1.json" \
  > "$out/capture-entry-contract.json"
c++ -std=c++23 -O2 -Wall -Wextra -Werror -I "$PWD/src" -isystem "$deps/include" \
  -DVK_NO_PROTOTYPES -DSPDLOG_COMPILED_LIB -DSPDLOG_USE_STD_FORMAT \
  -Wno-missing-field-initializers -c "$root/kirari-bake/kirari_context_probe.cpp" \
  -o "$out/kirari_context_probe.o"
c++ -std=c++23 -O2 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror \
  -I "$PWD/src" -isystem "$sdk/include" -DKIRARI_NCNN_ADOPT_CONTEXT "$p/replay.cpp" \
  "$out/kirari_context_probe.o" "$kirari/gpu/vulkan/compute/libkirari_vk_compute.a" \
  "$kirari/core/libkirari_core_log.a" "$kirari/core/libkirari_core_os.a" "$deps/lib/libspdlog.a" \
  -L "$sdk/lib" -Wl,-rpath,"$sdk/lib" -lncnn -ldl -pthread -o "$out/replay-borrowed"
"$out/replay-borrowed" "$out/rife_entry.spv" "$out/x0_to_f32.spv" --verify-spv
```

Les deux modules validés pour Vulkan 1.2 demandent le stockage de 16 bits. Le script de compilation réduit les capacités émises par Slang, puis réassemble et valide le résultat. La réflexion NCNN reconnaît quatre tampons et huit spécialisations pour l’entrée, deux tampons et cinq spécialisations pour le pont. L’oracle indépendant calcule la moyenne sur des mantisses entières et réalise 59 094 départages vers l'entier inférieur pair et 57 668 vers le supérieur pair par configuration.

## Qualifier sur le créneau GPU réservé

```bash
timeout -k 5s 60s "$out/replay-borrowed" "$out/rife_entry.spv" "$out/x0_to_f32.spv" --borrowed
```

Le rejeu teste les quatre combinaisons d’encodage planaire ou HWC4 et de sortie planaire ou HWC16. Chaque combinaison compare à l’oracle 489 600 valeurs FP16 et leur élargissement exact en FP32. Les cas HWC16 vérifient également que les 32 640 mots de bourrage initialement empoisonnés deviennent +0. Le plan de temps contient une seule valeur finie au premier élément. L’entrée et le pont sont enregistrés dans le même `VkCompute`, sans transfert hôte entre les deux dispatchs.

## Résultat sur RTX 4070 Ti

Les quatre configurations passent sur le `VkDevice` emprunté de Kirari. Les 3 916 800 comparaisons FP16 et FP32 sont exactes au bit. Les 65 280 mots de bourrage HWC16 valent +0. La file de Kirari accepte une soumission après l’arrêt de NCNN. Le journal atteste le pilote NVIDIA 620.73.04 et Vulkan 1.3. [Résultat](replay-borrowed-4070ti.txt) · [Journal](replay-borrowed-4070ti.log)

## Raccordement au rejeu NCNN FP32

`pair_rgb_to_f32` élargit trois plans RGB du tenseur de paire FP16 pour l’encodeur E. `rife_entry_ncnn_f32` reçoit les sorties d’encodeur FP32 pack1 ou pack4. Il applique l’arrondi CUDA FP16 à chaque échantillon lu, puis à chaque moyenne, et écrit la valeur élargie directement dans X0 FP32 pack1. L’instant est lu dans le premier élément du plan 6 de la paire, où il est déjà en FP16. Ces deux shaders utilisent le bloc 32×8×1 et le set 0 suivant.

| Shader | Tampons par numéro de liaison | Spécialisations par numéro d’identifiant | Dispatch |
| --- | --- | --- | --- |
| `pair_rgb_to_f32` | 0 paire FP16, 1 RGB FP32 pack1 | 0 w, 1 h, 2 `cstep` paire, 3 premier canal (0 pour A, 3 pour B), 4 `cstep` RGB | `ceil(w/32) × ceil(h/8) × 3` groupes, une invocation par canal de pixel |
| `rife_entry_ncnn_f32` | 0 paire FP16, 1 E(A) FP32, 2 E(B) FP32, 3 X0 FP32 pack1 | 0 w, 1 h, 2 réduction, 3 `cstep` paire, 4 `cstep` E(A), 5 `cstep` E(B), 6 `cstep` X0, 7 `elempack` E(A), 8 `elempack` E(B) | `8×17×1` groupes en 1920×1088, une invocation par pixel avec 15 écritures planaires |

```bash
bash "$p/compile_ncnn_f32.sh" "$PWD/build/rd-slang/usr/bin/slangc" "$out"
```

Les deux SPIR-V passent `spirv-val` pour Vulkan 1.2 avec `StorageBuffer16BitAccess` et `Shader`. Le C++ émis par Slang a été exécuté sur processeur contre une conversion `_Float16` indépendante. L’arrondi passe un million d’encodages binary32 et 190 458 points sur ou autour des seuils d’égalité binary16. La sonde CPU couvre aussi les quatre combinaisons de packs E(A)/E(B), les pas de plan distincts, le bourrage des sorties et la conversion des deux vues RGB. Les NaN sont comparés comme classe dans le test de l’arrondi.

## Préparation de la paire GPU

`prepare_pair.slang` porte directement `rife_input` de CUDA. Deux vues RGB FP16 fournissent les six premiers plans. Le shader applique le bord noir ou répliqué et écrit l'instant sur le plan 6 si la recette le demande. Le maillage et ses pas occupent les plans 7 à 10 dans la variante complète. Les plans inutilisés gardent leur contenu. Les constantes décrivent la fenêtre, les trois pas de plan et les variantes. Les deux mots dynamiques portent l'instant et le niveau du noir au format binary16.

Le SPIR-V du script ci-dessus passe la validation Vulkan 1.2. La sonde `check_prepare_pair.cpp` donne 22 991 232 mots exacts sur RTX 4070 Ti face à l'oracle C++, pour la forme 1920×1088 et trois variantes 24×16 contrôlant tous les plans. Elle réserve la lecture hôte à cette comparaison. [Journal GPU](prepare-pair-rtx-4070ti.txt)
