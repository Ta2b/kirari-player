# SPAN Balanced · C3, porte et concaténation du bloc 8

Ce shader reprend le calcul du noyau CUDA `span_native::vertical::gate_cat<64>` du SPAN Balanced C64. Les nœuds 24, 49, 74, 99 et 124 de la [capture 3](../span-capture-bridge-v1.json) lisent T2, X1, S0, K1 et T1, puis écrivent S0. Le profil de capture traite 960×540 pixels internes en cinq bandes de lignes, `[0,80)`, `[80,208)`, `[208,336)`, `[336,464)`, `[464,540)`.

Le port conserve Winograd F(2,3) sur les lignes et les trois prises horizontales directes. Les transformées d’entrée et des poids sont arrondies en FP16. Après la transformée inverse, la sortie C3 est d’abord arrondie en FP16, puis le biais forme v32. La 1×1 lit FP16(v32) et le résidu lit v32. Le produit de la porte et du résidu devient un Gate8 FP16 avant le `conv_cat`. La concaténation multiplie ses quatre sources dans l’ordre `[S0, Gate8, K1, T1]`. [CUDA Winograd et porte](../../../../src/gpu/cuda/backend/span_native_wino_vertical.cuh), [CUDA concaténation](../../../../src/gpu/cuda/backend/span_native_vertical_cat.cuh).

Le shader est une **référence scalaire**. Il réduit chaque groupe de 16 produits en FP32 puis arrondit l’accumulateur en FP16. L’ordre interne et la précision d’un `mma.sync.aligned.m16n8k16…f16` NVIDIA peuvent différer. La tangente hyperbolique Slang peut également différer de `tanh.approx.f32` CUDA. Le port conserve les frontières d’arrondi. La qualification matérielle devra mesurer les écarts éventuels.

## Interface

Le point d’entrée est `main` avec 64 fils locaux. Le set 0 contient ces huit StorageBuffer. Les cinq images de traits sont FP16 HWC64 contiguës.

| Binding | Mémoire | Rôle |
|---:|---|---|
| 0 | T2 | Sortie C2/ReLU du bloc 8, avec halo de l’image entière |
| 1 | X1 | Gate7, résidu du bloc 8 |
| 2 | S0 | Stem en entrée, résultat C64 de `conv_cat` en sortie |
| 3 | K1 | Gate1 |
| 4 | T1 | C1/ReLU du bloc 8 |
| 5 | Poids FP16 | Trois dispositions contiguës décrites ci-dessous |
| 6 | Biais FP32 | `[C3, porte, cat]`, 64 éléments chacun |
| 7 | Masque u32 | Un bit par tuile de 32×8, en ordre raster. Un mot suffit si le masque est désactivé |

Les paramètres poussés sont cinq `uint32_t` consécutifs, `{width, height, row_begin, row_end, use_mask}`. `row_end=0` indique la hauteur entière. Vérifier les vues avec [GateCatParams](gate_cat_abi.h), puis lancer `width × group_rows × 1` groupes. Chaque groupe possède un pixel en largeur et une paire de lignes adjacentes. Les fils finissent leurs lectures de S0 avant son écrasement par le groupe. Les entrées autres que S0 doivent rester distinctes. Les lignes exclues par la bande ou le masque restent intactes.

Les 69 632 éléments de poids FP16 du binding 5 sont, dans l’ordre, C3 transformé `[dx][point Winograd][CI][CO]`, porte `[CI][CO]`, cat `[source][CI][CO]`. Il s’agit du rangement logique du port. Les fragments CUDA `uint4` déjà packés pour `ldmatrix` exigent une remise en forme avant réemploi. Le port prend des vues HWC64 pleines et conserve la bande de sortie. L’adaptation de tampons circulaires à pas non nul reste à faire si le runner les utilise.

## Contrôle effectué

Le shader SPIR-V 1.4 passe `spirv-val` pour Vulkan 1.2. Il déclare `StorageBuffer16BitAccess` et garde les conversions de sortie en RTE. Les trois barrières de groupe sont visibles dans le SPIR-V. Le CPU compile le même calcul Slang en sérialisant ses trois phases et en conservant l’arrondi intermédiaire RTE. Ce contrôle CPU ne couvre pas les barrières Vulkan.

| Témoin CPU 35×13 HWC64 | Éléments | Valeurs différentes |
|---|---:|---:|
| Activations et poids dyadiques | 29 120 | 0 |
| Poids d’origine, activations ORT sur l’image archivée | 29 120 | 0 |
| Même image, bande impaire `[3,12)` et masque partiel | 29 120 | 0 |

Le troisième témoin met à jour 18 432 éléments et conserve tous les autres mots de S0. Pour les deux témoins réels, la préparation prend un recadrage RGB 70×26 de l’entrée de capture authentifiée. Elle extrait les cinq activations B8 par ONNX Runtime CPU FP32 et les convertit en HWC FP16. Elles ne sont pas un dump des activations CUDA. Le modèle scalaire NumPy évalue les mêmes frontières K16 avec une vectorisation indépendante de la simulation Slang. [Reçu CPU](results-cpu.json).

### Reproduction

```bash
repo="$PWD"
proof="$repo/reports/portabilite-kirari-20261130/kirari-bake/span-native-glue"
sdk="$repo/build/rd-slang/usr"
model="$repo/build/lecteur-zml/src/app/models/onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx"
rgb="$repo/build/chantier-nvidia/graph-recipe-probe/span-vulkan-replay-v1/auto-full-b128/X.raw"
work=$(mktemp -d)
bash "$proof/compile.sh" "$sdk" "$work" || exit
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 "$HOME/.local/share/kirari-modelopt/venv/bin/python" -B \
  "$proof/verify_cpu.py" "$work/replay_cpu" "$model" "$rgb" "$work/fixtures"
```

`gate-cat-ncnn.spv` et les huit vues dans chaque sous-dossier `fixtures` servent au rejeu Vulkan NCNN. La variante ajoute le nom de type `parameter` demandé par la réflexion de NCNN pour les constantes poussées. `expected.f16` contient l’oracle du modèle scalaire et `actual.f16` le rejeu C++.

## Rejeu matériel sur le VkDevice de Kirari

Sur la RTX 4070 Ti, pilote 620.73.04, la première variante a conservé l’identité des sorties entre les bandes et laissé les entrées en lecture seule intactes. L’oracle numérique a cependant refusé les trois cas. Les maxima sont 1,22 × 10⁻⁴ sur le témoin dyadique et 7,32 × 10⁻⁴ sur les deux témoins réels, soit 768 et 1 240 ULP FP16 près de zéro. Le dyadique GPU est bit à bit identique à l’oracle recalculé en supprimant l’arrondi intermédiaire entre les blocs K16. L’arrondi vers zéro, l’arrondi des ex æquo à l’opposé de zéro et le flush des sous-normaux seuls ne reproduisent pas ce résultat. [Reçu du premier passage](results-vulkan-r1.json).

La seconde variante encode l’arrondi intermédiaire FP16 RTE par opérations entières explicites. Elle passe la même porte exacte avec **0 mot différent sur 87 360** sur le VkDevice emprunté. Le rejeu par bandes est exact, le masque et les zones hors bande conservent S0 et les sept entrées en lecture seule sont intactes. La file Kirari reste utilisable après l’arrêt de NCNN. Le binaire chargé avait le SHA-256 `ffb22a2e2f8088ef9270cb4c238218c14f7248300a8c779eb24d3232e8a5bf91`. [Reçu du second passage](results-vulkan-r2.json), [sorties et relevés du banc](../../../../build/kirari-bake/span-native-gpu-v2).

```bash
ncnn=/tmp/kirari-ncnn-adopt-src/span-install
deps=/home/ta2b/ajp-deps-main
kirari="$repo/build/linux-prefix-cuda-release/src"
bake="$repo/reports/portabilite-kirari-20261130/kirari-bake"
c++ -std=c++23 -O2 -Wall -Wextra -Werror -I "$repo/src" -isystem "$deps/include" \
  -DVK_NO_PROTOTYPES -DSPDLOG_COMPILED_LIB -DSPDLOG_USE_STD_FORMAT \
  -Wno-missing-field-initializers -c "$bake/kirari_context_probe.cpp" -o "$work/context.o" || exit
c++ -std=c++23 -O2 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror \
  -I "$repo/src" -isystem "$ncnn/include" "$proof/replay_vulkan.cpp" \
  "$work/context.o" "$kirari/gpu/vulkan/compute/libkirari_vk_compute.a" \
  "$kirari/core/libkirari_core_log.a" "$kirari/core/libkirari_core_os.a" "$deps/lib/libspdlog.a" \
  -L "$ncnn/lib" -Wl,-rpath,"$ncnn/lib" -lncnn -ldl -pthread -o "$work/replay_vulkan" || exit
"$work/replay_vulkan" "$work/gate-cat-ncnn.spv" "$work/fixtures/actual" --verify-spv

# Exécuter uniquement dans le créneau GPU réservé, sous les deux verrous.
mkdir "$work/vulkan"
for case in dyadic actual actual-masked-band; do
  timeout -k 5s 45s "$work/replay_vulkan" "$work/gate-cat-ncnn.spv" "$work/fixtures/$case" \
    --borrowed "$work/vulkan/$case.f16" || exit
done
"$HOME/.local/share/kirari-modelopt/venv/bin/python" -B "$proof/compare_gpu.py" \
  "$work/fixtures" "$work/vulkan" "$work/results-vulkan.json"
```

Le [comparateur CUDA](replay_cuda.cu) prépare les mêmes huit vues et utilise directement le noyau d’origine `gate_cat<64>` sur les mêmes données. NVCC l’a compilé en SM89 avec les avertissements traités comme erreurs. ptxas relève 168 registres et zéro spill ou pile. Le prévol des trois jeux de poids packés est passé sur CPU. Les trois exécutions CUDA sur RTX ont terminé. Vulkan reproduit l'oracle scalaire exactement. Sur le recadrage réel, l'écart maximal Vulkan/CUDA est de 0,000977 et le p99 est de 0,000367. Les mots hors bande restent intacts. Le contrôle de l'effet de ces écarts dans la chaîne SPAN complète reste à faire. [Reçu comparatif](results-vulkan-vs-cuda.json) · [Compilation ptxas](cuda-compile-ptxas.log)

Pour une voie sur Tensor Cores, une tuile coopérative doit conserver les produits K16 à accumulation FP16 et leurs frontières, puis garder la porte dans la tuile. Il faut relever les formes coopératives réellement exposées par le VkDevice et comparer les sorties sur des entrées intermédiaires CUDA identiques. Le passage par un accumulateur FP32 complet changerait le calcul. La version scalaire ne donne aucune indication de débit.
