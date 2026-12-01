# SPAN Balanced C1/C2 ReLU et stem C64

Le port statique couvre la convolution verticale avec épilogue ReLU du nœud 26 du graphe CUDA 3. Le symbole archivé est `span_native::vertical::convolution<64, false, true, true, false>`. Ce lancement lit S0 et écrit T1 pour le bloc 1, lignes [126,254) de la grille de traits 960×540. Il suit le `conv_1` 25, premier lancement de la nouvelle bande après le `c3_gate_cat` 24. Les nœuds 1, 51, 76 et 101 appellent le même C1/ReLU du bloc 1 pour leur bande. [Capture](../span-capture-bridge-v1.json), [CUDA](../../../../src/gpu/cuda/backend/span_native_wino_vertical.cuh).

Le shader transforme quatre lignes à la fois sur les trois prises horizontales. Il partage cette transformée dans un groupe de 64 fils, un par canal, pour un pixel et une paire de lignes. La convolution effectue quatre accumulations Winograd, chacune dans l'ordre prise horizontale puis paquet K16. Elle arrondit en FP16 à chaque frontière K16, borne les sommes finies, applique la transformée inverse, arrondit la valeur de convolution en FP16, puis applique le biais FP32 et le ReLU avant l'écriture FP16. Le halo lit l'image de traits entière. Le masque conserve la grille CUDA 32×8.

| Binding | Mémoire | Rôle |
|---:|---|---|
| 0 | FP16 | S0, HWC64 contigu à la taille entière |
| 1 | FP16 | T1, HWC64 contigu à la taille entière |
| 2 | u32 | 24 576 mots dans la disposition originale `vertical::pack<64>` |
| 3 | FP32 | 64 biais |
| 4 | u32 | Masque par tuile, ordre raster. Un mot suffit si le masque est désactivé |

Les paramètres poussés sont cinq u32 contigus `{width, height, row_begin, row_end, use_mask}`. Le lanceur borne la bande à `0 ≤ row_begin < row_end ≤ height`. La grille est `width × ceil((row_end - (row_begin & ~1))/2) × 1`. S0 et T1 occupent des intervalles distincts. Le profil vertical utilise les tampons pleins du backend CUDA. La disposition des poids est consommée directement, avec décodage exact des mots stockés et sans repaqueter les poids en Vulkan.

Le CUDA emploie des MMA FP16. Le port conserve la suite des paquets K16 et leurs frontières d'arrondi avec un produit scalaire FP32 dans chaque paquet. L'ordre des additions à l'intérieur d'un MMA matériel et sa précision peuvent donner des écarts. La version Slang sert à la parité et l'intégration fonctionnelle. Le coût et une variante à matrices coopératives restent à évaluer.

## Vérification

SPIR-V 1.4 validé pour Vulkan 1.2, une barrière de groupe, conversions de stockage FP16 RTE, cinq bindings et cinq mots de push constants reconnus par NCNN. La voie C++ générée par Slang désactive la contraction FP sur l'hôte, car son générateur ignore `precise`. L'oracle NumPy indépendant compare exactement 87 360 mots sur trois cas, dont une bande impaire masquée qui modifie 11 008 mots et préserve tout le reste. Les poids C1 d'origine sont vérifiés contre les données numériques de la capture. L'activation S0 est issue d'ORT CPU FP32 sur le recadrage 70×26 de l'image de capture, convertie HWC FP16. [Résultats CPU](results-cpu.json).

Le premier comparateur C1 appelle la spécialisation à trois paramètres du checkout. Le précontrôle CPU vérifie ses 24 576 mots packés sur chaque fixture via `vertical::pack<64>`. La version C2 ci-dessous compile le symbole à cinq paramètres de la source archivée qui correspond au binaire capturé. La compilation NVCC 13.5 en SM89 relève 168 registres, 1 barrière et aucun spill ou stack. [Compilation ptxas](cuda-compile-ptxas.log).

Sur la RTX 4070 Ti, pilote 620.73.04, Vulkan 1.3, les trois cas Vulkan reproduisent exactement les 87 360 mots de l’oracle. Le rejeu CUDA est exact sur le cas dyadique. Sur les deux cas avec poids réels, la différence Vulkan/CUDA est de 0,000488 au maximum et 0,000244 au p99 sur les mots actifs. Les deux voies préservent les mots masqués ou hors bande. Les quatre entrées Vulkan en lecture seule sont intactes et la file Kirari reste utilisable après l’arrêt de NCNN. [Comparaison](results-vulkan-vs-cuda.json), [relevés du banc](../../../../build/kirari-bake/span-native-conv/gpu-v1).

## Reproduction

```bash
repo="$PWD"
p="$repo/reports/portabilite-kirari-20261130/kirari-bake/span-native-conv"
b="$repo/build/kirari-bake/span-native-conv"
capture="$repo/build/chantier-nvidia/graph-recipe-probe/span-vulkan-replay-v1/auto-full-b128"
model="$repo/build/lecteur-zml/src/app/models/onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx"
bash "$p/compile.sh" "$repo/build/rd-slang/usr" "$b"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 "$HOME/.local/share/kirari-modelopt/venv/bin/python" -B \
  "$p/check.py" "$b/replay_cpu" "$model" "$capture/X.raw" "$capture" "$b/fixtures"
bash "$p/build-runners.sh" /tmp/kirari-ncnn-adopt-src/span-install "$repo/build/linux-prefix-cuda-release" \
  /home/ta2b/ajp-deps-main "$b"
```

Sous les verrous GPU Kirari, dans un répertoire de résultats neuf.

```bash
for case in dyadic real real-masked-band; do
  f="$b/fixtures/$case"
  timeout -k 5s 45s "$b/replay_vulkan" "$b/c1-relu.spv" "$f" --borrowed "$b/$case-vk.f16" || exit
  cmp "$b/$case-vk.f16" "$f/expected.f16" || exit
  timeout -k 5s 45s "$b/replay_cuda" "$f" --local-authorized "$b/$case-cuda.f16" || exit
done
```

Une fois regroupés les fichiers des deux voies dans le même répertoire, comparer les mots actifs et les zones conservées.

```bash
"$HOME/.local/share/kirari-modelopt/venv/bin/python" -B "$p/compare_outputs.py" \
  "$b/fixtures" "$b" "$b/c1-relu.spv" "$b/results-vulkan-vs-cuda.json"
```

## Stem `conv_1`, nœud 25

Le premier lancement après `gate_cat` est `span_native::conv_kernel<16,64,9,1,kImage,kPlain,false,kF16>`, lignes [128,256). Il lit l'image entière NCHW FP16 3×1080×1920 et écrit cette bande de S0 HWC64. [Chargement et dégroupage CUDA](../../../../src/gpu/cuda/backend/span_native16_kernels.cuh), [convolution CUDA](../../../../src/gpu/cuda/backend/span_native_conv.cuh).

Le shader `stem.slang` fusionne le dégroupage avec le chargement du halo, comme CUDA. Chaque canal RGB produit quatre canaux correspondant aux coordonnées (0,0), (0,1), (1,0) et (1,1) du pixel 2×2. Les quatre entrées de remplissage sont nulles. Le produit 3×3 conserve les neuf étapes K16 à accumulation FP16 et le biais FP32 avant stockage FP16. Le masque direct utilise l’origine de la bande, comme le noyau CUDA direct. La capture n'active aucun masque. La forme de dispatch est `width × (row_end - row_begin) × 1`. Les cinq bindings et les paramètres sont ceux décrits plus haut, avec RGB au binding 0, S0 au binding 1 et 4 608 mots de poids originaux au binding 2.

Trois cas CPU et les mêmes cas Vulkan reproduisent exactement l’oracle sur 87 360 mots. Le noyau CUDA est exact sur le cas dyadique. L’écart Vulkan/CUDA sur les deux cas réels est de 0,000488 au maximum et 0,000244 au p99 des mots actifs. Les zones hors bande ou masquées sont identiques dans les deux voies. Les quatre entrées Vulkan restent intactes et la file Kirari reste utilisable après la destruction de l’instance NCNN. La compilation CUDA SM89 relève 96 registres, 1 barrière et aucun spill ou stack. [CPU](results-stem-cpu.json), [comparaison GPU](results-stem-vulkan-vs-cuda.json), [compilation CUDA](stem-cuda-compile-ptxas.log), [logs bruts](../../../../build/kirari-bake/span-native-stem/gpu-v1).

Le rejeu CPU raccorde aussi le S0 issu de `stem.slang` à `c1_relu.slang`. Il vérifie exactement les 29 120 mots de T1 sur le recadrage réel. Les tests GPU mesurent ces deux noyaux séparément. [Résultat de la chaîne CPU](results-stem-c1-chain-cpu.json).

Pour reproduire le stem, changer le dossier de sortie et ajouter l’option `stem` aux deux scripts de compilation. Les commandes GPU précédentes se rejouent avec `stem.spv`. La comparaison accepte `--stem` pour interpréter le masque du noyau direct.

```bash
s="$repo/build/kirari-bake/span-native-stem"
bash "$p/compile.sh" "$repo/build/rd-slang/usr" "$s" stem
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 "$HOME/.local/share/kirari-modelopt/venv/bin/python" -B \
  "$p/check.py" --stem "$s/replay_cpu" "$model" "$capture/X.raw" "$capture" "$s/fixtures"
bash "$p/build-runners.sh" /tmp/kirari-ncnn-adopt-src/span-install "$repo/build/linux-prefix-cuda-release" \
  /home/ta2b/ajp-deps-main "$s" stem

CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 "$HOME/.local/share/kirari-modelopt/venv/bin/python" -B \
  "$p/check.py" --from-stem "$s/fixtures/real" "$b/replay_cpu" "$model" "$capture/X.raw" "$capture" "$b/fixtures"
```

## C2/ReLU vertical, huit blocs et cinq bandes

Les 40 nœuds `c2_relu` de la capture 3 emploient exactement le même symbole CUDA que leurs prédécesseurs `c1_relu`. Le profil utilise `convolution<64, false, true, true, false>` avec 128 fils et 29 376 octets partagés par bloc. Dans la source compilée pour la capture, `L1Input=true` sélectionne le chargement `cp.async.ca` du halo et `DirectRelu=false` conserve le même épilogue. Pour chaque bloc, les cinq bandes C2 enregistrées couvrent les 540 lignes sans trou ni recouvrement. Le shader Slang C1/ReLU déjà compilé est aussi le shader C2/ReLU. Binder T1 au binding 0, T2 au binding 1 et les poids et biais C2 du bloc aux bindings 2 et 3. Chaque image de traits conserve la disposition HWC64. [Source CUDA de la capture](../../../../build/chantier-nvidia/upgrade-11.5-20261130/src/src/gpu/cuda/backend/span_native_wino_vertical.cuh), [reçu des nœuds et de la parité](results-c2-cpu.json).

Les poids et biais des huit convolutions correspondent exactement aux initialisateurs ONNX et aux données numériques exportées par la recette. Le précontrôle du comparateur CUDA de la capture confirme les 196 608 mots packés. Le rejeu C++ issu de Slang reproduit exactement 262 080 mots FP16 de l’oracle scalaire sur huit recadrages des activations T1 après ReLU, plus le cas B8 avec bande impaire et masque. Les activations proviennent d’ORT CPU sur un recadrage de l’image de la capture. Ce contrôle n’exécute pas ses 40 dispatchs en pleine résolution. La compilation CUDA du symbole archivé donne 168 registres et aucun spill ou stack en SM89. [Compilation ptxas de la capture](c2-capture-cuda-ptxas.log).

```bash
w="$repo/build/chantier-nvidia/graph-recipe-probe"
native="$repo/build/chantier-nvidia/upgrade-11.5-20261130/src/src"
c2="$repo/build/kirari-bake/span-native-c2"
mkdir -p "$c2"
nvcc -std=c++20 -O3 -arch=sm_89 -Werror all-warnings -Xcompiler=-Wall,-Wextra,-Werror -Xptxas=-v \
  -DSPAN_CAPTURE_ARCHIVE -I "$native" "$p/replay_cuda.cu" -o "$c2/replay_cuda_capture" > "$c2/ptxas-capture.log" 2>&1
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 "$HOME/.local/share/kirari-modelopt/venv/bin/python" -B \
  "$p/check_c2.py" "$b/replay_cpu" "$c2/replay_cuda_capture" "$b/c1-relu.spv" "$model" "$capture" \
  "$p/../span-capture-bridge-v1.json" "$w/production-v2/span-c64-vertical-recipe.json" \
  "$w/production-v2/captures.ndjson" "$c2/fixtures" > "$c2/results-cpu.json"
```

Le rejeu matériel des activations C2 peut utiliser le même shader et les mêmes lanceurs. Ni débit ni parité CUDA/Vulkan sur les activations C2 n’ont été mesurés.

```bash
case=block-8
f="$c2/fixtures/$case"
timeout -k 5s 45s "$b/replay_vulkan" "$b/c1-relu.spv" "$f" --borrowed "$c2/$case-vk.f16"
cmp "$c2/$case-vk.f16" "$f/expected.f16"
timeout -k 5s 45s "$c2/replay_cuda_capture" "$f" --local-authorized "$c2/$case-cuda.f16"
```
