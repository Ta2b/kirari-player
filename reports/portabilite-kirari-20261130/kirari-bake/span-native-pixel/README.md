# Épilogue natif SPAN Balanced `to_pixel`

Le graphe CUDA 3 contient 125 lancements de corps. Les cinq `conv_1`, quarante C1, quarante C2, trente-cinq C3 et cinq `c3_gate_cat` couvrent chacun une partie du corps. Le dernier `gate_cat` écrit S0. La recette identifie ensuite `/to_pixel/eval_conv/Conv` comme épilogue hors graphe. Ce port suit `NativeBody::launch_tail` dans la source construite pour la capture, avec `conv_kernel<64,48,9,1,kNhwc,kPixel,false,kF16>`. Le profil C64 Auto emploie les poids directs. [Inventaire CUDA](../span-capture-bridge-v1.json), [appel CUDA archivé](../../../../build/chantier-nvidia/upgrade-11.5-20261130/src/src/gpu/cuda/backend/span_native16.cu).

Le shader lit S0 HWC64, calcule les 48 sorties de la 3×3 directe, ajoute le biais et écrit le résultat via DepthToSpace(4, CRD). Le canal `16×c + 4×bh + bw` donne le plan `c` et le pixel `(4x+bw, 4y+bh)`. La convolution conserve les 36 étapes K16, les arrondis FP16 et la saturation qui précède le stockage FP16. Le modèle scalaire réduit les produits FP32 à l’intérieur de chaque K16. Le MMA FP16 CUDA peut donner des écarts. La quantification du ring démarre de la valeur arrondie FP16, borne les canaux entre 0 et 1 et écrit un alpha opaque. Pour RGB10A2, le port reprend le tramage TPDF par coordonnée du CUDA avec ses deux sels, lorsque demandé.

Cinq modules SPIR-V sélectionnent le tenseur FP16, l’une des deux images ou les deux sorties simultanément. Les modules image écrivent directement du RGBA16 UNORM ou A2B10G10R10 UNORM. L’appelant doit activer `shaderStorageImageExtendedFormats`, vérifier le support stockage du format et lier la vue en `GENERAL`. Les transitions de slot, sémaphores et durées de vie restent gérés par le lecteur. Le module du ring conserve l’ordre et la saturation des codes du CUDA. La qualification colorimétrique HDR reste indépendante de cet épilogue.

| Binding | Mémoire | Rôle |
|---:|---|---|
| 0 | FP16 | S0 HWC64 |
| 1 | FP16 ou image de stockage | Résultat FP16 NCHW, RGBA16 ou RGB10A2 selon le module |
| 2 | u32 | 13 824 mots de la disposition CUDA `span_native::pack`, 4 fragments K16 et 3 paires N8 par prise |
| 3 | FP32 | 48 biais |
| 4 | u32 | Masque raster, tuiles 32×8 à partir de `row_begin` comme le CUDA direct |
| 5 | FP16 | Résultat NCHW supplémentaire pour les deux modules à sorties simultanées |

Les huit paramètres poussés sont `{width, height, row_begin, row_end, use_mask, surf_width, surf_height, dither}`. Les deux premières dimensions sont celles de S0. Le tenseur de sortie couvre `4×width × 4×height`. La surface peut être plus petite, avec un recadrage partant de l’origine. La grille est `width × (row_end - row_begin) × 1` avec 16 fils locaux, un par sous-pixel. Une barrière partage le halo parmi les 16 fils. Le masque et la bande conservent les valeurs préexistantes hors région.

## Preuves

Les poids et biais correspondent aux initialisateurs ONNX et aux données exportées de la recette. Le comparateur compilé depuis la source CUDA archivée exécute sur CPU le même `span_native::pack` et retrouve les 13 824 mots de chaque fixture. La compilation SM89 relève 106 registres, 1 barrière et aucun spill ou stack. Les trois fixtures isolées couvrent un calcul dyadique, le S0 issu d’ORT sur l’image de capture et une surface impaire avec bande, masque et tramage. Le cas supplémentaire relit le S0 exact du rejeu Slang CPU de `gate_cat` et confirme le raccord. Les cinq sorties totalisent 547 610 mots exacts sur ces quatre cas, y compris les deux variantes simultanées. Le rejeu C++ vérifie les codes que les modules image écrivent. Les modules SPIR-V passent `spirv-val` et l’inspection des formats, de la taille locale et de la barrière. La parité du MMA, les écritures image Vulkan et le débit restent à mesurer sur GPU. [Reçu CPU](results-cpu.json), [compilation CUDA](cuda-compile-ptxas.log).

## Reproduction

```bash
repo="$PWD"
p="$repo/reports/portabilite-kirari-20261130/kirari-bake"
w="$repo/build/chantier-nvidia/graph-recipe-probe"
native="$repo/build/chantier-nvidia/upgrade-11.5-20261130/src/src"
b="$repo/build/kirari-bake/span-native-pixel"
model="$repo/build/lecteur-zml/src/app/models/onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx"
bash "$p/span-native-pixel/compile.sh" "$repo/build/rd-slang/usr" "$b"
nvcc -std=c++20 -O3 -arch=sm_89 -Werror all-warnings -Xcompiler=-Wall,-Wextra,-Werror -Xptxas=-v \
  -I "$native" "$p/span-native-pixel/replay_cuda.cu" -o "$b/replay_cuda" > "$b/ptxas.log" 2>&1
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 "$HOME/.local/share/kirari-modelopt/venv/bin/python" -B \
  "$p/span-native-pixel/check.py" "$b" "$model" "$w/span-vulkan-replay-v1/auto-full-b128" \
  "$p/span-capture-bridge-v1.json" "$b/fixtures" > "$b/results-cpu.json"
```

Ajouter `--from-gate-cat /chemin/vers/fixtures/actual/actual.f16` à la commande Python pour contrôler le raccord. Le générateur vérifie l’empreinte de cette sortie issue du [contrôle gate_cat](../span-native-glue/README.md). Le comparateur CUDA dispose des modes explicites `--verify-pack` sur CPU et `--local-authorized planar|rgba16|rgb10a2 SORTIE` sous les verrous GPU Kirari.
