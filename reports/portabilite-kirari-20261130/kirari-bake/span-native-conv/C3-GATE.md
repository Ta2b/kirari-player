# SPAN Balanced C3 et porte des blocs 1 à 7

Le port Slang couvre les 35 nœuds `c3_gate` du graphe CUDA 3 de la recette SPAN Balanced C64. Tous appellent le symbole de la source archivée `span_native::vertical::convolution<64, true, true, true, false>` avec 128 fils et 29 376 octets de mémoire partagée CUDA par bloc. Chaque C3 suit son C2/ReLU et les cinq bandes de chaque bloc couvrent les 540 lignes. Les cinq C3 du bloc 8 suivent le portage distinct `gate_cat`, où la concaténation est déjà fusionnée. [Capture](../span-capture-bridge-v1.json), [source CUDA archivée](../../../../build/chantier-nvidia/upgrade-11.5-20261130/src/src/gpu/cuda/backend/span_native_wino_vertical.cuh).

Le shader partage la transformée et le décodage des poids avec le port C1/C2. Après la convolution verticale F(2,3) et les frontières d’arrondi K16, il applique la transformée inverse, arrondit en FP16 et ajoute le biais de C3 en FP32. La 1×1 lit cette valeur ramenée en FP16. Le résidu conserve sa valeur FP32. La porte produit `(v32 + skip) × tanh(attention + biais)` et stocke en FP16. Le port conserve la suite des paquets et arrondis K16 avec une réduction scalaire FP32 à l’intérieur de chaque paquet. CUDA emploie le MMA FP16 et `tanh.approx.f32`, dont l’effet numérique est à vérifier sur matériel.

| Binding | Mémoire | Rôle |
|---:|---|---|
| 0 | FP16 | T2 HWC64, avec halo de l’image entière |
| 1 | FP16 | Sortie HWC64, K1 ou X0/X1 selon le bloc |
| 2 | u32 | 24 576 mots de C3 dans la disposition originale `vertical::pack<64>` |
| 3 | FP32 | 64 biais C3 |
| 4 | u32 | Masque raster, tuiles 32×8. Un mot suffit si le masque est désactivé |
| 5 | FP16 | Résidu HWC64, S0, K1 ou X0/X1, distinct de la sortie |
| 6 | u32 | 2 048 mots de la porte dans la disposition originale `span_native::pack` |
| 7 | FP32 | 64 biais de la porte |

Push constants, comme C1/C2. `{width, height, row_begin, row_end, use_mask}` en cinq u32 contigus avec `0 ≤ row_begin < row_end ≤ height`. Un groupe de 64 fils traite un pixel en largeur et une paire de lignes, avec deux barrières. La grille est `width × ceil((row_end - (row_begin & ~1))/2) × 1`. Les lignes exclues par la bande ou le masque restent intactes.

## Résultats

Le contrôle CPU des sept jeux de poids authentiques, d’un cas réel masqué et d’un cas dyadique est exact sur 262 080 mots FP16. Les activations T2 et résidu proviennent d’ORT CPU FP32 sur le recadrage 70×26 de l’image capturée. L’oracle indépendant réduit les produits par NumPy et utilise le `tanhf` de libm, comme le C++ généré par Slang. Le contrôle complémentaire avec le `tanh` vectorisé de NumPy diffère sur 15 mots, pour un maximum absolu de 0,000061035. Le lien du C2 Slang au C3 Slang du bloc 7 reproduit aussi exactement les 29 120 mots de son oracle. [Reçu CPU et inventaire des 35 nœuds](results-c3-cpu.json).

Le lanceur CUDA est compilé depuis les sources de la capture. L’empreinte du fichier `span_native_wino_vertical.cuh` est `666dc7baf6ee2573dc71f11fdc39d3e75f2b5df176e07e86ecb8861e90776d6b`. Il vérifie les deux jeux de poids packés sur CPU dans chaque fixture. ptxas rapporte 168 registres et aucun spill ou stack. Le SPIR-V passe `spirv-val` et la réflexion NCNN reconnaît huit bindings et cinq mots de push constants. Le SPIR-V C1/C2 recompilé avec la factorisation est bit-identique au précédent. [Compilation ptxas](c3-capture-cuda-ptxas.log).

Sur RTX 4070 Ti (620.73.04), le C3 Slang du bloc 7 reproduit 29 117 des 29 120 mots FP16 de l’oracle CPU, avec un écart absolu maximal de 0,0000305176. Sur les mêmes entrées, l’écart moyen absolu face à la capture CUDA est de 0,0000137709 et le maximum est de 0,000244141. Le rejeu CUDA présente quasiment le même écart face à l’oracle. Le test porte sur un recadrage 70×26. Le débit et le raccord du C3 spécialisé au rejeu complet restent à qualifier. [Journal Vulkan](../../../../build/kirari-bake/span-native-c3/rtx-block7-v1/slang.log)

## Reproduction

```bash
repo="$PWD"
p="$repo/reports/portabilite-kirari-20261130/kirari-bake/span-native-conv"
w="$repo/build/chantier-nvidia/graph-recipe-probe"
b="$repo/build/kirari-bake/span-native-c3"
native="$repo/build/chantier-nvidia/upgrade-11.5-20261130/src/src"
model="$repo/build/lecteur-zml/src/app/models/onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx"
bash "$p/compile.sh" "$repo/build/rd-slang/usr" "$b" gate
nvcc -std=c++20 -O3 -arch=sm_89 -Werror all-warnings -Xcompiler=-Wall,-Wextra,-Werror -Xptxas=-v \
  -DSPAN_GATE -I "$native" "$p/replay_cuda.cu" -o "$b/replay_cuda_capture" > "$b/ptxas-capture.log" 2>&1
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 "$HOME/.local/share/kirari-modelopt/venv/bin/python" -B \
  "$p/check_c3.py" "$b/replay_cpu" "$b/replay_cuda_capture" "$b/c3-gate.spv" "$model" \
  "$w/span-vulkan-replay-v1/auto-full-b128" "$p/../span-capture-bridge-v1.json" \
  "$w/production-v2/span-c64-vertical-recipe.json" "$w/production-v2/captures.ndjson" "$b/fixtures" \
  --from-c2 "$repo/build/kirari-bake/span-native-c2/fixtures/block-7" > "$b/results-cpu.json"
bash "$p/build-runners.sh" /tmp/kirari-ncnn-adopt-src/span-install "$repo/build/linux-prefix-cuda-release" \
  /home/ta2b/ajp-deps-main "$b" gate "$native"
```

Sous les verrous GPU Kirari, produire des sorties neuves.

```bash
f="$b/fixtures/block-7"
timeout -k 5s 45s "$b/replay_vulkan" "$b/c3-gate.spv" "$f" --borrowed "$b/block-7-vk.f16"
timeout -k 5s 45s "$b/replay_cuda_capture" "$f" --local-authorized "$b/block-7-cuda.f16"
```
