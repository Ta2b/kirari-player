# Graphe natif SPAN Balanced C64

Cette sonde autonome compose les cinq modules Slang du corps et de l’épilogue. Le paquet authentifie les 125 nœuds CUDA de la capture 3, leurs paramètres, les bandes de 128 lignes et les poids d’origine. Il ajoute `to_pixel`, la sortie FP16 RGB 4× planaire depuis S0. Pour une entrée 1920×1080, la grille interne est 960×540 et la sortie est 3840×2160. La trace d’origine, les poids et les cinq modules sont liés par leurs empreintes. [Manifeste](package-manifest.json), [capture](../span-capture-bridge-v1.json).

Le lanceur s’appuie sur un seul `VkDevice` Kirari, six allocations de traits HWC64 et un seul enregistrement Vulkan pour les 126 dispatchs. S0, K1, X0, X1, T1 et T2 sont réutilisés comme dans la capture. La dernière porte écrase S0 sur place. Les groupes Slang lisent leurs valeurs de S0 avant de les écraser, et le `Recorder` pose les barrières entre dispatchs qui partagent les vues. Les poids C1/C2/C3 et attention sont chargés dans la disposition CUDA. La dernière porte utilise les trois jeux de poids dans la disposition logique de son module Slang déjà validé. Les transferts hôte sont la préparation des ressources et le téléchargement final de RGB.

Le prévol C++ suit le producteur logique de chaque ligne dans les six allocations. Il vérifie le halo Winograd par paires, les lectures ponctuelles de la porte et de la concaténation, puis la couverture intégrale de S0 avant l’épilogue. Une fixture volontairement altérée relit X1 comme résidu avant sa production et est rejetée. [Refus enregistré](preflight-negative.txt).

## Mesures et contrôles

Le profil réduit garde 125 nœuds et l’épilogue, avec cinq bandes issues de la même politique de fronts. Il utilise un recadrage 18×514 de l’entrée de capture. Sur CPU, les séquences bandée et par couche entière donnent exactement les mêmes 148 032 mots de S0 et 111 024 mots RGB. L’oracle ONNX FP32 donne 74,87 dB de PSNR au pic 1 sur ce recadrage, avec un maximum de 0,001855. [Reçu CPU](results-cpu.json).

| Rejeu RTX 4070 Ti, pilote 620.73.04 | Résultat |
|---|---|
| Réduit v2, cinq vagues et par couche entière | 111 024 mots FP16 exacts entre les deux sorties Vulkan. 126 dispatchs et 125 barrières en bandes, 26 et 25 en couches entières |
| Réduit v2 contre l’oracle CPU Slang | Maximum 0,000366211, p99 0,000122070, moyenne absolue 0,000026507 |
| Capture v2, 960×540 interne vers 4K | 24 883 200 codes FP16 finis sur 126 dispatchs et 125 barrières, dans six allocations de traits |
| Capture v2 contre l’oracle ONNX FP32 de la même image | PSNR 73,46 dB au pic 1, maximum 0,003354, p99 0,000693277, moyenne absolue 0,000152883 |

[Reçu GPU réduit](results-vulkan-v2-small.json), [reçu GPU 4K](results-vulkan-v2-captured.json), [journal GPU 4K](rejeu-rtx-v2-captured.txt).

Le premier paquet avait relu la source NCHW comme HWC. Son rejeu reste un contrôle de composition sur les mêmes octets réinterprétés. Sur le profil réduit v1, les sorties Vulkan des deux ordonnancements sont exactes entre elles et l’écart maximal au CPU v1 vaut 0,000488281. Les chiffres 4K contre l’oracle concernent exclusivement le paquet v2 corrigé. Les 6 220 800 valeurs de `X.raw` reviennent exactement dans le tenseur FP16 NCHW sans transposition. [Reçu v1](results-vulkan-v1-small.json), [vérification NCHW](input-layout-verification.txt).

Ces mesures établissent la composition du graphe et ses écarts à un oracle FP32 sur une image. La parité du MMA CUDA, le débit temps réel et le passage au ring du lecteur restent à qualifier. La sonde produit le RGB planaire. Les variantes d’écriture des surfaces sont documentées séparément. [Port de l’épilogue](../span-native-pixel/README.md).

## Reproduction

```bash
repo="$PWD"
p="$repo/reports/portabilite-kirari-20261130/kirari-bake"
w="$repo/build/chantier-nvidia/graph-recipe-probe"
b="$repo/build/kirari-bake/span-native-graph"
model="$repo/build/lecteur-zml/src/app/models/onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx"
py="$HOME/.local/share/kirari-modelopt/venv/bin/python"
bash "$p/span-native-graph/compile.sh" "$repo/build/rd-slang/usr" "$repo/build/linux-prefix-cuda-release" \
  /home/ta2b/ajp-deps-main "$b"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 "$py" -B "$p/span-native-graph/prepare.py" \
  "$model" "$w/span-vulkan-replay-v1/auto-full-b128" "$p/span-capture-bridge-v1.json" \
  "$w/production-v2/span-c64-vertical-recipe.json" "$w/production-v2/captures.ndjson" \
  "$b/ingredients/shaders" "$b/package-v2"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 "$py" -B "$p/span-native-graph/check_cpu.py" \
  "$b/package-v2" "$b/ingredients" "$model" "$b/cpu-v2"
for profile in captured small small-unbanded; do
  "$b/span_native_vulkan" "$b/package-v2" "$profile" --verify || exit
done
```

Sous les verrous GPU Kirari, avec des sorties neuves.

```bash
g=$(mktemp -d)
for profile in small small-unbanded; do
  timeout -k 5s 45s "$b/span_native_vulkan" "$b/package-v2" "$profile" --local-authorized "$g/$profile.f16" || exit
done
"$py" -B "$p/span-native-graph/check_gpu.py" "$g/small.f16" "$b/cpu-v2/small.f16" \
  --gpu-unbanded "$g/small-unbanded.f16"
timeout -k 5s 45s "$b/span_native_vulkan" "$b/package-v2" captured --captured-local-authorized "$g/captured.f16"
"$py" -B "$p/span-native-graph/check_gpu.py" "$g/captured.f16" \
  "$w/span-vulkan-replay-v1/auto-full-b128/reference.raw" --capture "$b/package-v2"
```
