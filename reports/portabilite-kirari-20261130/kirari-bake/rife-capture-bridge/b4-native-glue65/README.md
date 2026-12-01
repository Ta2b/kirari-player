# RIFE 4.25 B4, colle étagée du nœud 65

La capture CUDA 2 lance `glue_staged<4,true,true,1,Acc::kF16>`, grille 60×136×1, 128 fils et 19 824 octets partagés. Elle relit les deux images et les encodages, accumule les flots des blocs précédents, puis forme l’entrée de la convolution de pas 2 sans stocker X4 en mémoire globale.

Le port Slang utilise les mêmes deux frontières de sortie dans un dispatch. Le nœud 66 reçoit HWC16 FP16 960×544. La tête reçoit le flot accumulé HWC4 FP16 1920×1088, layout CUDA `x_pitch=4`. La tuile de sortie mesure 16×4, avec un halo 33×9 dans l’espace source. Les deux tranches K=16 de X4 restent en mémoire partagée. Les neuf prises de la première tranche précèdent celles de la seconde, comme dans le CUDA. Les fils écrivent le flot compact seulement pour les pixels appartenant à leur tuile.

Le module reprend l’arrondi RTE et les fragments coopératifs déjà utilisés par les résiduels. Le shader de colle NCNN traduit la même construction logique des canaux mais applique des produits et additions non contractés. Le port du nœud 65 suit les trois FMA explicites de la bilinéaire émise par nvcc, après contrôle du PTX régénéré depuis la source archivée avec nvcc 13.5. Le SASS de l’objet archivé contient bien les FFMA de cette spécialisation. Chaque relèvement et chaque addition de flot après le premier bloc passe par le même arrondi FP16. Le biais est ajouté puis arrondi avant l’activation et le stockage final du nœud 66.

Le SPIR-V de la sonde contient vingt sites `GLSL.std.450 Fma`. La garantie d'un arrondi unique de `OpFmaKHR` nécessite une extension Vulkan et son activation sur le périphérique. La sonde actuelle n'émet pas cet opcode. La comparaison au CUDA reste à faire sur chaque pilote visé avant d'affirmer la parité entre constructeurs. [Contrat Vulkan de FMA](https://docs.vulkan.org/features/latest/features/proposals/VK_KHR_shader_fma.html)

## Interface

Les spécialisations 0 et 1 fixent la largeur et la hauteur source. La sonde qualifie la seule géométrie archivée 1920×1088.

| Descripteur | Tenseur |
| --- | --- |
| 0 | Paire et instant NCHW11 FP16 1920×1088 |
| 1–2 | Encodages A et B HWC4 FP16 1920×1088 |
| 3–6 | Y0…Y3 HWC56 FP16 120×68, 120×68, 240×136 et 480×272 |
| 7 | 2 304 mots U32 de poids dans le rangement CUDA |
| 8–9 | 16 biais et 16 pentes FP32 |
| 10 | Activation de sortie HWC16 FP16 960×544 |
| 11 | Flot accumulé HWC4 FP16 1920×1088 |

Les quatre échelles CUDA sont 8, 8, 4 et 2. Le module exige le stockage 16 bits, le modèle mémoire Vulkan et les matrices coopératives KHR FP16 M16N16K16 avec quatre sous-groupes de 32.

## Préparation et seuils

Le SPIR-V de 37 200 octets passe `spirv-val` en environnement Vulkan 1.2. La réflexion NCNN reconnaît 12 descripteurs de stockage et deux spécialisations. La sonde CUDA est liée à partir de l’objet archivé et son interface de lecture est identique à celles des nœuds 66 et 67. Le hook contrôle les dimensions, le layout, les symboles et le flux CUDA. Il relève les sept entrées, les paramètres de convolution et les deux produits, puis vérifie leurs consommations effectives par le nœud 66 et la tête. Les matières de compilation sont conservées dans `build/kirari-bake/rife-motion-runtime/rife-b4-glue65-cpu-v1/`.

Le rejeu exige la parité bit à bit des 8 355 840 mots de chacune des deux sorties du nœud 65. Il compare indépendamment le raccord CUDA d’activation au nœud 66 et le raccord de flot à la tête, puis injecte les deux sorties Vulkan dans les nœuds suivants. Le nœud 66, les huit résiduels et le flot final doivent être exacts. Le masque final reste dans le seuil qualifié de 30 mots différents au plus, à 1 ULP maximum. La qualification GPU reste à faire. La cadence, les performances et les autres GPU restent hors de ce périmètre.

```bash
p=reports/portabilite-kirari-20261130/kirari-bake/rife-capture-bridge/b4-native-glue65
bin=/tmp/kirari-b4-glue65-20261201
capture=/tmp/kirari-b4-glue65-capture-20261201
LD_LIBRARY_PATH="$PWD/build/rd-slang/usr/lib" bash "$p/compile.sh" "$PWD/build/rd-slang/usr/bin/slangc" "$bin"
python3 -B "$p/prepare_capture.py" --out "$capture"
```

Compiler `check_gpu.cpp` avec les mêmes bibliothèques et objet `kirari_context_probe.o` que le [nœud 66](../b4-native-stride2/README.md). Le mode `check_gpu glue65-coop.spv --verify-spv` exerce seulement la réflexion CPU.

Sur un créneau GPU réservé, depuis la racine du dépôt. Prévoir environ 200 Mio temporaires et une coupure globale à 125 s avec 4 s de grâce.

```bash
set -euo pipefail
exec 9</run/user/1000/kirari-banc-zml-1000.lock
flock -nx 9
exec 8<build/chantier-nvidia/rtx.lock
flock -nx 8
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json
stride=/tmp/kirari-b4-stride2-20261201
stride_cuda=/tmp/kirari-b4-stride2-capture-20261201/nia-b4-native
residual=/tmp/kirari-b4-resident-20261201
residual_cuda=/tmp/kirari-b4-resident-capture-20261201/nia-b4-native
head_cuda=build/kirari-bake/rife-motion-runtime/rife-b4-native-cuda-v1-fixture
head_spv=/tmp/kirari-b4-native-head/b4-coop.spv
TIMEFORMAT='elapsed_seconds=%3R'
time timeout -k 4s 125s bash "$p/run_chain.sh" "$capture" "$bin" "$stride" "$stride_cuda" "$residual" \
  "$residual_cuda" "$head_spv" "$head_cuda" /tmp/kirari-b4-glue65-run-20261201-v1
```
