# Corps résiduel natif de RIFE 4.25 B4

Les huit unités `resident_residual_kernel<1, Acc::kF16>` du verdict CUDA archivé B4 opèrent sur des activations HWC32 FP16 à 480×272. Chaque unité traite une tuile 32×4, halo nul d’un pixel, quatre groupes de 32 fils et 16 320 octets partagés dans le CUDA. La convolution 3×3 traite les prises dans l’ordre spatial et les deux moitiés K=16 dans l’ordre CUDA. L’épilogue arrondit en FP16 après le biais, relit le pixel central en résiduel, applique la pente négative par canal puis arrondit la sortie en FP16. Le premier de ces résiduels reçoit la sortie de la convolution initiale de B4.

`b4_resident.slang` lit directement les poids CUDA rangés par prise, moitié K, tuile de 16 sorties, lane et demis-mots. L’interface SPIR-V comporte les deux spécialisations largeur et hauteur, puis les tampons d’activation FP16, 4 608 mots de poids, 32 biais FP32, 32 pentes FP32 et activation FP16 de sortie. La variante coopérative utilise KHR cooperative matrix FP16 M16N16K16 avec quatre sous-groupes de 32. La variante scalaire permet le diagnostic avec stockage 16 bits seul et une somme FP32 avant arrondi à chaque tranche K=16. Sa réduction interne peut différer de l’instruction matricielle matérielle.

## Validation

Une fixture réduite dyadique 35×7, incluant des tuiles partielles dans les deux axes, a reproduit les 7 840 mots FP16 sur CPU. Les onze gardes sont intactes. L’oracle construit un filtre dense indépendant du parcours du shader. Les deux modules passent `spirv-val` en environnement Vulkan 1.2 et la réflexion NCNN reconnaît cinq tampons et deux spécialisations.

Le 1er décembre 2026, sur la RTX 4070 Ti et le pilote 620.73.04, la variante coopérative a reproduit exactement les 33 423 360 mots FP16 des huit sorties CUDA de la paire Nia authentifiée. Les résultats sont exacts lorsque chaque résiduel part de son entrée CUDA et lorsque les huit résiduels s’enchaînent entièrement sur Vulkan. Le dernier résiduel CUDA correspond bit pour bit à l’activation d’entrée issue de la capture séparée de la tête. Les deux captures CUDA produisent également des fichiers flot et masque identiques. Avec la dernière activation produite en Vulkan, la tête coopérative donne un flot bit-exact sur 8 355 840 mots et un masque à 1 ULP maximum sur 30 mots parmi 2 088 960. L’erreur absolue moyenne du masque est 5,60985 × 10⁻⁹. Le résultat masque est identique à la qualification de la tête seule.

L’essai qualifie la parité sur cette paire, ce pilote et cette forme. La convolution initiale de B4, l’intégration lecteur et la mesure de latence restent distinctes. Les journaux, les commandes de liaison et les empreintes des données sont dans `build/kirari-bake/rife-motion-runtime/rife-b4-residual-coop-rtx-v1/`. Les captures lourdes ont été conservées dans les dossiers temporaires référencés par les empreintes.

## Reproduction

Depuis la racine du dépôt, préparer la sonde CUDA et les deux shaders sans lancer de calcul GPU.

```bash
p=reports/portabilite-kirari-20261130/kirari-bake/rife-capture-bridge/b4-native-residual
bin=/tmp/kirari-b4-resident-20261201
capture=/tmp/kirari-b4-resident-capture-20261201
LD_LIBRARY_PATH="$PWD/build/rd-slang/usr/lib" bash "$p/compile.sh" \
  "$PWD/build/rd-slang/usr/bin/slangc" "$PWD/build/rd-slang/usr/include/shader-slang" "$bin"
"$bin/check_cpu"
python3 -B "$p/prepare_capture.py" --out "$capture"
```

Compiler `check_gpu.cpp` avec les mêmes bibliothèques que la sonde de tête, sans `timestamps.cpp`, et avec un objet `kirari_context_probe.o` compilé depuis les sources courantes. Voir la recette de liaison dans la [sonde de tête](../b4-native-head/README.md). Compiler cette sonde également depuis les sources courantes pour son option `--cooperative --full-native`.

Le script `run_chain.sh` exécute la capture CUDA, les deux modes Vulkan et le raccord avec la tête qualifiée. Dans les slots de la sonde CUDA réutilisée, `activation.f16` désigne l’entrée du premier résiduel, `accumulated.f16` les huit sorties FP16, `cuda_weights.u32` les huit filtres et `bias.f32` les biais suivis des pentes pour chaque résiduel. Le hook exige la chaîne de pointeurs sur un même flux CUDA et le passage effectif de la dernière sortie à la tête ciblée. Le raccord Python contrôle aussi cette continuité à partir des deux captures indépendantes.

```bash
set -euo pipefail
exec 9</run/user/1000/kirari-banc-zml-1000.lock
flock -nx 9
exec 8<build/chantier-nvidia/rtx.lock
flock -nx 8
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json
head_spv=/tmp/kirari-b4-native-head/b4-coop.spv
head_probe="$bin/check_head"
head_cuda=build/kirari-bake/rife-motion-runtime/rife-b4-native-cuda-v1-fixture
timeout -k 4s 105s bash "$p/run_chain.sh" "$capture" "$bin" "$head_spv" "$head_probe" "$head_cuda" \
  /tmp/kirari-b4-resident-run
```
