# RIFE 4.25 B4, convolution de pas 2

Le nœud 66 de la capture CUDA 2 appelle `conv_kernel<16,32,3,2,1,In::kNhwc,Out::kNhwc,Acc::kF16,false,false>`. La grille 15×68×1 utilise 128 fils et 28 080 octets partagés. Il consomme la sortie HWC16 FP16 960×544 de la colle étagée du nœud 65 et produit l’entrée HWC32 FP16 480×272 du premier résiduel, au nœud 67. Les lignes sont denses et le canal varie le plus rapidement.

Le shader reprend la tuile 32×4, le halo nul de taille 65×9, les colonnes paires et impaires rangées séparément et les neuf produits K=16 en ordre spatial. Le biais FP32 est ajouté après l’accumulation FP16, puis arrondi en FP16 avant application de la pente négative par canal. L’addition du résiduel nul de `finish8` transforme un éventuel zéro négatif en zéro positif. Le stockage final arrondit en FP16 avec RTE.

L’interface SPIR-V comporte cinq tampons de stockage, dans l’ordre activation HWC16 FP16, 2 304 mots U32 de poids dans le rangement CUDA, 32 biais FP32, 32 pentes FP32 et activation HWC32 FP16 de sortie. Les deux spécialisations sont la largeur et la hauteur d’entrée. La version coopérative utilise KHR cooperative matrix FP16 M16N16K16 et quatre sous-groupes de 32, comme le port des résiduels. La version scalaire sert de diagnostic et peut avoir un ordre de réduction interne différent.

## Frontière avec la colle étagée

Le nœud 65 est `glue_staged<4,true,true,1,Acc::kF16>`, grille 60×136×1, 128 fils et 19 824 octets partagés. Son premier produit public est `rife_native::Params::out`, dense HWC16 FP16 960×544. Le nœud 66 le lit directement. Le second produit est le flot accumulé compact HWC4 FP16 1920×1088, à `FusedGlueParams::x` avec `x_pitch=4`. La tête le relit indépendamment de la convolution de pas 2. Le branchement de cette sonde prend la sortie réelle de la colle CUDA et le flot compact capturé par la sonde de tête. Le shader Vulkan de la colle n’est pas requis pour qualifier le nœud 66.

Le hook vérifie les symboles, les grilles, le même flux CUDA et les adresses aux raccords 65→66 et 66→67. Il réutilise la sonde CUDA authentifiée et son format à quatre emplacements. `activation.f16` contient l’entrée du nœud 66, `accumulated.f16` sa sortie, `cuda_weights.u32` son filtre et `bias.f32` les 32 biais suivis des 32 pentes. Les fichiers de flot et de masque produits par le lecteur permettent d’authentifier la même paire et le même verdict entre captures indépendantes.

## Vérifications CPU

L’oracle réduit 69×11 donne une sortie 35×6. Les 6 720 mots FP16 et les onze gardes correspondent exactement. Le cas couvre les bords, les tuiles partielles et le zéro signé de l’épilogue. Les deux modules passent `spirv-val` en environnement Vulkan 1.2 et la sonde reconnaît cinq tampons et deux spécialisations. La factorisation des fonctions communes avec les résiduels conserve les binaires SPIR-V de ces résiduels à l’identique après retrait des métadonnées de débogage et recodage des identifiants.

## Vérification Vulkan

Le 1er décembre 2026, sur la RTX 4070 Ti avec le pilote NVIDIA 620.73.04, la convolution coopérative a reproduit les 4 177 920 mots FP16 du nœud 66 de la paire Nia. Les huit résiduels Slang enchaînés à sa sortie ont reproduit les 33 423 360 mots FP16 de la capture CUDA. Le flot issu de la tête est également exact sur 8 355 840 mots. Sur 2 088 960 mots du masque, 30 diffèrent de 1 ULP au maximum, comme lors de la qualification de la tête seule. L’erreur absolue moyenne du masque est 5,60985 × 10⁻⁹. Le contrôle par comparaison de fichiers confirme l’égalité du nœud 66 et de la sortie du dernier résiduel.

L’entrée vient de la colle CUDA du nœud 65 et la tête consomme le flot compact CUDA de la même paire. Cette mesure qualifie la parité du nœud 66 jusqu’à la tête sur la forme 1920×1088. Les journaux complets et les empreintes sont dans `build/kirari-bake/rife-motion-runtime/rife-b4-stride2-coop-rtx-v1/`.

## Reproduction

```bash
p=reports/portabilite-kirari-20261130/kirari-bake/rife-capture-bridge/b4-native-stride2
bin=/tmp/kirari-b4-stride2-20261201
capture=/tmp/kirari-b4-stride2-capture-20261201
LD_LIBRARY_PATH="$PWD/build/rd-slang/usr/lib" bash "$p/compile.sh" \
  "$PWD/build/rd-slang/usr/bin/slangc" "$PWD/build/rd-slang/usr/include/shader-slang" "$bin"
"$bin/check_cpu"
python3 -B "$p/prepare_capture.py" --out "$capture"
```

Compiler `check_gpu.cpp` avec les mêmes bibliothèques et le même objet `kirari_context_probe.o` que la sonde résiduelle. Les commandes de liaison sont décrites dans la [sonde de tête](../b4-native-head/README.md). La réflexion s’exécute sans GPU.

```bash
"$bin/check_gpu" "$bin/b4-stride2-coop.spv" --verify-spv
```

La commande pleine taille exige la parité bit à bit du nœud 66 et des huit résiduels. La tête doit reproduire le flot exactement et tenir le seuil déjà qualifié du masque, au plus 30 mots différents et au plus 1 ULP. Le binaire de tête doit accepter `--cooperative --full-native`. Prévoir 60 Mio de fichiers temporaires. La commande réserve les deux verrous pendant la chaîne avec une échéance globale de 105 s et une grâce de 4 s.

```bash
set -euo pipefail
exec 9</run/user/1000/kirari-banc-zml-1000.lock
flock -nx 9
exec 8<build/chantier-nvidia/rtx.lock
flock -nx 8
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json
residual=/tmp/kirari-b4-resident-20261201
residual_cuda=/tmp/kirari-b4-resident-capture-20261201/nia-b4-native
head_cuda=build/kirari-bake/rife-motion-runtime/rife-b4-native-cuda-v1-fixture
head_spv=/tmp/kirari-b4-native-head/b4-coop.spv
timeout -k 4s 105s bash "$p/run_chain.sh" "$capture" "$bin" "$residual" "$residual_cuda" "$head_cuda" "$head_spv" \
  /tmp/kirari-b4-stride2-run
```
