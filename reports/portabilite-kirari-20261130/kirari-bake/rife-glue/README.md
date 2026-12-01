# Colle RIFE 4.25 CUDA portée en Slang

`rife_glue.slang` porte la production de X1 à X4 à partir de `fused_glue` et de la colle partagée par les premières convolutions natives de B3 et B4. Chaque invocation lit le RGB des deux images, leurs encodages E(A) et E(B) et les Y des blocs précédents. Elle décompose les canaux CRD de Y, relève en bilinéaire demi-pixel, cumule le flot dans l'ordre des blocs, puis refait le warp en unités pixel avec bord répété. Le masque et les huit attributs viennent du dernier Y. L'instant est lu à l'élément 0 du plan 6. Les arrondis FP16 intermédiaires sont explicites, avec l'ordre `((00 + 10) + (01 + 11)) / 4` pour les quatre échantillons de la réduction, indices en (x, y).

| Étape | Facteur de réduction | Échelles des Y lus | X logique pour H1088 × W1920 |
|---|---:|---|---|
| glue1 | 8 | 8 | C28 × H136 × W240 |
| glue2 | 4 | 8, 8 | C28 × H272 × W480 |
| glue3 | 2 | 8, 8, 4 | C28 × H544 × W960 |
| glue4 | 1 | 8, 8, 4, 2 | C28 × H1088 × W1920 |

## Liaison Vulkan

L'ABI [GlueParams](abi.h) contient 88 octets de push constants. Les dimensions de Y sont déduites de H et W divisés par deux fois l'échelle de la source. Renseigner un tampon valide pour chacun des quatre descripteurs Y. Les bindings de suffixe ne sont pas lus quand leur indice atteint `flows`.

| Binding dans set 0 | Ressource | Variante NCNN |
|---:|---|---|
| 0 | Paire d'entrée, six plans RGB puis instant | FP16, planaire |
| 1, 2 | E(A), E(B), chacun quatre canaux | FP32, planaire ou pack4 |
| 3 à 6 | Y0 à Y3, chacun 52 canaux | FP32, planaire ou pack4 |
| 7 | X, 28 canaux | FP32, planaire |

La variante NCNN `glue-1-storage.spv` demande `storageBuffer16BitAccess`. Pour une vue planaire, le pitch vaut 0 et `cstep` est le pas de canal. Pour une vue pack4, le pitch vaut 4. E lit directement son groupe unique et Y lit ses 13 groupes avec `((canal / 4) * cstep + pixel) * 4 + canal % 4`. Renseigner le `VkMat::cstep` réel en groupes et l'offset de chaque vue dans son descripteur. X reste planaire avec `x_pitch = 0`.

Le shader applique la précision de frontière FP16 aux sorties FP32 de E et des Y lors de leur lecture, et écrit X en FP32 avec les valeurs issues d'un arrondi FP16. Ce choix reproduit les frontières FP16 explicites du port. Il laisse ouverte la qualification des calculs internes de NCNN et de la politique mixte du rejeu Vulkan précédent.

La variante CUDA `glue-0.spv` transporte les bits FP16. Elle demande les fonctionnalités SPIR-V déclarées, dont `shaderInt16` et `uniformAndStorageBuffer16BitAccess`. L'encodage accepte des plans ou du HWC4. Y accepte des plans ou du HWC56. X accepte des plans ou du HWC32 avec quatre canaux de remplissage à zéro. L'option HWC4 compacte de `glue4` écrit seulement les quatre canaux de flot pour la fin de la voie native. La voie NCNN produit tout X4 pour B4, puis sa fin doit lire les canaux 24 à 27 de cette vue planaire. Les noyaux natifs d'origine évitent la matérialisation de X3 et de X4 par une fusion avec la convolution. Le port conserve la frontière logique pour NCNN.

## Vérification

Le C++ généré depuis le même shader Slang est exécuté sur une paire H64 × W96 avec du mouvement, des entrées spatiales et des gardes. L'oracle NumPy matérialise les plans CRD, puis fait les relèvements, les warps des plans complets et la réduction. Les quatre étapes, les layouts FP16 planaires et HWC, les formats NCNN FP32 planaire et pack4 avec `cstep` non contigu et la sortie native compacte totalisent **971 136 valeurs exactes**. Les canaux de remplissage HWC et les gardes restent conformes. **253 950 conversions** binary32 vers binary16 correspondent aussi à NumPy, dont les sous-normaux et les égalités d'arrondi.

Les deux binaires SPIR-V passent `spirv-val` Vulkan 1.2. Le script contrôle les descripteurs, les offsets, le profil réduit de la variante NCNN et les décorations `NoContraction`. Le prévol CPU désactive la contraction flottante, comme le shader Slang. L'égalité avec le code machine CUDA et la variante mixte de référence, l'exécution Vulkan, la résidence NCNN et l'impact de la matérialisation restent à mesurer.

```bash
bash reports/portabilite-kirari-20261130/kirari-bake/rife-glue/build.sh \
  build/rd-slang/usr/bin/slangc build/rd-slang/usr/include/shader-slang \
  "$HOME/.local/share/kirari-modelopt/venv/bin/python" build/kirari-bake/rife-glue
```

Le reçu CPU est `build/kirari-bake/rife-glue/verify-cpu.json`. La [frontière de rejeu](../rife-capture-bridge/README.md) décrit les trois ordres et les conditions du repli à B2.

## Candidat de compilation à froid

`KIRARI_GLUE_SAMPLE_LOOP=1` réunit les cinq appels statiques à `sample_point` en un seul site d’appel. La boucle porte le contrôle SPIR-V `DontUnroll` et exécute un point pour la pleine résolution ou quatre points pour la réduction, dans l’ordre haut gauche, haut droite, bas gauche et bas droite. La réduction conserve `((haut gauche + haut droite) + (bas gauche + bas droite)) × 0,25` et les mêmes frontières FP16 et FP32. La disposition des tampons et les 22 constantes de poussée restent identiques. Le réglage par défaut conserve la version originale.

Après l’adaptation des noms de réflexion NCNN, le module candidat fait 122 988 octets, contre 555 136 octets pour le module exact du lecteur avant le changement. Les deux versions reproduisent les mêmes 971 136 valeurs et 253 950 conversions de l’oracle CPU. Les reçus CPU, la réflexion validée par `spirv-val` et les empreintes des deux modules sont dans `build/kirari-bake/rife-glue-sample-loop-v1/`. La durée de création Vulkan et le coût GPU du shader restent à mesurer.

```bash
p=reports/portabilite-kirari-20261130/kirari-bake/rife-glue
out=build/kirari-bake/rife-glue-sample-loop-v1
base=build/kirari-bake/rife-motion-runtime/shaders-media-sparse-v2
KIRARI_GLUE_SAMPLE_LOOP=1 LD_LIBRARY_PATH="$PWD/build/rd-slang/usr/lib" bash "$p/build.sh" \
  "$PWD/build/rd-slang/usr/bin/slangc" "$PWD/build/rd-slang/usr/include/shader-slang" \
  "$HOME/.local/share/kirari-modelopt/venv/bin/python" "$out/raw"
bash "$p/stage_loop.sh" "$base" "$out/raw/glue-1-storage.spv" "$out/shaders"
```

Le 1er décembre 2026, sur la RTX 4070 Ti avec le pilote NVIDIA 620.73.04, les six sorties de la paire Nia étaient bit à bit identiques entre modules en mode `tail` (X4, Y4, les deux encodages, le flot et le masque). Les dix sorties de la suite `motion` étaient également identiques pour les cinq appels avec réutilisation ou recalcul. Les journaux complets et les empreintes des fichiers vérifiés sont dans les sous-dossiers `tail-ab` et `motion-ab` du résultat.

```bash
set -euo pipefail
exec 9</run/user/1000/kirari-banc-zml-1000.lock
flock -nx 9
exec 8<build/chantier-nvidia/rtx.lock
flock -nx 8
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json
replay=build/kirari-bake/rife-presentation-sequence-offscreen-v1/motion_replay
package=build/kirari-bake/nvidia-to-vulkan-gpu-v2/rife-motion-425
fixture=build/kirari-bake/rife-motion-fixture
bash "$p/compare_loop_gpu.sh" "$replay" "$package" "$fixture" "$base" "$out/shaders" tail "$out/tail-ab"
bash "$p/compare_loop_gpu.sh" "$replay" "$package" "$fixture" "$base" "$out/shaders" motion "$out/motion-ab"
```

Pour isoler la création pilote, lancer chaque variante en processus neuf sous le même interposeur GIPA, avec le cache disque NVIDIA désactivé et la même paire. Conserver la durée de l’appel à `vkCreateComputePipelines` et l’identité du module. Mesurer ensuite les étapes B1 à B4 avec les horodatages Vulkan déjà disponibles, cache chaud et sans interposeur de création, avant de juger l’effet sur le lecteur.
