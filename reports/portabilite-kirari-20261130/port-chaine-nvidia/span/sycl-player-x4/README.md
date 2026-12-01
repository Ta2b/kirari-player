# SPAN Balanced par SYCLomatic et Vulkan

Le rejeu porte les 35 convolutions et toutes les opérations de SPAN Balanced. Il reprend la recette par bandes et l'arène NCHW FP32 déjà vérifiées face au graphe ONNX complet. Sur 1080p→4K, la recette contient 177 dispatchs. La [source CUDA scalaire](input/span_replay.cu) correspond aux sept opérations du [témoin GLSL](../../../graph-recipe-probe/span_replay.comp). Elle reprend ses poids OIHW, ses halos et l'ordre des sommes de la concaténation. L'inventaire des bandes vient du SPAN CUDA natif. Le noyau scalaire est une référence de la recette et les instructions spécialisées du noyau de production constituent un autre travail de portage.

SYCLomatic a traduit le noyau et ses deux fonctions de calcul en SYCL. Le [script d'adaptation](adapt.py) touche seulement l'inclusion DPCT et deux types du lanceur. AdaptiveCpp compile ce même code pour le CPU OpenMP et en extrait l'IR du noyau. Clspv compile cet IR en SPIR-V logique Vulkan. Le script sélectionne l'implémentation Vulkan de `tanh` pour retrouver l'opération du témoin GLSL. La réflexion vérifie huit liaisons de stockage et deux mots `width` et `height`. Après suppression des métadonnées non sémantiques, le renommage en `main` touche uniquement l'instruction d'entrée attendue par Kirari.

Le [rejeu Vulkan de Kirari](../../../graph-recipe-probe/span_replay_gpu.cpp) charge les deux shaders sans modification de la recette. Une [copie privée du code de création du périphérique](prepare_recorder.py) vérifie et active `shaderInt64`, requis par les indices émis par clspv. Les descripteurs sont utilisés sans adressage physique de tampons. Le SPIR-V passe `spirv-val --target-env vulkan1.2`.

| Vérification | Résultat |
|---|---|
| CPU OpenMP, extrait réel, 90 dispatchs | 202 608 valeurs RGB, maximum 1,09×10⁻⁶, p99 4,77×10⁻⁷ face à l'oracle ONNX FP32 |
| RTX 4070 Ti, même extrait, 90 dispatchs | Maximum 1,09×10⁻⁶, p99 4,77×10⁻⁷ face à l'oracle, sortie bit à bit égale au GLSL |
| RTX 4070 Ti, 1080p→4K, 177 dispatchs | 24 883 200 valeurs RGB, maximum 3,62×10⁻⁶, p99 6,26×10⁻⁷ face à l'oracle, sortie bit à bit égale au GLSL et à MLIR |
| Compilation CUDA témoin, sm_89 | 40 registres par thread, zéro pile et zéro spill |
| ABI du shader Vulkan | 8 SSBO dans le set 0, push constants de 8 octets, groupe 64×1×1 |

Les [reçus de parité RTX](../../../../../build/chantier-nvidia/graph-recipe-probe/span-syclomatic-replay-v3/) contiennent les SHA des sorties. La sortie entière commence par `2de5728d27aacddb`. Le rejeu CPU sur la forme entière atteint le délai maximal de 180 s.

Le témoin de lecture optimisé, RIFE, le grade HDR et la présentation ne font pas partie de ce rejeu isolé.

Depuis la racine du dépôt, le [script de construction](build_replay.sh) conserve les commandes, les journaux et la parité CPU de l'extrait dans un nouveau dossier. Il prend en premier argument un dossier de sortie et en second la fixture. La fixture par défaut est l'extrait existant avec `band=28`.

```bash
src=reports/portabilite-kirari-20261130/port-chaine-nvidia/span/sycl-player-x4
base=build/chantier-nvidia/graph-recipe-probe
out="$base/span-syclomatic-replay-v4"
bash "$src/build_replay.sh" "$out"
```

Sous réservation GPU, le même exécutable accepte le shader traduit et le témoin GLSL du rejeu. Les chemins de sortie doivent être nouveaux.

```bash
fixture="$base/span-vulkan-replay-v1"
timeout 60s "$out/span_replay_gpu" "$fixture/crop-b28" \
  "$out/span_replay.spv" "$out/crop.gpu.raw"
timeout 90s "$out/span_replay_gpu" "$fixture/full-b128" \
  "$out/span_replay.spv" "$out/full.gpu.raw"
```

Pour comparer, utiliser le [contrôle existant](../../../graph-recipe-probe/prepare_span_replay_gpu.py) avec le dossier de fixture et `--compare` suivi du fichier de sortie. Le seuil de la recette reste 5×10⁻⁵ en écart absolu maximal.

## Contrat RIFE 4.25 B2 mouvement

[Le relevé des programmes RIFE](rife_contract.py) relit chacun des six artefacts authentifiés de la recette B2. Il vérifie leurs SHA, l'identité ONNX, les grilles, le sous-groupe et le nombre de liaisons par dispatch. Il consigne les constantes et les tailles push émises par le désérialiseur. Les six ordres `Both/Second/None` × premier bloc `0/2` concordent sur 61 à 126 dispatchs et la copie de rotation en mode `Second`.

| Famille dans E et B0–B4, un exemplaire de E | Dispatchs | ABI à conserver |
|---|---:|---|
| Conv directe FP32 et FP16 | 48 | 7 liaisons et 38 mots de spécialisation |
| Conv coopérative stockage FP16 | 26 | 6 liaisons et 40 mots de spécialisation |
| Réduction du découpage de K FP32 | 16 | 6 liaisons et 38 mots de spécialisation |
| Copie avec permutation FP32 et FP16 | 20 | 2 liaisons, 29 mots push et type fixe par shader |
| DepthToSpace DCR FP32 et FP16 | 5 | 2 liaisons, 13 mots push, mode DCR fixe |

Le relevé inclut aussi le cast, l'entrée, les deux colles et la fin mouvement. Le warp/blend qui consomme le flot et le masque reste une étape aval de la lecture ×4. Les constantes de spécialisation du moteur actuel nécessitent une adaptation explicite pour des shaders clspv qui fixent les types ou lisent les paramètres au moment du dispatch. Le relevé corrigé est dans `build/chantier-nvidia/graph-recipe-probe/span-syclomatic-replay-v3/rife-contract-v2.json`. Les colles ont un bloc de 20 mots dont deux de remplissage avant les trois vecteurs.


La [construction des permutations RIFE](rife/build_reorder.sh) a traduit les copies à pas et DepthToSpace DCR pour les deux tailles de stockage. Le code SYCL reprend les coordonnées NCHW ou NHWC et les déplacements de la [référence CUDA](rife/reorder.cu). Sur le CPU, les quatre variantes vérifient 120 mots à l'identique et préservent les 72 mots de garde. Les quatre compilations CUDA sm_89 donnent 18 registres par thread, zéro pile et zéro spill.

Les quatre shaders passent `spirv-val` en environnement Vulkan 1.2. Chacun utilise 2 SSBO, un groupe 256×1×1 et le bloc push d'origine de 116 ou 52 octets. [L'adaptation LLVM](rife/trim_padding.py) vérifie que les quatre octets de padding d'AdaptiveCpp n'ont aucune utilisation avant de les retirer de l'interface d'entrée. Clspv requiert ensuite `shaderInt64` et, pour les variantes de stockage 16 bits, `shaderInt16`. La sélection doit aussi vérifier les constantes de type et le mode DCR des artefacts actuels.

Ces quatre variantes couvrent 25 dispatchs du catalogue des six morceaux, en comptant E une fois.


## Calcul et liaisons de RIFE

La [construction des convolutions](rife/convolution/build_convolution.sh) traduit quatre calculs de référence sur les blobs Kirari inchangés. Ils couvrent les 90 occurrences restantes, en comptant E une fois. Le noyau direct reprend les poids par blocs de 16 sorties, les découpes de K, le biais, le résiduel, LeakyReLU et l'éventuel DepthToSpace DCR. Le chemin de remplacement des matrices lit le rangement FP16 existant et effectue des produits scalaires en FP32. Sur une fixture dyadique, les 320 résultats CPU concordent à l'identique avec une convolution indépendante parcourue par coordonnées. Les quatre shaders passent la validation Vulkan 1.2. La compilation CUDA sm_89 donne 38 à 40 registres par thread, zéro pile et zéro spill.

L'[adaptation des dispatchs](rife/convolution/prepare_dispatches.py) convertit les spécialisations d'origine en 28 mots push pour les convolutions et 14 mots pour la réduction. Elle pointe la sortie du calcul FP32 vers le tampon des partiels si une réduction suit. Elle vérifie les contraintes constatées sur les 90 dispatchs des six artefacts et refuse les autres formes d'opérateur. Les grilles scalaires diffèrent de celles des noyaux optimisés.

La [construction des liaisons](rife/glue/build_glue.sh) qualifie sur CPU le cast, l'entrée, les deux colles et la fin mouvement. Les 796 valeurs de la fixture concordent à l'identique. Les colles utilisent la grille ONNX normalisée, le redimensionnement bilinéaire et le stockage mixte B2. Le shader final calcule le flot et le masque. Ses quatre liaisons prennent les indices 1 à 4 de la voie mouvement d'origine. Le bloc push de chaque liaison conserve le rangement du témoin, y compris les 80 octets des deux colles. Les cinq SPIR-V passent `spirv-val`. Le code CUDA témoin utilise 10 à 96 registres et zéro spill. Les deux colles CUDA ont 240 octets de pile. La colle précoce émise par clspv demande aussi les capacités Vulkan de pointeurs variables.

## Module privé RIFE B2

Le [script de liaison](rife/module/build_module.py) reprend le vrai moteur groupé B2 et relie les 13 shaders clspv. L'interface du module reste ABI 66 et son empreinte reste `b7be1118b57903de`. Le chargeur vérifie les poids, le graphe et les dispatchs via les empreintes des six artefacts et la comparaison avec leur programme sérialisé avant le remplacement. Il réutilise le recorder Vulkan et les ressources des six programmes. Le module demande au périphérique `shaderInt64`, `shaderInt16` et les pointeurs variables requis par les shaders.

Prévol CPU effectué sur les six artefacts, 115 dispatchs remplacés et refus d'une mutation dans chaque programme. Les [preuves de construction](../../../../../build/chantier-nvidia/graph-recipe-probe/rife-syclomatic-module-v3/receipt.json) contiennent les SHA des 13 shaders embarqués et la vérification d'interface. L'exécution du module sur RTX reste à qualifier. Les convolutions restent des références scalaires et la qualification de cadence du lecteur ×4 reste ouverte. Le warp/blend aval et le SPAN du module restent les voies du témoin.
