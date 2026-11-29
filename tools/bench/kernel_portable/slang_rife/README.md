# Encodeur RIFE 4.25 en Slang

Les quatre dispatchs de l’encodeur lisent une image RGB en plans FP16 et
réutilisent deux activations HWC16 à demi-résolution. Le troisième shader
écrit directement les quatre parités de la transposée dans la sortie
HWC4. Chaque convolution accumule en FP32. Après ajout du biais, les
trois premières arrondissent en FP16 avant le LeakyReLU et de nouveau
à sa sortie. La bordure de la convolution vaut zéro.

Le même shader Slang réutilise la disposition des poids du banc Triton,
rangée en colonnes pour les lectures coopératives de Slang. Vulkan exige
un sous-groupe de 32 et la forme M16N16K16 avec entrées FP16 et sommes FP32.
La cible MSL utilise des matrices 8×8. Le compilateur Slang émet les
trois sources MSL. La compilation Apple et la lecture Metal restent à
vérifier. [Matrices coopératives dans Slang](https://docs.shader-slang.org/en/latest/external/core-module-reference/types/coopmat-04/) · [SPIR-V KHR cooperative matrix](https://github.khronos.org/SPIRV-Registry/extensions/KHR/SPV_KHR_cooperative_matrix.html)

Le SPIR-V des trois variantes passe la validation Vulkan 1.3. Le pilote
RADV STRIX1 simulé compile des WMMA FP16 à sommes FP32, avec 48 VGPR
par sous-groupe, sans déversement. Le RGB réserve 27 648 octets de LDS.
Les deux autres variantes réservent 15 360 octets.
[Rapport du pilote simulé](../../../../build/lecteur-zml/slang-rife-encodeur/radv/compilation.log)

Le calcul de référence utilise les poids FP16 du modèle officiel RIFE 4.25
dans le paquet `bench_encoder.py`. Sur le panoramique 1280×768, il donne un
écart RMS de 0,00012018 et 0,00012032 face aux sorties ONNX CPU, avec un
écart maximal de 0,00097656. Le banc compare les quatre étapes sur les
deux images et sur un recadrage 62×18 qui exerce les tuiles incomplètes.
Le premier repère sur cette paire est 130 µs en médiane pour un encodeur
résident. Le banc Triton AOT mesure 127–130 µs et le CUDA natif 77–78 µs.
[Mesures des deux témoins](../../../../build/lecteur-zml/triton-rife/encodeur-rapport.jsonl)

```sh
p=tools/bench/kernel_portable
build=build/lecteur-zml/slang-rife-encodeur
ref=build/lecteur-zml/triton-rife
python3 "$p/slang_rife/prepare.py" \
  "$ref/encodeur-sm89" "$ref/d1-panoramique-ort.npz" "$build/paquet" --slangc "$SLANGC" --metal
c++ -std=c++23 -O3 -I"$KIRARI_DEPS_PREFIX/include" "$p/slang_rife/bench.cpp" -lvulkan -o "$build/encodeur-rife"
python3 "$p/slang_rife/measure.py" "$build/encodeur-rife" "$build/paquet" "$build/mesure"
```

Le wrapper applique le verrou commun et chronomètre les dispatchs sans
les transferts de l’entrée et de la sortie. L’encodeur est isolé dans le
banc.

Sur la RTX 4070 Ti, les deux passages sans horodatages par dispatch
donnent **135,168 µs** en médiane et **175,104 / 138,240 µs** au p95.
Les passages instrumentés donnent **63,488 µs** pour RGB,
**24,576 µs** pour chacune des deux convolutions HWC16 et **23,552 µs**
pour la transposée. Toutes les étapes passent le contrôle face au CPU sur
les trois entrées. À pleine taille, le RMS de la sortie est **0,0001262 à
0,0001267** et l’écart maximal **0,00097656**.

La borne de l’encodeur de 42,19 µs à 1920×1088, redimensionnée au premier
ordre par le nombre de pixels, donne **19,85 µs** pour 1280×768. Le
rendement brut à cette taille vaut **14,7 % en Slang**, **15,3–15,7 %
en Triton** et **25,4–25,7 % en CUDA natif**, avec les temps de deux
campagnes distinctes. Le RGB représente environ 47 % du temps Slang.
[A/B avec et sans profil Vulkan](../../../../build/lecteur-zml/slang-rife-encodeur/mesure/rapport.json) · [Borne commune 1080p](../triton_rife/README.md#profil-des-noyaux-avec-un-nouvel-encodage)

## Première convolution RGB en K32

L’option `--rgb-k32` range les 27 coefficients utiles des trois canaux et
des neuf prises dans 32 valeurs par canal de sortie. Cela ramène de neuf
à deux le nombre de produits K16 par fragment de sortie. Les 432 poids
et les seize biais sont identiques à ceux de l’ONNX officiel. Les 80
coefficients de remplissage sont nuls. Le paquet Vulkan conserve les deux
autres shaders, les poids des autres convolutions et les fixtures à
l’identique.

Les fils voisins écrivent des positions contiguës en mémoire partagée.
La préparation et les lectures des opérandes y passent de 55 584 à
16 384 octets logiques par tuile. Les lectures RGB logiques avant cache
passent de 3 510 à 6 912 octets par tuile intérieure. RADV STRIX1 simulé
alloue 16 384 octets de LDS et 80 VGPR, contre 27 648 octets et 48 VGPR.
Le nombre de sous-groupes simultanés par SIMD estimé par le pilote passe
de quatre à huit, avec zéro déversement dans les deux cas. Le calcul
CPU de la convolution compacte diffère au plus de 0,00000763 sur le
panoramique et produit les mêmes codes sur le recadrage.
[Vérification des poids et compilation](../../../../build/lecteur-zml/slang-rife-encodeur/k32-statique.json)

Pour rejouer, ajouter `--rgb-k32` à `prepare.py` et choisir la destination
`$build/paquet-k32`. Comparer ensuite les deux paquets avec un même binaire.
Le banc alterne les paquets en ABBA puis BAAB et vérifie les quatre
étapes K32 sur les deux images et le recadrage.

```sh
python3 "$p/slang_rife/measure.py" "$build/encodeur-rife" "$build/paquet" \
  "$build/mesure-k32" --comparer "$build/paquet-k32"
```

Sur RTX 4070 Ti, le premier RGB passe de **63,488 à 18,432 µs**
(−71,0 %). Chaque passage non instrumenté donne **135,168 µs** pour le
témoin et **89,088 µs** pour K32 (−34,1 %). Les p95 passent de
**136,192–137,216 à 91,136 µs**. La variante atteint **22,3 %** de la
borne Winograd + fusion estimée à 19,85 µs, contre **14,7 %** pour le
témoin. Les douze vérifications par étape et par entrée passent. Le
RMS de sortie face au CPU reste entre **0,0001262 et 0,0001267** et
l’écart maximal reste **0,00097656** sur le panoramique.
[Comparaison GPU appariée](../../../../build/lecteur-zml/slang-rife-encodeur/mesure-k32/rapport.json)

K32 est retenu pour la suite de la chaîne Slang. La préparation sans
`--rgb-k32` reste disponible pour reproduire le témoin.

## Premier résidu C192 de B0

Le premier IFBlock prend les images RGB, l’instant et les deux sorties
HWC4 de l’encodeur. Il les réduit à l’échelle 8 dans un tenseur HWC16
avec quinze canaux utiles. Deux convolutions 3×3 à pas 2, chacune avec
LeakyReLU, produisent HWC96 puis HWC192. Les huit résidus travaillent à
l’échelle 32, sur 60×34 à partir d’une entrée 1920×1088. La transposée
finale écrit 52 valeurs utiles sur les 56 canaux de la tête Y0. Le shader
ci-dessous couvre le premier des huit résidus. L’entrée du bloc, les deux
convolutions à pas 2 et la tête restent à porter pour rejouer B0 de bout en
bout. [Contrat B0 et poids Triton](../triton_rife/README.md#premier-ifblock-rife-425)

Deux sous-groupes calculent seize positions et 96 canaux par groupe
Vulkan. Le halo de 18×3 positions alimente les neuf produits 3×3 et
fournit le pixel central au skip. Le shader accumule en FP32, ajoute le
biais avec bêta replié puis arrondit en FP16. Il reprend le skip et le
LeakyReLU en FP32 avant le dernier arrondi. Le rangement des 331 776
poids, des 192 biais et des 192 pentes correspond à celui du témoin
Triton après transposition des poids.

La préparation extrait l’entrée et la sortie du premier résidu depuis
l’ONNX FP16 officiel et calcule un témoin CPU avec bêta replié. L’écart de
celui-ci face à ONNX Runtime vaut **0,0000327 RMS** sur la scène 60×34 et
**0,0000281 RMS** sur le recadrage 17×3. Le SPIR-V passe la validation
Vulkan 1.3. RADV STRIX1 simulé émet des WMMA FP16 avec sommes FP32 et
alloue 27 648 octets de LDS, 224 VGPR et zéro scratch. Le banc et ses
mesures restent séparés du lecteur.
[Témoin CPU](../../../../build/lecteur-zml/slang-rife-b0/rapport.json) · [Compilation RADV](../../../../build/lecteur-zml/slang-rife-b0/radv/compilation.log)

Sur RTX 4070 Ti, le résidu isolé et résident prend **82,944 µs** en
médiane et **83,968 µs** au p95 sur la scène. L’écart RMS face à ONNX
Runtime vaut **0,0000285** sur la scène et **0,00000606** sur le
recadrage. Les écarts maximaux valent **0,000977** et **0,000122**.
Le plafond publié pour B0 couvre le bloc entier. Le banc ci-dessous
mesure seulement une des huit convolutions résiduelles.
[Mesures RTX et qualité](../../../../build/lecteur-zml/slang-rife-b0/mesure/rapport.json)

```sh
p=tools/bench/kernel_portable/slang_rife
build=build/lecteur-zml/slang-rife-b0
python3 "$p/prepare_residual.py" "$modele_rife425" "$paire_1080p" "$build" --slangc "$SLANGC"
c++ -std=c++23 -O3 -I"$KIRARI_DEPS_PREFIX/include" "$p/bench.cpp" -lvulkan -o "$build/banc-rife"
python3 "$p/measure.py" "$build/banc-rife" "$build" "$build/mesure" --residual
```
