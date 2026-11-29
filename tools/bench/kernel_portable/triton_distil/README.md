# Sortie DistilDRBA v2 lite en Triton

Le banc part des 52 canaux FP16 du dernier bloc. Il produit les quatre plans de flot et le masque, ou réalise directement les deux warps et le mélange RGB. Il lit le DepthToSpace sans matérialiser le tenseur, avec le Resize demi-pixel, la grille de warp FP32 et les arrondis FP16 du lecteur. La tête peut être planaire ou rangée par pixel. Les dimensions remplies doivent être divisibles par deux fois le facteur du Resize.

Le banc teste les bords, trois instants et les facteurs ×4 et ×8 sur des données synthétiques. Sur NVIDIA, le pont du banc permet de comparer aux noyaux natifs de la branche CUDA. Indiquer le dossier de captures `drba-finish-separable` pour ajouter les activations de deux scènes à 1920×1088.

```bash
nvcc -std=c++20 -arch=sm_89 -O3 -Xcompiler=-fPIC -shared -I"$cuda_src/src" \
  -o "$banc/reference.so" tools/bench/kernel_portable/triton_distil/reference.cu \
  "$cuda_src/src/gpu/cuda/backend/drba_fused_kernels.cu"
python tools/bench/kernel_portable/triton_distil/bench.py \
  --data "$cuda_src/build/drba-finish-separable" --cuda-reference "$banc/reference.so" --temps
```

Le chronométrage alterne des graphes CUDA d'un seul noyau, avec 256 mesures par voie et par cas après échauffement. Le banc prend le verrou GPU commun de Kirari.

## RTX 4070 Ti

Les sorties Triton ont conservé tous les codes FP16 du CUDA natif sur les deux scènes 1080p et les six cas synthétiques. En mode mouvement, le regroupement retenu calcule deux lignes à la fois en réutilisant les mêmes quatre voisins du Resize. Chaque écriture reste contiguë. Sur la tête rangée par pixel avec un pas de 24, les trois voies ont été intercalées dans un même banc.

| Scène 1920×1088 | CUDA médiane / p95 | Triton 2×2 médiane / p95 | Triton 1×2 médiane / p95 |
|---|---:|---:|---:|
| Re:Zero 960,40 s | 23,55 / 23,84 µs | 35,84 / 36,86 µs | 18,43 / 19,46 µs |
| Re:Zero 983,00 s | 55,30 / 55,30 µs | 86,02 / 87,04 µs | 43,01 / 43,01 µs |

La cadence absolue a varié entre les cas. Sur ces deux passages appariés, le mouvement Triton 1×2 est environ 22 % plus rapide que le témoin CUDA. Le pas 0 de la première scène est trop variable pour en tirer un gain.

En RGB, la tuile retenue charge une fois les voisins du Resize par groupe de 32 pixels d'une ligne. Les quatre lectures logiques utilisent des échanges au sein du groupe. Le code machine Ada passe de 45 à 35 instructions de chargement global et introduit 20 échanges. Il utilise 40 registres par fil, sans mémoire partagée ni débordement en mémoire locale. Le banc `--compare-rgb-direct` alterne le CUDA natif, la lecture directe Triton et la tuile avec les mêmes entrées. Toutes les valeurs RGB restent identiques bit à bit.

| Scène 1920×1088, pas 24 | CUDA médiane / p95 | Triton direct médiane / p95 | Triton avec halo médiane / p95 |
|---|---:|---:|---:|
| Re:Zero 960,40 s | 59,39 / 86,02 µs | 98,30 / 129,34 µs | 54,27 / 73,07 µs |
| Re:Zero 983,00 s | 58,37 / 61,44 µs | 95,42 / 100,70 µs | 53,25 / 57,34 µs |

La tuile réduit la médiane d'environ 45 % par rapport au Triton direct et 9 % par rapport au CUDA natif dans ces deux cas appariés.

La compilation hors ligne des deux noyaux a produit des binaires SM 8.9 et gfx1152. Le passage sur Radeon et le raccordement de ces noyaux au réseau complet du lecteur restent à faire.

## Encodeur par lot de trois images

L'encodeur prend trois images RGB planaires de 480×272, après leur préparation par le lecteur. Il exécute trois convolutions avec LeakyReLU et une convolution transposée, en FP16 à sommes FP32. Il garde les activations intermédiaires en NHWC et écrit les 48 plans FP16 finaux directement. Chaque couche utilise un lancement pour les trois images.

```bash
python tools/bench/kernel_portable/triton_distil/encode_bench.py \
  "$cuda_src/build/drba-cuda-encoder/fixtures" --profil-couches --compare-transpose-directe
```

La convolution transposée retenue regroupe les deux phases horizontales. Elle lit le voisin commun une fois et écrit les deux pixels voisins ensemble. Sur SM 8.9 et gfx1152, elle émet deux écritures vectorielles de 128 bits par fil à la place des huit écritures scalaires FP16 du candidat à phases séparées. Elle conserve, pour chaque phase, l'ordre des quatre produits matriciels. Les deux implémentations ont donné les mêmes 6 266 880 codes FP16 sur chaque capture et atteignent respectivement 89,71 et 86,25 dB face à ORT FP32.

| Scène 480×272, trois images | Phases séparées, encodeur médiane / p95 | Phases alignées, encodeur médiane / p95 | Transposée isolée, séparée → alignée |
|---|---:|---:|---:|
| Re:Zero 960,40 s | 277,50 / 914,69 µs | 114,69 / 125,44 µs | 155,65 → 18,43 µs |
| Re:Zero 983,00 s | 174,08 / 177,15 µs | 57,34 / 58,37 µs | 135,17 → 18,51 µs |

Le premier passage a subi des variations importantes. La compilation croisée émet les MMA FP16 à sommes FP32 sur SM 8.9 et les WMMA correspondantes sur gfx1152. La lecture sur Radeon reste à qualifier.

La comparaison intercalée avec le batch CUDA natif utilise le même processus, les mêmes entrées et le même tampon de sortie. Chaque voie exécute quatre noyaux dans sa capture. Les 12 533 760 codes FP16 sont identiques entre les deux voies sur les deux scènes. [Journal du lot](../../../../build/lecteur-zml/triton-distil-finition/encode-cuda-abba.log)

| Scène 480×272, trois images | CUDA batch médiane / p95 | Triton phases alignées médiane / p95 |
|---|---:|---:|
| Re:Zero 960,40 s | 80,90 / 80,90 µs | 57,34 / 58,37 µs |
| Re:Zero 983,00 s | 82,94 / 2485,25 µs | 59,39 / 626,94 µs |

Les médianes baissent de 28 à 29 %. Les relevés p95 de 983,00 s incluent les ralentissements survenus au début du banc.

## Premier bloc du corps B0 à 1920×1088

Le bloc reçoit les 58 plans FP16 de X0 à 120×68. Deux convolutions de pas 2 abaissent la résolution, huit résidus conservent les 192 canaux à 30×17, puis la transposée produit les 52 plans Y0 à 60×34 avant DepthToSpace. Les activations internes utilisent NHWC. Les opérations Conv, Mul et Add du résidu gardent chacune leur frontière FP16, avec sommes FP32 pour les convolutions.

```bash
python tools/bench/kernel_portable/triton_distil/body_bench.py aot sm89 "$banc/b0-sm89"
python tools/bench/kernel_portable/triton_distil/body_bench.py aot gfx1152 "$banc/b0-gfx1152"
python tools/bench/kernel_portable/triton_distil/body_bench.py qualifier \
  "$cuda_src/build/drba-bloc0-wino/recette.bin" "$modele_bloc0" \
  "$cuda_src/build/drba-bloc0-wino/fixtures" --temps
```

La compilation hors ligne émet quatre binaires et indique le symbole, la grille, le nombre de fils et la mémoire partagée. Les deux premières convolutions et les résidus reçoivent cinq pointeurs `Image, Weights, Bias, Beta, Out`. La transposée reçoit quatre pointeurs `Image, Weights, Bias, Out`. Le tableau Beta s'utilise uniquement dans les résidus. Les poids FP16 sont rangés en `[prise,K,N]` ou `[phase,prise,K,N]` pour la transposée. K et N sont complétés par des zéros jusqu'au multiple des tuiles. Le biais est FP32 et Beta FP16. Les huit résidus partagent le même binaire et gardent chacun leurs poids.

Sur deux trios d'images à deux instants, le SNR des dix états intermédiaires face à ORT FP16 atteint au moins 61,77 dB. La sortie Y0 est à 65,73–67,25 dB et les plans de flot à 64,64–66,66 dB, face aux captures du graphe complet. Le bloc B0 seul prend 149,50–150,53 µs de médiane sur RTX 4070 Ti, avec des p95 dispersés. Les binaires SM 8.9 et gfx1152 utilisent les instructions matricielles FP16 à sommes FP32. L'exécution sur Radeon et le chemin X0→Y0 dans le lecteur restent à qualifier. [Mesures par capture](../../../../build/lecteur-zml/triton-distil-corps/qualification.log)

## Colle B0 → B1

La colle reçoit Y0 et le tampon de X1 déjà rempli dans ses 57 plans fixes et son plan du temps. Elle calcule le Resize, les quatre flots, les neuf contrôles et les warps des images et des encodages. Trois groupes d'un même lancement écrivent leurs plans disjoints. La géométrie est la même en CUDA et ROCm.

Sur les quatre captures, les 14 231 040 codes de X1 sont identiques au CUDA natif. Face au graphe ORT, le SNR des warps RGB atteint 75,59–78,61 dB, celui des encodages 70,45–70,95 dB. La médiane RTX est de 21,50–26,62 µs en Triton contre 27,65–32,77 µs en CUDA dans le même lot. [Qualification de la colle](../../../../build/lecteur-zml/triton-distil-corps/qualif-colle.log)

## Graphe RGB complet dans Kirari

Sur quatre captures, la chaîne allant des deux paires FP16 au RGB prend 1,261–1,281 ms de
médiane en graphe résident RTX. Elle atteint 79,24–82,44 dB de PSNR face à l'ONNX exécuté
par ORT FP16. Le plan précompilé couvre les trois blocs, leurs colles, l'encodeur et la sortie.
Il est disponible pour SM 8.9 et gfx1152. [Qualifications depuis les paires](../../../../build/lecteur-zml/triton-distil-corps/qualif-paires.log)

Sur l'extrait 1920×1080 à 23,976 i/s interpolé à ×2 sans SPAN, Kirari charge le plan RGB
Triton et partage ses tampons GPU. En ABBA, la médiane du rôle d'interpolation est de
3,62–3,66 ms en Triton et 2,06–2,54 ms en CUDA natif fusionné avec son encodeur par trio.
Les deux voies soumettent environ 47,5 images neuves/s. Les 95 images exportées sont
alignées et leur plus faible PSNR Triton/CUDA atteint 74,91 dB.
[Lecture appariée](../../../../build/lecteur-zml/triton-distil-corps/lecture-ab.log)

Avec les réglages par défaut, Kirari charge le plan Triton en 1920×1080
(tenseurs 1920×1088). Sans paquet pour une taille donnée, il utilise le graphe Vulkan.
Sur le plan Triton à tampons partagés,
la préparation de `pair12` écrit seulement les trois plans lus par le réseau.
En ABBA puis BAAB, le temps GPU de préparation des deux entrées ramené à une
interpolation passe d'environ 0,43 à 0,33 ms. Les 95 images FFV1 comparées sont
identiques. [Sélection du plan](../../../../build/lecteur-zml/triton-distil-corps/lecture-defaut-rgb.log) · [Repli Vulkan](../../../../build/lecteur-zml/triton-distil-corps/lecture-defaut-forme.log) · [Préparation des entrées](../../../../build/lecteur-zml/triton-distil-corps/pair12-abba.log)

## Chaîne RGB depuis les deux paires brutes

Les trois corps reprennent les poids du découpage ONNX de Kirari. L'extracteur vérifie les formes, le câblage du résidu, les attributs des convolutions et la pente LeakyReLU. Les poids du bloc B0 et de l'encodeur obtenus de cette manière sont identiques à ceux des recettes du banc CUDA. L'encodeur lit les neuf premiers plans de X2 et écrit les 48 plans suivants dans des sous-vues contiguës. Deux lancements préparent les encodages réduits de X0 et X1.

```bash
python tools/bench/kernel_portable/triton_distil/chain_bench.py \
  "$modele_dynamique" "$cuda_src/build/drba-finish-separable" "$bloc0" "$bloc1" "$bloc2" \
  --encodeur "$encodeur" --temps
```

Les quatre captures conservent des images réduites et des plans du temps identiques à ORT. L'écart absolu des plans d'encodage culmine à 0,001648. La sortie RGB atteint 79,24–82,44 dB face à ORT FP16. Le temps de calcul résident sur RTX 4070 Ti atteint 1,261–1,281 ms de médiane, avec des p95 de 1,736–1,939 ms. Il couvre la préparation, l'encodeur, les trois corps, les deux colles et le recalage final.

Le contrôle des flots garde le seuil de 45 dB. Pour un flot presque nul, la qualification peut aussi passer avec une erreur ramenée à la pleine résolution inférieure à 1/1024 pixel en RMS et 1/64 pixel au maximum, avec le contrôle RGB inchangé à 50 dB. Le noyau de recalage calcule directement les coordonnées en pixels FP32, selon la convention CUDA. Dans les deux mesures quasi immobiles, l'écart RMS du flot final reste inférieur à 0,0002 pixel et le plus grand écart atteint 0,001443 pixel. Le rapport affiche également le SNR de 20,77–21,26 dB de ces flots. [Qualification depuis les paires](../../../../build/lecteur-zml/triton-distil-corps/qualif-paires.log)

Le plan AOT RGB utilise 23 binaires et 45 lancements. Le SHA-256 fourni identifie le modèle dont Kirari a fixé les dimensions, l'empreinte du modèle dynamique appartient au protocole de qualité.

```bash
python tools/bench/kernel_portable/triton_distil/export_plan.py sm89 "$source_sm89" "$sha_fixe" \
  "$encodeur" "$bloc0" "$bloc1" "$bloc2"
python tools/bench/kernel_portable/triton_distil/export_plan.py gfx1152 "$source_gfx1152" "$sha_fixe" \
  "$encodeur" "$bloc0" "$bloc1" "$bloc2"
```

## Profilage des trois corps sur RTX

Nsight Systems a enregistré les 45 nœuds de chacun des 64 rejeux résidentiels du trio 983,00 s à tau 1,375. Les symboles et les grilles ont été rapprochés, dans l'ordre, des lancements du plan SM 8.9. La médiane des sommes d'un rejeu est de 1 263,58 µs. L'intervalle entre premier et dernier noyau atteint 1 265,13 µs, dont 1,63 µs d'intervalles. Les événements CUDA avant la trace donnent 1 296,70 µs. [Trace Nsight](../../../../build/lecteur-zml/triton-distil-corps/profil-paires.nsys-rep) · [Temps par groupe](../../../../build/lecteur-zml/triton-distil-corps/profil-groupes.tsv)

| Groupe | Médiane GPU |
|---|---:|
| Réductions images et encodages | 59,73 + 10,72 µs |
| Encodeur | 58,13 µs |
| B0, entrée / résidus / transposée | 21,86 / 170,35 / 13,22 µs |
| B1, entrée / résidus / transposée | 55,97 / 153,47 / 28,70 µs |
| B2, entrée / résidus / transposée | 191,68 / 278,16 / 93,31 µs |
| Colles B0 et B1 | 8,54 + 26,83 µs |
| RGB | 88,53 µs |

Le Winograd vertical F(2,3) appliqué aux huit résidus C96 de B2 garde les frontières d'arrondi FP16 et les sommes FP32. Sur les quatre captures, le RGB atteint 79,25–82,35 dB face à ORT et 82,40–90,24 dB face au direct. Il augmente néanmoins la médiane de 35,84–47,61 µs sur trois passages appariés et de 194,05 µs sur un passage plus dispersé. La variante compile pour SM 8.9 et gfx1152. Le plan de lecture garde la convolution directe. [Comparaison Winograd](../../../../build/lecteur-zml/triton-distil-corps/qualif-vertical-b2.log)

La première convolution de B2 prend à elle seule 167,06 µs. Le candidat `--entree-b2` s'inspire de l'entrée CUDA à tranches K16 et 48 sorties. Une tuile de 64 pixels réutilise chaque fragment d'activation dans deux produits de 32 et 16 sorties. Elle saute la dernière tranche K16 nulle, avec le même poids stocké en K128×N64. Le comptage à partir des grilles, masques et MMA émises donne 127,59 → 63,79 Mo de lectures logiques d'activation et 1,175 → 0,771 million d'instructions MMA exécutées par warp sur une passe. Les octets effectifs en DDR et en L2 dépendent des caches.

Sur les quatre comparaisons appariées RTX, les 6 266 880 codes FP16 de la première couche et le RGB final restent identiques. La couche isolée passe de 168,96–177,15 µs à 61,44–62,46 µs. La chaîne complète passe de 1 275,90–1 282,05 µs à 1 168,38–1 170,43 µs, avec un gain de 107,52–111,62 µs par capture. [ABBA de l'entrée B2](../../../../build/lecteur-zml/triton-distil-corps/qualif-entree-b2.log)

Ajouter `--entree-b2` à `export_plan.py` produit le plan candidat SM 8.9 ou gfx1152 à empaqueter avec `tools/prepare/triton/paquet.py`. Seuls le binaire `b2_down0` et sa ligne de géométrie dans le plan changent. L'empreinte ONNX, les poids, l'ordre des lancements, les sous-vues et le contrat d'entrée sont les mêmes. Le protocole A/B du lecteur contrôle ensuite ce paquet face au plan direct produit sans cette option.

Pour un rejeu applicatif Nsight Compute sur la même capture, la borne de chaque
noyau est le maximum de trois quotients. Le premier divise le nombre de FLOP
matriciels FP16 à sommes FP32, tuiles de remplissage comprises, par 160,4 TFLOP/s.
Les deux autres divisent les octets relevés en L2 et en DDR par 2,748 To/s et
504 Go/s. La borne du plan est la somme de ces maxima. Les caches et les
fréquences sont laissés dans leur état normal. Cette estimation couvre les
lancements GPU du plan et omet le coût propre aux instructions scalaires.

| Périmètre | Direct, temps / borne | Entrée B2 compacte, temps / borne |
|---|---:|---:|
| Première convolution B2 | 199,04 / 155,92 µs (78,3 %) | 63,78 / 56,98 µs (89,3 %) |
| Graphe RGB entier | 1 434,85 / 1 016,71 µs (70,9 %) | 1 272,35 / 909,16 µs (71,5 %) |

[Détail du plan direct](../../../../build/lecteur-zml/triton-distil-corps/toit-paires-direct.tsv) · [Détail du plan compact](../../../../build/lecteur-zml/triton-distil-corps/toit-paires-compact.tsv)

En lecture Wayland 1080p à ×2, les deux modules utilisent les mêmes tampons
partagés et écrivent seulement les trois plans de `pair12`. En ABBA puis BAAB,
la médiane des quatre p50 du rôle interpolation passe de 3,23 à 3,00 ms et
celle des quatre p95 de 5,28 à 4,69 ms. Les 95 images exportées sont
identiques. [Lecture appariée](../../../../build/lecteur-zml/triton-distil-corps/b2-abba.log)

### Transposée B2 par paires

Les deux phases horizontales réutilisent leur prise centrale et écrivent deux
pixels voisins ensemble. La somme FP32 intercale les deux prises de chaque
phase par tranche de canaux. Sur quatre captures RTX, la transposée passe de
96,26 à 47,10 µs et le graphe résident gagne 45 à 49 µs, avec 117,41 à 130,10 dB
de PSNR par rapport au plan précédent. En lecture, les 95 images exportées
atteignent au moins 111,7 dB. Le paquet se construit avec
`--entree-b2 --transposition-b2` ; la comparaison du graphe résident utilise
`chain_bench.py --encodeur … --transposition-b2 --temps`.
[Banc résident](../../../../build/lecteur-zml/triton-distil-corps/qualif-up-pairs.log) · [Banc lecteur](../../../../build/lecteur-zml/triton-distil-corps/transposition-abba.log)

Le même exportateur accepte `--taille 1280x768` pour le contenu 1280×720.
Utiliser l'empreinte de l'ONNX dont Kirari fixe les dimensions à 1280×768 et les
quatre morceaux fournis par `prepare::derive_drba_fused` à cette taille. En
lecture sur la RTX, le paquet Triton se prépare en 0,1 s à cache vide contre
134,9 s pour le repli Vulkan. Les médianes de l'interpolation en ABBA sont
1,84–1,87 ms pour Triton et 3,55–9,62 ms pour Vulkan. Sur 95 images alignées,
le PSNR minimal atteint 76,7 dB. Les paquets AMD aux deux tailles compilent.
[Lecture et export 720p](../../../../build/lecteur-zml/triton-distil-corps/lecture-720.log)

### Borne commune Winograd et fusion

`plafond.py` compte le travail des morceaux ONNX, du trio brut jusqu'au RGB.
Il modélise Winograd F(2×2,3×3) pour les convolutions admissibles, l'encodeur et
les réductions en un étage, les trois blocs fusionnés avec leurs colles, et les
20 plans de la tête B2 fusionnée avec le recalage. À chaque étage, la borne
retient le maximum du calcul matriciel FP16 à sommes FP32 (86,75 TFLOP/s),
du calcul FP32 (40,1 TFLOP/s), du L2 (2,748 To/s) et de la DDR (504 Go/s,
25 % des octets logiques par défaut). Elle suppose un recouvrement idéal et
modélise les opérations scalaires de colle et de recalage. Les octets des étapes
fusionnées ne passent qu'aux frontières. Cette estimation diffère de la borne
fondée sur les échanges Nsight du plan existant.

Pour 1920×1088 et un trio à encoder, la borne estimée vaut **0,1863 ms**.
Le passage de 1,1725 à 1,1259 ms, médianes des quatre captures résidentes,
fait passer le rendement de **15,89 à 16,55 %** de la même borne.

### Partage des activations dans les huit résidus B2

`chain_bench.py --residus-b2 --temps` conserve l'entrée K112/C48 et la
transposée par paires dans les deux graphes. Chaque tuile de 64 pixels charge
les activations une fois pour ses 96 sorties et réemploie les mêmes opérandes
dans deux produits matriciels de 64 et 32 canaux. À 1920×1088, le trafic
logique par résidu passe de 87,09 à 38,25 Mo. La baisse du nombre de blocs de
765 à 128 et la hausse de la pression sur les registres peuvent réduire
l'occupation. La génération de code SM 8.9 et gfx1152 utilise les instructions
matricielles FP16 à sommes FP32. Le binaire gfx1152 utilise 150 registres
vectoriels et zéro octet de mémoire privée par thread.

Sur quatre captures appariées de la RTX 4070 Ti, les 25 067 520 codes FP16
des résidus et les sorties RGB concordent bit à bit. Le PSNR RGB face à ORT
reste de 79,24–82,44 dB. Les huit résidus isolés gagnent 16,39–17,41 µs et le
graphe paires → RGB gagne 6,15–8,19 µs en médiane. Les p95 du graphe complet
s'étalent de 1,55 à 1,82 ms entre captures. Les durées isolées passent de
283,65–284,67 à 267,26–268,29 µs.

L'export `--entree-b2 --transposition-b2 --residus-b2` produit le paquet
candidat. Seuls le module `b2_residual` et sa ligne de géométrie changent
face au plan compact. L'option des résidus est expérimentale.

### Projection B2 limitée à la tête RGB

Dans le modèle RGB officiel, la transposée B2 alimente un `DepthToSpace`
CRD dont les seules sorties lues sont quatre composantes de flot et le
masque. Le recalage Triton utilise la même adresse planaire
`canal = 4 * composante + phase`. La tête peut donc écrire les 20 premiers
plans de B2. La taille et l'adresse des plans conservés restent identiques.

L'export `--entree-b2 --tete-rgb-b2` compile la transposée par paires pour
une tuile N32. Les poids N64 sont découpés sur leur dernier axe avec les
mêmes phases et les mêmes prises, puis stockés de manière contiguë. À
1920×1088, la grille de projection passe de 4×2×136 à 4×1×136. Les poids
passent de 196 608 à 98 304 octets et le tampon Y2 de 3 394 560 à
1 305 600 octets. Le nombre de lancements reste de 45.

`chain_bench.py --tete-rgb-b2 --temps` compare les deux têtes en ABBA avec
la même entrée B2 compacte et la même formulation de transposée par paires.
Il contrôle l'identité bit à bit des 20 plans conservés et du RGB final en
plus de la référence ORT, puis mesure la projection seule et le graphe
depuis les paires brutes.

Sur la RTX 4070 Ti, la médiane de projection isolée passe de 47,10 à
26,62–26,85 µs et son p95 de 47,42–47,53 à 27,65 µs. Le graphe complet
gagne 10,76 à 24,57 µs en médiane sur les quatre captures. Son p95 varie
fortement, avec une pointe à 5,38 ms pour le témoin. Les 2 611 200 valeurs
de la tête et toutes les sorties RGB concordent bit à bit. Le PSNR RGB
contre ORT reste de 79,24 à 82,44 dB. Le paquet gfx1152 compile avec
98 registres vectoriels et zéro octet de mémoire privée par thread.
[Résultats ABBA](../../../../build/lecteur-zml/triton-distil-corps/qualif-tete-rgb-b2.log)

La médiane des quatre passages résidents passe de 1,1182 à 1,0962 ms,
soit de 16,66 à 17,00 % de la borne commune Winograd et fusion. Dans le
lecteur, les 95 images exportées restent identiques bit à bit. Les
durées du rôle interpolation fluctuent entre les passages de lecture.
[Exports depuis Kirari](../../../../build/lecteur-zml/triton-distil-corps/tete20-abba.log)

### Recalage RGB de deux lignes à la fois

Les deux lignes d'une paire commencent sur la même cellule du Resize demi-pixel
aux échelles 4 et 8. Elles partagent le chargement planaire du halo et ses deux
interpolations horizontales. Chaque ligne garde son interpolation verticale,
ses arrondis FP16 et ses deux warps RGB. À 1920×1088, la grille passe de
15×1088 à 15×544 avec quatre warps. SM89 utilise 47 registres contre 40
et gfx1152 52 VGPR contre 47, sans mémoire privée ni mémoire partagée.

Sur la capture stable, le recalage isolé passe de 54,27 à 43,20 µs de
médiane et de 54,34 à 44,03 µs au p95. La seconde capture est perturbée
avec un p95 au-delà de 1,5 ms dans les deux variantes. Les 12 533 760
codes FP16 des deux captures réelles et les 1 729 728 codes des six cas
de bord sont identiques bit à bit. [Mesures ABBA](../../../../build/lecteur-zml/triton-distil-corps/recalage-paires-abba.log)

Les deux variantes du banc de chaîne partagent l'entrée B2 compacte, la
transposée par paires et la tête RGB à 20 plans. Sur les quatre captures,
le recalage isolé passe de 53,38–55,30 à 43,01–44,03 µs. La médiane des
quatre médianes du graphe passe de 1,10285 à 1,10644 ms, soit de 16,89
à 16,84 % de la borne commune de 0,1863 ms. La différence varie entre
un gain de 4,60 µs et une perte de 4,61 µs selon la capture. Les 25 067 520
codes RGB correspondent bit à bit. La variante reste disponible à l'export
avec `--entree-b2 --tete-rgb-b2 --recalage-paires`.
[Mesures du graphe](../../../../build/lecteur-zml/triton-distil-corps/qualif-recalage-paires.log)

```sh
python tools/bench/kernel_portable/triton_distil/bench_rgb_pairs.py aot sm89 "$banc/rgb-sm89"
python tools/bench/kernel_portable/triton_distil/bench_rgb_pairs.py aot gfx1152 "$banc/rgb-gfx1152"
python tools/bench/kernel_portable/triton_distil/bench_rgb_pairs.py comparer "$captures"
python tools/bench/kernel_portable/triton_distil/chain_bench.py \
    "$modele_dynamique" "$captures" "$bloc0" "$bloc1" "$bloc2" \
    --encodeur "$encodeur" --recalage-paires --temps
```

### Sortie mouvement et tailles de travail

`export_plan.py --mouvement --entree-b2 --taille 1280x768` crée un plan
`drba-triton-motion-v1` pour un contenu de travail 1280×720. La forme
1920×1088 est également disponible. L'empreinte du plan est celle de
l'ONNX officiel après `prepare::with_drba_motion_outputs`, puis
`prepare::with_fixed_dims` à la même taille. Les quatre morceaux
d'encodeur et de blocs proviennent de `prepare::derive_drba_fused` à
cette taille sur l'ONNX officiel.

Le plan conserve deux entrées FP16 `pair01` et `pair12` de forme
`[1,7,H,W]`. Il sort d'abord quatre plans de flot en pixels
(`/Mul_59_output_0`), puis le plan du masque (`/Sigmoid_output_0`),
tous deux FP16. Il réemploie la transposée à 20 plans et termine avec
`distil_motion`, en 23 noyaux et 45 lancements. Le warp RGB reste un
étage du lecteur.

Sur quatre cas par taille issus de deux paires de capture, la reconstruction
CPU de la sortie mouvement depuis la tête ORT retrouve exactement les
plans FP16 après Resize, dont le logit du masque. L'écart du flot après
mise à l'échelle reste sous 1,2 × 10⁻⁷ pixel. L'écart absolu de la
sigmoïde face à ORT CPU atteint au plus 0,0004883, avec un RMS maximal de
0,0001146. Le banc 1280×768 adapte les captures 1920×1088 par sélection
du pixel le plus proche.
`bench_motion.py "$modele_mouvement_fixe" "$captures"` rejoue le contrôle CPU.

Sur les huit cas RTX, le flot des scènes très mobiles atteint 62,16 à
66,46 dB de SNR. Pour les flots proches de zéro, l'écart RMS est d'au
plus 0,000193 pixel et le maximum de 0,001410 pixel. Le masque atteint
au moins 71,25 dB de PSNR, avec un écart maximal de 0,002076.
Le diagnostic montre des écarts dès les premiers plans encodés.
Injecter la tête ORT dans le dernier noyau Triton donne à nouveau
un flot à 1,2 × 10⁻⁷ pixel et un masque à 0,0004883 au maximum.

| Tenseurs | Médianes par capture | p95 par capture | Rendement Winograd et fusion |
|---|---:|---:|---:|
| 1280×768 | 0,669–0,670 ms | 0,953–0,984 ms | 13,06 % sur 0,0873 ms |
| 1920×1088 | 1,083–1,120 ms | 1,522–3,437 ms | 17,18 % sur 0,1863 ms |

Les temps GPU résidents couvrent la réduction des paires, l'encodage
des trois images, les trois blocs, leurs colles et la sortie flot/masque.
Le warp du lecteur et la composition restent hors mesure. Les paquets
aux deux tailles compilent pour SM89 et gfx1152.
[Mesure 1280×768](../../../../build/lecteur-zml/triton-distil-corps/mouvement-diagnostic-1280x768.log)
· [Mesure 1920×1088](../../../../build/lecteur-zml/triton-distil-corps/mouvement-diagnostic-1920x1088.log)

Kirari sous Wayland charge les deux plans Triton sur RTX. Les passes
observées utilisent l'entrée GPU partagée et la sortie GPU→GPU. Le rôle
interpolation prend 1,17 ms en médiane sur 6 mesures en 720p et 1,57 ms
sur 95 mesures en 1080p. Ces temps incluent les étapes du lecteur.
[Activation dans Kirari](../../../../build/lecteur-zml/triton-distil-corps/lecture-mouvement.log)

À 1920×1088, le profil à froid de l'autre banc couvre aussi les paires
brutes jusqu'au flot et au masque. Il mesure 1,0969 ms pour CUDA intégral,
soit 16,98 % de la borne commune, et 0,6983 ms pour le chemin mixte
TensorRT/CUDA, soit 26,68 %. La mesure CUDA provient de Nsight dans le
lecteur. La mesure Triton de 17,18 % provient du rejeu résident.

En lecture Wayland ×8 sur le même clip, les deux voies affichent environ
162 i/s, chacune avec son SPAN Performance. Les médianes du rôle
interpolation sont 1,43–1,44 ms pour Triton et 0,94 ms pour CUDA
intégral, qui réutilise les encodages en cours de lecture.
[Comparaison dans Kirari](../../../../build/lecteur-zml/triton-distil-corps/lecture-cuda-integral.log)

### Réemploi des encodages dans Kirari

`export_plan.py --reemploi-encodage` sépare la mise à jour des trois plans
de temps des neuf appels qui préparent les pixels et les encodages du
trio. Le plan passe à 24 noyaux et 46 lancements à froid. Lorsque le
lecteur signale que seuls les instants changent et que les adresses des
deux entrées correspondent au dernier trio, le même flux GPU rejoue
uniquement la mise à jour du temps et les blocs suivants. Le chemin à
transfert hôte exécute toujours le plan complet.

En lecture ×8 sous Wayland à 1920×1088, la médiane du rôle interpolation
passe de 1,41–1,43 à 1,29–1,30 ms. Le lecteur réutilise le trio sur 787/919
et 788/920 passes lors des deux passages. Les 233 images exportées à
chacune des deux tailles de mouvement sont identiques bit à bit à celles
du lecteur sans le réemploi.
[ABBA et exports](../../../../build/lecteur-zml/triton-distil-corps/lecture-reemploi.log)

Les paquets NVIDIA du lecteur local combinent `--reemploi-encodage` et
`--residus-paires-b01` pour les deux tailles, en RGB et en mouvement.
Avec le réemploi actif des deux côtés, les résidus par paires font
passer la médiane d'interpolation 1080p de 1,28–1,31 à 1,16–1,17 ms en
lecture ×8, et le p95 de 1,49–1,50 à 1,30–1,32 ms. La comparaison des
quatre exports de 185 images atteint un PSNR minimal de 87,54 dB en
mouvement 1080p, 86,34 dB en mouvement 720p, 78,99 dB en RGB 1080p et
83,21 dB en RGB 720p. Les paquets combinés compilent aussi pour
`gfx1152`. Leur exécution Radeon reste à qualifier.
[Lecture et exports des paquets combinés](../../../../build/lecteur-zml/triton-distil-corps/lecture-paires-reemploi.log)

```sh
python tools/bench/kernel_portable/triton_distil/bench_motion.py \
    "$modele_mouvement_fixe" "$captures" --encodeur "$encodeur" \
    --blocs "$bloc0" "$bloc1" "$bloc2" --diagnostic --temps
```

### Voisins horizontaux dans les résidus B0 et B1

Le banc calcule deux pixels adjacents à partir de quatre fragments d'entrée
par rangée de filtre et groupe de canaux. L'accès direct en lit six sur ce
même périmètre. Les deux fragments centraux sont réemployés et chaque
fragment de poids sert aux deux accumulations FP32. La grille reste à
96 CTA pour B0 et 256 pour B1 en 1920×1088. La disposition NHWC, les poids
et les arrondis FP16 demeurent compatibles avec le plan direct.

La compilation hors ligne vérifie les instructions matricielles SM89
et gfx1152. La mémoire partagée passe de 4 à 10 Kio par CTA. Sur SM89, les
registres passent de 48 à 64 pour B0 et de 44 à 48 pour B1. Sur gfx1152,
les VGPR passent de 72 à 160 et 161. Trois essais CPU sur de petites
formes concordent bit à bit avec la convolution NumPy indépendante.

```sh
python tools/bench/kernel_portable/triton_distil/bench_residual_pairs.py \
    "$modele_dynamique" "$captures" "$bloc0" "$bloc1"
```

Le banc démarre depuis une même activation extraite par ONNX Runtime.
Il contrôle les huit intermédiaires de chaque bloc sur quatre captures,
puis chronomètre les huit résidus avec des captures GPU appariées sous
le verrou commun.

Sur RTX 4070 Ti, les médianes B0 des trois passages stables vont de
117,76–122,88 à 74,75–77,82 µs. Leurs p95 vont de 118,78–125,44 à
75,78–77,82 µs. Un premier passage plus dispersé passe de 281,60 à
178,69 µs en médiane. Sur B1, les quatre médianes vont de 121,86–125,95
à 100,35–104,45 µs et les p95 de 122,88–137,47 à 102,40–105,47 µs.
Le pire SNR intermédiaire face à ORT atteint 61,79 dB pour les deux
voies. Le nouvel ordre des sommes donne entre 88,04 et 94,42 % de codes
FP16 identiques au direct selon la capture et le bloc.
[Mesures isolées](../../../../build/lecteur-zml/triton-distil-corps/qualif-residus-paires-b0-b1.log)

`--residus-paires-b01` sélectionne les seize résidus dans l'export AOT et
active leur comparaison appariée dans les bancs complets RGB et mouvement.
Les vérifications de l'export comparent les deux plans produits avec les
mêmes options. Aux deux tailles et sur les deux cibles, les modules
`b0_residual` et `b1_residual` changent, ainsi que leur symbole et leur
mémoire partagée. Les tampons, les poids, les grilles et les 45 appels
restent identiques.

Sur RTX 4070 Ti, chaque comparaison mesure quatre captures appariées.
Depuis les paires brutes, les temps couvrent l'encodeur et les trois
blocs jusqu'au RGB ou jusqu'au flot et au masque. Les durées indiquées
sont les médianes des quatre médianes. Les bornes Winograd et fusion
valent 0,1863 ms en 1920×1088 et 0,0873 ms en 1280×768.

| Sorties | Direct | Paires B0/B1 | Rendement physique | Gain par capture |
|---|---:|---:|---:|---:|
| RGB 1920×1088 | 1,10336 ms | 0,97331 ms | 16,88 → 19,14 % | 127,49–133,12 µs |
| Flot et masque 1920×1088 | 1,08800 ms | 0,95258 ms | 17,12 → 19,56 % | 135,17–138,24 µs |
| Flot et masque 1280×768 | 0,66919 ms | 0,53248 ms | 13,05 → 16,39 % | 135,17–139,26 µs |

Le p95 de la variante va de 1,341 à 1,380 ms en RGB, de 1,354 à
1,428 ms en mouvement 1920×1088 et de 0,784 à 0,817 ms en mouvement
1280×768. Le premier passage du témoin mouvement a un p95 supérieur à
5 ms dans les deux tailles.

Le RGB atteint 79,24–82,30 dB de PSNR face à ORT et 82,73–90,58 dB face
au direct. Sur les huit cas de mouvement, le flot fort atteint au moins
61,33 dB de SNR face à ORT et 68,56 dB face au direct. Pour le flot
faible, les écarts maximaux sont de 0,001542 pixel face à ORT et
0,001526 pixel face au direct, pour un RMS de 0,000195 pixel au plus.
Le PSNR du masque atteint au moins 70,70 dB face à ORT et 74,26 dB face
au direct. La lecture réelle et les performances Radeon restent à mesurer.
[RGB 1920×1088](../../../../build/lecteur-zml/triton-distil-corps/qualif-residus-paires-rgb-1920x1088.log)
· [Mouvement 1920×1088](../../../../build/lecteur-zml/triton-distil-corps/qualif-residus-paires-mouvement-1920x1088.log)
· [Mouvement 1280×768](../../../../build/lecteur-zml/triton-distil-corps/qualif-residus-paires-mouvement-1280x768.log)

### Winograd F(2×2,3×3) dans les résidus B2

Le candidat transforme une fois les huit jeux de poids sur l'hôte. Un CTA
traite jusqu'à 32 tuiles de deux par deux pixels et 32 canaux de sortie.
Il partage deux colonnes du halo entre tuiles voisines et traite les 16
phases en deux groupes matriciels. Pour chaque tranche de 16 canaux
d'entrée, il applique l'inverse partiel et ajoute sa contribution aux
quatre pixels en FP32. L'épilogue reprend les frontières FP16 du résidu.
[Lavin et Gray, CVPR 2016](https://arxiv.org/abs/1509.09308)
· [Produit matriciel groupé Triton](https://triton-lang.org/main/python-api/generated/triton.language.dot.html)

Le code CUDA compagnon du bloc B0 utilise une écriture des entrées
transformées et une écriture des produits FP32. Cette disposition
ajouterait 37,60 Mo de lectures et d'écritures par résidu B2 à 1920×1088.
La variante Triton calcule les transformées dans le noyau qui écrit
l'activation finale. À cette taille, le trafic logique du noyau est
de 31,55 Mo par résidu, dont 9,54 Mo de halo, 18,87 Mo de poids
transformés et 3,13 Mo pour le résidu et sa sortie. Pour les mêmes
tuiles et sans tenir compte de la réutilisation par cache, le direct
charge environ 87 Mo et le direct à activations partagées 38 Mo.
Le débit L2 de la RTX donne 11,48 µs à 2,748 To/s pour ce trafic.
Les multiplications matricielles représentent 6,96 µs au débit
théorique FP16 à sommes FP32. Le coût des transformées et des
échanges internes au CTA reste à mesurer.

La compilation SM89 et gfx1152 produit les instructions MMA ou WMMA
pour 1920×1088 et 1280×768. L'inverse partiel ramène la mémoire partagée
de 64 à 32 Kio par CTA. Le binaire final utilise 113 registres sur SM89
et 141 VGPR sur gfx1152, sans mémoire locale. Trois essais CPU avec
bordures et passage de tuile donnent 78,15–80,66 dB de SNR face à une
convolution NumPy directe, avec un écart absolu maximal de 0,000245.

```sh
python tools/bench/kernel_portable/triton_distil/bench_winograd_b2.py \
    "$modele_dynamique" "$captures" "$bloc2"
```

Le banc compare les trois voies sur quatre activations de départ issues
d'ORT, mesure les huit résidus ensemble et prend le verrou commun avant
les lancements GPU.

Sur RTX 4070 Ti en 1920×1088, les médianes des quatre captures sont
279,04 µs pour le direct, 266,24 µs pour le direct à activations partagées
et 386,05 µs pour le Winograd 2D fusionné. Sur les quatre captures,
il perd 106,49–109,57 µs face au direct et 118,78–123,91 µs face au
direct partagé. Le p95 Winograd s'étend de 397,31 à 424,45 µs.
Les p95 des trois captures stables s'étendent de 282,62 à 292,35 µs
pour le direct et de 278,53 à 293,12 µs pour le direct partagé.
La première capture des deux directs a un p95 de 2,50 et 1,94 ms.
Le PTX SM89 Winograd contient 18 barrières, 40 instructions
`ld.shared` et 68 `st.shared` par tranche K. Il montre un coût de
réorganisation locale en plus du trafic global estimé. Les 32 Kio de
mémoire partagée et les 113 registres bornent à deux CTA par SM la
résidence du noyau sur Ada.

Le pire PSNR des huit états Winograd par capture atteint 80,97–89,06 dB
face à ORT et 80,76–89,31 dB face au direct, avec le pic de la référence
de chaque état. Le pire SNR vaut 61,27 dB face à ORT et 61,06 dB face au
direct. Entre 2 928 523 et 3 299 086 des 6 266 880 codes FP16 concordent
avec le direct par capture. Le direct partagé conserve tous les codes.
Le plan du lecteur garde les résidus directs.
[Mesures des huit résidus B2](../../../../build/lecteur-zml/triton-distil-corps/qualif-winograd2d-b2.log)
