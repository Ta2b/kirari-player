# Tuiles directes et Winograd vertical en Slang

Ce banc mesure la convolution C64 isolée de SPAN Balanced sur la RTX 4070 Ti. Il reprend la capture HWC du lecteur en 960×540, ses poids FP16 et ses biais FP32. Le témoin de justesse est le noyau CUDA direct. Le recadrage 31×17 exerce les quatre bords et les tuiles incomplètes. L'option `--taps 12` du lanceur Vulkan lit les douze matrices du filtre transformé d'un shader externe. Les convolutions directes gardent les neuf prises existantes.

Les variantes directes reprennent le pas mémoire du halo à 72 demi-flottants, le préchargement des fragments de poids et deux lignes de sortie par sous-groupe. La tuile 32×8 réemploie l'allocation partagée du halo pour les sommes. La disposition en colonnes range le filtre dans l'ordre demandé par le chargement coopératif. Le banc vérifie la sortie mot par mot, y compris au bord.

La variante Winograd transforme l'axe vertical, garde les trois prises horizontales et calcule quatre produits matriciels par prise. Les quatre fragments de la transformée d'activation sont formés en registres. Les poids sont transformés une fois en dehors du chronométrage. Les produits accumulent en FP16 et la transformée inverse s'effectue en FP32 avec arrondi intermédiaire en FP16 avant ajout du biais, comme pour le Winograd CUDA. Le changement d'ordre des sommes implique des écarts de quantification face au direct. Le banc mesure séparément les erreurs aux bords et à l'intérieur.

La série confirmatoire alterne le témoin, le meilleur direct et le Winograd (A/B/C/C/B/A), à 64 mesures GPU chacune. Les entrées et sorties restent en mémoire GPU pendant les événements. Ce sont des temps de couche isolée. Les mesures CUDA de référence proviennent d'une campagne distincte. Aucun débit du lecteur ni PSNR sur le réseau complet n'est déduit de ce banc.

## Résultats sur la RTX 4070 Ti

| Convolution C64 | Médianes GPU des deux passages | P95 GPU des deux passages | Sortie |
|---|---:|---:|---|
| Slang initial, tuiles 32×4 et poids par ligne | 0,511 / 0,521 ms | 0,765 / 0,752 ms | Identique au CUDA direct |
| Slang direct, tuiles 32×8 et poids par colonne | 0,470 / 0,481 ms | 0,684 / 1,021 ms | Identique au CUDA direct |
| Slang Winograd vertical, tuiles 32×4 et poids par colonne | 0,373 / 0,377 ms | 0,592 / 0,895 ms | RMS 0,0001283, écart max 0,006836 |

Sur les 2 996 pixels de bord de l'image entière, l'erreur Winograd vaut 0,0001294 RMS et 0,003906 au maximum. La mesure de référence CUDA directe séparée est de 0,417 ms. Le Slang Winograd consomme entre 9,5 et 10,5 % moins de temps à la médiane. Le Winograd CUDA de référence est à 0,341 ms. Les queues de distribution Slang varient entre les passages. [Mesures et justesse](../../../../build/zml/mesures/portabilite-c64/slang-tuning/confirme/rapport.json)

L'essai réseau remplace les 24 convolutions 3×3 du corps et laisse les extrémités et les portes inchangées. Toutes les variantes exécutent les mêmes 36 dispatchs avec 48 mesures par série et la capture 1080p `6.rgb.f16`. Les temps excluent les transferts de la capture et de la sortie 4K.

| Réseau entier | Médianes GPU | P95 GPU | Sortie 4K face au Slang initial |
|---|---:|---:|---|
| Slang initial | 19,57 / 19,81 ms | 20,01 / 20,02 ms | Référence |
| Slang direct optimisé | 18,64 / 18,10 ms | 20,07 / 18,80 ms | 24 883 200 codes identiques |
| Slang Winograd vertical | 15,36 / 16,31 ms | 16,42 / 17,82 ms | 67,44 dB sur cette image |

[Temps du réseau](../../../../build/zml/mesures/portabilite-c64/slang-tuning/reseau-perf.json) · [Comparaison 4K directe](../../../../build/zml/mesures/portabilite-c64/slang-tuning/reseau-direct-qualite.json) · [Comparaison 4K Winograd](../../../../build/zml/mesures/portabilite-c64/slang-tuning/reseau-wino-qualite.json)

## Reproduction

Depuis la racine du dépôt, la commande suivante reconstruit et mesure les trois variantes avec Slang 2026.18.2, Vulkan et NumPy. Elle utilise le verrou commun à tous les bancs.

```bash
export KIRARI_DEPS_PREFIX=/home/ta2b/ajp-deps
export SLANGC="$PWD/build/rd-slang/usr/bin/slangc"
export LD_LIBRARY_PATH="$PWD/build/rd-slang/usr/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
local_build=/home/ta2b/.codex/worktrees/kirari-165hz/Ultimate-Anime-VideoPlayer/build
tools/bench/kernel_portable/slang_tuning/confirm.sh build/zml/mesures/portabilite-c64/slang-tuning/rejeu \
    "$local_build/span-zml.caeXaa/mesure-f2-gemm" "$local_build/nvidia-specialise/reference-c64/sorties" /dev/shm
```

Pour le réseau complet, recompiler le même hôte avec `tools/bench/kernel_portable/build.sh` et préparer un paquet à partir des deux paquets anciens. La commande de mesure peut utiliser `--mode direct` ou `--mode winograd`. Enregistrer également la sortie du plan Slang initial avec la même capture pour le contrôle 4K.

```bash
resultats="$PWD/build/zml/mesures/portabilite-c64"
tuning=tools/bench/kernel_portable/slang_tuning
python3 "$tuning/package.py" "$resultats/slang-span/paquet" "$resultats/triton-span/paquet"     "$resultats/slang-tuning/reseau-winograd" --mode winograd --slangc "$SLANGC"
python3 tools/bench/zml/serie.py "$resultats/slang-tuning/rejeu/c64" --balanced     "$resultats/slang-tuning/reseau-winograd"     "$local_build/span-zml.caeXaa/mesure-historique-span/fixture/6.rgb.f16"     /dev/shm/slang-winograd-4k.f16 48
```

### Fusion des portes Winograd

Avec `--mode winograd --fuse-gates`, le shader réutilise le tampon partagé des transformées pour
la porte 1×1. Le paquet omet le tampon intermédiaire de 63,28 Mio. Sur les deux séries ABBA
effectuées avec la même capture, tous les codes FP16 sont identiques à ceux du plan Winograd à
36 lancements. Les médianes s'étalent de 13,80 à 14,64 ms avec la fusion et de 15,31 à 16,19 ms
avec les portes séparées. [Rapport du réseau](../../../../build/lecteur-zml/slang-winograd-portes/rapport.json)

Sur RTX 4070 Ti à 119,88 images source/s en SDR Wayland, sans interpolation ni réutilisation,
la médiane des trois passages par plan donne 63,69 images neuves/s et 15,02 ms de médiane GPU
avec la fusion, 57,55 images neuves/s et 16,86 ms avec les portes séparées. Les 120 images
des exports FFV1 sont identiques. [Rapport de lecture](../../../../build/lecteur-zml/slang-winograd-portes/lecture.log)

Le plan à 27 lancements (`--fuse-project`) fusionne aussi la projection avec la dernière porte.
Sur une seconde image au SHA différent, les plans à 36, 28 et 27 lancements donnent les mêmes
24 883 200 codes FP16. Les deux séries chronométrées ne montrent pas de gain reproductible
face au plan à 28 lancements, qui reste retenu pour le lecteur. [Comparaison](../../../../build/lecteur-zml/slang-projection-fusionnee/rapport.json) · [Seconde image](../../../../build/lecteur-zml/slang-projection-fusionnee/qualite-image-distincte.json)

La compilation RADV hors ligne sur le profil STRIX1 émet 96 WMMA FP16 dans la porte fusionnée
et ne réserve pas de scratch. Réduire la tuile de 32×4 à 16×4 ramène de 32 à 16 Kio la mémoire
partagée et de 256 à 128 les VGPR alloués sur ce profil. Sur la RTX, les deux tailles donnent
les mêmes pixels et leurs timings ABBA se recouvrent. La tuile 32×4 a été retenue pour la lecture
qualifiée. La comparaison sur une Radeon physique reste à faire.
## SPAN Performance C48

`package_c48.py` construit les paquets Vulkan 1080p de SPAN Performance et
Performance Sharp1 depuis leurs ONNX FP16 officiels. Les cinq blocs gardent
leurs activations en HWC48. Le corps Winograd vertical répartit chaque paire
de lignes entre trois groupes N16. La projection lit quatre sources
de 48 canaux dans l’ordre du graphe. Les deux paquets ont six shaders et
19 lancements. Chaque activation intermédiaire HWC48 occupe 49 766 400 octets.

```sh
python tools/bench/kernel_portable/slang_tuning/package_c48.py \
  "$performance_onnx" "$banc/performance" --slangc "$SLANGC"
python tools/bench/kernel_portable/slang_tuning/package_c48.py \
  "$sharp1_performance_onnx" "$banc/sharp1" --slangc "$SLANGC"
cmake -S . -B "$lecteur" \
  "-DKIRARI_SLANG_ADDITIONAL_BUNDLES=$banc/performance;$banc/sharp1"
cmake --build "$lecteur" --target kirari_backend_slang
```

Le catalogue conserve le paquet principal de `KIRARI_SLANG_BUNDLE` et
sélectionne les paquets supplémentaires par empreinte du modèle. Il vérifie
ensuite l’empreinte du manifeste, celle de chaque binaire et le rangement du
plan. Les 464 208 poids et biais par modèle ont été contrôlés face à l’ONNX
et aux transformées Winograd FP16. Les cinq shaders matriciels contiennent
des opérations de matrices coopératives.

Sur RTX 4070 Ti, le plan Performance résident mesure **5,434 ms** en médiane
et **6,257 ms** au p95, avec **72,93 dB** face à la référence. La borne commune
Winograd F(2×2) et fusion idéale vaut 1,2093 ms. Le rendement du plan Slang
est **22,25 %**. Les traces denses publiées donnent **22,0 % en Triton** et
**29,8 % en CUDA**. En lecture à source 120 i/s, les médianes GPU de Performance
et de Sharp1 sont **6,45 et 6,44 ms**, avec environ **120 images neuves/s**.
Les 120 images de chaque export FFV1 aligné avec Triton donnent des PSNR
minimaux de **69,73 et 69,22 dB**. Le lecteur a partagé tous ses tampons GPU
et validé également le chargement du plan Balanced dans le même catalogue.
[Mesures RTX](../../../../build/lecteur-zml/slang-c48/rapport.json)

La compilation RADV hors GPU sur le profil simulé STRIX1 confirme des vagues
de 32, les instructions WMMA FP16 et zéro déversement pour les six shaders.
Les noyaux ReLU et porte occupent chacun 25 600 octets de mémoire partagée.
Les mesures de qualité et de latence sur Radeon restent à faire.
[Rapport RADV](../../../../build/lecteur-zml/slang-c48/radv/rapport.json)

### Ventilation du réseau résident

`c64 --balanced … --stages` place un horodatage Vulkan après chaque dispatch
et sa barrière. `network_times.py` alterne des passages avec et sans les
horodatages intermédiaires, compare le SHA du RGB et vérifie que les intervalles
reconstituent le temps du réseau. Chaque ligne du tableau est la médiane de la
somme des occurrences du même shader dans une image. Les médianes par groupe
peuvent donc différer légèrement de la médiane du réseau une fois sommées.

| Étapes | Balanced | Performance |
|---|---:|---:|
| Réarrangement d’entrée | 0,056 ms | 0,056 ms |
| Première convolution | 0,188 ms | 0,132 ms |
| ReLU | 5,417 ms | 2,396 ms |
| Portes fusionnées | 4,923 ms | 1,898 ms |
| Projection | 0,789 ms | 0,557 ms |
| Sortie RGB | 1,004 ms | 0,376 ms |

Sur la capture RTX, la médiane totale varie de **12,530 à 12,533 ms** pour
Balanced et de **5,434 à 5,441 ms** pour Performance avec l’horodatage des
étapes. Les valeurs FP16 restent identiques pour chaque modèle.

`package_c48.py --fuse-project` conserve la dernière sortie de porte en
mémoire partagée pour la projection 192→48. Le plan passe à 18 lancements
et évite une écriture puis une lecture de l’activation HWC48, soit
99 532 800 octets logiques. La grille du shader fusionné reste celle de la
dernière porte. La dernière porte et la projection passent de **0,933 ms**
en deux dispatchs à **0,679 ms** dans le même intervalle instrumenté.
En ABBA sans instrumentation, le réseau passe de **5,428–5,431 ms** à
**5,172–5,190 ms**, avec des valeurs FP16 identiques. Le rendement brut
Performance progresse de **22,27 à 23,34 %** sur la borne commune de
1,2093 ms. En lecture Wayland, sur quatre passages par variante, la médiane
GPU passe de **6,477 à 6,113 ms** et la médiane des p95 de **7,325 à 6,737 ms**.
Les deux plans présentent environ 120,2 images neuves par seconde, sans
abandon. Les 120 images de l’export FFV1 4K ont les mêmes pixels et horodatages.
[Ventilation](../../../../build/lecteur-zml/slang-etapes/mesure/rapport.json) · [ABBA résident](../../../../build/lecteur-zml/slang-etapes/mesure/abba.json) · [Lecture et export](../../../../build/lecteur-zml/slang-etapes/lecture-c48/resultats/rapport.json)

### Transformée inverse ReLU Balanced dans les fragments

Le prototype archivé calcule la transformée inverse FP32 sur les éléments correspondants des
quatre fragments de même type. Il conserve l’arrondi FP16 avant biais et
ReLU. Écrire deux plans en mémoire partagée au lieu de quatre réduit le
trafic logique de cet épilogue de 64 à 32 Kio par tuile, soit 2,12 Go pour
les seize ReLU par image. Le SPIR-V utilise les opérations coopératives
KHR. Sur le profil RADV STRIX1 simulé, on relève 144 puis 80 instructions
statiques `ds_store_b16`, toujours 64 WMMA, 256 VGPR alloués, 32 Kio de
LDS et aucun déversement.

Sur la RTX 4070 Ti, la médiane des passages des seize ReLU passe de
**5,407 à 5,214 ms** (−3,6 %) et la médiane des p95 de **6,143 à 6,014 ms**.
Le réseau sans instrumentation passe de **12,792 à 12,502 ms**, soit
**24,28 à 24,84 %** de la borne Winograd et fusion de **3,1054 ms**. Les
empreintes de sortie sont reproductibles par variante et diffèrent entre
elles. Le gain est inférieur au seuil de 5 % et l’option a été retirée.
[Patch expérimental](../../../../build/lecteur-zml/slang-relu-registres/experience.patch) · [Compilation RADV simulée](../../../../build/lecteur-zml/slang-relu-registres/rapport-statique.json) · [A/B RTX](../../../../build/lecteur-zml/slang-relu-registres/mesure/rapport.json)
