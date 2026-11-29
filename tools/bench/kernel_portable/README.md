# Noyaux portables de SPAN Balanced

Le banc utilise le modèle FP16 Balanced b8f64 de Kirari. Deux expériences répondent à deux questions différentes. La première suit une convolution 3×3 à 64 canaux jusque dans le code machine. La seconde exécute les huit blocs du modèle et produit une image 4K à partir d'une source 1080p. Tous les essais partagent le verrou `tools/bench/zml/serie.py`, y compris entre worktrees.

## Mesures du réseau complet sur RTX 4070 Ti

Triton exécute le réseau complet en 36 lancements à partir de sept binaires. Une capture GPU contient le graphe pour le microbanc. Le module du lecteur charge les binaires précompilés, partage les tampons d'entrée et de sortie avec Vulkan et ordonne les files par sémaphore. La mesure du lecteur inclut le raccordement. Slang émet sept shaders SPIR-V pour les mêmes 36 étapes. Les poids des convolutions du corps sont rangés par tuile hors lecture. [Noyaux Triton](triton_span/kernels.py) · [Génération du paquet Slang](slang_span/package.py) · [Module Triton du lecteur](lecteur/README.md)

Sur la même capture 1080p, les médianes du réseau entier sont de 16,90 et 16,97 ms pour Triton et de 19,58 et 19,73 ms pour Slang/Vulkan. Les deux utilisent des horloges GPU. Le paquet de poids chargé par ces deux bancs a la même empreinte SHA-256 que celui émis pour ZML. L'exécutable PJRT de la version courante du lecteur a pris environ 21 ms depuis la soumission par l'hôte jusqu'à la disponibilité de sa sortie. Sur les 24 883 200 composantes de l'image 4K, les deux alternatives donnent un PSNR de 67,58 dB face à ZML, avec un pic de référence de 1. Entre Slang et Triton, chaque code FP16 de cette image est identique. [Triton](../../../build/zml/mesures/portabilite-c64/triton-span/rapport.json) · [Slang](../../../build/zml/mesures/portabilite-c64/slang-span/reseau.json) · [ZML](../../../build/zml/mesures/portabilite-c64/triton-span/reseau-zml.json)

| Lecture avec composition, deux passages de 15 s | Images neuves soumises/s au pire | Agrandissement GPU p95 au pire |
|---|---:|---:|
| Vulkan du lecteur | 32,05 | 32,85 ms |
| ZML du lecteur | 41,49 | 25,32 ms |
| Triton | 52,11 | 20,22 ms |

La source est cadencée à 119,88 i/s. Chaque voie a exporté 180 images FFV1 4K 10 bits aux mêmes horodatages. Le PSNR de l'image la moins proche atteint 67,24 dB pour Triton/ZML, 67,25 dB pour Triton/Vulkan et 77,54 dB pour Vulkan/ZML. Les profils et les cadences source des autres campagnes peuvent modifier le débit absolu du lecteur. [Résultats de lecture](../../../build/zml/mesures/portabilite-c64/triton-span/lecture/rapport.md)

Dans une deuxième campagne, le clone du lecteur Slang importe directement les deux tampons Vulkan et leur sémaphore de synchronisation. Les six passages suivent l'ordre ZML, Triton, Slang, Slang, Triton, ZML. Au plus lent des deux passages, Slang soumet **46,63 images neuves/s**, Triton **51,64** et ZML **41,26**. Les p95 respectifs de l'agrandissement atteignent 22,63, 20,55 et 25,52 ms. Slang gagne ainsi **13,0 %** sur ZML dans cette campagne. Slang et Triton donnent exactement les mêmes pixels décodés sur les 180 images FFV1, avec un PSNR minimal de 67,24 dB face à ZML. Le moteur Vulkan du lecteur et le SPIR-V produit par Slang utilisent ici la même API graphique et des noyaux différents. [Lecture Slang, Triton et ZML](../../../build/zml/mesures/portabilite-c64/slang-span/lecture/rapport.json)

## Convolution C1 sur la même activation

Les données sont une activation HWC 960×540×64 de SPAN, un filtre KRSC et 64 biais FP32. Un recadrage 31×17 exerce les tuiles incomplètes et le padding nul aux quatre bords. Chaque sortie complète est comparée aux 33 177 600 codes FP16 du stencil CUDA de référence. Les transferts et la préparation des poids précèdent le chronométrage. Les horloges, nombres de répétitions et agrégations figurent dans les relevés individuels. Les résultats décrivent les formulations testées.

| Formulation sur RTX | Médiane C1 | Comparaison au direct CUDA |
|---|---:|---|
| CUDA direct, référence native du banc | 0,417 ms | Oracle |
| ZML/cuDNN direct | 0,612–0,617 ms | Écart maximal 0,00586 |
| ZML expérimental, intérieur FP16 et bords FP32 | 0,418–0,425 ms | Écart maximal 0,00293 sur les bords |
| Triton, tuile de 64 pixels | 0,466–0,473 ms | Identique bit à bit |
| Slang vers Vulkan, poids en tuiles, groupe 32×4 pixels | 0,513 ms | Identique bit à bit |
| Slang vers CUDA, mêmes poids en tuiles et même géométrie | 1,66–1,73 ms | Identique bit à bit |
| GLSL Vulkan à matrices coopératives, version initiale | 1,243 ms | Identique bit à bit |
| IREE CUDA, accumulateur FP16 | 1,681 ms dans la trace Nsight, halo et convolution | Identique bit à bit |
| CubeCL CUDA, CMMA FP16 | 1,95–2,00 ms | Identique bit à bit |
| Mojo/MAX CUDA, TensorCore FP16 | 2,03–2,07 ms | Identique bit à bit |
| TileLang CUDA, première tuile FP16 | 3,32 ms | Identique bit à bit |
| AdaptiveCpp CUDA, SYCL standard avec arrondi par tranche | 13,72 ms | RMS intérieure de 0,000126 |

Les temps ZML de cette table incluent la soumission PJRT et l'attente de l'hôte. L'expérience avec accumulation FP16 au centre a été construite spécifiquement pour cette couche. La comparaison au ZML livré sur le film utilise son véritable exécutable. [Rejeu ZML](zml_replay.py) · [Triton](../../../build/zml/mesures/portabilite-c64/triton/rapport.md) · [Slang CUDA](slang_cuda/README.md) · [IREE](iree/README.md) · [Mojo](mojo/README.md)

## Ce que Slang reprend du CUDA

Le stencil reprend le halo en mémoire partagée, le découpage en tuiles et l'ordre des sommes. La copie de la tuile utilise des accès groupés et une barrière. Le chargement des fragments et leur multiplication utilisent `CoopMat.Load` et `coopMatMulAdd`. Sur RTX, ajouter huit demi-flottants au pas en mémoire partagée abaisse la médiane de 1,18–1,23 à 0,99–1,03 ms. Ranger les poids constants par tuile K×N la ramène à 0,58–0,60 ms, puis une tuile spatiale de 32×4 pixels à 0,513 ms. Le filtre rangé contient exactement les mêmes coefficients et le même biais. [Shader](c64.slang) · [Préparation des poids](slang_weights.py)

Slang peut soumettre un fichier CUDA à NVRTC par pass-through pour produire du PTX. L'entrée CUDA ainsi testée est refusée par le frontal Slang lors d'une demande de SPIR-V ou de Metal. Les instructions PTX inline de Kirari nécessitent une formulation portable. Pour les sept shaders du réseau, RADV/ACO a produit des exécutables hors ligne pour le profil virtuel Radeon 890M (STRIX1) avec sous-groupes de 32 explicitement exigés. Les six shaders matriciels contiennent chacun `v_wmma_f16_16x16x16_f16`. La largeur de sous-groupe par défaut de ce pilote est 64. AMD dispose donc d'une voie Vulkan à shader commun, sous réserve de négocier les capacités requises sur l'appareil réel. [Compilateur Slang](https://docs.shader-slang.org/en/stable/external/slang/docs/cuda-target.html) · [Matrices coopératives](https://docs.shader-slang.org/en/latest/external/core-module-reference/types/coopmat-04/index.html) · [Désassemblage RADV](../../../build/zml/mesures/portabilite-c64/slang-span/radv-strix1-wave32/compilation.log)

Sur la Radeon 860M (`gfx1152`), la compilation hors ligne du réseau Triton aboutit aussi pour les sept noyaux. Les six produits matriciels utilisent les WMMA FP32 sur opérandes FP16. Le point d'arrondi peut donc différer du chemin NVIDIA. IREE génère également un HSACO FP16 pour cette architecture avec un descripteur de cible explicite. La vitesse et la précision dans le lecteur AMD restent à mesurer physiquement. [Compilation Triton](triton_span/compile_amd.py) · [ISA complète de Triton](../../../build/zml/mesures/portabilite-c64/triton-span/gfx1152/rapport.json) · [Rapport IREE](../../../build/zml/mesures/portabilite-c64/iree/conclusions.md)

## Conversion littérale de CUDA vers HIP

Les deux convertisseurs AMD ont traité les véritables en-têtes de la convolution C64. La sortie brute de chacun achoppe sur la conversion FP8 de l'en-tête partagé lors de sa compilation NVIDIA. Une correction conditionnelle conserve l'include et l'expression E4M3 du source NVIDIA dans cette branche. Les instructions du calcul FP16 restent celles que les convertisseurs ont produites. Sur la RTX, nvcc 13.5 produit les mêmes 2 688 instructions SM89 pour l'original et les deux conversions corrigées, dont 128 HMMA FP16. Les images et leurs bords sont identiques, et les temps se recouvrent dans les séries ABBA. [Mesures, sources et diff](../../../build/zml/mesures/portabilite-c64/hipify/rapport.md)

Le compilateur AMD officiel ROCm 7.2 produit un ELF FP16 de contrôle pour `gfx1152`. Sur les deux conversions C64 brutes, il refuse `__cvta_generic_to_shared` et les contraintes de registres de l'assembleur NVIDIA. Un contrôle du fragment MMA isolé confirme également le refus de `mma.sync.aligned.m16n8k16`. Dans un essai distinct, SCALE 1.7.2 accepte sa syntaxe et produit sur cette cible des multiplications et additions vectorielles FP16. Le désassemblage de ce fragment ne contient aucune instruction matricielle WMMA. [Diagnostics ROCm officiel](../../../build/zml/mesures/portabilite-c64/hipify/amd-officiel.json) · [Essai SCALE](scale/README.md) · [Guide officiel HIPIFY](https://rocm.docs.amd.com/projects/HIPIFY/en/latest/index.html)

Sur le noyau réel `pack_features<false>` de GMFSS, HIPIFY Perl et Clang fonctionnent sans retouche. Les trois programmes NVIDIA ont les mêmes 272 instructions et les 67 456 sorties du crop sont identiques. Les deux sorties HIP génèrent un binaire AMD pour `gfx1152`. Pour porter Kirari, ces résultats favorisent HIPIFY pour les noyaux de déplacement de données écrits en CUDA ordinaire. Les chemins qui chargent directement des fragments ou exécutent une MMA en PTX nécessitent une couche matricielle spécifique ou un langage à matrices coopératives. [Témoin GMFSS](../../../build/zml/mesures/portabilite-c64/hipify/positif/rapport.json)

## Suite du banc RTX, reprise des optimisations du CUDA natif

Le tuilage de 128 pixels, le rangement des poids en `[tap,K,N]` et deux étapes de pipeline donnent au Triton direct une médiane de **370 à 381 µs** à pleine taille. Le CUDA direct apparié prend **398 à 405 µs**. Le recadrage et l'activation entière restent exacts bit à bit. Le réemploi explicite du halo par `tl.gather` ne gagne pas dans la formulation testée. Le réglage Winograd à 64 paires atteint **365–367 µs** avec un arrondi différent. Slang Winograd atteint **373–377 µs**, avec un p95 plus variable. Dans le même banc que son propre témoin, Slang direct optimisé atteint **470–481 µs** et conserve tous les codes. [Triton direct](triton_tune/README.md) · [Triton Winograd](triton_wino/README.md) · [Slang](slang_tuning/README.md)

Pour le Winograd natif de Kirari, HIPIFY Perl et Clang conservent exactement le code machine SM89 après la correction FP8 et reproduisent sa sortie numérique entière. Le port C64 HIP écrit pour gfx1152 compile avec des matrices FP16 wave32. Il reste à mesurer en lecture sur le Ryzen. [Mesures HIPIFY et port AMD](hipify/README.md)

| Réseau Balanced complet, une capture 1080p → 4K | Médianes GPU | Vérification sur la capture |
|---|---:|---|
| CUDA natif forcé en direct | 10,65 / 10,81 ms | Référence native, `--no-winograd --fp16 --acc16` |
| Triton initial, 36 lancements | 16,92 / 16,96 ms | Sortie de référence pour les variantes Triton |
| Triton direct, tuiles réglées, 36 lancements | 14,42 / 15,59 ms | Identique au Triton initial, 78,12 dB face au CUDA direct |
| Triton Winograd, 36 lancements | 14,41 / 15,43 ms | 67,35 dB face au CUDA direct |
| Triton direct, convolution et porte résiduelle fusionnées, 28 lancements | 12,27 / 12,28 ms | Identique au Triton direct réglé |
| Slang direct, optimisé | 18,10 / 18,64 ms | Identique au Slang initial |
| Slang Winograd vertical | 15,36 / 16,31 ms | 67,44 dB face au Slang initial |

Chaque chemin utilise le même modèle, la même capture et des tampons résidents. Les timings CUDA natif et Triton sont des événements de graphes CUDA. Slang est horodaté par Vulkan. Les voies n'ont pas toutes été mesurées dans les mêmes blocs alternés. La comparaison native utilise le binaire du banc CUDA au hachage enregistré et ses noyaux de production de convolutions directes. [CUDA natif](../../../build/zml/mesures/portabilite-c64/triton-span-tuned/cuda-direct-reseau.log) · [Qualité face à CUDA](../../../build/zml/mesures/portabilite-c64/triton-span-tuned/qualite-cuda-direct.json) · [Triton avec portes fusionnées](../../../build/zml/mesures/portabilite-c64/triton-span-tuned/portes/rapport.json) · [Slang](../../../build/zml/mesures/portabilite-c64/slang-tuning/reseau-perf.json)

En lecture réelle sur la RTX, deux passages de 15 s suivant l'ordre ZML, Triton, Slang, Slang, Triton, ZML donnent au pire **71,97 images neuves soumises/s** et **14,38 ms p95** en Triton fusionné, **56,85 images/s** et **18,60 ms p95** en Slang Winograd, **41,35 images/s** et **25,80 ms p95** en ZML. Les 180 images FFV1 4K 10 bits sont alignées. Le plus faible PSNR par image atteint 67,16 dB entre Slang et Triton, 68,68 dB entre Slang et ZML et 67,24 dB entre Triton et ZML. Le CUDA direct forcé a son banc réseau dédié mentionné plus haut. Les essais en composition concernent les modules de banc et la source à 119,88 i/s. [Lecture et qualification complète](../../../build/zml/mesures/portabilite-c64/triton-span-tuned/lecture-fusion/rapport.json)

### Dernière porte et projection dans le même noyau

Le plan à 27 lancements garde en registres la sortie FP16 de la dernière porte et l'utilise dans la projection 1×1, avec les mêmes points d'arrondi. Sur la capture de référence, les 24 883 200 codes FP16 restent identiques. En lecture SDR Wayland à partir d'une source à 119,88 i/s, avec interpolation et réutilisation désactivées, trois passages de 8 s donnent les médianes suivantes sur RTX 4070 Ti.

| Plan Triton | Images neuves soumises/s | Temps GPU médian | p95 GPU |
|---|---:|---:|---:|
| 28 lancements | 73,75 | 12,89 ms | 14,34 ms |
| 27 lancements | 75,54 | 12,61 ms | 13,96 ms |

Les 120 images FFV1 de chaque plan ont donné les mêmes pixels. La compilation hors ligne du plan à 27 lancements produit un HSACO `gfx1152`. [Banc résident](../../../build/lecteur-zml/triton-span-opt/projet-abba/rapport.json) · [Banc Wayland](../../../build/lecteur-zml/triton-span-lecture/rapport.log)

Le CUDA Winograd vertical optimisé, rejoué aux mêmes réglages, soumet 100,58 et 101,26 images neuves/s et prend 9,79 à 9,87 ms de médiane GPU. Sur l'image du banc résident Triton, il prend 7,995 à 8,040 ms de médiane, avec 67,36 dB de PSNR pour Triton face à sa sortie et un pic de référence de 1. Triton à 27 lancements prend 11,52 à 11,96 ms de médiane en graphe résident. [CUDA en lecture](../../../build/lecteur-zml/triton-span-lecture/cuda-native.log) · [CUDA résident](../../../build/lecteur-zml/triton-toits/cuda-native.log)

Nsight Compute a relevé les compteurs par noyau après 35 passages d'échauffement, en rejeu applicatif. Avec 27 lancements, la somme des durées est de 10,697 ms, avec 4,258 Go de DDR et 26,307 Go de L2. Le maximum par noyau des trois coûts estimés (matrices FP16 à 160,4 TFLOP/s, DDR à 504 Go/s, L2 à 2,748 To/s) donne une borne cumulée de 9,980 ms, soit 93,3 % de cette borne rapportée au temps mesuré. La capture native Winograd publiée séparément effectue beaucoup moins de trafic, à 2,464 Go de DDR et 16,991 Go de L2. Réduire les octets transférés est nécessaire pour rapprocher les latences. [Trace Triton](../../../build/lecteur-zml/triton-toits/fusion-app.csv)

Le calcul par bandes de 128 lignes reprend le front spatial CUDA. Les noyaux calculent chaque ligne une seule fois. En rejeu Nsight, le trafic DDR baisse de 29 % à 3,025 Go et le trafic L2 reste à 26,324 Go. Le temps passe à 11,268 ms. Un front aligné sur des paires de lignes retire des masques et réduit les accès à la mémoire locale. Il reste 4,4 % plus lent que le plan à 27 lancements en ABBA avec sortie identique. Le plan en bandes reste au banc. Le Winograd vertical testé réduit le L2 à 23,628 Go depuis 26,307 Go, avec 4,376 Go de DDR et 10,963 ms. [Trace par bandes](../../../build/lecteur-zml/triton-toits/bande128-app.csv) · [Front aligné](../../../build/lecteur-zml/triton-span-opt/bande-alignee-128/rapport.json) · [Trace Winograd](../../../build/lecteur-zml/triton-toits/vertical-app.csv)

Grouper les quatre produits du Winograd vertical en une multiplication matricielle par lots donne les mêmes codes que le Winograd vertical initial. Le bloc ReLU utilise 32 Kio de mémoire partagée avec quatre warps, contre 8 Kio. Le réseau passe de 11,35–11,54 ms à 17,52–17,68 ms en médiane. Cette variante reste hors du lecteur. [Banc groupé](../../../build/lecteur-zml/triton-toits/vertical-groupes.json)

Avec le plan à 28 lancements, le graphe de soumission ramène le temps moyen passé dans les appels de lancement CUDA d'environ 72 µs à 23 µs par image pendant la trace Nsight Systems. Sur deux passages par voie, la cadence reste autour de 74 i/s. Les lancements directs restent le réglage par défaut. Le témoin à attente hôte, avec les deux tampons toujours partagés côté GPU, soumet 70,92 à 74,20 i/s. Les 120 images exportées par chacun des trois chemins donnent les mêmes pixels. [Sémaphore, graphe de soumission et attente hôte](../../../build/lecteur-zml/triton-graphes-ab/rapport.log)

### Pixels voisins dans les convolutions ReLU de Balanced

Les 16 convolutions C64 avec ReLU totalisent 5,581 ms et 15,459 Go de trafic
L2 dans le profil Nsight du plan à 27 lancements. Le candidat calcule 64
paires horizontales par CTA. Chaque paire lit quatre colonnes de halo
pour deux sorties au lieu de six, sans gather. Il garde les neuf prises
dans l'ordre et couvre K64 dans chaque produit à sommes FP16. Le budget
logique diminue d'environ 199 Mo par couche, soit 3,19 Go au total.
À 2,748 To/s, cet écart de trafic représente 1,16 ms avant de compter
les effets du changement de pavage et des caches. [Profil Nsight Compute](../../../build/lecteur-zml/triton-toits/fusion-app.csv)

Le plan AOT ne change que le module `relu` et garde les 27 appels.
Avec huit warps, SM89 compile à 110 registres et 40 Kio de mémoire
partagée, contre 168 et 24 Kio pour les quatre warps du direct.
Les ressources permettent jusqu'à 16 warps par SM au lieu de 12.
Sur gfx1152, le candidat passe de 256 à 229 VGPR et de 24 à 8 Kio de
mémoire partagée. Les deux binaires utilisent les instructions
matricielles et évitent les débordements de registres. Les 13 952 codes
FP16 d'un contrôle CPU avec bords et tuiles partielles concordent
avec le direct. [Ressources Ada](https://docs.nvidia.com/cuda/ada-tuning-guide/index.html#occupancy)

```sh
python tools/bench/kernel_portable/triton_span/bench_relu_pairs.py assembler \
    "$plan_direct" "$plan_paires"
python tools/bench/kernel_portable/triton_span/bench_relu_pairs.py mesurer \
    "$plan_direct" "$plan_paires" "$capture_fp16"
```

Sur la RTX 4070 Ti, les médianes ABBA passent de 11,300–11,487 à
14,993–15,024 ms et les p95 de 12,574–12,626 à 16,042–16,067 ms.
Les 24 883 200 codes FP16 concordent. Le rendement sur la borne
Winograd et fusion de 3,1054 ms passe de 27,26 à 20,69 %.

Dans le TTGIR SM89, chaque produit M64 utilise une disposition de huit
warps le long de M. L'instruction couvre 16 positions, ce qui duplique
le calcul de la moitié des warps. Le PTX contient autant de MMA pour
un flux de huit warps que le direct pour quatre. Les chargements
`ld.global` puis `st.shared` remplacent le pipeline `cp.async` du direct.
La version du lecteur utilise les ReLU directes. [ABBA résident](../../../build/lecteur-zml/triton-span-opt/paires-relu-abba.jsonl)

### Performance et Sharp1 Performance à 48 canaux

Le plan à 18 lancements évite de stocker les 16 canaux de remplissage. Les deux modèles
conservent tous leurs codes FP16 face au stockage C64. En ABBA, Performance passe de
7,05–7,16 ms à 5,89–5,99 ms. Sharp1 Performance passe de 7,01–7,92 ms à 5,86–6,60 ms.
Le PSNR face à la référence FP16 à sommes FP32 atteint 71,82 et 70,99 dB sur la capture.
[Performance](../../../build/lecteur-zml/triton-performance/abba-48/rapport.json) · [Sharp1 Performance](../../../build/lecteur-zml/triton-performance-sharp1/abba-48/rapport.json)

La trace Nsight réchauffée de Performance mesure 17,269 → 12,017 Go de trafic L2,
2,812 → 2,114 Go de DDR et 6,965 → 5,503 ms en temps cumulé. La borne par noyau estimée
avec les tuiles de calcul actuelles et le trafic compact est de 4,743 ms, soit 86,2 % de
rendement pour ce profil. À trafic mesuré identique, 90 % correspondrait à 5,270 ms.
[Pavé C64](../../../build/lecteur-zml/triton-performance/ncu-rembourré.csv) · [Stockage C48](../../../build/lecteur-zml/triton-performance/ncu-compact.csv)

En lecture, Performance compact tient environ 120 images neuves/s comme le CUDA natif
Winograd sélectionné sur cette carte. Vulkan en présente environ 73. Le p95 de SPAN
est de 7,92 ms en Triton, 4,93 ms en CUDA natif et 14,80 ms en Vulkan. La source
cadence la comparaison à 119,88 i/s. Les 120 images FFV1 sont alignées. La pire image
Triton face au CUDA natif atteint 69,69 dB de PSNR. [Banc de lecture](../../../build/lecteur-zml/triton-performance/lecture/rapport.md)

La variante qui scinde la convolution ReLU en tuiles de 32 et 16 canaux a été jouée
en ABBA puis BAAB. La médiane des quatre p50 passe de 6,86 à 6,77 ms, à environ 120
images neuves/s dans les deux cas. Les p95 s'étendent de 7,68 à 7,77 ms avec le plan
actuel et de 7,64 à 8,36 ms avec la variante. Les 120 images exportées sont identiques.
Le plan actuel reste sélectionné sur la RTX, le gain de médiane étant faible et le
p95 variable. La variante AMD `gfx1152` compile sans mémoire privée pour ce noyau et
attend une mesure sur la carte. [Banc de la variante](../../../build/lecteur-zml/triton-performance/lecture-split/rapport.log)

### Rendement face à la borne Winograd et fusion

La comparaison dense 1920×1080 utilise la même estimation par modèle pour Triton
et CUDA. Elle compte Winograd F(2×2,3×3), la fusion idéale des convolutions et
de la porte de chaque bloc, ainsi que la fusion de la dernière porte avec sa
projection. Elle inclut les transformées et les échanges aux frontières. Une étape prend
le maximum des coûts calcul matriciel, transformées FP32, L2 et DDR. Elle
suppose des sommes FP16 à 160 TFLOP/s, 2,748 To/s au L2 et 25 % des octets
logiques en DDR à 504 Go/s. Le rapport divise cette estimation par le temps
GPU mesuré. Les ratios établis à partir du trafic de chaque plan, plus haut,
servent au diagnostic des noyaux existants.

| SPAN | Borne commune | Slang, durée et rendement | Triton, durée et rendement | CUDA, durée et rendement |
|---|---:|---:|---:|---:|
| Balanced | 3,1054 ms | 12,89 ms · 24,1 % | 10,697 ms · 29,0 % | 8,171 ms · 38,0 % |
| Performance | 1,2093 ms | 5,434 ms · 22,3 % | 5,503 ms · 22,0 % | 4,062 ms · 29,8 % |

[Calcul de la borne commune](../../../build/lecteur-zml/triton-toits/plafond-partage-span.py) · [Calcul de DistilDRBA](triton_distil/README.md#borne-commune-winograd-et-fusion)

Sur SPAN Balanced, Slang prétransforme le halo Winograd en deux groupes de
phases. La variante tient dans les 32 Kio de mémoire partagée du plan d'origine.
Sur deux passages résidents par variante, la moyenne des médianes passe de
14,22 à 12,89 ms, soit de 21,8 à 24,1 % de la même borne. Sur trois passages
par variante avec composition Wayland, la médiane passe de 63,55 à 68,89
images neuves/s et de 15,14 à 13,87 ms de temps GPU. Les 120 images FFV1
ont les mêmes pixels et horodatages.
[Réseau résident](../../../build/lecteur-zml/slang-halo-par-phases/abba/rapport.json) · [Lecture Wayland](../../../build/lecteur-zml/slang-halo-par-phases/lecture/resultats/rapport.json)

Le catalogue Slang Vulkan accepte aussi Performance et Performance Sharp1.
Les deux paquets C48 gardent les activations compactes et exécutent
19 lancements. En lecture 1080p sur RTX, les médianes GPU atteignent 6,45
et 6,44 ms, avec environ 120 images neuves/s. Face à Triton, le PSNR
minimal des 120 images exportées par modèle atteint 69,73 et 69,22 dB.
[Qualification C48](../../../build/lecteur-zml/slang-c48/rapport.json)
