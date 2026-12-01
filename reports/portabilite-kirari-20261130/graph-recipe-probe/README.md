# Convertisseur Kirari NVIDIA vers Vulkan/GLSL

30/11/2026, RTX 4070 Ti, pilote 620.70.06. Première réponse expérimentale à l'automatisation du portage de l'orchestration. **Pas de traducteur de moteurs TensorRT opaques** et pas de changement du lecteur. La recette explicite est le contrat (rôles, forme NCHW FP16, unités flot, dernier consommateur) ; la capture CUDA est un témoin de couverture, pas un format d'échange des arguments et pointeurs.

## Preuves

- [Recette](warp-recipe.json) : deux vrais warps bilinéaires successifs A/B→tmp puis tmp/B→out, 31×17 RGB, flot entier (+1,0)/(-1,0), masque 0,5, bords clamp. [Validateur et générateur](recipe.py) : six tests CPU verts, rejette nœuds opaques, dépendance manquante, symbole inconnu, alias et génération non prise en charge.
- CUDA : C++ exact RC11 `warp_kernels.cu`, Release SM89, `ptxas` vrai 48 registres, stack32, 0 spill pour `warp_blend<false,false>`. Le symbole est attesté par `cuobjdump`, table [locale](warp-symbols-sm89.json). Capture réelle 2 nœuds / 1 dépendance CUDA ordinaire, bloc16×16, grille2×2, indépendamment de l'ordre d'énumération. Rejeu après empoisonnement des deux sorties : **1 581 éléments RGB exacts** au premier intermédiaire et à la fin, contre oracle CPU dyadique indépendant. `build/chantier-nvidia/graph-recipe-probe/{ptxas.log,capture.json,coverage.json}`.
- Vulkan : le même JSON génère une table C++ de dispatchs (`recipe_generated.inc`), qui appelle le vrai `KernelRunner::warp_blend` existant avec la même allocation sémantique. Relink CPU privé Release `-Werror`; six sources du warp/Recorder/rig contrôlées identiques à RC11. Vrai test NVIDIA UUID exact sous les deux verrous, **31 assertions vertes** : deux dispatchs, **une barrière de dépendance** générée par le Recorder, une seule soumission par rejeu, deux rejeux du même command buffer, les deux sorties bit-exactes à chaque fois. Aucune copie ni attente hôte entre les dispatchs ; seulement uploads/lecture de validation aux frontières. `build/chantier-nvidia/graph-recipe-probe/{vulkan-build.json,vulkan-gpu.log}`. Couche validation explicitement off, pas de qualification interop écran, aucune matrice coopérative utilisée dans ce warp.

## Ce que cela prouve et ne prouve pas

Une recette neutre de petite taille peut produire du code de dispatch Vulkan et vérifier que le CUDA Graph réel exécute les mêmes opérations et dépendances, **si** une table de correspondance et les rôles de ressources sont explicitement établis. Aucun pointeur, handle, argument opaque ni détail d'une tactique TensorRT n'a été converti. Les barrières CUDA/Vulkan ne sont pas présumées équivalentes : leur dépendance effective est contrôlée ici. Le prototype n'est pas un compilateur général (ordre topologique ambigu, branches, child graphs, memcpy non mappée, alias et ressources inconnues sont refusés).

Prochaine expérience raisonnable : ajouter une vraie convolution coopmat et une fusion dont les implémentations comparables existent déjà, puis observer les graphes d'un moteur réel comme mesure de couverture. Ne pas construire un second ordonnanceur du lecteur ; le contrat de cadence, génération, slots et dernier consommateur reste celui de Kirari. Requiert parité à l'oracle et ABI/RX/Intel/Apple réels avant généralisation. Aucun gain de débit n'a été mesuré par ce petit test.

## Microbanc 1080p CUDA Graph / Vulkan, 19:05

Extension même recette à 1920×1080, mêmes données dyadiques, deux vrais warps et deux sorties bit-exactes avant chaque chrono. Release, deux verrous, aucun transfert CPU entre les dispatchs. 32 mesures par bras de service (rejeu→attente hôte, sans instrumentation) et 32 mesures séparées GPU (CUDA events ; Vulkan timestamps TOP/BOTTOM dans l'enregistrement instrumenté, donc barrière de mesure éventuellement incluse). Pas de grade, décodage, SPAN, présentation ou interop lecteur.

Premier ABBA conservé mais **non comparable** : premier CUDA p50 GPU861µs, GPU froid 390→690 MHz vs 2730 MHz et mémoire5001 vs10501 MHz des autres bras. Une seule répétition prévue avec préchauffage soutenu 1s commun, aucune modification des fréquences. Tous résultats du second ABBA exacts, fréquence sortie2805–2820 MHz et mémoire10251–10501 MHz. Température/charge du bureau variables : diagnostic local, pas une qualification de débit lecteur.

| Bras v2 | Service p50 / p95 / p99 (µs) | GPU p50 / p95 / p99 (µs) |
|---|---:|---:|
| CUDA A1 | 257,34 / 532,88 / 630,97 | 254,35 / 273,20 / 286,76 |
| Vulkan B1 | 251,02 / 1214,10 / 1423,11 | 225,55 / 238,94 / 243,73 |
| Vulkan B2 | 246,58 / 385,37 / 1125,50 | 225,97 / 256,20 / 272,32 |
| CUDA A2 | 260,13 / 284,66 / 667,55 | 261,25 / 305,61 / 310,42 |

Médianes GPU Vulkan ~12% plus faibles ici, service p50 proche (~4% d'écart), **queues service Vulkan non robustes**. Ce résultat mesure la paire de warps choisie, pas la supériorité générale de Vulkan ni une économie de FPS. Les deux ABBA, données brutes et télémetries sont archivés dans `build/chantier-nvidia/graph-recipe-probe/perf-abba-v{1,2}/`, binaires v1 distincts préservés, compilation actuelle `ptxas-perf.log` et `vulkan-build_perf.json`. Pas de nouvelle répétition sans besoin de chaîne réelle.

## Convolution coopmat et fusion d'épilogue — 19:43

Extension explicite à un vrai C1 SPAN C64 HWC 960×540, convolution 3×3 + biais FP32 et ReLU fondus dans le noyau, accumulations FP16 historiques (pas le plein modèle RC11 acc32). [Recette](conv-recipe.json) encode rôle des 4 buffers, précision, layout KRSC et deux pavages ; générateur vérifie le contrat et produit `conv_generated.inc` partagé par les deux wrappers. Sept tests CPU (dont rejet bindings dupliqués), preuve du symbole par cuobjdump et ptxas SM89 142 registres, 0 stack/spill, un barrier. CUDA compile le vrai `span_native::conv_kernel` du RC11 exact ; Vulkan exécute le même SPIR-V coopmat C64 Slang déjà attesté par [IREE](../iree-custom-c64/README.md), même poids reconditionnés, aucune traduction de PTX opaque. Le CUDA Graph contient un seul kernel et aucune dépendance ; correspondance symbole et grille vérifiée. Le shader Vulkan emploie une autre géométrie, générée par la même recette. 33 177 600 codes FP16 du vrai oracle historique exacts deux fois avant mesure et après chaque bras, pas de copies dans les chronos.

ABBA interrompu juste après A1 par un parseur de dernière ligne sur JSON multiligne; A1 exit0 réel récupéré sans rejouer, SHA conservé, télémetrie de fin A1 manquante. Les trois autres bras sont contigus, 1s de chauffe chacun, 32 service +32 timestamps séparés ; toutes sorties égales.

| Bras | Service p50/p95/p99 µs | GPU p50/p95/p99 µs |
|---|---:|---:|
| CUDA A1 | 337,00 / 396,61 / 1010,55 | 335,74 / 386,05 / 391,81 |
| Vulkan B1 | 553,76 / 559,62 / 565,64 | 526,10 / 532,74 / 554,72 |
| Vulkan B2 | 551,31 / 579,74 / 1451,62 | 526,26 / 527,71 / 527,78 |
| CUDA A2 | 338,14 / 356,34 / 392,70 | 341,38 / 387,07 / 388,74 |

Le CUDA natif exact gagne ici ~1,55× en temps GPU, ~1,64× en service sur les médianes. La recette automatise la couverture et génération du dispatch, pas le choix ni l'implémentation du calcul matriciel. Elle réunit désormais deux preuves complémentaires : dépendance inter-dispatch warp et calcul coopmat+fusion C1. Aucune promotion de l'ancien chemin SPAN réseau complet à précision réduite. Reçus `build/chantier-nvidia/graph-recipe-probe/conv-abba-v{1,2}/summary.json` et bruts ; A1 valide conservé dans v1.

## Captures du lecteur NVIDIA pendant la lecture de référence

Le [module de diagnostic](capture_production.cpp) intercepte l'instanciation CUDA Graph au lien d'une copie privée du module RC11. Il relève les types, symboles accessibles, grilles et arêtes. Les adresses de ressources et les arguments restent dans le processus. La [sonde de lecture](run_capture_production.py) réutilise la recette SPAN C64 + RIFE 4.25 Auto Instantané, le grade HDR, le segment PTS 220–226 s et les deux verrous GPU. TemporalFix est désactivé. L'original de la pile certifiée a été identifié par SHA-256 avant la lecture.

- **SPAN natif.** Trois captures de 125 nœuds et 124 arêtes, avec 125 symboles résolus à chaque fois et une séquence identique. Les noyaux identifiés comprennent les convolutions verticales et la porte avec concaténation.
- **RIFE hybride.** Six captures de 68 à 107 nœuds, quatre séquences distinctes et 128 symboles résolus sur 502 nœuds cumulés. Le lecteur confirme 132 rejeux, six captures et aucun refus. Les symboles disponibles identifient les noyaux spécialisés RIFE. Les 374 nœuds sans nom accessible doivent être associés aux blocs de calcul source, avec une sélection de tactique propre au backend.

Les neuf captures sont des chaînes linéaires d'arêtes CUDA ordinaires. Le vérificateur de recette accepte désormais des branches identifiables. Huit vérifications CPU couvrent entre autres deux consommateurs finaux concurrents et le refus des correspondances ambiguës. Les deux warps capturés précédemment passent toujours le contrôle. Le nouveau relevé observe les graphes de production et sert à construire leur correspondance avec Vulkan. Le rejeu complet de ces graphes reste à établir. Journal, capture brute, commande et reçu dans `build/chantier-nvidia/graph-recipe-probe/production-v1`.

Une seconde capture, avec `cuGraphKernelNodeGetParams` en repli des appels du runtime, a résolu les **877/877 symboles**, dont les 374 nœuds TensorRT que le runtime refusait. Les 502 nœuds RIFE appartiennent à quatre séquences. Les symboles décrivent les tactiques exécutées, avec certains noms générés. Les frontières ONNX et les ressources des blocs viennent du code du moteur. [Inventaire reproductible](inventory_production.py).

La [recette SPAN C64](span_vertical_recipe.py) dérive 125 dispatchs en cinq bandes du corps CUDA et vérifie leur ordre, géométrie et symbole dans les trois captures. Pour chaque ligne, elle contrôle que les halos et les entrées résiduelles résident encore dans les six allocations réutilisées. Elle associe les 34 convolutions du corps à leurs poids et biais ONNX, puis identifie la convolution `pixel` exécutée hors capture. Le reçu est dans `build/chantier-nvidia/graph-recipe-probe/production-v2/span-c64-vertical-recipe.json`. L'exécution Vulkan par bandes du noyau C1/C2 est vérifiée séparément. La porte avec concaténation, la queue et l'exécution du corps entier restent à raccorder. [Parité Vulkan de la convolution](../port-chaine-nvidia/span/README.md).

## Rejeu SPAN complet de référence

Le rejeu FP32 porte les 35 convolutions SPAN Balanced sur le recorder Vulkan de Kirari. Les plages proviennent de la recette CUDA, et chaque dispatch Vulkan a une barrière vers le suivant. L'épilogue porte la porte, la concaténation puis le réarrangement pixel, avec une copie avant réutilisation de `S0` pour éviter une course lecture-écriture entre invocations. Le même shader assemble les poids OIHW attestés et l'entrée RGB brute. [Oracle indépendant](span_replay_oracle.py) · [Préparation du rejeu](prepare_span_replay_gpu.py) · [Shader](span_replay.comp) · [Harnais Vulkan](span_replay_gpu.cpp).

Sur un extrait réel à sortie 268×252, les 90 dispatchs donnent **202 608 valeurs RGB**, avec 1,09×10⁻⁶ d'écart maximal et 4,77×10⁻⁷ au p99 face au graphe ONNX complet FP32. Les résultats sont dans `build/chantier-nvidia/graph-recipe-probe/span-vulkan-replay-v1`. Le rejeu de référence dissocie plusieurs opérations fusionnées en CUDA, et sa cadence n'est pas qualifiée pour le lecteur.

À la résolution de lecture 1080p vers 4K, les cinq bandes provenant de la capture CUDA donnent **177 dispatchs Vulkan** et 24 883 200 valeurs RGB. L'écart maximal est de **3,62×10⁻⁶**, p99 6,26×10⁻⁷, face au même oracle indépendant. L'arène FP32 du rejeu de référence alloue 1,35 Go sur le GPU. Les logs `full-b128` et les empreintes des données sont dans le même scratch. Cette parité complète démontre l'ordonnancement portable des données sur un cadre réel. Les noyaux optimisés et l'intégration continue au lecteur restent un chantier distinct de cette version de référence.

La mesure résidente de ce rejeu FP32 donne **917 à 966 ms par cadre** sur six répétitions, avec une sortie mesurée identique bit à bit à celle qui a passé l'oracle. Le rejeu scalaire reste un outil de validation. Un raccordement temps réel exige les noyaux Vulkan optimisés et une arène adaptée. [Horodatages par dispatch](../../../build/chantier-nvidia/graph-recipe-probe/span-vulkan-replay-v1/full-b128.measure.tsv).

## Variantes SPAN entières

`prepare_span_replay_gpu.py --deployment-shape --capture RECIPE TRACE` vérifie les SHA, le modèle et la correspondance des nœuds, puis parcourt les dépendances de la capture CUDA avant de construire les dispatchs Vulkan. Sur le graphe CUDA 3, 125 nœuds deviennent 177 dispatchs Vulkan avec les épilogues et les opérations scindées. La sortie 4K est identique bit à bit à la référence GLSL et à 3,62×10⁻⁶ au maximum de l'ONNX FP32. La recette fournit le contrat des ressources et les correspondances sémantiques. La capture fournit l'ordre et les dépendances. [Préparation du rejeu](prepare_span_replay_gpu.py)

La variante MLIR abaisse les sept familles d'opérations du même graphe en SPIR-V, avec huit liaisons de stockage et les dimensions dans le tampon de paramètres. Elle a tourné sur la RTX sur l'extrait et à la résolution de lecture, dont toutes les 24 883 200 valeurs de sortie 4K sont identiques bit à bit au rejeu GLSL de référence. Deux compilations ont produit le même SHA SPIR-V. Le graphe RIFE en MLIR et le raccordement des deux modèles au lecteur à ×4 restent à faire. [Source MLIR](span_replay.mlir) · [Compilation reproductible](build_span_replay_mlir.py)

Le rejeu SYCLomatic fait passer les sept familles d'opérations de la référence CUDA portable par DPCT, AdaptiveCpp et clspv. Le vrai shader Vulkan exécute les 177 dispatchs SPAN à la résolution de lecture. Son rendu 4K a le même SHA que le GLSL et le MLIR, `2de5728d…`. La preuve concerne le graphe SPAN complet sur un cadre et sa précision FP32. RIFE et le branchement au lecteur continu restent à réaliser. [Sources SYCLomatic et Vulkan](../port-chaine-nvidia/span/sycl-player-x4/).
## Préparation et raccordement du convertisseur

Le convertisseur privé reconstruit les recettes SPAN Balanced 1080p→4K et RIFE 4.25 B2 à partir des captures authentifiées. Il régénère les dispatchs SPAN et les trois ordres RIFE, compile et valide les shaders, puis peut relier le module Vulkan RC11. Les groupes TensorRT opaques sont reconstruits à partir des programmes Vulkan issus des modèles ONNX. La reprise RIFE B2 chaude utilise son équivalent segmenté existant.

```bash
p=reports/portabilite-kirari-20261130/graph-recipe-probe
w=build/chantier-nvidia/graph-recipe-probe
py=/home/ta2b/.local/share/kirari-modelopt/venv/bin/python
OPENBLAS_NUM_THREADS=1 "$py" -B "$p/kirari_convert.py" --out "$w/conversion-nouvelle" --build
OPENBLAS_NUM_THREADS=1 "$py" -B "$p/inventory_converter_ops.py" "$w/inventaire-nouveau.json"
```

Le premier passage a régénéré **125 nœuds CUDA SPAN vers 179 dispatchs Vulkan**, ainsi que **502 nœuds CUDA RIFE vers trois ordres de rejeu**. Le module produit a le même SHA-256 que le module combiné déjà exécuté dans le lecteur. Le SPAN de référence reste scalaire FP32. Le raccordement des équivalents GLSL optimisés est nécessaire pour la cadence. [Reçu du convertisseur](../../../build/chantier-nvidia/graph-recipe-probe/kirari-convert-v1/conversion.json) · [Lecture combinée](rife-replay/capture-order-v1/README.md)

Le vocabulaire des 16 modèles authentifiés comprend **54 types ONNX** sur **34 176 occurrences**. Le registre IR de travail reconnaît ces 54 types. Le registre du binaire RC11 utilisé lors du premier import en omet 23. La présence dans l'IR établit l'import du type, tandis que l'équivalent Vulkan, ses formes et sa parité doivent être vérifiés. Les neuf captures disponibles documentent une autre partie du périmètre, celle des noyaux et dépendances observés. [Inventaire par modèle et capture](../../../build/chantier-nvidia/graph-recipe-probe/converter-operator-inventory-v1.json)

`Neg` devient un `Mul` par −1 scalaire du même type dans les deux modèles GMFSS pair. Sur ORT CPU, les deux expressions donnent les mêmes **63 490 codes FP16 hors NaN**, zéros signés et infinis compris. Le prévol RC11 passe les 18 `Neg` de chaque modèle et s'arrête ensuite sur `InstanceNormalization`. [Normalisation](lower_neg.py) · [Reçus d'import](../../../build/chantier-nvidia/graph-recipe-probe/neg-v1/)

TemporalFix S1, S2 et S3 replient **120 nœuds de forme** avec une référence ONNX exacte, dont 42 `ConstantOfShape`, 39 `Equal` et 39 `Where`. Les six prévols directs et matriciels dépassent ces nœuds et s'arrêtent à `Expand`. Les variantes GLSL FP16 et FP32 d'`Expand` compilent en Vulkan 1.2. La recette contiguë accepte le rang cinq et calcule les pas de diffusion. Deux entrées ORT par modèle attestent les **69 occurrences** et retrouvent les mêmes 23 contrats par modèle. L'analyse des dépendances confirme que les formes sont fixes pour le profil épinglé, et refuse une taille effectivement dérivée des valeurs d'entrée. Sur la RTX, les 23 vrais contrats et huit cas de stress donnent **50 224 832 valeurs bit à bit identiques par passe**, avec deux préremplissages et des gardes intactes. Les données de la sonde GPU sont synthétiques. Le raccordement au graphe TemporalFix complet reste à faire. [Repli statique](../port-chaine-nvidia/glsl-converter/CONSTANT-OF-SHAPE.md) · [Trace des formes](../port-chaine-nvidia/glsl-converter/trace_expand_contract.py) · [Qualification RTX](../port-chaine-nvidia/glsl-converter/expand-qualification/build/gpu-first.json)

Le shader `InstanceNormalization` couvre les six signatures NCHW des deux modèles GMFSS pair. Il conserve les activations et le résultat FP16, avec moyenne et variance centrée en FP32. Sur les 25 cas CPU, les aplats et quasi-aplats sont exacts face à la référence FP64 quantifiée. Les écarts sur bruit sont d'au plus un code FP16 adjacent. Sur la RTX, les quatre longueurs de plan testées jusqu'à 138 240 positions produisent les mêmes codes FP16 que l'oracle. Le test utilise trois canaux et deux instances avec des données synthétiques. Le raccordement au graphe GMFSS reste à vérifier. [InstanceNormalization](../port-chaine-nvidia/gmfss/instance-normalization-private/README.md) · [Reçu RTX](../port-chaine-nvidia/gmfss/instance-normalization-private/probe/rtx-v1.log)

Le premier `Expand` dépendant de l'image est maintenant raccordé dans un vrai sous-graphe TemporalFix S1. Kirari a enregistré `Unsqueeze → Expand → Reshape → Concat` avec deux vues sans copie, un dispatch de diffusion et cinq dispatchs de concaténation existants. La RTX retrouve **734 400 codes FP16 exacts** face à ORT sur deux passes. La surcouche CPU suivante abaisse les dix `Gather` résiduels et avance jusqu'au `Concat_40` de rang cinq. Celui-ci est suivi d'un `Reshape` qui retire l'axe initial singleton. La preuve GPU couvre le sous-graphe avec `Expand`. [Sous-graphe TemporalFix](../port-chaine-nvidia/glsl-converter/expand-subgraph/README.md) · [Sortie RTX](../port-chaine-nvidia/glsl-converter/expand-subgraph/build/gpu-v1.log) · [Reçu CPU Gather](../port-chaine-nvidia/glsl-converter/expand-subgraph/gather-build-v2/receipt.json)

