# GMFSS Fortuna Union pur sous Vulkan

Le softsplat poussé à grille identique fonctionne dans une sonde Vulkan 1.2 isolée, avec des déplacements XY planaires FP32, une métrique FP16 séparée, une accumulation FP32 et des sorties FP16. Le GLSL et le lecteur de sonde sont hors de la chaîne produit. La référence est le checkout privé RC11 `fb6b1b58`.

## Parité de la projection

La sonde compare les sorties Vulkan avec `kernels/ref/gmfss.cpp::soft_splat_at` du RC11. Elle reconstruit la mire de l'essai CUDA privé et ajoute des superpositions de flux avec métriques négatives, extrêmes et non finies, des caractéristiques signées et des plans de 3, 64, 128 et 192 canaux. Le canal de couverture suit le même dénominateur, `poids + 1e-7`. Le côté droit utilise `1 − t`. Le seuil préalable est le `< 0,001` du consommateur CUDA privé.

| Cas | Valeurs | Erreur absolue maximale |
|---|---:|---:|
| Bord avec XY arrondis en FP16 | 837 | 0,000030339 |
| Bord avec XY FP32 A | 837 | 0,000095010 |
| Bord avec XY FP32 B | 837 | 0,000030339 |
| RGB, côté 0, s = 0,25 | 476 | 0,000241756 |
| 64 caractéristiques, côté 1, s = 0,75 | 7 735 | 0,000240088 |
| 128 caractéristiques, côté 1, s = 0,75 | 15 232 | 0,000240088 |
| 192 caractéristiques, côté 1, s = 0,75 | 22 848 | 0,000240088 |

Les **48 802 valeurs** ont franchi le seuil. Au bord gauche, la couleur et la couverture sont toutes deux `0 / 0,99902344 / 0`, comme dans l'essai CUDA. Le shader a été exécuté par llvmpipe avec son ICD seul. La couche Khronos a été chargée, avec validation de synchronisation demandée, et le journal ne contient aucune erreur de validation. Deux modules SPIR-V 1.5 passent `spirv-val` pour Vulkan 1.2. Le désassemblage confirme les éléments FP16 de 2 octets, les éléments XY et les sommes de 4 octets, les atomiques entières et `NoContraction` pour les coordonnées. L'appareil active uniquement la capacité de stockage en 16 bits requise par les shaders. Voir [le journal de qualification](../../../../build/portabilite-kirari-20261130/gmfss/qualification.log) et [l'essai CUDA d'origine](../../../nvidia-stack-upgrade-20261130/gmfss-split-product/full-control-rgb/mixed-splat/README.md).

L'ABI de la sonde est planaire et contiguë. La première passe lit la source FP16, XY FP32 et la métrique FP16 puis dépose les quatre contributions dans un tampon `canaux + 1`. Une comparaison-échange entière sérialise chaque addition FP32 sans extension atomique flottante. La seconde passe normalise, écrit le FP16 et peut ajouter le plan de couverture. Les dépendances portent sur l'effacement et la relecture des sommes, puis sur la sortie relue par l'hôte. Cette première variante réserve un tampon de sommes par travail. Pour 64 plans à 960×576, il atteint **137,1 Mio**, au-delà du minimum garanti de `maxStorageBufferRange`. Mesurer le chemin complet exigera de borner ce coût, par exemple par tranches de canaux et réutilisation des poids, puis de comparer un index de contributions en cas de contention. Les pitches du plan produit, le remaillage, le splat tiré et la cadence restent à qualifier.

```bash
case_dir=reports/portabilite-kirari-20261130/port-chaine-nvidia/gmfss
candidate=build/chantier-nvidia/upgrade-11.5-20261130/rc115-stack-only-candidate
scratch=build/portabilite-kirari-20261130/gmfss
VK_LAYER_PATH=/home/ta2b/ajp-tools/vvl-arch/usr/share/vulkan/explicit_layer.d \
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation VK_LAYER_VALIDATE_SYNC=true VK_LOADER_DEBUG=layer \
  bash "$case_dir/run.sh" "$candidate" "$scratch" \
    /home/ta2b/ajp-tools/lavapipe/usr/share/vulkan/icd.d/lvp_icd.json /home/ta2b/ajp-deps-main/include
```

## Inventaire des convolutions

[convolutions.json](convolutions.json) recense **247 occurrences ONNX** sur six graphes, spécialisées à l'espace vidéo de travail rempli 1920×1152. Un seul choix de paire et la fusion comprennent ensemble **126 occurrences**. Les trois coupes et variantes de précision renvoient à leur nœud d'origine. Les comptages incluent les transposées et les invocations distinctes de FeatureNet sur les deux sources.

| Graphe | GMFlow | FeatureNet | MetricNet | IFNet | GridNet |
|---|---:|---:|---:|---:|---:|
| Paire au flot entier | 20 | 12 | 5 | | |
| Paire au demi-flot | 20 | 12 | 5 | | |
| Fusion Union | | | | 44 | 45 |
| Coupe TensorRT GMFlow demi-flot | 20 | | | | |
| Coupe TensorRT IFNet | | | | 44 | |
| Variante GMFlow demi-flot, sorties XY FP32 | 20 | | | | |

Les transposées sont au nombre de quatre dans IFNet et quatre dans GridNet. Pour chaque occurrence, le manifeste donne dimensions NCHW logiques, identifiants des tenseurs et des consommateurs, type et disposition des poids, biais, groupe, filtre, pas, dilatation, padding et pièce native. Le `Cast` des poids du candidat est tracé jusqu'à l'initialiseur d'origine. L'inférence stricte ONNX est recoupée avec les dimensions des poids et avec le calcul des tailles de sortie. Les deux convolutions de l'agrandissement convexe GMFlow héritent de la grille 1/4 déclarée par le trident et le code natif RC11. Les six poids FeatureNet sont partagés entre les côtés et le lecteur peut reprendre le côté A entre paires adjacentes. Le journal de l'essai 1920×1152 indique des sommes FP16 pour FeatureNet et FP16/couche de sortie FP32 pour MetricNet. Les autres sélections natives par morceau et les tactiques TensorRT ont besoin de leurs reçus d'exécution ou d'Inspector.

Le champ `geometry.lowering` distingue les convolutions 1×1, les lectures directes ou à pas et les transposées par phase. La matrice de conversion ci-dessous associe les preuves et les statuts à ces identifiants. Les blocages historiques de certaines chaînes de compilation portent sur d'autres noyaux, tandis que le refus M3 porte sur une candidature GMFlow complète. Voir [le comparatif portable](../../DEBRIEF-TOTAL-20261130.md).

```bash
case_dir=reports/portabilite-kirari-20261130/port-chaine-nvidia/gmfss
models=build/lecteur-zml/src/app/models/rife
cache=/home/ta2b/.cache/kirari/modeles
evidence=reports/nvidia-stack-upgrade-20261130/gmfss-split-product/full-control-rgb
/home/ta2b/ajp-nvof-venv/bin/python -B "$case_dir/inventory.py" \
  --pair-full "$models/gmfss_fortuna_union_pair.onnx" \
  --pair-half "$models/gmfss_fortuna_union_s05_pair.onnx" \
  --fusion "$models/gmfss_fortuna_union_fusion.onnx" \
  --flow-cut "$cache/gmfss_fortuna_union_s05_pair-1920x1152-t2-7b8e76826304da62-natif1-576x960-3a97c5c7739732c7-flow.onnx" \
  --ifnet-cut "$cache/gmfss_fortuna_union_fusion-1920x1152-t2-8b50ad681f7c32ec-natif1-576x960-76b14e6b8fc49cc1-ifnet.onnx" \
  --flow-xy-fp32 "$evidence/mixed-flow-cpu/gmflow.xy-f32.onnx" \
  --m3-decision "$evidence/mixed-flow-trt-v1/decision.json" --out "$case_dir/convolutions.json"
```

## Conversions réellement exécutées

[conversion-matrix.json](conversion-matrix.json) associe un verdict et les reçus de compilation à chaque occurrence. La sonde reconstruit chacun des 247 nœuds ONNX, avec ses poids, son biais, ses attributs et ses formes. Elle élargit exactement les initialiseurs FP16 lorsqu'un `Cast` FP32 du graphe candidat les précède. Les 247 occurrences donnent 166 modèles isolés distincts après déduplication octet par octet. La matrice vérifie l'identité de ces modèles entre routes.

| Route | Résultat par occurrence | Périmètre |
|---|---:|---|
| Kirari Vulkan RC11, import et abaissement | 247/247 | Choix direct et cible coopérative sur frontière NCHW. Six modules de production retrouvés par leur empreinte et validés pour Vulkan 1.2. |
| Kirari Vulkan, frontière interne NHWC16 | 227/227 FP16 en coopmat, 20/20 FP32 en direct | Vue interne simulée sur le même nœud. Les 12 transposées des six graphes, coupes comprises, empruntent la réécriture Conv + DepthToSpace avec la cible coopérative. |
| IREE 3.14, import et compilation Vulkan Ada | 247/247 importées, 238/247 compilées par défaut | Neuf convolutions 1×1 GMFlow se heurtent au même refus de génération GPU subgroup MMA. |
| IREE Ada, seconde compilation ciblée | 9/9 | Seule la liste de capacités MMA change dans les attributs de la cible. Les activations, les poids et la précision restent les mêmes. |
| Slang 2026.18.2, convolution scalaire planaire | 68/68 signatures SPIR-V valides, couvrant 247/247 occurrences | Accumulation FP32. Les poids sont des ressources injectées. Le biais absent correspond à un tampon de zéros. |

Les dix-sept autres routes de la matrice ont le statut `non_tente` sur ces convolutions. Les conversions ci-dessus ont été effectuées hors GPU. Les tests de parité du softsplat concernent uniquement la projection décrite plus haut.

Les six graphes complets sont refusés par Kirari au premier opérateur importé qui manque. Les paires renvoient `Neg`, la fusion et la coupe IFNet renvoient `ConstantOfShape`, et les deux coupes GMFlow renvoient `InstanceNormalization`. IREE importe les six graphes après spécialisation des formes, puis refuse les six au moment de légaliser `onnx.GridSample`. La réussite des convolutions isolées donne un chemin de conversion précis, tandis que les refus de graphe déterminent les dépendances à lever avant un essai du moteur entier.

Les reçus bruts et les commandes exécutées figurent dans les champs `receipts` et `whole_graphs` de la matrice. [Scripts des nœuds exacts](convert.py), [abaissement Kirari](lower.cpp), [compilation Slang](compile_slang.py), [vérification de la matrice](merge_receipts.py).

## Rejeu dans le lecteur

Le binaire stock Kirari 0.13.0 a reçu `--motion=gmfss --rife=2` sur `shots.mkv` (320×180, 24 i/s) en mode hors écran, avec llvmpipe comme seul pilote Vulkan. Le lecteur a refusé GMFSS, réservé à TensorRT sur ce binaire. Il a continué sans interpolation dans ce profil sans moteur de repli chargé. Le passage se termine avec un code 0, 23 images sources nouvelles et 76 présentations comptées hors écran. [Commande reproductible](run_reader.sh), [journal de lecture](../../../../build/portabilite-kirari-20261130/gmfss/reader-lavapipe-v2/run.log), [présentations](../../../../build/portabilite-kirari-20261130/gmfss/reader-lavapipe-v2/frames.tsv).

Le rejeu avec un modèle de repli explicite a terminé avec un code 0 sur une copie FFV1 de `seek.mkv` (64×48, 25 i/s). Après le refus de GMFSS, le lecteur a construit RIFE 4.22 Lite sous llvmpipe, franchi sa garde à 80,8 dB, puis traité 14 paires RIFE sur 14 à ×2 et compté 21 présentations hors écran. Cette mesure atteste le chemin de repli du lecteur. [Journal du repli RIFE](../../../../build/portabilite-kirari-20261130/gmfss/reader-rife-lavapipe-v3/run.log).

## Garde et prochaine expérience

M3 reste à **34/36**. Les vingt-quatre sorties XY passent, tandis que les masques de translation et d'occlusion à l'entrée de MetricNet restent refusés. À valeur identique avant arrondi, les flots TensorRT réels conservés en FP32 passent de **60,30 à 64,78 dB** sur la mire translation, avec un pire écart RGB d'environ **0,106**. La parité du softsplat sur une mire justifie de porter sa frontière. L'admission de GMFSS en Auto Instantané reste soumise à M3, à la validation au niveau lecteur et à la cadence réelle. Voir [le rejeu GMFlow et sa garde](../../../nvidia-stack-upgrade-20261130/gmfss-split-product/full-control-rgb/README.md).

Le prochain passage doit couvrir les opérateurs qui bloquent les graphes complets, puis rejouer les branches avec les mêmes poids, épilogues, usages et arrondis. Pour la projection, utiliser une paire réelle aux trois niveaux, garder les entrées FP16/XY FP32 authentifiées et vérifier les écritures vers GridNet, la réutilisation des banques et le plafond mémoire. La RTX, les autres pilotes et la cadence GMFSS Vulkan restent à mesurer.
