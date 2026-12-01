# Frontière inter-blocs réelle de RIFE 4.25 — 28 novembre 2026

Périmètre : SPAN/RIFE du chantier NVIDIA, pas de modification du moteur du lecteur. Modèle local original
`rife_v4.25.onnx` SHA-256 `de0fb71ae50fe082eb3903fd5cf752063dea5e9fd61e8bbf3c4577e11b877c9c`, ONNX
opset 16. Pièces `fusion3` 1088×1920 vérifiées poids par poids contre l'original. Clip local `clip-960.mkv`,
images 0 et 2 (0 et 83 ms), largeur 1920, hauteur 1080 rembourrée à 1088 ; t=0,25 et 0,75.

## Contrat véritable, pas deux convolutions juxtaposées

La découpe du lecteur (`prepare/rife_split.*`, `kernels/spec/rife_fused.h`, `rife_glue.cuh`) exploite les cinq
réductions 8, 8, 4, 2, 1. B1→B2 reçoit X1 (`1×28×136×240`), Y0 (`1×52×68×120`), RGB A/B et encodages A/B
déjà calculés, et un seul demi-flottant t. Rend Y1 (`1×52×68×120`) et Y2 (`1×52×136×240`) ; conserver Y1
est indispensable aux additions de flot de B3/B4. B0 n'est pas recalculé, l'encodeur et la réutilisation
d'encodages restent hors moteur. Les passes de B1 et B2 sont les originaux TensorRT très typés FP16.

La colle n'emploie jamais la grille FP16 normalisée v1. Elle décode Y en CRD, relève aux quatre pixels
réellement lus par le `Resize` d'entrée de B2 (lattice 544×960, pas pleine résolution 1088×1920), arrondit en
FP16 après chaque relèvement, addition de flot, warp et mise à l'échelle comme `rife_glue.cuh`. La variante
`direct` évalue x+flot et y+flot en FP32, `Clip`, quatre `Gather` aux indices pixels, interpolation bilinéaire ;
la réduction finale, FP32, moyenne les quatre taps avant le cast de X2 en FP16. `grid` évalue les mêmes
coordonnées en FP32 puis renormalise pour `GridSample` ; challenger moins exact à cause de l'aller-retour
des coordonnées. Les valeurs de temps, Y0 et encodages sont des entrées, pas des constantes du clip.

Le banc traite uniquement le chemin sans reprise des blocs grossiers. `--rife-warm` (désactivé par défaut)
peut reprendre B0 et B1 et démarrer à B2 (`RifeFusedEngine::warm_blocks_` vaut 2). Une intégration future
devra conserver la pièce B2 seule et la colle actuelle pour ce chemin. Ne pas recalculer un B1 gardé pour
faire fonctionner une fusion. Les caches d'encodages et le repli doivent rester intacts.

## CPU, indépendance et arrondis

`tools/bench/span_native/rife_interblock.py` produit deux candidats ONNX à partir des pièces exactes et la
référence NumPy à coordonnées pixels (mêmes arrondis aux frontières physiques). Une première comparaison
naïve CPU FP16 a montré X2 vers 73 dB alors que Y1 exposé était identique. Cause démontrée en inspectant
le graphe optimisé ORT CPU : le transformateur `InsertedPrecisionFreeCast` promeut `ConvTranspose` de B1 en
FP32, branche le consommateur FP32 sur sa sortie interne non arrondie et ne réserve le Cast FP16 qu'à Y1
exposé. Cette réécriture CPU ne représente pas la frontière typée de TensorRT. Pour la preuve CPU uniquement,
les deux blocs sont explicitement promus FP32, avec Cast half explicites entre Y1, colle, X2 et B2 ; le
candidat GPU reste le graphe FP16 original et l'oracle NumPy reste indépendant de cette représentation ONNX.

| Frontière, mode | t=.25 | t=.75 |
|---|---:|---:|
| B1→B2 direct : Y1, X2, Y2 | bit-identiques | bit-identiques |
| B1→B2 grid : X2, PSNR crête1 | 98,92 dB | 98,91 dB |
| B1→B2 grid : Y2, PSNR crête1 | 76,32 dB | 77,44 dB |
| B3→B4 direct : Y3, X4, Y4 | bit-identiques | bit-identiques |
| B3→B4 grid : Y4, PSNR crête1 | 67,18 dB | 68,79 dB |

Le mode direct est donc le seul challenger à qualité arithmétique exacte sur ces deux entrées CPU. B3→B4
ne bénéficie pas de réduction de lattice : son X4 entier est seize fois plus volumineux que X2 et les
opérations intermédiaires sont à pleine résolution. Les artefacts CPU B3/B4 existent, mais le premier cas
utile à mesurer reste B1→B2. Aucun GPU lancé par les scripts CPU.

## Plan TensorRT 11.5 direct et format réel

Le moteur direct a été construit par l'agent titulaire du verrou GPU, configuration optimisation 5, pavage 3,
166,361 s, environ 5,92 Mio. `direct.layers.json` confirme sept entrées/deux sorties, formats externes
HWC8 pour X1, Y0/Y1/Y2 (pitch 32/56), CHW pour RGB et scalaire, canal dernier non vectorisé HWC4 pour les
encodages. Ce sont leurs vues réellement utilisées dans la colle native. Aucun adaptateur externe nécessaire.

L'Inspector rapporte 20 convolutions Cask, 2 déconvolutions, 1 `kgen` pour la majeure partie de la colle,
1 pooling Cask et 3 reformats. Deux reformats changent les encodages HWC4 en plans pour kgen (chacun 16,71 Mo
lus et réécrits, soit au total 66,85 Mo de trafic logique). `kgen` matérialise encore le Concat FP32
`1×28×544×960` (58,49 Mo) lu ensuite par le pooling, qui matérialise `1×28×272×480` FP32 (14,62 Mo) pour
le cast de X2. Ceci explique un risque de coût mémoire sans présumer le trafic DRAM réellement observé.

## Comparaison même stream, corrections d'arrondi et qualité GPU

Le binaire `trt_interblock_bench` lie **l'objet de colle CUDA existant** du build Release ; il compare
B1 HWC8 → `launch_fused_glue` HWC8 → B2 HWC8 aux deux sorties du candidat. Tous les bindings, strides et
ordres sont vérifiés par l'API TensorRT ; les deux graphes CUDA partagent le stream non bloquant et la même
arène d'activations utilisateur, les encapsulations ont les mêmes entrées et sorties. Le mode de repli
convertit les éventuels formats de frontière du candidat sur le GPU, à l'intérieur de son graphe, pas hors
chrono. Le seul noyau neuf de banc `layout_copy` compile sur SM89, 10 registres, zéro stack et spill ; non
utilisé si les bindings exposent les formats exacts. Aucun changement de noyau produit. Les témoins de validation
GPU se trouvent dans les dossiers t025/t075 ; ils ont été produits sous verrou par l'agent principal.

Première lecture absolue stricte crête 1 par canal (55 dB) : rejet pour les deux instants, même Y1 bit-identique
entre les deux moteurs (témoin et candidat descendent vers 44 dB par canal de flot). Ce résultat est conservé,
ne pas le confondre avec la garde RIFE existante par rôles (plages des valeurs de flot/mask/attributs).

Seconde lecture : **fonctions exactes** `qualify_trt_linear.metrics`, `output_groups`, `candidate_eligible`
existantes, groupes 0:16, 16:20, 20:52, seuil 50 dB par rôle, baisse maximale 0,5 dB, max/p99 au plus +10 %
avec leurs planchers existants. L'oracle de ce tableau est le CPU FP32 avec frontières FP16 explicites.

| t | Y1 témoin = fusion (pire rôle) | Y2 témoin → fusion (pire rôle) | Y2 fusion vs témoin (pire rôle) |
|---|---:|---:|---:|
| .25 | 66,614 dB (bits égaux) | 67,15898 → 67,15884 dB | 94,08 dB |
| .75 | 64,967 dB (bits égaux) | 65,50418 → 65,51971 dB | 90,00 dB |

Zéro non-fini ; la garde préexistante passe dans les deux cas. Y2 n'est pas bit-identique : PSNR crête1
80,41 / 79,20 dB face au témoin, max 0,0078125 / 0,01171875. Pour isoler la différence de fin de chaîne,
l'oracle de colle NumPy est recalculé avec le Y1 GPU effectivement commun : X2 native est bit-identique à
99,99893 % / 99,99912 % des éléments, max 0,000244 / 0,000488, PSNR 133,32 / 129,03 dB. On compare
aussi à des blocs CPU **FP32 non arrondis en sortie**, entrées half figées : B1 66,671 / 64,995 dB égal
entre les moteurs ; B2 68,85234→68,84863 et 66,46515→66,47709 dB, garde passée. La X2 interne du moteur
fusionné n'est pas exposée ; impossible d'attribuer le faible écart final de Y2 au kgen de colle ou aux
tactiques de convolution B2 sans un plan de diagnostic qui expose X2 (qui pourrait changer le plan).

Ces résultats autorisent des chronos exploratoires même stream ; ils ne prouvent ni bit-identité du moteur
GPU, ni fidélité finale de la vidéo. Il faut une qualification de chaîne complète, à PTS/poids/cadence
égaux, et la préservation du cache de reprise, avant toute intégration au lecteur.

### Chronos exploratoires : voie ONNX directe rejetée

En ABBA répété, 4000 valeurs par voie et instant, graphes CUDA sur le même stream, témoin B1/B2 HWC8
à optimisation 5/pavage 3. Mesures non profilées sous verrou par l'agent principal :

| instant | CUDA natif + 2 TRT p50/p95/p99 (ms) | Fusion ONNX directe p50/p95/p99 (ms) |
|---|---|---|
| .25 | 0,468 / 0,699 / 0,986 | 2,027 / 2,742 / 2,825 |
| .75 | 0,469 / 0,721 / 0,993 | 2,023 / 2,583 / 2,701 |

La variante directe coûte environ 4,3× le témoin : rejet sans ambiguïté. Les journaux et temps bruts
`gpu-timing-t025/t075.*` sont conservés. Ce résultat ne démontre pas isolément l'origine du coût (il faudrait
un profil de couches non utilisé pour le choix), mais confirme que réunir les opérations dans kgen ne
supprime pas les matérialisations et ne garantit pas le débit de la colle CUDA spécialisée. L'API runtime
mesure l'arène d'activations B1=1 566 720 octets/B2=4 700 160 octets, contre 91 914 240 octets pour la fusion
(19,6× la plus grande des deux arènes de convolution réutilisées ; ajouter les tampons de colle au témoin
pour un bilan mémoire complet).

## Suite falsifiable si la frontière ne gagne pas

Si ABBA montre une régression, essayer **une seule** réécriture de réduction : les quatre sous-lattices
`Slice` de pas 2, somme `(a+b)+(c+d)` en FP32, ×¼, puis cast, au lieu d'AveragePool opaque à kgen. Une
réduction par groupes avant Concat évite la grande vue 28×544×960 ; vérifier si Inspector n'a plus le
pooling/la matérialisation. Une autre réécriture orthogonale est de déclarer les encodages comme tenseurs
logiques NHWC linéaires (octets HWC4 inchangés) et saisir leurs indices dans `[1,H×W,4]` afin d'éviter le
Reformat interne HWC→CHW. Ne modifier qu'un levier à la fois et vérifier la parité CPU/GPU à chaque fois.
Si les deux échouent, un plugin IPluginV3 qui appelle directement les mêmes noyaux peut conserver le coût
de colle natif tout en regroupant les enqueues, mais il n'est pas supposé fusionner les activations. Le
challenger à battre reste les deux plans TRT indépendants avec la colle native actuelle, sous capture CUDA.

Le variant `direct-slices.onnx`, dérivé à partir du manifeste existant sans recopier les entrées, remplace
l'AveragePool par ces sommes séparées par groupe. La parité CPU Y1/X2/Y2 est bit-identique aux deux instants
(`direct-slices.cpu.json`). Il reste candidat de banc GPU seulement ; aucune promotion.

L'expérience séparée IPluginV3 `plugin.onnx` est également prête : même B1/B2, plugin sans état ni workspace,
Y0/Y1/X2 HWC8 et entrée source CHW unique (vue sur 7 des 11 plans usuels, seul scalaire lu dans le plan 6),
encodages NHWC logiques linéaires, exactement les octets HWC4 physiques. Le plugin lance directement
`launch_fused_glue(p, stream)` sur le stream du contexte, sans recopier de données ni synchroniser ; le
comparateur accepte cette vue sans adaptateur. Bibliothèque `libkirari_bench_rife_glue.so` compilée contre
les en-têtes TensorRT 11.5 et l'objet CUDA Release existant ; comparateur `trt_interblock_bench_plugin`
compilé. L'agent principal a construit le plan (35,722 s) : Inspector 20 convolutions, 2 déconvolutions,
1 PluginV3, **zéro Reformat**, arène 11,49 Mo. Y1/Y2 sont bit-identiques au témoin aux deux instants et la
garde FP32 par rôle passe. Chronos ABBA p50 : t=.25 0,465920→0,462848 ms ; t=.75 0,464896→0,462848 ms.
Les tails sont mêlées (par exemple p99 à .75 : 0,99327→1,03423 ms). L'encapsulation exacte est donc possible
au coût pratiquement neutre, mais ne donne pas un gain robuste compensant l'intégration. Ne pas promouvoir.
L'objet plugin reste hors paquet. Une éventuelle intégration demanderait un
manifest/version/empreinte du plugin, une stratégie de chargement et de confiance, plusieurs E/S dans
le moteur de bloc, et le contrôle du repli si le plugin ou plan est absent ; ces coûts ne sont pas engagés.

Artefacts et manifestes : `build/chantier-nvidia/lot3-rife425-interblock-b1b2-20261128/` (contre-épreuve ORT),
`lot3-rife425-interblock-b1b2-explicit-20261128/` (candidat, plan, Inspector, données et preuves GPU/CPU),
`lot3-rife425-interblock-b3b4-explicit-20261128/` (preuve CPU seulement). 30 fichiers doublons ont été
remplacés atomiquement par reflinks octet-identiques avec SHA avant/après : 156,88 Mio physiques récupérés,
aucune preuve supprimée.
