# GMFSS union en temps réel : bilan du chantier natif

> **Chantier repris le 20 novembre 2026.** La partie 4 conserve le point d'arrêt du 19 novembre et les
> hypothèses de départ. Les mesures de la reprise figurent ci-dessous.
>
> Avant, le 19 novembre en fin de journée :
> - étape 0 de la séance PC faite sur `e5f56f69` : paire et fusion natives retenues, 0 forme écartée ; la forme
>   en flux n'est retenue qu'en sommes mixtes (partie 1) ;
> - gel avant la première release : seule l'étape 0 de la séance PC passe avant elle ; elle décide de la fusion
>   de #959. Le reste de la séance vient après la release (partie 4) ;
> - CI de #959 : un débordement de registres de l'attention de GMFlow en sm_120 (CUDA 13.4) et le calendrier de
>   la forme en flux compilé sans `--expt-relaxed-constexpr`, corrigés ;
> - GridNet : la forme en flux (chargement en double tampon) est écrite et entrée dans #959 comme candidate du
>   réglage, avec son étape à la séance PC ; le bloc résiduel fondu est écarté pour l'instant (parties 2, 3.4, 4) ;
> - GMFlow natif : attention fondue (PR 2) et MLP fondu (PR 3), audités et entrés dans #959 ; leurs bancs et leur
>   règle de décision ajoutés à la séance PC (partie 4) ;
> - avant : le budget du ×2 en 1080p corrigé (partie 3.2).

Le but : GMFSS Fortuna Union en temps réel sur la RTX 4070 Ti de Tatoub. GridNet, IFNet, FeatureNet et
MetricNet passent par nos noyaux CUDA sur le chemin retenu en 1080p. GMFlow CUDA est exécutable au banc.
À l'ouverture du lecteur, le contrôle de qualité sélectionne encore TensorRT pour le flot.
Le détail technique est dans [`gmfss-natif.md`](gmfss-natif.md) et
[`gmflow-natif.md`](gmflow-natif.md). Ce document dit ce qui est fait, ce qui a été essayé, jusqu'où l'on peut
aller, ce qui reste, et où reprendre.

Décision de Tatoub : la séance PC de GMFSS passe en dernier, après les autres chantiers. Tout ce qui peut se faire
dans le cloud s'y fait d'ici là.

## Reprise du 20 novembre

Mesures sur RTX 4070 Ti, taille de fusion 960×576 en lecture 1080p. Les essais de couches isolées
indiquent leurs propres dimensions. Les hypothèses et les résultats antérieurs restent plus bas.

### GMFSS Instantané à l'écran

En Instantané, la paire et la fusion partent au créneau déclaré utile par l'étage de sortie. Le
précalcul des fusions saturait le GPU avec des images abandonnées avant présentation. Le facteur
fixe, l'export et le mélange GMFSS avec RIFE conservent leur propre ordonnancement.

Extrait Re:Zero, PTS [979, 986), 1080p, sans SPAN, KDE Wayland 165 Hz et splats C8. Les i/s comptent
les **images nouvelles** après composition, par jointure de `present_id` avec les retours
`wp_presentation`. Le p95 couvre les intervalles entre les images nouvelles, y compris les pauses.

| Passage | i/s visibles | Images nouvelles | Répétitions confirmées | Intervalle p95 |
|---|---:|---:|---:|---:|
| Avant, fusions à l'arrivée | 9,58 | 67 | 7 | 421,21 ms |
| Fusion au créneau, essai | 25,36 | 175 | 3 | 103,03 ms |
| Version intégrée, reprise de FeatureNet sans copie | 25,26 | 174 | 4 | 105,46 ms |
| Idem, fenêtre de splat expérimentale | 26,05 | 180 | 6 | 109,09 ms |

Passage de contrôle après correction du réglage GridNet, fenêtre [980, 986) : 25,49 i/s nouvelles,
151 images nouvelles, 4 répétitions confirmées, p95 de l'intervalle à 106,37 ms. GridNet et IFNet
natifs restent retenus. Ce passage vérifie le chargement et la cadence, avec une fenêtre plus courte
que les quatre passages du tableau.

La fenêtre de splat (`KIRARI_AB_GMFSS_SPLAT_CROP=1`) est gardée pour les essais. La somme des
médianes de splat et de fusion augmente de 25,60 à 26,67 ms sur ce passage. Le gain isolé sur
certaines paires ne suffit pas à conclure pour la lecture.

Sur le bloc résiduel C64 à 960×576, deux convolutions enchaînées avec une bande de 96 lignes dans
un anneau de 128 lignes passent de 0,887 à 0,777 ms, avec 35,4 millions de valeurs FP16 identiques.
En lecture, l'essai `KIRARI_AB_GMFSS_GRID_RING=1` a pu tourner sur les trois blocs compatibles.
La fusion passe de 21,54 à 21,27 ms en médiane. Sur ce passage, 25,59 à 26,46 i/s visibles et
103 à 121 ms au p95 d'intervalle. La dispersion des intervalles doit être vérifiée avant activation.

Pour reproduire les mesures avec les relevés bruts :

```sh
python3 -I tools/bench/banc_resume.py --visible 979 986 lecture.tsv
```

### Mesures des morceaux

| Unité | Mesure de la reprise |
|---|---|
| GridNet | 45 convolutions CUDA. La transposition des plans passe de six à trois lancements. Avec l'IFNet natif, fusion en lecture de 22,18 à 20,16 ms (médianes). |
| Sortie GridNet | La dernière convolution écrit les trois plans RGB bornés directement. En sommes FP32, 0,839 à 0,732 ms au même Kc32. En sommes FP16, 0,830 à 0,706 ms. Égalité bit à bit sur 6 635 520 sorties à 1920×1152 et sur les bords à 127×75. En lecture, médiane de fusion de 21,60 à 21,16 ms sur le même extrait. |
| IFNet | Les quatre blocs d'Union en CUDA, 1,35 ms contre 1,47 ms sous TensorRT et 73,19 dB sur la sortie de l'IFNet. |
| Splats | 8,16–8,41 ms au témoin, 5,37 ms par groupes L2, 4,00 ms après partage du dénominateur et réduction de la marge des tuiles. Au dernier passage, p95 de 4,64 ms. |
| Splats directement dans GridNet | Le premier rangement par pixel alourdit l'ensemble splats et fusion de 25,90 à 27,46 ms, par somme des médianes. Le rangement par groupes de huit canaux passe de 1,51 à 0,89 ms pour normaliser et ranger le niveau 960×576 au banc, avec les mêmes codes. En lecture, splats et fusion passent de 25,42 à 24,12 ms, par somme des médianes sur Re:Zero. La cadence affichée n'a pas progressé dans cet A/B. Essai local avec `KIRARI_AB_GMFSS_PACKED_SPLATS=2`. |
| Réemploi de FeatureNet | Avec `--gmfss-feature-reuse`, deuxième paire consécutive à 19,47 ms de médiane sur 40 occurrences. Les 49 paires complètes du même passage coûtent 21,95 ms. Le banc isolé retrouve les mêmes codes FP16 et passe de 2,71–2,78 à 0,60–0,65 ms pour le côté réemployé. |
| GMFlow | Chaîne CUDA exécutable. Le réemploi exact du CNN et le MLP Ada donnent environ 6,9 ms au minimum dans le banc GPU au demi-flot en 1080p. Au chargement du lecteur, `motion1_1` tombe encore à 39,3 dB pour un seuil à 45 dB. Le flot appliqué reste TensorRT. Voir [la mesure du réemploi et de la précision](gmflow-natif.md). |
| Winograd GridNet | Couche `residual_model_head2.3`, C128, 480×288. Bloc calculant toutes les sorties : 0,46–0,49 ms en sommes f32, contre 0,58 ms en direct f32. En sommes f16, 0,45–0,49 ms contre 0,34–0,37 ms en direct. Le direct f16 reste le plus rapide. |
| Winograd GridNet C192 | Couche `residual_model_head3.3`, 240×144. Winograd f32 à 0,279 ms contre 0,394 ms en direct f32. Winograd f16 à 0,273 ms contre 0,227 ms en direct f16. Sur 47×29, Winograd f16 descend à 0,023 contre 0,030 ms. |
| Winograd GridNet, réemploi des poids | Une tuile de 128 pixels réutilise chaque chargement des poids deux fois et reproduit les bits du Winograd précédent. En C192 à 240×144, 0,192 ms de médiane, contre 0,259 ms pour l'ancien Winograd et 0,186 ms pour le direct FP16 sur le même banc. |
| Tuiles directes GridNet et PReLU | Sur couches réelles C128 et C192, les tuiles de sortie élargies conservent les bits à groupement K égal. Le meilleur direct C128 passe de 0,325 à 0,319 ms. C192 reste à 0,189 ms. Avancer le PReLU à l'écriture de la transposée est aussi exact. Les minima mesurés montent de 0,993 à 1,011 ms (R1) et de 0,965 à 0,968 (R2). Les variantes restent au banc. |
| Double tampon GridNet avec permutation XOR | La permutation des groupes de huit canaux économise le bourrage et garde les huit banques distinctes. Les deux convolutions sont bit à bit identiques sur C128 et C192, ainsi que sur les tailles de bord. Sur le bloc C128 à 480×288, le direct est à 0,700 ms contre 0,765 ms pour le meilleur double tampon XOR. Sur C192 à 240×144, 0,404 contre 0,428 ms. Le direct reste retenu. |
| Phases jumelées des transposées C64 | Les deux jonctions apprises 04 et 05 gardent chaque code FP16 pour les quatre couples K32/K64 et R1/R2 à 960×576 et 250×158. Dans le lecteur, la médiane de fusion passe de 22,23 à 19,82 ms en GMFSS seul, avec un p95 de 24,37 à 21,93 ms. En hybride, 20,06–20,19 à 19,65 ms. Jumelage en service par défaut sur les jonctions compatibles Ada, sous la garde bit à bit au chargement. Le déplacement du PReLU et le chargement PReLU en FP16x2 restent archivés après leurs essais. |
| Sorties du FeatureNet | Transposition par tuiles sur Ada. Le niveau C64 à 960×576 passe de 559 à 375 µs en médiane, le C128 à 480×288 de 215 à 176 µs. Les 53 084 160 codes FP16 des deux niveaux sont identiques au banc. Le C192 et les autres tailles ou architectures gardent la conversion par groupes de huit. |

Les budgets historiques de 3 ms pour les splats et 11,2 ms pour la fusion modélisent des algorithmes et des
rangements précis. Les mesures ci-dessus servent à calculer la marge de l'implémentation actuelle et à choisir
une autre méthode lorsque le coût modélisé dépend d'un transfert ou d'un calcul qu'on peut supprimer.

Trace Nsight Systems du 21 novembre sur le lecteur, GMFSS seul en ×2, 1080p, projections directes et
`--gmflow-fast` actifs. Les durées vont du premier noyau au dernier noyau CUDA soumis dans chaque plage
NVTX, après les essais de chargement. Le réemploi de l'image A est actif sur 145 paires.

| Plage | Passages | Médiane | p95 | Borne modélisée | Rendement sur la médiane |
|---|---:|---:|---:|---:|---:|
| GridNet, hors IFNet et projections | 148 | 16,568 ms | 18,812 ms | 7,915 ms avec Winograd et queue composée | 47,8 % |
| GMFlow rapide, avec réduction et préparation du MetricNet | 149 | 7,148 ms | 8,098 ms | 4,096 ms avec réemploi et Winograd | 57,3 % |
| FeatureNet | 149 | 2,717 ms | 3,229 ms | — | — |
| MetricNet | 149 | 1,942 ms | 2,364 ms | — | — |

La transposition par tuiles tourne sur les deux premiers niveaux de 151 images au cours de cette lecture.
Le troisième niveau utilise la conversion précédente. Pour qualifier 90 % avec ces hypothèses, GridNet
devrait passer sous 8,794 ms et GMFlow rapide sous 4,551 ms. Les bornes supposent des transformations et des
fusions supplémentaires dont le coût et le rendu restent à vérifier ensemble. Le modèle GMFlow s'arrête
au flot sur sa grille, tandis que la plage de lecture comprend aussi sa mise en forme et la préparation
du MetricNet. Le rapport de 57,3 % porte donc sur la chaîne mesurée avec ces opérations en plus.
Le [rejeu ultérieur de l'attention au quart](gmflow-natif.md#mode-rapide-facultatif) ramène cette
plage à 6,585 ms.

Dans cette trace, les trois premières dépenses par convolution de GridNet sont la tête
C128→64 à 960×576 (0,656 ms), la tête C256→128 à 480×288 (0,656 ms) et le résidu C64 à
960×576 qui suit la tête planaire (0,563 ms). Un candidat pour C256→128 partage le halo
des deux groupes de sortie. Les vrais poids et le PReLU de sortie donnent les mêmes
codes sur deux paires et une fenêtre de bord. Les chronos isolés sont de 0,657–0,704 ms
pour le témoin et de 0,642–0,695 ms pour le candidat. Le réglage en lecture l'a mesuré,
puis a gardé le noyau précédent. Les deux passages ont confirmé 48,00 i/s en ×2.

Un autre essai réemploie la sortie du premier niveau du FeatureNet pour les tuiles
dont le halo RGB est identique. Il publie les valeurs propres à la fois en plans
et en NHWC, et n'exporte en plans que les tuiles recalculées. Sur la meilleure scène,
3 112 tuiles sur 4 320 sont réemployées, avec les mêmes codes dans les trois sorties.
Le calcul de l'image B passe de 2,428–2,434 à 2,485–2,486 ms. Le repli complet en présence
d'une valeur non finie produit la sortie du témoin. Cette stratégie reste au banc.

### Formes fixes du FeatureNet CUDA direct

Sur Ada à 60 SM et pour des plans source 1920 × 1152, le premier noyau FeatureNet utilise des
tuiles de 32 canaux de sortie, puis les cinq convolutions suivantes des tuiles de 64 canaux.
Les sommes FP32, leur ordre et les frontières FP16 restent identiques. Le banc au chargement
des autres voies garde son propre choix. `KIRARI_AB_GMFSS_FEATURE_WIDTH=0` rétablit les tuiles
historiques de 16 canaux pour comparer sous CUDA direct.

La borne modélisée du FeatureNet A+B est de 2,385 ms sur la RTX 4070 Ti. Elle compte les trois
convolutions à pas 2 en direct avec canaux complétés par seize, puis les trois convolutions
à pas 1 en Winograd F(2×2,3×3), avec leurs transformées. Le modèle suppose que les deux
convolutions de chaque niveau et l'écriture en plans sont fusionnées. Il compte une lecture
d'entrée et une écriture de sortie pour le niveau. À 80,2 Tflop/s pour les sommes FP32 et
504 Go/s pour la mémoire, les durées des trois niveaux sont de 0,755, 0,985 et 0,645 ms.

Sur trois paires réelles, les 358 318 080 codes FP16 des six sorties sont identiques.
Le FeatureNet isolé passe de 10,163 à 6,246 ms en médiane des scènes, soit 23,47 % → 38,19 %
de la borne. En lecture GMFSS seul sur le passage 48 i/s à ×2, les médianes de la paire
complète passent de 23,54–23,64 à 19,31–19,47 ms et, avec réemploi de A, de 15,34–15,59 à
13,59–13,79 ms. En quatre passages Wayland A/B/B/A, 25,31–27,58 → 30,11–36,96 nouvelles
images/s, sans abandon ni passe de RIFE. Ces cadences dépendent de cet extrait et de la fenêtre.

### Anneau entre la tête planaire et son premier résiduel

Sur Ada avec au moins 40 Mio de L2, GridNet à 960×576 peut enchaîner les couches 02 et 03 par bandes
de 96 lignes dans les 15 Mio d'un anneau existant dans l'arène. Le premier noyau lit ses neuf plans
directement et le second garde le regroupement K32 ou K64, les prises et leur ordre. Le plan vérifie
que le temporaire n'a qu'un lecteur et reste disjoint du résiduel externe et de la sortie.
L'essai de chargement compare l'image RGB FP16 bit à bit et conserve la tête dense si elle diffère.

Sur deux paires réelles à formes identiques K16/R1 et K32/R1, les deux couches passent de
0,747–0,790 à 0,549–0,562 ms en bandes de 96 lignes. Les 35 389 440 codes du tenseur restent
identiques sur chaque paire et les recadrages 127×145 confirment la parité. Le producteur R2,
suivi du consommateur K64, garde aussi les mêmes codes et passe de 0,754–0,808 à 0,570–0,640 ms
sur ces bandes.

En lecture sur 123 à 124 paires, la plage des deux couches passe de 0,760 à 0,542 ms et Wayland
confirme 122 images sur 122 à 47,99 i/s des deux côtés. Le témoin a choisi un consommateur K64 et
le passage avec l'anneau un K32. D'autres formes de GridNet changent au réglage entre les deux
passages. La médiane de la fusion GridNet complète augmente dans cet A/B, de 17,67 à 19,22 ms.
Le banc K32 à formes identiques isole le gain de l'anneau. `KIRARI_AB_GMFSS_PLANAR_RING=0` garde
le chemin dense pour une comparaison.

Le même principe appliqué entre 00 et 01 garde les bits avec un producteur C8 et deux tranches
K32 côté résiduel. Les bandes qui réduisent le trafic ne gagnent pas en durée sur ces scènes.
Ce second anneau reste au banc.

La transposée 192→128 à 240×144 peut partager son halo entre deux groupes CT64 d'une même phase.
Le réglage Ada l'essaie uniquement si le noyau dense a déjà choisi K64/R2. Il compare les mêmes
codes FP16 et exige un gain d'au moins 2 % avant de la retenir. Sur la convolution 28, il mesure
237 µs contre 244 µs. Dans la trace du lecteur, les transposées correspondantes passent de 264,1
à 238,5 µs sur la file d'interpolation. Wayland confirme toutes les images nouvelles du segment,
à 47,95 et 47,91 i/s. D'autres choix de réglage diffèrent dans ces passages. La plage complète
d'interpolation est plus longue dans le second passage. `KIRARI_AB_GMFSS_UP192_GROUPED=0` garde
le noyau dense pour le banc.

Le partage du halo entre trois groupes de sortie a aussi été essayé sur neuf convolutions
192→192 et deux scènes, avec et sans résiduel. Il garde les mêmes bits et allonge le temps
médian apparié d'environ 10 % en K32/R1 et 13 % en K64/R1. Cette forme reste au banc.

Le Winograd vertical de la tête C8 256→128 (convolution 06 à 480×288) ramène les produits
de 81,54 à 54,36 GFLOP hors transformées. En K32 avec halo partagé, deux scènes donnent
630–664 µs contre 666–742 µs pour le direct K64/R2 au banc ABBA. Rejouer le reste de
GridNet sur CPU avec les sorties GPU donne 90,41 et 90,70 dB RGB face à la tête directe
à sommes FP32, contre 89,40 et 89,81 dB avec le direct FP16. Les noyaux K64 sont plus
lents. Le F(2×2) complet améliore encore la fidélité de la couche, à 57,3–58,1 dB sur les
activations contre 54,0–54,9 dB pour le vertical. Il prend 0,769–0,796 ms contre 0,627–0,687 ms.

Le test du Winograd vertical dans le lecteur écarte la variante quand sa fusion complète
passe de 18,506 à 18,597 ms. Il la retient dans un autre réglage de la fusion, de 19,368 à
19,079 ms. Les deux passages à ×2 confirment 47,99 i/s après composition. Avec une source
recadencée à 48 i/s, un passage dépasse le pic d'erreur RGB autorisé et garde la tête dense.
Le passage qui retient Winograd confirme 35,74 i/s, dans la plage des témoins denses de
34,63 à 36,06 i/s. Cette variante reste au banc.

Une variante écrit la sortie C192 du FeatureNet directement en NHWC. Les splats la lisent
ainsi et conservent leur disposition de sortie habituelle. La variante reproduit les 405 504 codes testés
dans chacun des vingt cas du microbanc. Sur une source à 48 i/s avec interpolation ×2,
Wayland confirme 38,45 i/s au témoin et 38,86 i/s au candidat. La médiane de la paire native
avec reprise passe de 10,57 à 10,39 ms, son p95 de 11,66 à 11,79 ms. Le p95 du moteur
d'interpolation complet passe de 18,54 à 19,09 ms. Cet A/B ne démontre pas un gain composé
reproductible. La variante reste au banc.

Sur deux convolutions C64 avec poids et activations réels à 960×576, le chargement du halo
peut laisser les 16 octets copiés dans le L1. Avec la géométrie de huit rangées par bloc,
un second relevé passe de 0,384 à 0,377 ms pour la couche avec PReLU et de 0,533 à 0,530 ms
pour la couche résiduelle. Les 35 389 440 codes FP16 sont identiques sur chaque couche,
ainsi que les 609 600 codes sur un recadrage 127×75. Mettre en cache les seules zones de
recouvrement ou rapprocher les tuiles voisines dans la grille donne des temps variables.

Après 48 lancements de chauffe, une capture Nsight Compute R2 par chemin donne les
volumes suivants. `cp.async.ca` peut servir les copies depuis le L1, sur le même ordre
de sommes que `cp.async.cg`. [Référence PTX de NVIDIA](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cp-async).

| Couche | L2, témoin → L1 | DDR, témoin → L1 | Borne des octets et du calcul, témoin → L1 |
| --- | ---: | ---: | ---: |
| C64 avec PReLU | 375,25 → 347,56 Mo | 138,35 → 138,34 Mo | 0,274 → 0,274 ms |
| C64 avec résiduel | 446,33 → 400,47 Mo | 226,59 → 219,29 Mo | 0,450 → 0,435 ms |

Les bornes prennent le maximum entre les octets mesurés à 504 Go/s en DDR et
2,748 To/s en L2, et les 40,77 GFLOP à 160,4 TFLOP/s. Le profil du résiduel dure
1,066 et 1,002 ms. Ces durées profilées appartiennent à deux lancements isolés
et diffèrent du banc itéré ci-dessus. Le tableau ne couvre que ces deux couches.

Pour une pente de PReLU représentable exactement en FP16, le produit de deux demi-flottants
finis tient dans le format FP32 avant son arrondi. Le banc compare les 65 536 motifs pour la
pente 0,204345703125. Le calcul par paires FP16 ne donne aucun écart hors NaN et diffère
sur 2 045 codages NaN. Les deux sorties de convolution réelles gardent leurs bits, avec un
temps plus long sur certaines tuiles. Le chemin de production garde son PReLU et ses copies.

Dans l'anneau de PixelShuffle, les deux phases peuvent écrire par groupes de quatre
canaux, en échangeant des paires FP16 entre voisines du même warp. Le tampon de sortie
de 18 432 octets partagés et les synchronisations entre phases disparaissent. Au banc
avec le vrai GridNet, la queue conserve les 6 635 520 codes RGB à 960×576 et les
6 284 292 codes à 947×553. Ses médianes passent de 1,938 à 1,781 ms et de 1,754 à
1,633 ms respectivement. Le regroupement de deux pixels RGB dans le même MMA réduit
le nombre de produits lancés d'un tiers et conserve aussi ces codes. Son chronomètre
K32 à 960×576 augmente de 1,732 à 1,786 ms sur la queue déjà sans tampon de sortie.
La variante RGB reste au banc.

L'anneau avec écritures directes est retenu par le contrôle de parité intégrale
du lecteur avec une tête FP32 K32 et, dans un essai ciblé, une tête FP16 K64.
Il accepte la précision de la queue choisie au réglage et garde son regroupement K.
Sur la queue FP32, la voie retenue passe de 2,701 à 2,017 ms en direct et de 2,557
à 2,159 ms sous graphe face au dense. Sur la queue FP16, elle passe de 2,613 à
2,026 ms en direct et de 2,647 à 2,007 ms sous graphe. La queue composée est éteinte
pour ces mesures. Le passage FP32 sur une source à 48 i/s en ×2 donne 35,36 i/s
nouvelles confirmées par Wayland, avec 148 retours sur 148 dans la fenêtre centrale.
Le passage FP16 donne 36,56 i/s avec 155 retours sur 155. Ces cadences incluent les
autres étages GMFSS et la composition. Les deux passages sélectionnent des précisions
différentes en tête et servent à vérifier les deux chemins dans le lecteur.

### Lecture des poids des MLP de GMFlow

Lire directement les fragments de poids via le cache retire 96 synchronisations par
bloc dans les cinq MLP rapides au quart. Sur deux entrées réelles des couches B0 et
B1, les 4 423 680 sorties FP16 gardent les mêmes bits. Les gains appariés au banc sont
de 18,3 et 15,0 µs, avec un bruit témoin contre lui-même de 1,4 et 0,5 µs. Au rejeu
chaud de la paire entière, les gains appariés sont de +0,053, −0,274 et +0,467 ms sur
trois triplets. Les neuf tenseurs de sortie sont identiques en reprise et à froid,
mais le gain ne se reproduit pas sur toutes les scènes. Sur le MLP FP32 B5, les
sorties FP16 sont également identiques et le gain apparié de 13 µs reste dans le
bruit du témoin de 24 µs. Les deux variantes restent au banc.

Un tampon double qui publie les poids par trois étapes est également exact après
avoir attendu la copie du résiduel avant sa première lecture. Il ramène les barrières
de 96 à 64 par bloc, avec 48 Kio partagés au lieu de 40 et deux blocs résidents par SM.
Sur B0 et B1, les médianes appariées se dégradent de 2,5 et 1,1 µs. Le MLP garde
ses chargements actuels.

### Réemploi de l'auto-attention de GMFlow au huitième

Au premier bloc du 1/8, l'auto-attention d'une image dépend uniquement de
ses jetons et de leur position. La variante garde la sortie B et la réemploie
comme A lorsque le squelette confirme la continuité sur le même flux CUDA.
Elle copie 540 Kio et lance les projections et l'attention pour le nouveau B.
Les neuf tenseurs de la paire restent identiques sur trois triplets, y compris
après interruption et après rejet d'un appel.

Le banc isolé prépare les mêmes jetons hors mesure et compare aussi le témoin
à lui-même. Après avoir ordonné l'envoi hôte et la préparation sur le même
flux, les trois extraits retrouvent les mêmes 552 960 codes sur douze
transitions. Les gains appariés sont de 15,86, 17,30 et 12,75 µs, pour un bruit
témoin de 5,11, 0,75 et 0,63 µs. Une bascule d'emplacements sans copie
gagne 14,02, 10,61 et 14,13 µs face au calcul complet. Elle nécessiterait
de rétablir l'ordre du lot avant la corrélation globale. Le temps de la paire
entière reste trop variable pour attribuer un gain au lecteur.

En lecture sur la source 1080p à 48 i/s, GMFSS ×2 avec la voie optique CUDA
rapide et les projections directes garde une cadence centrale Wayland de
36,533 et 37,011 i/s au témoin, puis 37,011 et 33,526 i/s avec le réemploi.
Les quatre p95 entre images nouvelles restent à 42,43 ms. Côté CUDA, les
médianes de la paire avec reprise de A passent de 10,362–10,516 à
9,955–10,444 ms. La fusion GridNet, identique dans les deux variantes,
varie elle aussi de 16,389 à 18,410 ms. Les réglages de précision de MetricNet
et de la queue GridNet ainsi que la géométrie de l'anneau varient au
chargement. Le réemploi d'auto-attention reste au banc.

Sur les convolutions d'agrandissement convexe, deux cases partagées
avec permutation XOR ramènent les barrières de 19 à 11 par bloc. Les
mêmes fragments MMA FP32 donnent les mêmes codes FP16 sur deux entrées
réelles de 120×72 et une forme de 47×29. La meilleure résidence passe
de trois à quatre blocs par SM sur Ada. Les médianes candidates restent
entre 167 et 179 µs pour des témoins appariés entre 165 et 175 µs.
Le lecteur garde le chargement actuel.

Le remplacement de la GELU du MLP par une table de 128 Kio retrouve les
mêmes valeurs pour tous les codes FP16 et les mêmes sorties sur deux
états réels. Au banc Ada, les deux médianes par couche augmentent de
226 à 456 µs et de 230 à 379 µs. Les lectures du tableau ne compensent
pas les instructions élémentaires retirées. Cette variante reste au banc.

### Projections directes dans GridNet

L'option « Projections GMFSS directes (essai) » dans Interpolation > Avancé, ou
`--debug --gmfss-direct-splats`, demande l'écriture des six projections de caractéristiques
directement par groupes de huit canaux. Elle est décochée par défaut. La voie se limite à Ada lorsque
les entrées de la fusion sont à 960×576. Le contrôle de qualité et de temps de la fusion reste actif.
Si la fusion avec ce rangement est écartée au chargement, le lecteur essaie la disposition normale.

Sur quatre passages en fenêtre Wayland du même extrait 1080p, GMFSS seul et ×2, les deux témoins
mesurent 19,57 et 20,02 ms en médiane pour la fusion, contre 18,28 et 17,82 ms pour la voie directe.
En additionnant les médianes de projection et de fusion, les passages vont de 21,08 et 21,53 ms à
20,12 et 19,42 ms. Le p95 du rôle interpolation passe de 20,67–21,21 à 18,91–19,63 ms, avec une
médiane qui augmente de 14,46–14,61 à 15,40–15,80 ms. La cadence confirmée reste à 47,91–48,00 i/s
avec ou sans le rangement direct, pour une source à 23,976 i/s doublée. Le réglage au chargement
choisit aussi la précision de la tête. Les deux passages ayant retenu le même réglage de précision
donnent 62,5 dB face à TensorRT.

Sur Re:Zero en 1080p vers 4K, `python tools/bench/gmfss_budget_resume.py lecture.gpu.tsv --key-span --extra-key-ms 2`
propose `--gmfss-budget=24,43` à partir des durées par étage relevées avec la sortie RGB directe. Le premier
coût couvre les caractéristiques et les flots d'une paire froide. Le second couvre chaque instant GMFSS,
son agrandissement et une provision de 2 ms pour les autres opérations de la clé. Les voies se recouvrent
en lecture. La somme des p95 sert à essayer un budget avec les mêmes réglages et à mesurer ensuite la
cadence réelle.

En GMFSS seul à facteur fixe, le témoin 1080p ×2 sans SPAN a produit 124 fusions et repris 36 précalculs
dont tous les instants étaient déjà tardifs à l'arrivée de la paire. La garde qui attend que le PTS de B
soit dépassé évite ces précalculs dans le test d'horloge. Elle n'en évite aucun dans cet extrait. L'essai
`KIRARI_AB_GMFSS_AHEAD_DEADLINE=1` rejoue à la place la grille fixe de la prochaine paire et applique le
même horizon de présentation que la lecture. Sur le même passage de 7 s, 28 avances évitées, une seule
reprise tardive et 138 fusions. La fusion reste possible à la demande après un recalage d'horloge.
Le contrôle du binaire final avec l'option activée a évité 25 avances, repris une avance tardive et
rendu 137 fusions.

Le garde-fou de la grille fixe est désormais appliqué sans option expérimentale. Il ne modifie ni les
instants demandés ni les calculs de GMFSS : une paire dont tous les intermédiaires sont déjà hors
échéance n'est pas anticipée mais reste calculable à la demande si l'horloge se recale. En Instantané,
le lecteur attend déjà la décision sur l'instant avant de lancer la fusion ; ce garde-fou n'y change rien.

Dans un A/B/B/A Wayland sur une source 48 i/s interpolée à ×2, la garde avec prévision a éliminé
29–36 reprises tardives et ramené le p95 des intervalles d'affichage de 66,7–71,5 à 54,6 ms. La
cadence des images nouvelles est passée de 28,8–29,8 à 27,7–28,3 i/s. Le résultat dépend de la
marge retenue et de la cadence de la source. À 24 i/s, les passages avec une période de marge
donnent 24,3–25,6 nouvelles images/s contre 25,4–25,5 pour le témoin. La garde avec prévision reste
réservée au banc.

Une ablation sur la paire réelle à 960,40 s remplace tour à tour les sorties CUDA intermédiaires par celles
de l'ONNX. Témoin à 34,84 dB en fusion. Remplacer le CNN donne 43,54 dB, remplacer la propagation au huitième
47,25 dB, les deux ensemble 55,07 dB. Rétablir les frontières FP16 de l'attention et du MLP attestées par
les couches TensorRT aide sur certaines paires. Forcer les arrondis FP16 du softmax global en deux passes
n'améliore pas ce cas. Les chiffres ne suffisent pas à qualifier le flot complet.

## 1. Ce qui est fait

### Les PR

| PR | Contenu | État |
|---|---|---|
| #870 | Étape 1 : le tri des paires dans l'étage GMFSS (`--pair-triage` : dessins tenus, paires impossibles, panoramiques purs) | fusionnée |
| #872 | Étape 2 : les lectures des splats sur la bibliothèque de warp | fusionnée |
| #902 | Étape 3 : le GridNet de la fusion par nos noyaux (`--gmfss-native`) | fusionnée |
| #923 | Étape 4 : FeatureNet et MetricNet de la paire par nos noyaux | fusionnée |
| #927 | Étape 5 : GMFSS union de retour au menu, derrière le natif | fusionnée |
| #930 | GMFlow natif, PR 1 : étude et squelette CNN (pas encore branché) | fusionnée |
| #931 | Commandes de la séance PC | fusionnée |
| #950 | La fusion se coupe sur les deux exports (IFNet d'union et de RIFE 4.26), recherche des graphes élargie | fusionnée |
| #959 | Le natif par défaut ; mélange par morceau et réglage des formes par couche ; plages NVTX ; une paire périmée cède à l'autre paire du dossier, dans les deux sens ; GMFlow natif, attention (PR 2) et MLP (PR 3), pas encore branchés ; ce bilan | ouverte : fusion après une CI verte sur sa tête et l'étape 0 de la séance PC |

### Les mesures du PC

Mesures faites sur la RTX 4070 Ti, sur un extrait de Re:Zero. Réglages : GMFSS union seul, SPAN derrière, plans
de la paire à 1920×1152 (lecture en 1080p), paire au demi-flot.

| Mesure | TensorRT | Natif | Écart |
|---|---|---|---|
| Une passe de la paire (essai au chargement) | 22,55 ms | **19,75 ms** (f16) | −12 %, 64,8 dB au pire contre TensorRT |
| Une passe de la fusion (essai au chargement) | 25,57 ms | **21,90 ms** (f16) | −14 %, 62,3 dB au pire contre TensorRT |
| Paire et fusion par image interpolée, en lecture (30 s, ×2, SPAN FP8) | 48,0 ms | **41,6 ms** | −13 % |
| Splats d'un instant (huit), en lecture | | 7,14 ms | |
| Export sans perte de 5 s, ×2, natif contre TensorRT | | **63,15 dB** en moyenne, 57,84 au pire | 50 dB visés |

En lecture, par `kirari compare`, avec TensorRT en A et le natif en B :
- en ×2, la cadence tient des deux côtés : 1,1 % et 1,4 % d'images perdues ;
- en ×3, elle ne tient ni d'un côté ni de l'autre : 35,6 % et 28,4 % perdues ;
- en ×2 avec le tri des paires, 0,7 % perdues des deux côtés.

En 1080p avec SPAN, GMFSS n'a pris que 180 des 671 paires fortes. RIFE a gardé les 491 autres, faute de temps.

À la première ouverture, la construction prend 149 s pour la paire, 180 s pour la fusion entière et 54,6 s pour la
fusion coupée, où l'IFNet reste seul sous TensorRT.

TensorRT FP16 lui-même n'est qu'à 67,7 dB du natif f32 sur la paire, et à 65,3 dB sur la fusion. Les écarts contre
TensorRT mêlent donc deux arrondis.

### Étape 0 de la séance PC, sur `e5f56f69` (mélange, réglage par couche et forme en flux)

| Unité | TensorRT | Natif retenu | dB contre TensorRT | Chargement |
|---|---|---|---|---|
| Paire (demi-flot) | 22,48 ms | **19,73 ms** | 64,8 | réglage 2,0 s, essai 11,3 s |
| Fusion | 25,83 ms | **21,63 ms** | 62,5 | zone de 337 Mio |

- 0 forme écartée : chaque forme candidate a rendu la sortie de la référence.
- Temps seuls des morceaux en f16 : FeatureNet 4,93 ms, MetricNet 1,45 ms ; GridNet ligne 0 5,90 ms, ligne 1
  5,76 ms, ligne 2 2,71 ms, queue 2,41 ms.
- La forme en flux n'est retenue qu'en sommes mixtes : en f16, le réglage garde la tuile.
- Les temps d'une passe sont ceux d'avant le mélange et le réglage (19,75 et 21,90 ms) : sur cette séance, ni
  l'un ni l'autre ne fait gagner de temps. L'écart au plafond reste à expliquer par le profil Nsight (étape 1,
  après la release). La ligne 0 seule, 5,90 ms, est au-dessus du plafond de 3,9 ms.

### Ce qui marche par défaut

- **Sur main** : GMFSS union est au menu derrière `--gmfss-native`. La paire au demi-flot
  (`gmfss_fortuna_union_s05_pair.onnx`) est prise par défaut quand elle est là.
- **Avec #959** :
  - le natif devient le défaut. La paire et la fusion ont chacune leur essai au chargement, et TensorRT reprend
    l'unité qui perd. `--no-gmfss-native` laisse tout GMFSS à TensorRT et le retire du menu ;
  - l'essai coupe chaque réseau en morceaux et règle la forme de chaque convolution au banc ;
  - une paire périmée, d'avant le format 2, cède à l'autre paire du dossier, avec un avertissement au journal.
    C'était le cas du PC : sa paire au flot entier est périmée, celle au demi-flot est à jour.

## 2. La recherche : pistes essayées, gardées ou écartées

| Piste | Verdict | Pourquoi |
|---|---|---|
| GridNet de la fusion par nos noyaux | **gardé**, f16 | −14 % contre TensorRT à 62,3 dB, mesuré au PC |
| FeatureNet et MetricNet par nos noyaux | **gardé**, f16 | −12 % sur la paire à 64,8 dB, mesuré au PC |
| Demi-flot (paire `s05`) | **gardé par défaut** | Paire environ −65 %, GMFSS environ −40 % en tout. Dans l'ancien lecteur, il coûtait 0,5 dB. Au flot entier, même ×2 en 720p ne tient pas. |
| FP8 de la paire (TensorRT, hors squelette de GMFlow) | **retiré** le 30/10 | 46,9 dB sur les paires de test, mais une très mauvaise image dans les gros mouvements, que ces paires ne couvraient pas |
| FP8 de la fusion | **écarté** | 36,9 dB sur un cas de mouvement fort |
| GMFlow en E4M3 (émulé) | **écarté** | 35,1 dB au pire sur l'image : chaque famille de GEMM seule en E4M3 coûte déjà 10 à 25 dB |
| Mélange par morceau (`native_mix.h` ; le RIFE natif a pris son propre choix, `rife_mix_choice.h`) | **dans #959**, jamais lancé sur une carte | En émulation, tous les crans tiennent 45 dB de loin. Fusion : f16 partout 66,5 dB, tête f32 72,8, mixtes 76,2. Paire : 65,2 à 72,0. Le choix se fera donc sur les temps. TensorRT ne peut pas servir un seul morceau, car la paire et la fusion sont chacune un seul moteur. |
| Formes réglées par couche | **dans #959** | Attendu sans mesure : 1,5 à 3 ms de moins sur la fusion, 0,3 à 1 ms sur la paire |
| GMFlow par nos noyaux | **en cours** | La PR 1 est fusionnée. Les PR 2 (attention fondue) et 3 (MLP fondu) sont écrites, auditées et dans #959 avec leurs bancs, sans être branchées. En émulation, l'image gagne 9,6 dB sur le graphe actuel, parce que le flot reste en f32. La vitesse n'est pas prouvée : le banc du PC décide de la suite. |
| IFNet de la fusion | **reste sous TensorRT** | Plafond 0,4 ms : rien à gagner en vitesse. La coupe accepte les deux exports. |
| Tri des paires (`--pair-triage --scene-map`) | **gardé** | 0,7 % d'images perdues en ×2 |
| Forme en flux du GridNet (chargement en double tampon) | **dans #959**, candidate du réglage | Écrite et vérifiée au bit près sur l'hôte ; gardée par le banc du chargement seulement si elle est plus rapide. Prévu : fusion de 21,9 vers 19,1 à 19,6 ms. |
| Bloc résiduel fondu de la ligne 0 | **écarté** pour l'instant | 0,5 ms au mieux, une perte au pire : le halo refait la première convolution 1,4 à 1,6 fois et la mémoire partagée ne laisse qu'un bloc par multiprocesseur |

## 3. Plafonds, et au-delà

### 3.1 Le plafond de chaque morceau en 1080p

Calcul fait sur processeur par `tools/gmfss/plafond_gmfss.py`, à partir des graphes de l'export d'origine. Les
formes sont celles d'une lecture en 1080p : plans 1920×1152, paire au demi-flot.

Hypothèses :
- débits de la 4070 Ti, avec 60 SM à 2,61 GHz :
  - 160 Tflop/s en sommes f16 ;
  - 80 Tflop/s en sommes f32 ;
  - 321 Tflop/s en FP8 ;
- bande passante de 504 Go/s ;
- chaque couche lit son entrée une fois, écrit sa sortie une fois et lit ses poids, en f16. PReLU, additions et
  PixelShuffle sont fondus ;
- le plafond d'une couche est le plus lent du calcul et des octets. Celui d'un morceau est la somme de ses couches.

| Morceau | Gflop | Mo minimaux | Plafond f16 | Plafond FP8 | Mesuré |
|---|---|---|---|---|---|
| Paire : FeatureNet (1152×1920) | 284 | 959 | 2,3 ms | 1,9 ms | |
| Paire : MetricNet (1152×1920) | 133 | 584 | 1,2 ms | 1,2 ms | |
| Paire : GMFlow, demi-flot (288×480) | 363 | 3 283 | 2,3 à 6,6 ms | (exclu) | probablement 12 à 15 ms (déduit, pas mesuré) |
| **Paire entière** | **780** | | **5,7 à 10,1 ms** | | **19,75 ms** |
| Fusion : IFNet (576×960) | 44 | 171 | 0,4 ms | 0,3 ms | |
| Fusion : GridNet (576×960, sortie 1152×1920) | 1 560 | 3 987 | 10,9 ms | 8,2 ms | environ 20 ms |
| **Fusion entière** | **1 604** | | **11,2 ms** | **8,5 ms** | **21,90 ms** |
| Splats d'un instant (estimés à la main, voir plus bas) | | environ 1 500 | environ 3 ms | | **7,14 ms** |

Notes sur le tableau :
- **GMFlow** : le plafond est une fourchette.
  - 2,3 ms si l'attention est fondue, c'est-à-dire que ses scores ne quittent pas la puce.
  - 6,6 ms si chaque produit de matrices écrit sa sortie en mémoire.
- **Splats** : le calcul est fait pour ce bilan. Il compte les deux côtés, l'image et les caractéristiques de 64,
  128 et 192 canaux à 576×960, 288×480 et 144×240. Chaque source est lue une fois en f16, les sommes f32 sont
  écrites puis relues une fois, et la sortie f16 est écrite une fois.

**Où va le temps aujourd'hui** (hypothèses ; le profil Nsight de la séance les tranchera) :
- **Fusion, deux fois son plafond.** `conv_kernel` ne recouvre pas son propre chargement : il charge une tranche
  par `cp.async`, l'attend, puis calcule. Le calcul (9,7 ms) et les octets (7,9 ms) s'additionnent alors en
  17,6 ms, près des quelque 20 ms du GridNet. Les convolutions de la ligne 0 (64 canaux à 960×576) sont à
  l'équilibre : 0,255 ms de calcul contre 0,28 ms d'octets. Elles coûtent 0,28 ms recouvertes, 0,54 ms l'un
  après l'autre. Onze d'entre elles sont des 3×3 de 64 vers 64 au pas 1, dont six lisent un résiduel : comptés,
  ces résiduels mettent le plafond de la ligne 0 à 3,9 ms et celui de la fusion vers 12 ms plutôt que 11,2.
- **Paire, deux à trois fois et demie son plafond.** FeatureNet et MetricNet natifs ont un plafond de 3,5 ms à eux
  deux. Le reste est GMFlow sous TensorRT. L'étude de GMFlow déduit 6 à 7 ms en travail 720p au demi-flot, soit
  environ 13 à 15 ms en 1080p.
- **Splats, 2,4 fois leur plafond.** Les sommes f32 font l'aller-retour en mémoire. Les entrées en plans du GridNet
  ajoutent deux copies.

### 3.2 Le budget du temps réel, corrigé

À 23,976 i/s, une période source dure 41,7 ms. Elle paie :
- la paire, une fois ;
- pour chaque image que GMFSS crée : ses splats, sa fusion et **une passe de SPAN**. GMFSS crée son image avant
  SPAN. Seuls RIFE et DistilDRBA savent warper après SPAN (en Auto au-dessus de 1080p ou dès ×3), GMFSS ne le
  peut pas ;
- le SPAN de l'image source ;
- environ 2 ms pour le reste de la chaîne : grade, présentation, mesures. C'est à lire au profil.

**Correction.** `gmfss-natif.md` disait que la porte du ×2 en 1080p laissait « environ 28 ms » à la paire et à la
fusion. Ce compte ne prenait qu'un SPAN par période source et oubliait les splats. Le budget réel est le suivant :
- **avec le SPAN d'aujourd'hui** (b8f64 natif au cran Équilibre, environ 11 ms par image 1080p vers 4K) :
  41,7 − 2 × 11 − 7,1 − 2, soit
  environ **10,6 ms** pour la paire et la fusion, quand chaque paire passe par GMFSS. C'est sous la somme de leurs
  plafonds f16, 17 à 21 ms ;
- **avec un SPAN à 6 ms** (le modèle plus léger b5f48 fait 6,2 ms chez AnimeJaNai ; le lecteur ne l'a pas
  mesuré) : il reste environ 20,6 ms, à portée des plafonds.

**Vérification sur la mesure du PC.** Avec SPAN FP8 à 14,5 ms par image :
- le modèle donne environ 80 ms pour une paire prise par GMFSS ;
- il donne environ 20 ms pour une paire laissée à RIFE, en supposant 4 ms pour RIFE lui-même ;
- le crédit de temps ne peut donc donner à GMFSS qu'au plus 36 % environ des paires fortes.

Le PC en a donné 27 % (180 sur 671). C'est cohérent avec un crédit prudent.

### 3.3 Ce que donne chaque palier

Le tableau donne le coût d'une période source quand **chaque** paire passe par GMFSS seul. C'est le pire cas, celui
de l'extrait de Re:Zero : 671 paires fortes sur environ 720. Une cadence tient si le coût reste sous 41,7 ms. Une
entrée en gras tient. Les images par seconde montrées sont 48 en ×2, 72 en ×3, 96 en ×4 et 120 en ×5.

Coût d'une période source, en ms :

| Sortie, SPAN | Palier | ×2 | ×3 | ×4 | ×5 |
|---|---|---|---|---|---|
| 1080p vers 4K, SPAN d'aujourd'hui (11 ms) | aujourd'hui | 72,7 | 112,7 | | |
| | plafonds f16 de GMFSS | 46,1 | 71,3 | | |
| | au-delà | **37,0** | 55,3 | | |
| 1080p vers 4K, SPAN à 6 ms | aujourd'hui | 62,7 | 97,7 | | |
| | plafonds f16 de GMFSS | **36,1** | 56,3 | | |
| | au-delà | **27,0** | **40,3** | 53,6 | |
| Travail 720p vers 1440p, SPAN d'aujourd'hui (4,9 ms) | aujourd'hui | **33,4** | 51,2 | | |
| | plafonds f16 de GMFSS | **21,6** | **32,8** | 44,0 | |
| | au-delà | | **25,7** | **33,8** | 42,0, à la limite |

Les trois paliers :
- **Aujourd'hui** : les mesures du PC. Paire 19,7 ms, splats 7,1 ms, fusion 21,9 ms.
- **Plafonds f16 de GMFSS** : paire 7,9 ms (le milieu de sa fourchette), splats 3 ms, fusion 11,2 ms.
- **Au-delà** :
  - paire 5,7 ms, avec l'attention de GMFlow fondue, toujours en f16 ;
  - splats 1,5 ms, avec la normalisation fondue dans le GridNet ;
  - fusion 5,8 ms, en FP8 avec des couches fondues : le plafond du calcul seul en FP8 est de 4,9 ms pour le
    GridNet.

Le travail 720p met tout à l'échelle de ses pixels, soit 0,444 fois ceux du 1080p. SPAN y vaut le même rapport.

Ce qu'on en tire :
- **En 1080p vers 4K avec le SPAN d'aujourd'hui, le mur est SPAN.** En ×2, deux passes prennent 22 ms sur 41,7. Aux
  plafonds f16, GMFSS seul ne tient pas le ×2 sur chaque paire. Il faut :
  - soit les leviers au-delà du plafond ;
  - soit un SPAN plus léger ;
  - soit laisser le tri et le crédit lui donner les paires fortes que le temps permet, ce que fait déjà le lecteur.
- **En ×3 et plus, la voie est le mélange :**
  - une clé GMFSS au milieu de la paire, passée une fois par SPAN ;
  - RIFE warpe les autres instants après SPAN, pour environ 0,4 ms par warp ;
  - le coût reste alors proche de celui du ×2 de GMFSS seul.
- **En travail 720p** :
  - le ×2 tient déjà sur chaque paire, au modèle ;
  - le ×3 tient aux plafonds f16 ;
  - le ×4 tient au-delà.

  La séance PC (étape 2) mesure le ×2 et le ×3 d'aujourd'hui, en 1080p comme en 720p.

### 3.4 Les leviers au-delà du plafond

Le plafond par couche suppose que chaque couche lit et écrit la mémoire. On peut aller plus bas de quatre façons :
- garder les tenseurs sur la puce d'une couche à l'autre ;
- faire moins de multiplications (Winograd, creux 2:4) ;
- passer en FP8 ;
- faire travailler GMFlow plus bas.

| Levier | Morceau | Gain attendu | Risque | Où |
|---|---|---|---|---|
| Forme en flux : un bloc descend une colonne, l'entrée dans un anneau de 10 lignes, la bande suivante en vol pendant les mma | GridNet, ligne 0 | ligne 0 de 6,7 vers 3,9 à 4,5 ms ; fusion de 21,9 vers 19,1 à 19,6 ms (modèle) | faible : le banc ne la garde que plus rapide et juste ; occupation de 8 warps, sm_75 sans doute perdant | **écrite, dans #959** ; temps au PC |
| Bloc résiduel fondu par tuiles (conv, PReLU, conv, addition), comme SPAN natif | GridNet, ligne 0 | 0,28 ms d'octets épargnés par bloc, mais le halo refait la première convolution 1,4 à 1,6 fois : +0,5 ms au mieux pour les trois blocs, une perte à 65 % des tensor cores | moyen à élevé : 70 à 99 Ko de mémoire partagée, un bloc par multiprocesseur, rien sur sm_75 | **écarté** ; à rouvrir si Nsight Compute montre le flux à 88 % de la bande avec des tensor cores sous 60 % |
| Queue fondue : la convolution du PixelShuffle écrit en sortie de phases et `conv_last` lit sa tuile sur la puce | GridNet, queue | fusion complète : le halo refait 20 à 40 % des 163 Gflop de la convolution du PixelShuffle, et une tuile utile ne tient pas en mémoire partagée ; ne fondre que le PixelShuffle et `conv_last` : 0,1 à 0,6 ms au mieux | moyen | **à écarter** (calcul non fini, en pause) |
| Couches enchaînées par bandes dans le L2 (48 Mo) | GridNet | plafond du calcul seul : 9,7 ms au lieu de 10,9 ; plus au réel, où la ligne 0 ne recouvre pas ses octets | moyen à élevé : ordre des bandes, halo qui grandit | cloud, après le double tampon |
| Winograd F(2,3) sur les couches limitées par le calcul (surtout les lignes 1 et 2 et la convolution du PixelShuffle : 6,3 ms au plafond) | GridNet | plafond du GridNet de 11,65 à 8,97 ms en F(2×2), 8,71 en F(4×4) (`plafond_leviers.py`). La ligne 0, limitée par les octets, reste vers 3,8 ms. | moyen : sur une couche 64 → 64 aux poids aléatoires, F(2×2) perd 0 à 2 dB face au direct f16, F(4×4) environ 14 dB | émulation sur le vrai réseau écrite, **pas lancée** (en pause) |
| FP8 (E4M3) dans le GridNet, ligne par ligne | GridNet | plafond du GridNet de 11,65 à 8,79 ms ; 5,82 ms avec les activations stockées en FP8 | **élevé** : le FP8 de GMFSS a été retiré pour les gros mouvements ; une couche seule tombe vers 43 dB ; la 4070 Ti ne double son débit FP8 qu'en sommes f16, qui débordent si les échelles servent toute la plage E4M3 | émulation écrite, **pas lancée** (en pause) ; lignes 1 et 2 d'abord, la queue en f16 |
| Attention fenêtrée fondue (PR 2) et MLP fondu (PR 3) de GMFlow | paire | GMFlow de 6,6 à 2,3 ms au plafond. Modèle : environ 9 ms natif contre 13 à 15 sous TensorRT en 1080p. | moyen : vitesse non prouvée, Myelin fond peut-être déjà l'attention | cloud, en cours (`gmflow-attn-mlp`) ; banc au PC |
| Sommes f16 dans GMFlow | paire | débit doublé sur les GEMM ; −5 dB sur l'image, encore au-dessus du graphe actuel | moyen : débordement, il faut un garde-fou | après les PR 4 à 6 de GMFlow |
| Flot au quart (GMFlow sur 144×240 en 1080p) | paire | GMFlow divisé par environ 4 | **élevé** : le demi-flot coûtait déjà 0,5 dB | émulation d'abord, sur de gros mouvements |
| Splats par étapes dans le L2 : les sommes f32 des huit splats (environ 500 Mo en 1080p) en étapes qui tiennent dans la moitié du L2 | splats | de 7,14 à environ 2 à 3 ms par instant (modèle) ; zone des sommes de 501 à 24 Mio | faible à moyen : que les sommes restent dans le L2 d'un lancement à l'autre | **écrit, pas lancé sur une carte** (en pause, patch rangé) |
| Entrées du GridNet lues par pixel (mode « plans » des convolutions de tête) | splats et fusion | environ −1,0 ms, une recopie de 506 Mo en moins | moyen : un champ ajouté à `Params`, les noyaux RIFE à vérifier au SASS | à faire (en pause) |
| Creux 2:4 (sparsity) | GridNet | ×2 sur les couches limitées par le calcul, environ −3 ms | **élevé** : demande un réentraînement et une requalification | déconseillé pour l'instant |
| IFNet par les noyaux du RIFE natif | fusion | temps : presque rien ; construction : −54,6 s | faible | cloud, facultatif |
| Hors GMFSS : un SPAN plus léger pour l'image créée | chaîne | 5 ms par image créée, avec un SPAN à 6 ms au lieu de 11 | qualité de SPAN | fil SPAN |

Ce que ces leviers donnent ensemble, d'après le tableau 3.3 :

| Sortie | GMFSS seul aujourd'hui | Aux plafonds f16 | Au-delà |
|---|---|---|---|
| **1080p vers 4K** | ×2 au crédit, environ 27 % des paires fortes | ×2 avec un SPAN à 6 ms | ×2 avec le SPAN d'aujourd'hui ; ×3 avec un SPAN à 6 ms |
| **Travail 720p** | ×2 | ×3 | ×4 ; ×5 à la limite |

Avec le mélange, une clé GMFSS par paire et RIFE pour les autres instants, chaque case gagne un ou deux paliers :
le coût reste à peu près celui du ×2 de GMFSS seul, plus les flots et les warps de RIFE.

## 4. Ce qui reste, dans l'ordre

### Dans le cloud, maintenant

1. Ce bilan, relu et fusionné. Il voyage avec #959 et corrige le budget de `gmfss-natif.md`.
2. GridNet : la forme en flux est faite et dans #959. Ensuite, par ordre de gain : la queue fondue, la
   normalisation des splats dans la lecture du GridNet, puis les couches enchaînées par bandes dans le L2 ; les
   lignes 1 et 2, limitées par le calcul, attendent l'émulation de Winograd et du FP8.
3. GMFlow : les PR 2 et 3 sont dans #959, auditées, avec leurs bancs. La suite attend le banc du PC (règle
   ci-dessous). Si elle continue :
   - PR 4 : appariement global et propagation globale au 1/8 ;
   - la position sinus, calculée au chargement ;
   - PR 5 : le chemin du 1/4 (déformation, transformeur, appariement local, propagation, agrandissement convexe) ;
   - l'assemblage en un `GmflowNet` (un espace de travail, un graphe CUDA par forme), le partage des clés entre
     blocs pour les petites grilles du 1/8, les sommes f16 sous la porte de qualité ;
   - la préparation de l'entrée du MetricNet en natif, pour sortir TensorRT de la paire ;
   - le branchement dans `GmfssPairEngine`, avec un essai au chargement contre TensorRT, coupé par défaut
     jusqu'à la mesure.

   Gain attendu en 1080p au demi-flot : GMFlow natif vers 9 ms en sommes f32 (6,5 à 7 ms en f16) contre 13 à 15 ms
   déduits pour TensorRT, soit 4 à 8 ms de moins par paire.
4. Nouveaux leviers de ce bilan :
   - la queue fondue ;
   - la normalisation des splats fondue dans le GridNet.
5. Émulations, avant d'écrire du code :
   - le FP8 du GridNet ligne par ligne, sur de vraies paires à mouvement fort ;
   - le flot au quart ;
   - l'erreur de Winograd F(2,3) en f16.
6. Facultatif : l'IFNet par les noyaux du RIFE natif, pour retirer la construction TensorRT de la fusion.

### En pause (19 novembre 2026, au soir)

Tatoub a mis GMFSS de côté une fois #959 fusionné. Ce qui était en cours :

| Levier | État | Chiffres | Où le reprendre |
|---|---|---|---|
| Splats par étapes dans le L2 | écrit et commité (branche locale `gridnet-plafond`, `c0c57845`), jamais lancé sur une carte. Le calendrier est dans `gmfss_splat_plan.h` ; le budget vient de `cudaDevAttrL2CacheSize` (32 Mio au moins, sinon le passage unique d'avant). Compile en sm_75, 86, 89 et 120 sous CUDA 13.4 et 13.5, sans débordement ; le test hôte rejoue les étapes au bit près contre le passage unique et `kernels/ref`. Le test GPU `gmfss_splat_steps_test.cpp` (backend_tensorrt) est écrit, pas lancé | 28 étapes, 84 lancements par instant en 1080p ; mémoire vive de 2,5 à 0,5 Go ; reste surtout la boucle CAS des atomiques en mémoire partagée (environ 0,6 ms) | le patch `chantier-natif/en-pause/gridnet-plafond/` du dossier partagé |
| Entrées du GridNet par pixel | examiné, pas écrit. Deux voies : le contrat étage, backend, moteur (jugé fragile), ou un mode « plans » dans les convolutions de tête (un champ en fin de `Params`) | environ −1,0 ms | à écrire |
| Lignes 1 et 2 du GridNet vers 60 % du pic | analyse SASS commencée sur sm_89 : `conv_kernel<64,64,3,1,2,f16>` tient en 192 registres, sa boucle des prises paraît propre (128 HMMA pour 16 LDSM et 20 LDG). La cause de l'écart demande Nsight Compute | — | au PC, `ncu --section SpeedOfLight,WarpStateStats` sur `conv_kernel` |
| Queue fondue | à écarter (tableau 3.4), calcul à écrire au propre | 0,1 à 0,6 ms au mieux | — |
| Winograd et FP8 du GridNet | émulation écrite (`tools/gmfss/emul_gridnet_leviers.py`, avec `plafond_leviers.py` et `resultats-leviers/`). Seules les bases sont mesurées, sur six paires de Re:Zero (1024×576, GridNet à la moitié, t = 0,5 ; quatre paires voisines jusqu'à 433 px de mouvement, deux mouvements de caméra synthétiques de 96 px) : natif f32 à 78,8 dB au pire contre ORT FP32, natif f16 à 66,8 dB au pire. Aucune variante de Winograd ni de FP8 lancée : environ 2 h de processeur pour 60 variantes | plafonds en partie 3.4 | `python3 -I tools/gmfss/emul_gridnet_leviers.py PAIRE FUSION --video rezero-s4e18-1710.mkv --work DOSSIER --levier winograd`, puis `--levier fp8` |
| Attention fondue de GMFlow, au-delà des PR 2 et 3 | pas commencée : la suite (PR 4 et 5) attend le banc du PC | — | règle de décision ci-dessous |

Ordre de reprise :
1. Au PC : le test `[gmfss]` de backend_tensorrt avec le patch des splats, puis la plage `gmfss.splats` de Nsight
   Systems contre 7,14 ms ; les bancs de GMFlow (étape 4 ci-dessous) et Nsight Compute sur les lignes 1 et 2.
2. Dans le cloud : l'émulation de Winograd puis du FP8 (les variantes, une par morceau puis en mélange) ; les
   entrées du GridNet par pixel par le mode « plans », avec le contrôle du SASS des noyaux RIFE.
3. Les lignes 1 et 2 d'après Nsight Compute ; la queue écrite comme écartée dans `gmfss-natif.md`.

### Sur le PC, en dernier, une seule séance

**Avant la première release, l'étape 0 seulement** (l'essai au chargement, court) : elle décide de la fusion de
#959. Tout ce qui suit l'étape 0 vient après la release. Ce qui n'a pas passé sa porte reste éteint par défaut :
la paire et la fusion natives ont chacune leur essai au chargement (TensorRT reprend l'unité qui perd), la forme
en flux n'est gardée que si le banc du chargement la trouve plus rapide et juste, et GMFlow natif n'est pas
branché.

À la tête de #959 (branche `claude/project-thread-1t05iy`), avec le binaire de lecture CUDA, pas `linux-prefix` en
Debug :

```sh
git fetch origin claude/project-thread-1t05iy && git checkout --detach FETCH_HEAD
cmake --preset linux-prefix-cuda-release && cmake --build --preset linux-prefix-cuda-release
G="--gmfss-dir $HOME/ajp/models/rife"   # <extrait> : l'extrait habituel de Re:Zero

# 0. Essai au chargement en 1080p (la première ouverture construit les moteurs).
kirari --debug play --motion=gmfss --rife=2 --start=960 $G <extrait> 2>&1 | grep -i "gmfss natif"

# 1. Profil Nsight Systems en 1080p ×2 : le temps de chaque plage gmfss.* et les 15 noyaux les plus lourds.
nsys profile -o gmfss --trace=cuda,nvtx --cuda-graph-trace=node --delay=20 --duration=30 \
  kirari --debug play --motion=gmfss --rife=2 --start=960 $G <extrait>
nsys stats -r nvtx_kern_sum,cuda_gpu_kern_sum gmfss.nsys-rep

# 2. Portes du temps réel : 1080p puis travail 720p, ×2 puis ×3, sans (A) puis avec (B) le tri des paires.
for w in "" "--work-height=720"; do for x in 2 3; do
  kirari compare <extrait> --a="--motion=gmfss --rife=$x --start=960 $G $w" \
    --b="--motion=gmfss --rife=$x --start=960 $G $w --scene-map --pair-triage" \
    --seconds=30 --report="gmfss${w:+-720}-x$x.txt"
done; done
```

À relever :
- **Étape 0** :
  - « N écartées » doit valoir 0 ;
  - une ligne « … seul : » par morceau ;
  - « retenu » ou « écarté », avec les dB et le temps d'une passe, à comparer aux 21,90 ms de la fusion et aux
    19,75 ms de la paire.
- **Étape 1** :
  - les plages `gmfss.paire.gmflow`, `paire.featurenet`, `paire.metricnet`, `fusion.ifnet`, `fusion.gridnet` et
    `splats` ;
  - les noyaux les plus lourds.

  Cette étape confirme ou corrige la partie 3.
- **Étape 2** :
  - les images perdues et le p95 ;
  - les paires prises par GMFSS et celles laissées à RIFE.

Ensuite, dans la même séance, les bancs de GMFlow natif (le détail est dans `gmflow-natif.md`, « Séance sur le PC
(attention et MLP) »). Il faut cmake, nvcc, trtexec, ffmpeg et un python avec torch, onnx et onnxruntime. `ROUE`
est le dossier `vsgmfss_fortuna` extrait de la roue de vs-gmfss_fortuna.

```sh
# 3. Entrées du contrôle (processeur, une vingtaine de minutes).
W=~/kirari-reports/gmflow-natif-entrees; P=$HOME/ajp/models/rife/gmfss_fortuna_union_pair.onnx
python -I tools/gmfss/gmflow_natif_emule.py ROUE/vsgmfss_fortuna --work $W --recettes fp32
cmake -S tools/gmfss/gmflow_attention -B build/gmflow_attention -DCMAKE_BUILD_TYPE=Release
cmake --build build/gmflow_attention --target gmflow_attention_vide
cmake -S tools/gmfss/gmflow_mlp -B build/gmflow_mlp -DCMAKE_BUILD_TYPE=Release
cmake --build build/gmflow_mlp --target gmflow_mlp_vide
build/gmflow_attention/gmflow_attention_vide $W/paire_fp32.onnx $W/attn32
build/gmflow_attention/gmflow_attention_vide $P $W/attn16
build/gmflow_mlp/gmflow_mlp_vide $W/paire_fp32.onnx $W/mlp32
build/gmflow_mlp/gmflow_mlp_vide $P $W/mlp16
python -I tools/gmfss/gmflow_attention_emule.py --fp32 $W/paire_fp32.onnx --plan32 $W/attn32 --plan16 $W/attn16 \
    --paires 1 --dump $W/attention
python -I tools/gmfss/gmflow_mlp_emule.py --fp32 $W/paire_fp32.onnx --fp16 $P --plan32 $W/mlp32 --plan16 $W/mlp16 \
    --work $W --banc $W/mlp

# 4. Bancs ABAB contre TensorRT, deux fois chacun (moteurs gardés ; le premier banc de l'attention construit
#    64 moteurs, environ une heure).
for passage in 1 2; do
  flock ~/kirari-reports/gpu-bench.lock tools/gmfss/gmflow_mlp_banc.sh $P ~/kirari-reports/gmflow-mlp $W/mlp
  flock ~/kirari-reports/gpu-bench.lock tools/gmfss/gmflow_attention_banc.sh $P ~/kirari-reports/gmflow-attention \
      $W/attention
done
```

Si la lecture des plans refuse la paire au flot entier du PC (export d'avant le format 2), la réexporter par
`tools/gmfss/export_gmfss.py`.

À relever pour GMFlow :
- `banc-mlp.md` et `banc-attention.md` de chaque passage, et l'écart entre les deux (au-delà de 3 %, refaire) ;
- `nvidia-smi -q -d CLOCK,TEMPERATURE` avant et après ;
- dans `trt/*.profile.json`, si TensorRT a pris un noyau d'attention fondu (`fmha`, `mha`).

La règle de décision : les deux contrôles tenus, puis le rapport de la couche entière du transformeur au quart de
720p, (attention native + 6 × MLP natif) sur la même somme sous TensorRT. **0,80 ou moins : on continue** (PR 4 et
5) ; au-dessus, TensorRT garde GMFlow.

Puis la forme en flux du GridNet (détail dans `gmfss-natif.md`, « Séance finale », étape 4) :

```sh
# 5a. Au réglage (première ouverture, étape 0) : une ligne par convolution où une forme en flux passe.
kirari play --motion=gmfss --rife=2 --start=960 $G <extrait> 2>&1 | grep -E "réglage : convolution|retenu pour"
# 5b. Le temps de chaque noyau, dans le profil de l'étape 1.
nsys stats -r cuda_gpu_kern_sum --format csv gmfss.nsys-rep | grep -E "stream_kernel|conv_kernel"
# 5c. Une convolution de la ligne 0 au détail (si rien ne se profile, ôter --nvtx et --nvtx-include).
ncu --nvtx --nvtx-include "kirari@gmfss.fusion.gridnet/" -k regex:stream_kernel -c 12 \
  --section SpeedOfLight --section Occupancy --section MemoryWorkloadAnalysis -o flux \
  kirari --debug play --motion=gmfss --rife=2 --start=960 $G <extrait>
ncu --import flux.ncu-rep --page details --csv > flux.csv
```

À relever pour le GridNet :
- « flux retenu » ou « tuile gardée » pour chaque convolution ; attendu sur la bande du banc : 270 à 300 µs en
  flux contre 500 au plus en tuile sans résiduel, 400 à 450 contre 640 avec ;
- « N formes écartées » doit rester à 0 ;
- la plage `gmfss.fusion.gridnet` (étape 1) : attendu 2,3 à 2,8 ms de moins que les 21,90 ms de la fusion ;
- dans Nsight Compute : la durée, les octets lus et écrits, le débit mémoire (88 % visés), les tensor cores (85 %
  visés) et l'occupation (8 warps).

Pour un ABAB du GridNet entier contre la seule tuile, un second binaire se construit au premier parent de la
fusion de `gridnet-noyaux` dans #959 (le commit « Fusion de gridnet-noyaux », `^1`) ; il n'est utile que si le
réglage garde le flux et que le gain reste flou.

La séance se termine par la fusion de #959.

Toute modification de `src/core`, `src/gpu`, `src/kernels` ou `src/prepare` demande un nouveau paquet TensorRT
Linux. Il ne se fait que sur demande de Tatoub, comme toute release.

## 5. Point de reprise

| Branche | Commit | Contenu |
|---|---|---|
| `main` (#959 fusionnée) | `19060168` | Le natif par défaut, le mélange, GMFlow PR 2 et 3, ce bilan, à jour de main (#962) |
| `gmfss-defaut` | `6532362a` | Le natif par défaut seul, à jour de main |
| `gmfss-melange-2` | `4f1df2bf` | Le mélange, le réglage, les plages NVTX, la doc de la fusion mesurée |
| `gridnet-noyaux` | `aa81450b` | La forme en flux du GridNet, fusionnée dans #959 |
| `gmflow-attn-mlp` | `e7e5cba0` | Les PR 2 et 3 de GMFlow auditées, fusionnées dans #959 |
| `gridnet-plafond` (locale, en pause) | `c0c57845` | Les splats par étapes dans le L2, pas lancés sur une carte ; patch dans le dossier partagé |

| Fichier | Rôle |
|---|---|
| `src/gpu/cuda/backend/gmfss_native_net.cu`, `gmfss_pair_native_net.cu` | GridNet, FeatureNet et MetricNet natifs |
| `src/gpu/cuda/backend/gmfss_conv_plan.cu`, `.cuh` | Les formes des convolutions, le réglage au banc, les zones par durée de vie |
| `src/gpu/cuda/backend/gmfss_trial.cpp`, `gmfss_mix.*`, `native_mix.*` | L'essai au chargement et le mélange par morceau |
| `src/gpu/cuda/backend/gmfss_kernels.cu` | Les splats |
| `src/prepare/gmfss_native.cpp` | La coupe de la fusion et les morceaux du GridNet |
| `src/app/play/engines/gmfss_model.cpp`, `chain_gmfss.cpp` | Le choix des graphes, la paire périmée qui cède |
| `tools/gmfss/` | `export_gmfss.py`, les émulations (`emul_mix_native.py`, `emul_pair_native.py`, `gmflow_natif_*.py`) et `plafond_gmfss.py` |
| [`gmfss-natif.md`](gmfss-natif.md), [`gmflow-natif.md`](gmflow-natif.md) | Le détail technique et les résultats |

Une copie de ce bilan est rangée dans le dossier partagé du projet, sous `chantier-natif/bilan-gmfss.md`, à côté de
la séance (`seance-pc-gmfss.md`), des plafonds (`gmfss-plafonds.md`) et du travail en pause (`en-pause/`, un patch
par branche, à appliquer par `git am` sur `main`).

## 6. Prototype entièrement CUDA en demi-flot 1080p

Un exécutable de banc lit les deux ONNX distribués et enchaîne GMFlow strict, FeatureNet,
MetricNet, les projections, IFNet et GridNet. Il construit les réseaux aux géométries de
référence, sans autotune ni moteur TensorRT. La table de liaison de l'exécutable indépendant
contient le runtime CUDA et les bibliothèques standard, sans TensorRT ni Vulkan.

Sur deux paires réelles de 1920 × 1080, complétées à 1920 × 1152 pour le demi-flot,
une référence ONNX Runtime CPU exécutant les mêmes fichiers donne après recadrage les
écarts suivants. La préparation ONNX a pris 127 à 130 ms, puis le chargement CUDA
413 à 426 ms par processus à froid.

| Paire | PSNR RGB | RMSE | Écart absolu au p99 | Plus grand écart |
| --- | ---: | ---: | ---: | ---: |
| 960,40 s | 52,15 dB | 0,002469 | 0,008850 | 0,15918 |
| 983,00 s | 74,13 dB | 0,000197 | 0,000732 | 0,00732 |

Sur la première paire, 1 337 pixels sur 2 073 600 ont un écart de plus de 0,04 dans
au moins un canal RGB. L'écart maximal se trouve en (922, 534), après recadrage.
Un rejeu sur CPU injecte séparément les six flots GMFlow natifs et l'entrée du
MetricNet d'une capture indépendante des mêmes trames. Le témoin CPU donne 95,87 dB
face à la référence de rendu, le rejeu avec les flots 52,82 dB et celui avec l'entrée
MetricNet 61,65 dB. Avec les deux groupes, le rejeu donne 52,77 dB et reproduit le
pic du canal vert à 0,00049 près. Le sous-échantillonnage de la paire est bit à bit
identique. Il reste à instrumenter les sorties intermédiaires du prototype direct
pour attribuer le résidu.

Le banc isolé utilise une référence séquentielle pour les projections et inclut des
transferts. Le passage au lecteur demande les projections parallèles existantes et
une mesure Wayland avec composition.

La capture des frontières du binaire direct confirme la provenance du pic.
En donnant à GridNet les entrées FP16 capturées, ONNX Runtime reproduit
exactement le canal vert au point (922, 534). Sur cette paire, garder les
deux réductions et la normalisation du CNN de GMFlow en FP32 jusqu'à
l'entrée du CNN fait passer le rendu de 52,15 à 52,60 dB face à la
référence CPU. Le nombre de pixels à plus de 10 % d'écart passe de 42 à
24, avec un écart maximal qui monte de 0,1592 à 0,1606. Le second plan
reste autour de 74,14 dB. Cette variante reste au banc.

### Lecture Wayland et géométries GridNet fixes

Le prototype de lecteur a chargé la paire et la fusion directement depuis les
poids. Sur le passage en fenêtre de 1 600 × 900, le journal confirme les splats
groupés, 68 paires et 68 fusions, sans passe ni repli RIFE. Le chargement des
deux objets CUDA prend environ 0,63 s après préparation. Le témoin historique
réutilise quatre plans TensorRT et effectue ses contrôles au chargement. Il
garde notamment GMFlow sous TensorRT et emploie GridNet avec des sommes FP16
sur une partie de la chaîne. Les recettes diffèrent donc par leur précision,
leurs noyaux et leur mode de chargement.

| Voie à 1920 × 1152 remplies | Fusion GPU médiane | Nouvelles images confirmées sur le passage | Cadence Wayland |
| --- | ---: | ---: | ---: |
| Lecteur actuel, avec splats directs | 17,28 ms | 181 | 36,42 i/s |
| Prototype CUDA direct, GridNet CT16 | 48,29 ms | 109 | 22,18 i/s |
| Prototype CUDA direct, GridNet CT32 | 32,05 ms | 144 | 29,12 i/s |

La variante CT32 regroupe 32 canaux de sortie au lieu de 16 pour 44 des 45
convolutions de GridNet. Elle garde les sommes FP32 et le découpage de K.
Le rejeu de GridNet seul, avec les mêmes activations d'entrée, retrouve les
26 542 080 valeurs bit à bit sur deux scènes, aux formats NHWC et C8. Le
rejeu de la chaîne complète à 960,40 s donne 89,59 dB entre les deux sorties.
Ce rejeu inclut les additions atomiques du splat et ne fixe pas leur ordre.
Le gain d'environ 16 ms concerne la fusion CUDA directe. La chaîne complète
reste en prototype, avec une cadence inférieure au témoin sur ce passage.

Passer de CT32 à CT64 sur 31 couches sélectionnées garde les mêmes codes
dans les deux dispositions sur les deux scènes. Dans un autre passage
apparié, la fusion passe de 32,07 à 28,61 ms. Le lecteur traite 119 paires
et 82 fusions contre 107 et 78 au témoin, mais la cadence confirmée passe
de 32,17 à 29,74 i/s. Ces deux passages en régime saturé ne démontrent
pas un gain de cadence. La sélection reste au banc.

Quatre passages suivants en alternance A/B/B/A donnent 28,68 et 28,77
nouvelles images/s en CT32, puis 30,23 et 32,21 avec la sélection CT64.
La fusion GPU passe de 31,98–32,42 à 28,56–28,57 ms. Le p95 de
l'intervalle de présentation reste autour de 72,7 ms. Le gain GPU se
répète, tandis que le débit affiché dépend aussi du nombre de paires
calculées en avance et du rattrapage d'horloge.

### Palier du GridNet strict FP32

`plafond_leviers.py --modele-actuel --sommes-fp32` calcule le palier de
GridNet seul avec des entrées FP16 et des sommes FP32, sur l'export officiel
à 1 152 × 1 920. Il applique le débit FP32 des Tensor Cores aux canaux
complétés jusqu'aux groupes MMA, ajoute les transformées Winograd et prend,
par couche, le plus grand des temps de calcul et de transfert. Il remplace
les deux dernières convolutions par le modèle de leur queue composée.
Ce modèle aboutit à 11,037 ms et place les 90 % à 12,263 ms. La recette
Winograd et queue composée reste à qualifier avec les sommes FP32 sur
l'ensemble du réseau.

| Rejeu GridNet C8 | CT32 | CT32 et CT64 sélectionnés | Part du palier avant et après |
| --- | ---: | ---: | ---: |
| 960,40 s | 28,483 ms | 24,956 ms | 38,8 % → 44,2 % |
| 983,00 s | 28,154 ms | 24,970 ms | 39,2 % → 44,2 % |

Les temps sont les sommes des médianes des 45 noyaux sur les mêmes entrées.
Ils excluent la paire, les projections, IFNet et la composition. Le palier
de 7,915 ms des mesures historiques utilise des sommes FP16 et concerne
une autre recette.
