# Coût de la fusion de deux ReLU SPAN sur Ada

## Que disent les compteurs du vrai bloc 4 ?

### À retenir

Les compteurs par lancement de SPAN Balanced F2 à 128 lignes existent. Le couple C1/C2 du bloc 4 prend 574 µs dans le relevé de Balanced et 517 µs dans celui de Sharp1 Balanced. Les deux ont environ 1,25 Go de trafic L2, tandis que les lectures DRAM divergent fortement. [Relevé Balanced](/home/ta2b/.codex/worktrees/kirari-165hz/Ultimate-Anime-VideoPlayer/build/span-zml.caeXaa/mesure-compteurs-span/Balanced.csv) · [Relevé Sharp1](/home/ta2b/.codex/worktrees/kirari-165hz/Ultimate-Anime-VideoPlayer/build/span-zml.caeXaa/mesure-compteurs-span/Sharp1_Balanced.csv)

### Constats sourcés

Chaque relevé contient 126 lancements CUDA, dont cinq séquences de 25 qui démarrent par la convolution d’entrée. Le C1/C2 du bloc 4 correspond aux ID 10/11, 35/36, 60/61, 85/86 et 110/111. Ce mappage suit l’ordre du source et l’outil de plafonds de l’archive. J’ai additionné `gpu__time_duration.sum`, les octets DRAM lus et écrits et `lts__t_bytes.sum` sur ces ID. Les unités de débit sont décimales. [Ordonnancement des couches](/home/ta2b/Documents/Ultimate-Anime-VideoPlayer/src/gpu/cuda/backend/span_native16.cu:384) · [Regroupement de l’archive](/home/ta2b/.codex/worktrees/kirari-165hz/Ultimate-Anime-VideoPlayer/build/span-c64-toits/toits.py:38)

| Modèle et scope | Temps des noyaux | DRAM lue | DRAM écrite | Volume L2 |
|---|---:|---:|---:|---:|
| Balanced bloc 4 C1 | 272,928 µs | 32,268 Mo | 47,440 Mo | 0,619 Go |
| Balanced bloc 4 C2 | 300,960 µs | 52,649 Mo | 47,273 Mo | 0,628 Go |
| Balanced bloc 4 C1+C2 | 573,888 µs | 84,917 Mo | 94,713 Mo | 1,247 Go |
| Sharp1 Balanced bloc 4 C1 | 257,152 µs | 2,509 Mo | 49,250 Mo | 0,619 Go |
| Sharp1 Balanced bloc 4 C2 | 259,968 µs | 5,274 Mo | 49,483 Mo | 0,635 Go |
| Sharp1 Balanced bloc 4 C1+C2 | 517,120 µs | 7,784 Mo | 98,734 Mo | 1,254 Go |
| Balanced réseau | 8,171 ms | 1,086 Go | 1,378 Go | 16,991 Go |
| Sharp1 Balanced réseau | 8,101 ms | 1,016 Go | 1,381 Go | 17,028 Go |

Les captures ont une passe de compteurs par lancement, sans vidage forcé du cache ni verrouillage des horloges. Le fichier brut relève 48 Mio de L2 et 9 Mio de persistance réservée au lancement. La réservation observée ne renseigne pas à elle seule sur les octets réellement persistants ni sur le propriétaire de la zone. L’outil capture un passage sans `--bench`. Les durées du tableau sont la somme des noyaux et excluent les intervalles, la composition et la présentation. [Commande d’archive](/home/ta2b/.codex/worktrees/kirari-165hz/Ultimate-Anime-VideoPlayer/build/span-zml.caeXaa/mesure-compteurs-span/lancer.sh:14) · [Sortie par couche publiée dans les archives](/home/ta2b/.codex/worktrees/kirari-165hz/Ultimate-Anime-VideoPlayer/build/span-c64-toits/toits.log:14)

Une seconde expérience sur le graphe complet alloue des T1/T2 compressibles par le matériel CUDA. La lecture des compteurs du témoin dense est de 2,369 Go DRAM et 15,700 Go L2. Avec la compression, le taux de succès du compteur de secteurs est de 21,11 %, et les écritures DRAM baissent de 67,58 Mo. Simultanément, les lectures montent de 75,38 Mo et le L2 de 0,239 Go. Le temps NCU de la capture unique s’améliore, mais le véritable ABBA événementiel dense Balanced régresse de 8,335 à 8,485 ms, et le test Wayland ne gagne pas. Les codes FP16 sont identiques. [Compression T1/T2, protocole et résultats](/home/ta2b/.codex/worktrees/kirari-165hz/Ultimate-Anime-VideoPlayer/build/span-c64-relu-compact/README.md)

### Interprétation

L’ampleur de la variation de lectures entre Balanced et Sharp1 interdit d’attribuer la différence à un effet de modèle en l’absence de répétitions. Ce sont néanmoins d’excellents points de contrôle. Même les 94,7 Mo d’écritures de Balanced désignent toutes les écritures DRAM pendant les créneaux des deux opérations. Les évictions d’une autre opération peuvent y apparaître et des écritures de T1 peuvent arriver plus tard. Pour décider, il faut comparer un graphe complet sous politique de cache égale et mesurer le delta causal produit par la seule modification. Comparer aussi les deux ReLU séparément aide à localiser les accès, mais ne remplace pas ce delta. [Compte rendu des captures](/home/ta2b/.codex/worktrees/kirari-165hz/Ultimate-Anime-VideoPlayer/build/span-zml.caeXaa/mesure-compteurs-span/releve.log) · [Guide NVIDIA pour l’état du cache](https://docs.nvidia.com/nsight-compute/ProfilingGuide/#cache-control)

### Ce qui manque

Aucune adresse ou allocation n’est attribuée par les compteurs collectés. Le contraste entre le témoignage NCU et l’ABBA de la compression est une raison supplémentaire de réserver à NCU le diagnostic des ressources, et aux événements du graphe non profilé et à la lecture le verdict de vitesse. Aucun nouveau test GPU n’a été exécuté ici. [Guide NVIDIA de comparaison d’outils](https://docs.nvidia.com/nsight-compute/ComputeTriage/#symptom-nsight-compute-time-differs-from-nsight-systems)

## Quelles versions de la fusion ont déjà été essayées ?

### À retenir

La paire de convolutions ReLU avec anneau de halo existe déjà dans les archives de Kirari. Elle est correcte au bit près et prend environ deux fois le temps du témoin, en C64 comme en C48. Un second essai ne fusionne pas les lancements et prépare les valeurs Winograd de C2 une fois dans le partagé. Lui aussi perd. [Anneau C64/C48](/home/ta2b/.codex/worktrees/kirari-165hz/Ultimate-Anime-VideoPlayer/build/span-c64-toits/README.md:14) · [Préparation V32](/home/ta2b/.codex/worktrees/kirari-165hz/Ultimate-Anime-VideoPlayer/build/span-f2-v32/README.md)

### Constats sourcés

- Le premier prototype emploie les poids du premier bloc sur une activation réelle, les mêmes biais et le même ordre de MMA. Sa tuile C64 30×32 lit le halo avec un anneau. Il passe de 3 110 400 à 7 053 312 `LDSM` de warp pour la paire et recalcule les transformées A dans quatre warps de 16 canaux au lieu de réutiliser A dans deux warps de 32 canaux. Il fait 13,4 % de MMA et de lectures de poids B supplémentaires, et passe de 12 à 8 warps résidents par SM, avec 47 360 octets partagés et 119 registres sans spill. Il garde tous les codes aux trois tailles. Le modèle C48 tombe de 18 à 6 warps résidents. [Résultats et diagnostic du noyau](/home/ta2b/.codex/worktrees/kirari-165hz/Ultimate-Anime-VideoPlayer/build/span-c64-toits/README.md:14) · [Code de l’anneau](/home/ta2b/.codex/worktrees/kirari-165hz/Ultimate-Anime-VideoPlayer/build/span-c64-toits/two-relu.cuh:9)
- La préparation V32 garde séparés les lancements C1 et C2. Dans C2 seulement, elle partage le résultat de la transformation d’entrée et ramène les registres de 168 à 136, avec toujours trois CTA résidentes. Les médianes isolées du couple passent de 590,5 à 697,0 µs sur Balanced et de 636,9 à 777,3 µs sur Sharp1. Les médianes des deltas ABBA sont respectivement +104,8 et +122,0 µs. [Banc de la préparation V32](/home/ta2b/.codex/worktrees/kirari-165hz/Ultimate-Anime-VideoPlayer/build/span-f2-v32/README.md)
- Le 32×4 existe déjà pour **Winograd vertical**, et la tentative 16×8 a le même nombre de trois CTA effectivement observé, mais est un peu plus lente malgré moins de LDSM par pas K. Le 16×12 compact vérifie trois CTA et garde les codes, mais perd 9 à 14 µs par ReLU. La proposition précédente de 32×4 se rapporte au **calcul direct** du microbanc C64 et reste un essai séparé de ces variantes Winograd. [Essais F2 16×8](/home/ta2b/.codex/worktrees/kirari-165hz/Ultimate-Anime-VideoPlayer/build/span-c64-f2-16x8/README.md) · [Essais F2 16×12](/home/ta2b/.codex/worktrees/kirari-165hz/Ultimate-Anime-VideoPlayer/build/span-c64-f2-compact/README.md) · [Étude précédente](</home/ta2b/Documents/Ultimate-Anime-VideoPlayer/reports/Optimisations GPU ciblées pour Kirari.md>)

### Interprétation

Le résultat de l’anneau a priorité sur l’argument statique « moins d’écritures ». Mettre la fusion en pause pour ce couple. Une nouvelle proposition doit réutiliser A au moins aussi bien que la convolution verticale actuelle, maintenir les ressources proches de trois CTA, et éviter de copier l’intermédiaire réel en registres, partagé et mémoire globale de façon redondante. La piste V32 historique indique aussi qu’extraire ou partager une transformée ne crée pas mécaniquement de gain. [Résultats anneau et résidence](/home/ta2b/.codex/worktrees/kirari-165hz/Ultimate-Anime-VideoPlayer/build/span-c64-toits/README.md:14) · [Résultats des deux opérations](/home/ta2b/.codex/worktrees/kirari-165hz/Ultimate-Anime-VideoPlayer/build/span-f2-v32/README.md)

### Ce qui manque

Le premier bloc de ces deux bancs n’est pas le bloc 4. Les mêmes biais et MAC garantissent un contrôle de correction, mais le déficit d’environ 2× caractérise cette organisation et ne constitue pas un théorème contre toute fusion ou toute autre répartition des warps. Aucun nouveau chronométrage d’une autre fusion n’est disponible. [Paramétrage du banc direct](/home/ta2b/.codex/worktrees/kirari-165hz/Ultimate-Anime-VideoPlayer/build/span-c64-toits/banc-deux-relu.cu)

## Quel seuil fixer pour rouvrir cette piste ?

### À retenir

Une fusion **directe** 32×32 de deux 3×3 exigerait déjà environ 509 µs de MMA à 160 TFLOP/s, avant les échanges et les écritures. Son budget restant face au vertical F2 du bloc 4 est d’environ 65 µs sur Balanced et 9 µs sur Sharp1 dans les traces. La voie de recherche doit conserver Winograd ou changer la cible. [Hypothèses du bilan](/home/ta2b/Documents/Ultimate-Anime-VideoPlayer/docs/span-bilan.md:148) · [Relevés du bloc 4](/home/ta2b/.codex/worktrees/kirari-165hz/Ultimate-Anime-VideoPlayer/build/span-c64-toits/toits.log:14)

### Calculs sourcés

Le tenseur FP16 intermédiaire 960×540×64 coûte 66,3552 Mo. Une lecture et une écriture logiques font 132,7104 Mo, soit 126,56 Mio. Le couple direct requiert `2 couches × 2 FLOP/FMA × 9 × 64² × 960 × 540`, soit 76,4412 GFLOP. Avec le modèle de halo de la bande 32×32 (+6,445 %), la valeur est 81,3681 GFLOP, ou **508,55 µs** à 160 TFLOP/s. Le Winograd vertical compte six termes matriciels par pixel au lieu de neuf. Son plancher mathématique sur emprise utile est 318,50 µs, ou environ 323 µs en comptant les blocs réellement lancés dans l’archive. Le couple direct ajoute environ 190 µs de temps matriciel au niveau du pic nominal. Pour battre 573,888 µs/517,120 µs, il devrait tenir au moins 141,8/157,3 TFLOP/s de calcul utile dans ce modèle, même si toutes les autres opérations étaient entièrement cachées. La tuile naïve 8×32 monte à 556,14 µs de MMA seule. Ces chiffres sont des bornes de calcul conditionnelles au débit et au modèle géométrique, pas des prévisions de durée. [Modèle des halos](</home/ta2b/Documents/Ultimate-Anime-VideoPlayer/research_notes/Optimisations GPU ciblées pour Kirari/fusion-span.md>) · [Comptage de F2 par grille](/home/ta2b/.codex/worktrees/kirari-165hz/Ultimate-Anime-VideoPlayer/build/span-c64-toits/toits.py:16)

### Interprétation

Pour un **diagnostic de sensibilité seulement**, 132,71 Mo valent 48,3 µs à l’étalon L2 lecture/écriture de 2,748 To/s. Les mêmes octets valent 263,3 µs au pic théorique DRAM de 504 Go/s, ou 347,0 µs à l’étalon de copie 382,4 Go/s. Économiser 50 µs avec le seul débit DRAM demanderait environ **19 Mo d’octets effectivement supprimés et exposés** au débit de l’étalon, ou 25,2 Mo avec l’hypothèse 504 Go/s. Une économie de 50 µs seulement par le L2 à l’étalon choisi demanderait 137,4 Mo, légèrement au-dessus de la lecture et de l’écriture logiques du tenseur. Ce ne sont pas des maximums de gain universels. La latence, la variation de transactions et le recouvrement peuvent changer le temps, et la microcopie n’impose pas le débit des convolutions. Les coûts L2, DRAM et MMA ne s’additionnent pas sans preuve qu’ils sont en série. Les indices du profil sont à interpréter par lancement ou par périmètre apparié. [Microbanc mémoire local](/home/ta2b/.codex/worktrees/kirari-165hz/Ultimate-Anime-VideoPlayer/build/span-zml.caeXaa/mesure-compteurs-span/memoire.log) · [Roofline hiérarchique chez NVIDIA](https://docs.nvidia.com/nsight-compute/ProfilingGuide/#roofline)

Le premier banc reste un comparatif CUDA/Triton sans biais de bandes, puis le seul paramètre de tuile CUDA directe, comme dans l’étude précédente. Si une fusion à valider se présente, faire un vrai ABBA sans profiler sur un graphe dense et alterner Balanced/Sharp1 **dans des séries propres par modèle**, avec les mêmes bandes et conditions de cache. Pour les compteurs, isoler une courte famille de métriques DRAM/L2 dans une passe et garder le même préchauffage, la même politique de cache et les mêmes horloges entre variantes. Pour les graphes à dépendances, NCU distingue les profils par nœud et par graphe entier. Un relevé `--replay-mode app-range --cache-control none` avec plage déterministe convient si la collecte doit se faire en plusieurs passes et préserver le contexte d’exécution. `--graph-profiling graph` donne un deuxième périmètre agrégé pour les octets d’une image, selon la version et le mode utilisés. Nsight Systems ou les événements CUDA saisis sans NCU contrôlent les durées et les espacements. Ne pas additionner les timings sur lesquels le profileur force un régime différent de la lecture réelle. [Banc C64](/home/ta2b/Documents/Ultimate-Anime-VideoPlayer/tools/bench/kernel_portable/triton_tune/README.md) · [Options NVIDIA NCU et replay](https://docs.nvidia.com/nsight-compute/NsightComputeCli/#command-line-options) · [Profilage des graphes et plages](https://docs.nvidia.com/nsight-compute/ProfilingGuide/#application-range-replay)

### Ce qui manque

Le modèle ne mesure ni l’occupation finale du candidat, ni l’économie de transactions qui seraient effectivement critiques. La condition de réouverture est une proposition F2 qui maintient le partage de A, puis un delta causal de trafic ou de temps dans un A/B. L’anneau historique et la préparation V32 sont des témoins négatifs à préserver. [Bancs SPAN archive](/home/ta2b/.codex/worktrees/kirari-165hz/Ultimate-Anime-VideoPlayer/build/span-c64-toits/README.md:14)
