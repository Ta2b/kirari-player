# SPAN Balanced — ordre spatial des CTA de C2

**Statut** — géométrie, ressources, parité GPU et contrôles CUDA validés sur le candidat RC11. Le chronométrage exploratoire sous bureau actif ne justifie pas de retenir la variante. Piste 5 de l'[audit libaji 0.33](../ANALYSE-AMONT-MPV-ANIJ.md). Le [bilan SPAN](../../span-fermeture-convs-20261130/README.md) documente un remappage par colonnes déjà écarté et distingue ce cas précis, qui inverse seulement C2.

Sur la RTX, C1 et C2 sont bit à bit identiques au témoin sur 38 080 codes chacun au crop, puis sur **33 177 600 codes chacun** en 960×540. `memcheck`, `initcheck`, `racecheck` et `synccheck` passent au crop. `memcheck` passe aussi en pleine taille. Le prévol de chronométrage contrôlé a identifié KWin sous contexte C+G. Deux cycles hors qualification donnent un p50 de **0,569→0,558 ms** puis **0,560→0,561 ms**. KWin passe de 16 à 35 % entre les relevés. Le gain observé varie de +1,98 % à −0,10 %, sous la porte de 5 % dans les deux cycles. Les compteurs L2/DRAM restent à mesurer si une nouvelle piste justifie ce coût. [Parité](rc11-parity-shared-desktop-v1/parity.log) · [Chronométrage exploratoire](rc11-parity-shared-desktop-v1/diagnostic-abba.log)

## Canal exact de l'essai

Le témoin est la voie **Balanced b8f64 FP16, F(2,3) vertical, dense Ada, `Flat=true`, `L1Input=true`** du commit `6a7fe551b8b9d149272efc0d48335818050f08fb`. Sur ce commit le chargeur essaie et retient le vertical sous garde de parité et vitesse ; `NativeBody::configure_gates` sélectionne le chargement L1 à 960×540 en demi-résolution, C64, 8 blocs, sans masque ni désactivation d'essai. `NativeBody::wave` relie C1→C2 du premier bloc (C64→C64 3×3 + ReLU) par `T1`, dans un stream. `NativeBody::block` appelle pour les deux le vrai `vertical::convolution<64,false,true,true>`, FP16 NHWC, 128 threads, 29 376 o de partagé dynamique par CTA de 32×4 pixels. Voir le [banc C64 historique](../../span-rows-c64-20261129/README.md) pour les mesures précédentes sur cette route ; celui-ci changeait les fragments A, pas la géométrie des CTA.

A lance le noyau d'origine deux fois. B lance le même C1 et, pour C2 seulement, transforme `(blockIdx.x, blockIdx.y)` en `(gridDim.x−1−blockIdx.x, gridDim.y−1−blockIdx.y)`. L'origine Y de chaque grille reste `floor(y0/4)*4`, le store reste tronqué à `[y0,y1)`. Si l'on énumère nominalement X en premier, c'est une inversion exacte de cette énumération, **pas** une garantie d'ordre d'exécution CUDA. Les poids, lectures de halo, échantillonnage, ordre K et arithmétique, adresses, données, découpe des bandes et nombre de CTA restent les mêmes. Pas de remap du producteur, de flush ni de synchronisation insérée entre C1 et C2. Pas de changement de consommation de `T2`, qui est seulement la sortie observée. Le masque n'est pas exercé : sa formule, inutilisée ici, prend le même X logique que les charges et les stores dans la variante.

La sonde reproduit les deux fronts successifs de rayon 1 et quantum 2, hors des autres couches : les premiers intervalles 1080p sont C1 `[0,126)` et C2 `[0,124)`, puis `[126,254)` et `[124,252)`. Le crop 35×17 provient de l'activation réelle à `(7,11)` et recalcule ses bords avec padding nul propre ; la grille utilise ses coordonnées locales. Ses bandes de 7 gardent les fronts `[0,6)→[0,4)`, `[6,12)→[4,10)`, `[12,17)→[10,17)`, donc aussi un départ C2 non aligné sur 4 et deux bords partiels. Les autres CNN du réseau ne sont **pas** dans le banc.

**Hypothèse falsifiable :** commencer C2 à la fin logique d'une bande peut relire davantage de `T1` récent. Une activation complète vaut 63,28 Mio et la bande de 128 lignes nominale vaut 15 Mio. Les bandes existantes rendent déjà la localité bonne ; il se peut qu'il ne reste presque rien à gagner, ou que les halos, le L1, les poids et la perturbation des ressources/queues de vagues annulent ce gain. Le meilleur témoin reste la production dense dans le même régime de bandes, pas le calcul plein cadre ni un C64 direct. Aucun débit n'est inféré de la seule taille du cache.

## Prévol CPU (exécuté)

Depuis la racine Kirari, sans compilation CUDA :

```bash
set -euo pipefail
kit=reports/tfix-libaji033-20261130/span-cta-order
stable=/home/ta2b/.codex/worktrees/release-engine-cleanup/Ultimate-Anime-VideoPlayer
test "$(git -C "$stable" rev-parse HEAD)" = 6a7fe551b8b9d149272efc0d48335818050f08fb
git -C "$stable" diff --exit-code 6a7fe551 -- src
cpu_out=$(mktemp -d /tmp/span-cta-cpu.XXXXXX)
c++ -std=c++20 -O2 -Wall -Wextra -Werror "$kit/test_cpu.cpp" -o "$cpu_out/test_cpu"
"$cpu_out/test_cpu"
python3 -B "$kit/test_header.py" "$stable/src/gpu/cuda/backend/span_native_wino_vertical.cuh"
python3 -B "$kit/test_static.py"
sha256sum --check --strict reports/span-rows-c64-20261129/inputs.sha256
bash -n "$kit/run_sm89_locked.sh"
```

CPU : bijection des CTA, couverture exacte des pixels valides sur 1/31/32/33/35/65 px, bords impairs, origines de bandes non nulles/alignées ou non, et fronts/halo valides ; refus d'une source altérée et restauration octet pour octet du témoin après annulation du delta ; trois tests du lecteur ptxas/SASS **sur données historiques renommées**, pas sur le candidat ; SHA vérifiés des 147 968 o de poids et 66 355 200 o d'activation partagés, sans copie. Le test géométrique ne prouve ni compilation ni parité GPU.

## Compilation Release SM89

```bash
bash reports/tfix-libaji033-20261130/span-cta-order/run_sm89_locked.sh --prepare
```

Le [banc préparé](release-sm89.exGKoD/) utilise les sources du RC11 publié `fb6b1b58d4d3054904bbaff3ec60e23b322b2168` (pile TensorRT 11.5.0.63). Le générateur vérifie le SHA de l’en-tête vertical, identique au témoin `6a7fe551`. Le binaire de 1,45 Mo embarque le code natif SM89 et utilise la convolution CUDA directe. Il se lance hors du build Kirari et sans charger TensorRT. La sortie réelle [ptxas](release-sm89.exGKoD/ptxas.log) de CUDA 13.5.37 et le [relevé cuobjdump](release-sm89.exGKoD/resources.log) donnent 168 registres par thread, stack et spills à zéro, et 536 octets de constantes pour chaque bras. Les lancements demandent 29 376 octets de partagé dynamique. Le [contrôle SASS](release-sm89.exGKoD/static.log) trouve 96 HMMA, 24 LDSM, 29 LDG, 5 LDGSTS et 3 BAR de part et d’autre. Ces comptes vérifient la porte statique. La parité du calcul reste à mesurer.

## Créneau SM89 ultérieur

Au créneau exclusif autorisé, depuis la racine :

```bash
kit=reports/tfix-libaji033-20261130/span-cta-order
bash "$kit/run_sm89_locked.sh" --gpu "$kit/release-sm89.exGKoD"
```

Le script vérifie le manifeste du banc préparé et refuse une entrée absente ou modifiée, un verrou occupé ou un contexte compute actif. Il archive les résultats dans un nouveau sous-répertoire et réutilise les poids et activations en place. `--gpu` sans dossier prépare un nouveau binaire avant de demander les verrous. La porte statique exige SM89, ≤168 registres, stack et spills nuls et comptes SASS concordants. Les trois CTA par SM restent une borne théorique. Les comptes SASS laissent l’ordonnancement machine à vérifier si les mesures l’exigent.

Avant les chronos, la sonde exige **zéro mot A/B différent et zéro NaN/Inf** sur C1 et C2, après remplissage NaN des sorties, au crop et en 960×540. Sur le crop, stock et candidat (identiques) doivent aussi être à ≤3 % de RMSE relative de l'oracle indépendant : 2× convolution spatiale FP32 sans Winograd ni packing, poids pré-transformés exclus, ReLU après chaque couche. Cette garde exploratoire est fixée avant mesure ; elle ne qualifie pas la fidélité du lecteur. Les quatre sanitizers passent sur l'impair, `memcheck` aussi en grand. Stop en cas d'échec ; ne pas relâcher les seuils.

Pour NCU : un seul consommateur C2 (première vague complète, 30×31 CTA), `--cache-control none`, un compteur par processus et ABBA pour les secteurs L2 lus, les hits et les octets DRAM lus. Vérifier chaque rapport : **une passe et un lancement C2** (son symbole doit changer en B). Un replay multipasse efface la causalité du producteur ; résultat cache alors inconnu. L'absence de baisse reproductible du trafic DRAM, même si le taux de hits monte, réfute la porte de ce banc. Les chronos hors NCU gardent les deux couches et toutes les vagues, mêmes graphes CUDA et mêmes tampons, 2 cycles ABBA/BAAB de 24 replays par fenêtre après 8 de chauffe. Porte : **≥5 % p50 et p95, p99 non dégradé dans chaque cycle**, plus diagnostic DRAM/L2 cohérent. La latence seule ne vaut pas promotion. Si la porte passe, exiger une parité et une mesure réseau puis lecteur combiné, même voie chargée, sorties et cadence ; sinon garder les résultats et arrêter la piste.
