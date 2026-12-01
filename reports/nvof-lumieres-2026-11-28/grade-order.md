# Diagnostic HDR : grade avant le warp ou à l'écran à recette identique

29/11, base `198ac94cc23f990f4ae01fbea207ec763e7d5450` (chantier local modifié). **Option debug seulement, pas un nouveau réglage utilisateur ni une décision de qualité.** Le défaut reste le grade avant warp chaque fois qu'il est admissible. `--debug --grade-at-screen` force l'autre route pour isoler la question de Tatoub ; il ne force pas un grade lorsque le réglage ou la source/l'écran ne le permettent pas.

## Contrat et ordre réel des traitements

- `UpscaleStage::ingest_source` (dont l'anticipation de RIFE/DRBA) remplit le RGB de travail, après TemporalFix si actif. `SceneMap::start` lit ces tenseurs RGB, donc le NVOF de la matière avant SPAN et avant grade. RIFE mouvement/les mesures partent des sources de travail, non de la couleur HDR de sortie.
- Dans le chemin où le warp suit SPAN (`[interpolation] span_order='after'`), `UpscaleStage::span_current` fait SPAN, puis `layers_.after_span` (plaque éventuelle, avant grade), puis `grade_spanned`. Si admissible, le grade réécrit le tenseur SPAN et marque `span_graded_`. Le warp et `LayerStage::compose_pair` prennent alors les sources déjà gradées ; la garde photométrique des calques peut ainsi recevoir du RGB PQ au lieu de SDR **sans changer ses seuils** (hypothèse de différence à tester). `RingFrame::graded` empêche l'écran de grader une deuxième fois.
- `--grade-at-screen` ne touche que `player_run.cpp::graded()`, qui n'installe pas `setup.grader` (le remet à `nullptr`). Le même `grade_spanned` existant retourne sans grade et réinitialise les drapeaux ; le même warp/calque garde la matière non gradée. Dans `PlaceboScreen::Impl::compose`, la condition historique `grade.has_value() && graded(target.color) && !frame_graded` applique le grade final. Pas de changement aux modèles, au calcul de flot, à l'ordre TemporalFix/SPAN/warp, aux réglages lueurs/carte/plaque/calques, au backend, au grade HDR/SDR ou à l'export. La source PQ native, un écran SDR, Anime4K ou un autre chemin qui ne faisait déjà pas de grade source sont des témoins sans différence d'ordre attendue.
- Le grade utilisateur `PlaySettings::grade` et ses valeurs restent inchangés (ON ou OFF), aucune clé nouvelle dans play.toml. La seule preuve d'option est le journal par construction de chaîne : `grade diagnostic : écran final (grade source avant le warp non installé)`. Il ne prouve pas l'activation du grade ; exiger en plus `HDR10 output (PQ BT.2020) · HDR · grade` et le scope exact de chaque instantané. Pour A préwarp, exiger au moins une source réellement gradée (`grade avant le warp : N images sources gradées`, N>0) et son scope ; pour B écran, le nouveau marqueur, 0 source gradée et scope `écran`. Utiliser `.pq.ppm` (16 bits, vidéo seule) ; un PPM SDR ne restituerait pas le grade effectué en PQ.
- Ce n'est pas une promesse que les **exécutions** de calques/plaques seront identiques : enlever un rendu+relecture source peut modifier le débit, la disponibilité des tickets et les réutilisations SPAN. Les paramètres et le code de ces chemins n'ont pas changé ; les traces par paire doivent attester leur identité. Un pixel PQ différent avec une plaque/affine/carte différente ne prouve pas la non-commutativité du grade. Les scopes/états de guide sont eux-mêmes spécifiques aux deux routes : `grade(source A/B)` puis mélange n'est pas `grade(image interpolée)`. Le test doit garder un témoin contrôle sans pulse et un guide réellement positif.

## 0. Vérification technique et témoins sans différence d'ordre

L'option n'existe pas sans `--debug`, n'apparaît que dans l'aide debug. Tests C++ ajoutés dans `tests/unit/app/options_test.cpp` (CLI + persistance active/inactive), `tests/unit/app/source_grade_stage_test.cpp` (sans grader, mêmes SPAN/RIFE continuent et ring non gradé). RED observé avec l'ancien binaire : `kirari play --debug --grade-at-screen --help` → exit1 OptionUnknown. `clang-format-20 --dry-run --Werror` passe sur les fichiers modifiés ; **GREEN compilation/Catch2 restant à effectuer par le root après rebuild groupé**, pas de compilation pendant les bancs GPU. Les tests Python ont exercé les routes/identités/trace sur synthèses, et les dry-runs ont vérifié la construction des commandes, pas un rendu GPU.

Après rebuild, répéter `...kirari play --debug --grade-at-screen --help` (exit0 et option présente), et sans debug `...kirari play --grade-at-screen --help` (refus). Vérifier une lecture SDR avec grade actif et une sortie HDR avec grade utilisateur OFF, même clip/recette. À PTS/trace identiques, le champ RingFrame reste non gradé et l'écran suit la préférence ; pas de changement d'image attendu dans ces cas qui n'auraient pas réellement gradé les sources. Ne pas interpréter un contraste A/B hors vraie sortie HDR comme une décision d'ordre.

## 1. Fixture `lumieres` : guide, extinction et calques

Repartir du jeu source intégré qui a déjà donné le rouge (pulse lumineux et contrôle sans pulse), sans modifier le modèle, le guide ni les valeurs du TOML. `lumieres_prewarp_probe.py` accepte maintenant `--grade-at-screen`. Il garde les mêmes quatre passages A guidage OFF/ON et contrôle OFF/ON, et applique le **même** `motion_gate` (route `prewarp` ou `screen`, le scope réel est vérifié ; voir [preuve initiale](prewarp-integrated-diagnostic.md)). Le contrôle rouge intégré n'est pas remplacé par un test SPAN seul ou sans RIFE. Les captures vidéo seules sont au PTS réellement présenté, et les paires sont exactes.

Après disponibilité du GPU et rebuild, séquentiellement sous le verrou root avec le profil chaud original de la fixture (ne pas laisser TensorRT reconstruire) :

```sh
ref=/tmp/kirari-hdr-pulse-interp-prewarp-x2-video-only-20261128
# profil chaud original exact, à choisir par le root (mêmes caches et modèles).
profile=PROFIL_CHAUD_ORIGINAL
python tools/bench/qualite/lumieres_prewarp_probe.py \
  --reference "$ref" --profile-from "$profile" --mode integrated --trace \
  --out /tmp/kirari-grade-order-prewarp-20261129
python tools/bench/qualite/lumieres_prewarp_probe.py \
  --reference "$ref" --profile-from "$profile" --mode integrated --trace --grade-at-screen \
  --out /tmp/kirari-grade-order-screen-20261129
```

Chaque appel a sa porte de qualité et peut renvoyer 1 si elle est rouge **avec** rapport complet ; ne pas enchaîner les deux avec `&&` si l'objectif est de conserver le résultat des deux. Un refus de route/recette est en revanche une raison de réparer la prise, pas de passer à la conclusion. Vérifier les deux `rapport.json`, puis hors chrono de lecture (CPU seul, BLAS=1, volume de captures PQ important) :

```sh
OPENBLAS_NUM_THREADS=1 nice -n 10 python tools/bench/qualite/lumieres_grade_order_compare.py \
  --prewarp /tmp/kirari-grade-order-prewarp-20261129 \
  --screen /tmp/kirari-grade-order-screen-20261129 \
  --out /tmp/kirari-grade-order-differences-20261129.json
```

Le comparateur exige les mêmes commandes (hors option et chemins de capture), même TOML et mêmes PTS, fraction et deux IDs/PTS sources, refuse duplications et rapport d'une autre route, puis lie chaque ΔE_ITP halo/hors halo aux traces `--trace-scene-layers` correspondantes. Différence de ticket seule non pertinente, différence d'affine ≥0,05 px travail repère **matériel** existant ; les différences exactes sont rapportées séparément. Une capture sans trace exacte ne prouve pas l'égalité du chemin. Les gates d'extinction restent les **gates intra-ordre** (base→guidé et contrôle, pas ΔE inter-ordre où un changement est attendu). Mesurer positif réel pendant l'impulsion, au moins cinq PTS quiet, p95 ΔE_ITP≤.2/p99,9≤1, scope et neutralité selon route ; ne pas abaisser ces seuils. Examiner échec éventuel relatif à une apparition/Forget de plaque ou carte tardive, pas seulement le score agrégé.

Si les traces intégrées divergent, refaire sous **`--mode guide-only`** (les deux ordres, garder `--trace`, nouveaux dossiers) : calques et plaque explicitement OFF dans les deux TOML, NVOF/guide/TFix/SPAN/RIFE conservés. Ce test qualifie seulement guide indépendant ; si l'intégrée diverge et guide-only pas, isoler l'interaction plaque/calque. Ajouter le **mode `sources`** dans les deux routes (toujours RIFE ×2 chargé, capturer mixtes puis retenir sources vraies PTS `t0/1`, même ID), pour distinguer grade différent d'une source réelle et grade d'un mélange. Les trois modes ne sont pas des preuves interchangeables.

## 2. Nia E07, même parallax, même fraction réelle

Le [lanceur Nia existant](../nvof-decor-20261128/suivi-local/capture-nia-propre.py) accepte un mode optionnel `--hdr-grade-order prewarp|screen`, séparé du diagnostic SDR historique. Il active le grade utilisateur dans **les deux** copies de réglages, force warp après SPAN dans les deux, garde TemporalFix OFF (périmètre actuel), retire `--sdr`, conserve le remux vidéo seule dont PTS/payload étaient vérifiés, et demande des PPM PQ vidéo seule avec trace. Exige le scope réel du grade sur chaque synthèse (les sources ×0 ne servent qu'à attester les PTS). Chaque ordre capture ses deux mêmes variantes parallax OFF et ON ; ce sont **deux** comparaisons inter-ordre séparées, pas un A/B qui change parallax et grade à la fois. Le script refuse de donner un résultat si le PTS grille 1266587000 t5/7 et endpoints1266557000/1266599000 ne sont pas réellement retrouvés et si la diversité de fractions est insuffisante.

```sh
PYTHONDONTWRITEBYTECODE=1 python reports/nvof-decor-20261128/suivi-local/capture-nia-propre.py \
  --hdr-grade-order prewarp --out /tmp/nia-clean-20261128/grade-prewarp-20261129 \
  --profile-from build/chantier-nvidia/nvof-nia7-1265-20261128
PYTHONDONTWRITEBYTECODE=1 python reports/nvof-decor-20261128/suivi-local/capture-nia-propre.py \
  --hdr-grade-order screen --out /tmp/nia-clean-20261128/grade-screen-20261129 \
  --profile-from build/chantier-nvidia/nvof-nia7-1265-20261128
OPENBLAS_NUM_THREADS=1 nice -n 10 python tools/bench/qualite/lumieres_grade_order_compare.py --nia \
  --prewarp /tmp/nia-clean-20261128/grade-prewarp-20261129 \
  --screen /tmp/nia-clean-20261128/grade-screen-20261129 \
  --out /tmp/nia-clean-20261128/grade-order-differences-20261129.json
```

Les prises sont adaptatives ; le comparateur n'assimile pas un numéro de fichier à un PTS. Il compare OFF à OFF, ON à ON et seulement les intersections exactes, vérifie recette/TOML et indique si la fenêtre/nombre de captures ont changé (la trace de **cette tentative** est la preuve, pas celle d'une autre). Mesure ΔE_ITP plein écran, grille ROI historique, proche personnage gauche/droite et cœur acteur, rapporte exactitude matérielle et stricte du masque/affine/plaque. Pour une interprétation principale exige ≥3 PTS communs et trace exacte au PTS1266587000 dans chaque mode ; sinon conserver diagnostic d'interférence d'échéance, ne pas soutenir une causalité ordre seul. Examiner également les quatre vrais crops PQ à t5/7 côte à côte : continuité grille sans micro-moucheté, silhouette, aplats et détails, mais pas de vérité temporelle cachée à cet instant. Ne pas donner les PPM PQ au rejeu RGB SDR `raccord-captures-propres.py` ; il les refuse explicitement.

Si grade écran réduit fortement l'artefact à trace strictement identique, c'est une preuve de sensibilité d'ordre **pour cette scène**, pas que la segmentation/occupation ait été corrigée. Si les deux ordres restent mauvais, ne pas multiplier des seuils de texture ; reprendre l'[oracle segmentation/occupation](../nvof-decor-20261128/suivi-local/segmentation-consensus.md). Si le grade source et final diffèrent déjà sur une vraie source avec même SPAN/plaque, vérifier état HDR/guide et paramètres temporalisés ; la non-commutativité du warp n'explique pas un PTS source. Nia reste SDR-source→HDR, pas une généralisation aux sources nativement HDR.

## 3. Lecture combinée : TemporalFix → SPAN → warp/calques → grade

**Après** la porte qualité, une ablation de lecture combinée Release ABBA sur la recette déjà qualifiée (`TemporalFix light demi-taille`, SPAN Balanced 1080p, warp mouvement après SPAN, grade actif HDR10, même vidéo SNK, 60/120/165 Hz selon celui qui tient réellement). Le script `build/chantier-nvidia/lecture-combinee.py` est sous contrôle root et **n'a pas été modifié pendant la campagne**. Pour l'étendre plus tard, ajouter `grade-at-screen: ['--grade-at-screen']` à ses ablations, autoriser cette ablation pour les trois mouvements (ne pas jouer le test de compatibilité réservé aux ablations d'un bloc), exiger `--grade --system-hdr --require-hdr --strict-pts`, et ajouter une preuve de route : A source grade positif, B marker nouveau et aucune source gradée, sortie HDR grade active pour les deux. **Ne pas ajouter `--no-scene-map`** ni désactiver plaque/calques, ni changer précision/ordre SPAN/TFix. La séquence déjà prévue A-B-B-A doit rester sur le même moteur CUDA et le même profil chaud ; éventuellement répéter ABBA à la cadence choisie, pas de concurrence GPU.

Exemple de commande **après** cette extension autorisée, en reprenant le fichier/recette de `lot2-rife425-hdr-60-120-20261129` :

```sh
python build/chantier-nvidia/lecture-combinee.py \
  --kirari build/chantier-nvidia/release-nvidia/src/app/kirari \
  --models build/lecteur-zml/src/app/models \
  --video '/home/ta2b/Downloads/[MTBB] Shingeki no Kyojin S1 (BD 1080p)/[MTBB] Shingeki no Kyojin - 01v2 (BD 1080p) [0FE64CCD].mkv' \
  --start 220 --seconds 20 --hz 120 --motion rife425 --window 1280x720 --present wayland \
  --switch-display --grade --system-hdr --require-hdr --strict-pts --cache-only --stop-on-invalid \
  --profile-from PROFIL_CHAUD_COMBINE --ablation grade-at-screen \
  --out build/chantier-nvidia/lot2-grade-order-rife425-120-20261129
```

Reprendre ensuite RIFE4.22 et DistilDRBA aux mêmes PTS et fréquences pertinentes, et, en qualité séparée, vérifier le même Nia avec TFix actif **dans les deux** routes. GMFSS peut être un chemin où le grade source ne tourne pas : le contrôler mais ne pas le classer comme A préwarp sans source réellement gradée. Le système et les horaires d'écran doivent être confirmés (pas seulement les soumissions). Mesurer temps source/paire/instant, p95/p99, débit de vraies présentations, échéances, VRAM, grade calculé par sources vs images affichées. Ne pas utiliser snapshots/traces calques dans un chrono formel (coût supplémentaire et changement des délais). Si le grade final améliore qualité mais ne tient pas la cadence, documenter le compromis au propriétaire ; si le préwarp plus rapide dégrade des plans réels, ne pas le déclarer intrinsèquement supérieur. Un changement de défaut serait une décision produit séparée de ce diagnostic.

**État** : outil et protocole prêts, aucune capture réelle ni nouveau chrono exécutés dans cette tranche ; qualifications C++ et GPU restant en attente du rebuild/disponibilité du root. Les résultats red/green historiques `lumieres` restent distincts. Ne pas présenter cet ordre comme déjà meilleur, ni en qualité ni en débit.

## 4. Rejeu HDR réel des deux ordres — 29/11/2026, 02:14–02:21

Release `98b359853e0e0f6ece5e94b54997f128928093348e0d3973a5d58c0441829e2f`, grade actif, RIFE ×2, cartes et calques de décor actifs, captures vidéo seules et traces de paire exactes. Les deux portes globales sont **rouges**, mais pour des contrôles différents :

| Ordre | Positif | 35 PTS après extinction | Contrôle sans lueur |
|---|---|---|---|
| Avant warp | vert | vert (p95 max 0,047 ; p99,9 max 0,107 ΔE ITP) | rouge (p95 max 0,437) |
| Écran | vert | rouge (p95 0,843 ; p99,9 3,404 au PTS 1 272 000) | vert |

Les deux échecs coïncident avec une disponibilité différente de la carte du **même** couple source : avant warp contrôle 1 772 500 (1 752 000→1 793 000), écran lueur 1 272 000 (1 251 000→1 293 000). Base `relue` avec calque primaire, passage comparé `trop-tard` sans calque. L'écart écran est aussi hors région lueur (p95 0,857) et aucun masque écran ne fuit après extinction. Cela établit un facteur de confusion spatial, pas une preuve d'absence de tout défaut photométrique.

Le comparateur inter-ordre oppose 47/44/45/45 PTS exacts (base/contrôle/base contrôle/guidé) mais seulement 1/0/1/0 traces matérielles égales. Première différence matérielle 83 000→125 000 pour les quatre passages. Impossible d'isoler la causalité de l'ordre du grade à partir de ces mesures. Conserver le défaut existant et qualifier un diagnostic d'attente bornée de carte exacte, puis répéter à composition identique avant de promouvoir un ordre. Cette piste concerne également le clignotement des décors signalé sur Nia.

Preuves : `/tmp/kirari-grade-order-{prewarp,screen}-20261129/{rapport.json,trace-bright.json,trace-control.json}`, `interorder.json` dans le dossier écran ; archive sans perte des deux campagnes `build/chantier-nvidia/hdr-grade-order-20261129.tar.zst` (captures PQ comprises). Aucun nouveau verdict de débit.
