# Nia — comparer le mouvement continu, pas quelques captures appariées

## Porte réutilisable

`tools/bench/qualite/motion_capture_compare.py` compare deux séries de `--snapshot-video-only` issues de la **même source, du même segment et de la même recette**. Les chemins A/B et réglages doivent correspondre à l'unique facteur voulu (par exemple parallax désactivée/activée, ou deux versions successives avec même réglage, jamais les deux à la fois). Le script ne prétend pas identifier tout seul la recette GPU dans les journaux ; conserver les commandes, SHA des binaires, mêmes modèles/configurations et avis du lecteur. Les captures proviennent d'une composition hors écran de Kirari, pas d'un enregistrement des pixels du moniteur.

Contrat :

- `--start`, `--end`, `--anchor` sont des PTS **média** en secondes rationnelles exactes, non du temps hôte. Fenêtre inclusive. `--fps` est la cadence nominale des images distinctes attendues, `--tol-us` la tolérance d'arrondi sur la grille nominale ; elle doit rester strictement inférieure au demi-pas. Chaque tick nominal dans la fenêtre est exigé, y compris premier/dernier. Pas de trou > pas + tolérance, pas de collision de deux PTS vers un tick, progression PTS/source/fraction. Deux PTS différents même à 1 µs ne sont **jamais** appariés entre A/B. Les deux ensembles doivent être exactement égaux, complets et ordonnés. Pour une synthèse dont les deux sources sont capturées, vérifier `PTS=A+t(B−A)` à 1 µs ; l'absence d'un endpoint intérieur est un refus, les endpoints hors fenêtre sont comptés séparément. Les journaux attestent `SourceId left/right` et numérateur/dénominateur exacts pour chaque PTS.
- Un PTS répété est regroupé **seulement** quand chaque capture a un fichier distinct, la même paire/fraction et un PPM entier de SHA256 identique. Un changement d'un seul pixel ou la réutilisation ambiguë d'un nom rend la campagne rouge. Les lignes `instantané écrit`, les métadonnées PTS, le reçu « vidéo seule » et le type de sortie réelle sont requis. Aucune intersection partielle ne produit un clip, même si tous ses pixels sont identiques.
- `--stats-a` et `--stats-b` sont les **bases** des fichiers `.tsv` / `.screen.tsv` de ces mêmes lectures, sans extension. L'outil réutilise `nvidia_ablation_e2e.presentation_evidence` et exige un feedback `wayland` valide pour **chaque** PTS capturé dans les deux bras, pas seulement une couverture de 90 % ou un submit. Si stats fournies et preuve rouge, aucun clip. Sans stats, une chronologie exacte peut produire un clip **composition seule**, explicitement non qualifié comme présentation. Même avec feedback, la preuve est de présentation du PTS, pas d'une capture des pixels physiques de l'écran.
- Si la porte passe, `comparison.mkv` est un **FFV1 sans perte** A gauche/B droite, sans redimensionnement (dimensions de chaque capture conservées), à FPS nominal. Le script relit toutes les images décodées et vérifie les mêmes SHA RGB code par code, le nombre d'images, l'ordre, dimensions, tags colorimétriques et les PTS conteneur dans un tick d'arrondi. `frames.json` et `report.json` conservent les **vrais PTS**, paire/fraction, jitter, chemins, SHA, doublons, différences RGB (codes, pas jugement perceptuel), et le FPS rationnel exact. Le FPS du conteneur est une représentation nominale : Matroska rapporte parfois `7001/146` pour `48000/1001` (durée en ns), jamais un remplacement par 48 Hz. Le codec et l'ordre sont revérifiés. En cas d'erreur, fichier temporaire retiré, rapport de refus conservé.
- Couleurs : PPM SDR RGB8 déclaré `--color sdr-srgb` (surface sRGB/primaires BT.709) ou `sdr-bt709` (courbe BT.709), avec log sortie SDR ; ne pas inventer les primaires d'une autre surface. `.pq.ppm` P6 RGB16 big-endian seulement avec `--color pq-bt2020` et reçu exact HDR10/PQ BT.2020 ; FFV1 RGB16 code entier, tag transfert SMPTE ST2084, primaires BT.2020, pleine plage, matrice RGB. Un nom `.pq.ppm` 8 bits est refusé. `hdr-preview-srgb` est explicitement le rendu SDR d'une sortie HDR, non un oracle du grade HDR. Sur FFmpeg 9 local, les options d'encodage primaires/TRC seules perdaient les tags dans un Matroska RGB ; `setparams` les attache aux images, sans transformation des valeurs (confirmée par redécodage). Les métriques PQ sont des écarts de codes, non des nits ni ΔE.

Tests TDD : 17 tests synthétiques minuscules, d'abord import rouge puis vert ; trous partagés, sets distincts malgré le jitter autorisé, collisions, doublons différents pixels/métadonnées, fraction source invalide, début/fin, PPM, sidecar à 90 % (défaut d'un PTS refusé), refus CLI sans clip, et trois trames FFV1 4×2 SDR/PQ et cadence rationnelle préservée. Aucun banc média réel ni GPU exécuté par cet outillage pendant les chronos NVIDIA.

## Phase A — Nia, fenêtre 4 secondes à ×2, vraie capture continue

Source remux vidéo seule `/tmp/nia-clean-20261128/nia7-video-only.mkv`, mêmes payloads et PTS source que l'original (cf. provenance). Plan latéral autour du PTS source 1 266,557 s, prochain PTS 1 266,599 s. **Vérification du 29/11** : la première proposition `[1266.557,1270.557]` franchit une coupe. FFprobe atteste les PTS de paquets et le contrôle FFmpeg luma 160×90, `select='gt(scene,0.10)'`, une seule thread CPU, détecte les changements à 1265.556 et **1270.060**. Le dernier PTS de la prise est 1270.019. Fenêtre retenue `[1266.557,1270.019]` ancrée à 1266.557, 24000/1001 ×2 = **48000/1001**, **167 instants** théoriques, tolérance 1 000 µs (timebase source 1 ms). Les deux bornes sont de vraies sources. Un dessin tenu ou une décision du lecteur peut légitimement omettre un instant : le banc reste rouge, sans interpolation des preuves manquantes. Le seuil de coupe est un contrôle, pas une garantie universelle.

Attention : `--snapshot-frames` est borné à 240 **présentations**, pas 240 PTS uniques. À 165 Hz, 240 captures couvrent seulement ~1,45 s et ne peuvent valider cette prise. À 60 Hz les 240 prises couvrent ~4 s nominales ; les répétitions identiques sont autorisées. Les téléchargements PPM hors écran peuvent perturber la cadence ; si couverture/feedback insuffisants, garder le refus et choisir une nouvelle prise, jamais interpoler les fichiers manquants. Ne pas utiliser `--snapshot-interpolated` ici, car les vraies sources font partie de la timeline. La fenêtre logique **640×360** vise une composition **physique 1280×720** : les anciennes prises `--window=1280x720` donnaient en réalité des PPM 2560×1440 sur ce bureau avec DPI 2× (en-têtes P6 attestés). Le lanceur vérifie la taille physique réelle dès l'en-tête, refuse au moindre écart ; aucun resize dans le comparateur. C'est un compromis de volume qui peut atténuer les défauts de grille haute fréquence, non un témoin de qualité à 1440p/4K.

Le lanceur versionné `tools/bench/qualite/nia_motion_campaign.py` conserve la recette SDR/TFix-off, SPAN Balanced FP16 natif, RIFE 4.25 mouvement fusionné, calques oui/plaque non et le duel parallax seule variable. Il clone le même fichier de réglages dans les deux bras, utilise `player_environment` et le seul profil chaud généré `build/chantier-nvidia/nvof-nia7-1265-20261128/profil`, `--bench-out` pour interdire la retraite d'étage, `--trt-cache-only` et vérifie marqueurs effectifs/caches, inventaire des plans et SHA du binaire, backend et modèles avant/après chaque bras. Le mode écran est changé par `change_mode` existant, puis **165 Hz restaurés dans finally**, même en cas de refus du mode 60 ou d'une capture. Le comparateur CPU ne tourne qu'après restauration. `--grade-order prewarp|screen` est identique aux deux bras ; grade SDR désactivé, donc ce n'est pas une preuve de changement de qualité HDR. Utiliser `lumieres_prewarp_probe.py` pour un duel HDR dédié, indépendamment de parallax.

Préflight sans changement écran :

```bash
OPENBLAS_NUM_THREADS=1 python tools/bench/qualite/nia_motion_campaign.py \
  --dry-run --out /tmp/nia-motion-dry-unique
```

**Exécuter seul sur le GPU**, avec un nouveau dossier et le SHA du binaire Release convenu :

```bash
OPENBLAS_NUM_THREADS=1 python tools/bench/zml/serie.py \
  python tools/bench/qualite/nia_motion_campaign.py \
  --out /tmp/nia-motion-final-unique --binary-sha256 SHA_RELEASE
```

`campaign.json` garde les commandes A/B et comparison, les reçus SHA/cache/recette, PTS source/coupes, sorties Wayland, états et erreurs. La comparaison finale appelle `motion_capture_compare.py` avec les deux logs `reglages/kirari.log`, sidecars `stats.tsv`/`stats.screen.tsv`, fenêtre 167 ticks et preuve de **tous** les PTS dans les deux bras. Le mode `--dry-run` réel a passé (manifeste `/tmp/nia-motion-campaign-dry-20261129/campaign.json`) ; cinq tests synthétiques du lanceur passent. Aucun GPU pour cette préparation. Les snapshots ne sont pas un chrono du lecteur.

Estimation : 240×2 PPM RGB8 1280×720 = ~1,24 Gio, plus 167×2 raster pour le clip FFV1 (~0,86 Gio avant compression), journaux et manifests. Budget actif par défaut **2,8 Gio**, réserve libre 512 Mio (donc préflight ≥3,3 Gio libres) ; garde du volume et des dimensions pendant chaque capture et pendant l'encodage. Si espace ou forme non conformes, interrompre uniquement le processus du banc, conserver tous les bruts et restaurer 165 Hz. À l'instant du dry-run, il ne restait que 2,0 Gio libres : aucun banc réel autorisé sans espace additionnel. PQ double le raster ; campagne HDR séparée, pas de downgrade des codes PQ ni suppression de bruts pour faire passer le banc. Pas de fichier raw vidéo intermédiaire ; encodage et redécodage streamés, deux threads FFmpeg.

Regarder `comparison.mkv` à vitesse nominale et image par image, en particulier grillage et contours du personnage. Les différences RGB ne jugent pas automatiquement la fidélité artistique ni les bavures ; demander l'avis visuel. Une réduction de clignotement sur un ROI au prix d'une nouvelle bavure n'est pas une réussite. La revue et les mesures appariées/compensées du raccord sont détaillées dans `lecture-continue-raccord.md`.

### Premier A réel, refus conservé (29/11 02:22)

`/tmp/nia-motion-final-20261129/A` a produit 238 PPM physiques 1280×720/8 bits
vidéo seule. Après A, le lanceur a refusé avant B (« inventaire des plans
TensorRT modifié malgré cache-only ») et a restauré 165 Hz. Pas de clip A/B.
Le diagnostic indépendant `A-cache-lru-diagnostic.json` établit que l'inventaire
reste à 228 éléments, aucun ajouté/supprimé, les empreintes des six `.engine`
RIFE sont strictement identiques (taille/inode/dev/mtime), seuls les six fichiers
adjacents `.engine.sha256` changent de mtime, sans changement d'inode/taille.
Les noms exacts sont archivés dans ce JSON ; ce sont les six blocs `moteur en
cache` du journal : préfixes de clé `55558997`, `24221a43`, `9fb3a961`,
`8b803063`, `35ff579f`, `2ef123ff` (encode et blocs 0–4). Le contenu de chaque
sidecar actuel porte une empreinte, une taille exacte de son moteur et son stamp.
Le contenu avant A n'avait pas été haché par l'ancien lanceur ; on ne qualifie
donc pas rétroactivement le passage. Cause prouvée dans
`src/prepare/cache.cpp::mark_used()` : `produce_once` touche volontairement
`entry.digest_file()` à chaque moteur intact repris, afin que la purge de cache
sache ce qui sert. Aucune construction observée (marqueur cache-only, six reçus
moteur en cache, fichiers moteur inchangés).

Correction du garde : chaque sidecar inclut désormais le SHA de son contenu.
Seule la mtime du sidecar peut varier, avec hash contenu, inode/taille/dev
identiques. Toute modification de contenu/engine, ajout/suppression ou
remplacement reste un refus. Les touches LRU et mutations sont distinguées
dans chaque `plan_cache_checks` du manifeste. Six tests du lanceur passent,
dont touch accepté, mutation de contenu de même taille/inode/mtime rejetée,
touch du moteur lui-même rejeté. Cette correction ne touche pas les seuils
d'appariement des PTS.

Diagnostic A strict (`A-strict-diagnostic.json`) : **166/167 ticks, 99,401 %** ;
166 uniques, aucune duplication, bornes exactes 1266557000/1270019000 ; trou
tick 84, source 99 à **1268309000 µs**, entre deux synthèses à 1268288000 et
1268329500 (gap 41 500 µs). L'absence de cet endpoint cause deux erreurs de
fraction en plus du trou. Ce PTS manque aussi dans les stats/feedback Wayland,
donc ce n'est pas seulement un PPM oublié ; tous les 166 PTS capturés ont eux
une preuve écran, sans erreur globale `presentation_evidence` (322 images
neuves, 320 confirmées, 59,997 Hz ; log/bench 323 présentations, composition
médiane 19,222 ms). Le taux 99,4 % ne satisfait pas la grille complète.
Ce premier A ne peut pas être repris pour un B seul. Une relance A+B identique
est informative ; au-delà d'un nouvel échec, investiguer le coût propre de
la capture plutôt que détendre la porte.

Grade : `play.toml` isolé `grade.enabled=false`, sortie SDR attestée, résumé
source `0 images sources gradées ... 170 laissées à l'écran (pas de grade sur
cette sortie)`. Le message `éclats sur les effets (écran) : 322 images gradées`
est trompeur : `PlaceboScreen::Impl::follow_effects` compte les images
distinctes avec `!frame->graded` dès qu'un objet `Grade` existe (il est créé à
l'ouverture), même si ce grade n'est pas actif. `decide_grade` retourne Neutral
pour `!context.enabled`, `select_grade` laisse `grade_loaded_pq` vide, et
`compose` ne passe les hooks que si `graded(target)` est vrai. Aucun profil de
grade GPU reçu. Ce tally ne prouve donc pas une recette grade différente ; il
mesure le suivi des effets sur les images qui seraient gradées à l'écran.
Corriger son libellé ou sa condition serait un chantier distinct, pas une
raison d'altérer les réglages du témoin.

Plan B si la relance manque encore des PTS : `snapshot-packed.patch` est un
patch **non appliqué** (git apply --check réussit) qui compacte le téléchargement
RGBA en RGB sur place, puis écrit le raster PPM en un appel au lieu de 921 600
appels à 720p (2 764 800 en PQ16). En-tête, dimensions, ordre des pixels,
conversion BE du PQ et colorimétrie inchangés, aucun second buffer. Un harness
CPU autonome compilé avec les warnings du dépôt compare l'ancien chemin
d'écriture octet pour octet : 14 rasters RGB8/PQ16 passent, y compris 1280×720.
Le patch contient le test Catch2 ; aucun nouveau binaire Kirari ni mesure GPU
du candidat. Seulement si la prochaine capture est encore trouée : appliquer
ce patch, rebuild ciblé, tester `[app][present]` puis une nouvelle capture
avec vérification de ses PPM/PTS. Le gain CPU/GPU réel reste inconnu ; si
insuffisant, concevoir un transfert/écrivain asynchrone qui respecte la vie des
slots et la composition, pas remplacer les timestamps manquants.

## Phase B — vrai playback ×7, sans aucune capture

Revenir au mode physique **165 Hz** validé, après la phase A, conserver même source/segment et même recette sauf `--rife=7`. Deux nouvelles lectures A/B avec réglages isolés et `--stats=…`, `--present=wayland`, **sans `--snapshot*`**, idéalement passage long puis ABBA selon le protocole GPU. Archiver séparément car la soumission et le readback des PPM ne doivent pas contaminer les mesures de cadence. Le facteur demandé ×7 ≈167,83 i/s nominal n'est pas exactement 165 Hz : la politique de cadence peut légitimement faire des choix différents ; ne pas créer une fausse timeline complète ou annoncer 167,83 PTS visibles/s depuis le réglage seul.

Reprendre la commande de phase A (nouveau dossier, nouveaux réglages et logs, même duel, pré-roll), remplacer `--rife=2` par `--rife=7` et **retirer tous** les arguments `--snapshot*` :

```bash
playback="$(mktemp -d /tmp/kirari-nia-playback7.XXXXXX)"
for arm in A B; do
  d="$playback/$arm"; mkdir -p "$d/reglages"
  cp "$ref/play.toml" "$d/reglages/play.toml"
  cp "$settings" "$d/reglages/settings.toml"
  extra=(); if [ "$arm" = B ]; then extra+=(--scene-parallax); fi
  "$kirari" play "$source" --start=1264.5 --seconds=8 --window=1280x720 \
    --present=wayland --debug --mute --no-resume --work-height=1080 --sdr \
    --model="$models/onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx" \
    --rife=7 --motion=rife --rife-model="$models/rife/rife_v4.25.onnx" --trt-cache-only \
    "${extra[@]}" --data-dir="$d/reglages" --stats="$d/stats.tsv" > "$d/stdout.log" 2>&1
done
```

Relire les vrais retours :

```bash
PYTHONPATH="$PWD/tools/bench" python - "$playback/A/stats" "$playback/B/stats" <<'PY'
from pathlib import Path
import json,sys
from nvidia_ablation_e2e import presentation_evidence
a,b=(presentation_evidence(Path(base)) for base in sys.argv[1:])
start,end=1266557000,1270557000
sets=[{p for p in result['confirmed_pts'] if start<=p<=end} for result in (a,b)]
print(json.dumps({'A':a,'B':b,'fenetre_pts_confirmes_A':len(sets[0]),'fenetre_pts_confirmes_B':len(sets[1]),
                  'seuls_A':sorted(sets[0]-sets[1]),'seuls_B':sorted(sets[1]-sets[0]),
                  'scope':'lecture réelle sans capture; intersection diagnostique, pas oracle visuel'},ensure_ascii=False,indent=2))
PY
```

Une preuve stricte de la vidéo A/B à ×2 n'atteste pas la cadence ×7. Réciproquement, une lecture ×7 aux retours complets n'atteste pas les pixels des captures. Garder l'observation visuelle continue réelle et les retours Wayland des deux bras distincts. Aucun seuil qualité NVOF ou correction runtime n'est modifié par ce protocole.
