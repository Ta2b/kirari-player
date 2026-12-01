# HDR guide avant warp ×2 : résidu mesuré et hypothèse de plaque

28/11/2026. Preuves : `/tmp/kirari-hdr-pulse-interp-prewarp-x2-video-only-20261128` (4 logs, captures PQ,
rapport), fixture `/tmp/kirari-hdr-pulse-bright-20261128` et commande exacte dans `*.command.json`.
La porte intégrée est **rouge** : contrôle sans pulse identique, effet utile pendant pulse, 34 PTS
de synthèse entre deux sources éteintes, mais halo post-pulse p95 max 3,198 et p99,9 max 8,876
contre portes 0,2 et 1. Ce ne sont ni sous-titres ni OSD (capture vidéo seule). Le grade écran ×2 est
une recette distincte, pas un témoin de parité de celle-ci.

## Discrimination mesurée

| Périmètre | Pulse A sans guide | Pulse B avec guide |
|---|---:|---:|
| Reprise SPAN entier | 0/96 | 0/96 |
| SPAN par tuiles | 0/96 | 0/96 |
| Carte NVOF lancée / relue | 94/94 | 94/94 |
| Carte à la paire / trop tard | 94/0 | 91/3 |
| Paires avec calques | 94 | 91 |
| Sources reprises par plaque | 91 | 88 |
| Clés plaque | 2 | 2 |
| Sources gradées avant warp | 92 | 92 |
| Notes effet de source / masques actifs | — | 89 / 5 |

Les deux passages du contrôle sans pulse donnent **exactement** 93 paires calques et 91 sources plaque,
et aucun écart de rendu aux PTS communs. Le cache SPAN classique n'a donc tourné ni sur A ni B.
La plaque, distincte de ce cache, a tourné presque à chaque source avec historique possiblement différent.
Les deux clés comptées ne prouvent pas qu'elles aient le même SourceId ou la même image. Le grade
avant warp ne recopie pas ses pixels gradés dans la plaque : `span_current()` effectue
`layers_.after_span()` et seulement ensuite `grade_spanned()` ; la clé `Refresh` copie `spanned` avant grade.

Le résidu apparaît pendant le premier pulse (indice source 26) ; au premier couple éteint (29/30),
halo p95 0,031, mais outside p95 **1,782**. L'outside reste ~1,75–1,80 jusqu'au second pulse. Le halo
croît graduellement à 3,198 vers 59/60 et repart à 0,047 à 65/66 avant de croître de nouveau. Il ne s'agit
pas de redescente exponentielle simple d'un halo post-pulse.

### Mesure spatiale CPU sur neuf couples (sans rejeu)

Sur les captures 1280×720 PQ, échantillon 1/2 en X/Y ; en dehors d'un rayon 3 sigma du centre mobile
de la lueur, retirer huit pixels échantillonnés au bord. Luma PQ diagnostique
`A = .2627 R + .678 G + .0593 B`, `D = B-A`, et moindres carrés de D sur `grad_x(A), grad_y(A)`
(déplacement infinitésimal, ramené en pixels pleine sortie) ou sur `A,1` (gain+biais global). Le taux
`1 - MSE(résidu)/MSE(D)` exprime la fraction d'énergie expliquée, pas une estimation exacte du flot.
Les écarts signés RGB sont en codes PQ 10 bits ; corrélation absolue D/gradient. Ne pas utiliser
ces ajustements pour recaler les images de la porte de qualité.

| Source gauche | Outside p95 ΔE_ITP | Déplacement ajusté (px) | Énergie expliquée mouvement | Gain+biais seul | Corr. |diff|/gradient |
|---:|---:|---|---:|---:|---:|
| 22 (avant) | 0,000 | 0,000 / 0,000 | — | — | — |
| 26 (pulse) | 1,511 | +0,243 / −0,133 | 65,0 % | 0,2 % | 0,694 |
| 29 | 1,782 | +0,234 / −0,246 | 44,3 % | 0,1 % | 0,607 |
| 32 | 1,798 | +0,226 / −0,240 | 46,2 % | 0,2 % | 0,648 |
| 40 | 1,787 | +0,220 / −0,237 | 43,7 % | 0,2 % | 0,632 |
| 50 | 1,755 | +0,201 / −0,209 | 37,2 % | 0,1 % | 0,626 |
| 59 | 1,752 | +0,194 / −0,205 | 34,8 % | 0,1 % | 0,631 |
| 65 | 1,679 | +0,186 / −0,183 | 31,7 % | 0,1 % | 0,625 |
| 73 | 2,128 | −0,285 / +0,254 | 35,0 % | 0,5 % | 0,591 |

Entre 29 et 59, RMS luma hors halo ≈1,13–1,28 codes, moyenne signée de chaque canal <0,04 code,
donc l'écart suit surtout les contours/décalages spatiaux, pas une variation monotone de luminosité
globale. Le signe s'inverse après le deuxième pulse (73). La part non expliquée peut venir d'autres
déformations, de masques de décor, du ré-échantillonnage et aussi de l'état de grade local ; ces
chiffres ne prouvent pas la cause unique. Le code et les compteurs font de la plaque/calques la piste
prioritaire, plutôt qu'un défaut établi du masque d'effet.

## Mécanisme candidat, réfutable

`UpscaleStage::scene_pair()` attache à la paire sa carte réelle `SceneMap::for_pair()` ; en cas de carte
non disponible, le résultat manque. `LayerStage::arrive()` choisit une carte/affine sûre et appelle
`PlateTrack::step()`. Ce dernier (`layer_plan.cpp`) fait explicitement `forget()` quand `!pair`, car
il ne connaît plus le mouvement cumulé depuis la clé ; la prochaine paire sûre fait `Refresh`,
nouvelle clé B. Les pixels de toute la zone décor des sources suivantes et les affines cumulées
dépendent de cette décision. L'ajout seul du guide n'altère pas la source RGB de NVOF, prélevée avant
SPAN/grade ; il peut modifier sa disponibilité à l'échéance de rendez-vous asynchrone. A/B ont des
comptes de cartes attachées différents. Le même enchaînement de PTS/masques/affines/plaque serait
déterministe, mais les comptes globaux n'établissent pas que cet enchaînement a effectivement été le
même. Une autre plaque à la reprise et un différent cumul de caméra à fractions subpixel expliquent
le signal spatial persistent observé sans faire intervenir un halo résiduel.

Contre-hypothèses maintenues : l'historique du grade avant warp provient de paramètres écran
republiés sur un fil séparé, le rendu libplacebo peut avoir des états d'historique, et le sampler de
capture peut relire une composition. Il faut tester les mêmes vraies sources `0/1`, même RIFE actif,
puis la même synthèse sans calques/plaque mais avec NVOF/guide effectifs. Un témoin SPAN seul en
supprimant RIFE ne répondrait pas à la question.

## Commandes de discrimination prêtes, sous verrou détenu par le parent

`tools/bench/qualite/lumieres_prewarp_probe.py` lit les véritables commandes et TOML du banc rouge
sans toucher l'ancien dossier. Deux dry-runs et contrôle des quatre journaux historiques effectués :
la chaîne intégrée est attestée dans les quatre, les quatre sont **refusés** si on exige le mode guide seul.

```sh
python tools/bench/qualite/lumieres_prewarp_probe.py \
  --reference /tmp/kirari-hdr-pulse-interp-prewarp-x2-video-only-20261128 \
  --profile-from PROFIL_CHAUD_ORIGINAL \
  --out /tmp/kirari-prewarp-source-probe-20261128 --mode sources
```

La seule différence de capture : supprimer `--snapshot-interpolated`, garder RIFE ×2 et toute la
chaîne, 150 captures mixtes, vidéo seule ; retenir uniquement `t=0/1`, `left==right`, PTS exactement
dans la source FFprobe, même ID source dans A/B. Une répétition au même PTS dont les pixels ou le
résumé de masque divergent est signalée, pas remplacée arbitrairement. Accumuler résultats halo
et outside pour chaque source exacte, résumés de masque réels, et compter les PTS quiet communs.
Une source quiet fausse discrimine le défaut amont du warp ; des sources exactes et synthèses
inexactes isolent le mélange, calques de paires ou rendu de capture. Le rythme de capture mixte peut
lui-même changer l'échéance des cartes : conserver les preuves de route et ne pas conclure au-delà.

```sh
python tools/bench/qualite/lumieres_prewarp_probe.py \
  --reference /tmp/kirari-hdr-pulse-interp-prewarp-x2-video-only-20261128 \
  --profile-from PROFIL_CHAUD_ORIGINAL \
  --out /tmp/kirari-prewarp-guide-only-20261128 --mode guide-only
```

Cette ablation conserve `--scene-map` et le guide uniquement côté B, désactive explicitement
`[interpolation] layers=false, background_plate=false` de part et d'autre via l'interface TOML réelle
(`settings_toml.cpp:370`). Les deux réglages ne sont pas des options CLI ; `--no-scene-map` serait
incorrect (désactive aussi le guide). Le code ne journalise pas positivement les deux options off :
la preuve est le TOML avant/après, absence du journal d'activation plaque, du résumé calques (la
fonction retourne si les deux sont off) et absence des étapes/profils calques/plaque, avec preuve
positive de carte NVOF et grade avant warp ×2 dans les quatre passages. Garder les deux contrôles sans
pulse, les captures synthétiques, le même appareillage de PTS et la porte `motion_gate` inchangée.

Si le guide seul passe, on a qualifié **le guide seul avant warp** sur ce fixture ; le résultat intégré
reste rouge et la piste calques/plaque devient fortement étayée. Si le guide seul reste rouge, la
séparation source réelle / synthèse et la structure spatiale dicteront la suite. Si la chaîne intégrée
dévie encore après retrait du guide, ne pas abaisser les seuils ni attribuer tout écart au rendu HDR.

**Résultat matériel communiqué par le détenteur du GPU : guide seul vert, exit 0.** 45 synthèses
appariées, pulse p95 max 1,734, 33 PTS quiet p95 max 0,0471 et p99,9 max 0,0946 ; contrôle sans pulse
max 0,0493 / 0,1069. La porte originale est franchie sans désactiver NVOF ni le guide. La différence
persistante de la chaîne intégrée est donc liée à la présence des calques/plaque ou à leur interaction,
pas démontrée comme un halo du guide lui-même. Aucun nouveau seuil n'a été appliqué à ce résultat.

### Correctif ciblé à envisager après preuve

Pas de changement d'algorithme sur un simple soupçon. Diagnostic opt-in **implémenté statiquement**
`--debug --trace-scene-layers` : époque:SourceId@PTS de A/B, carte relue/trop tard/absente et ticket,
caméra affinée/résidu/affine, masque FNV exact et grille/affine des plans primaire/secondaire, actions
`Refresh/Use/None`, `Forget`, clé prévue et clé réellement copiée, affine cumulée, composes réellement
enfilées (pas leur temps GPU). Pas de nouveau polling/attente, aucune trace par défaut ; ne pas utiliser
ce mode pour les chronos. Le journal explicite aussi l'état des deux options calques/plaque dans ce
mode. Tests C++ options et SceneMap/PlateTrack écrits, non compilés pendant le verrou des chronos.

Après rebuild autorisé et avec le même profil chaud :

```sh
python tools/bench/qualite/lumieres_prewarp_probe.py \
  --reference /tmp/kirari-hdr-pulse-interp-prewarp-x2-video-only-20261128 \
  --profile-from PROFIL_CHAUD_ORIGINAL \
  --out /tmp/kirari-prewarp-trace-integrated --mode integrated --trace
python tools/bench/qualite/lumieres_layer_trace_compare.py \
  --base /tmp/kirari-prewarp-trace-integrated/base.log \
  --guided /tmp/kirari-prewarp-trace-integrated/guided.log \
  --report /tmp/kirari-prewarp-trace-integrated/rapport.json \
  --out /tmp/kirari-prewarp-trace-integrated/differences.json
```

Le parseur associe la paire par époque/PTS, vérifie SourceId, compare disponibilité/qualification et
masques/plaque/actions/affines. Il distingue différence exacte et différence matérielle (repère
diagnostique 0,05 px de travail aux coins pour une affine, sans aucune modification de la porte
ΔE_ITP). Les tickets sont locaux au processus. `--report` doit provenir de **ces mêmes passages**.
Quatre tests synthétiques CPU verts, notamment première carte tardive et divergence de clés maintenue
après reprise. Vérifier d'abord si l'écart spatial commence à un Forget asymétrique et si la suite de
clés explique les deux signes observés.

Suite du 29/11 : [diagnostic grade avant warp / écran à recette identique](grade-order.md), option debug
`--grade-at-screen` sans réglage persistant, mêmes fixtures, traces et PTS. Nouveau comparatif de qualité
et de lecture combinée à exécuter seulement après rebuild root.
Une qualification intégrée contrôlée pourrait attendre **uniquement en diagnostic** la vraie carte
de la paire (ou rejouer une suite enregistrée) pour A et B ; ne jamais remplacer une carte manquante
par une approximation, ni ajouter d'attente au chemin de lecture par défaut.

La stabilisation produit la plus conservatrice à explorer est une **suspension** de la plaque sur une
paire dont la carte manque : ne pas composer cette source, conserver éventuellement les pixels de
l'ancienne clé sous un état non utilisable et l'identité exacte de la paire manquante. Ne reprendre la
clé à la paire suivante que si l'on récupère **la carte complète et qualifiée de cette paire exacte**
dans la même époque/plan, puis la carte qualifiée courante, sans coupe/fondu, dans les gardes
de couverture/zoom/âge et de décor existantes. Si le pas récupéré aurait demandé `Refresh`, la source
clé de ce pas n'est plus disponible : oublier et reprendre le comportement actuel, sans réutiliser
une clé périmée. Une caméra `previous_refined()` seule ne prouve ni le masque exact ni les autres
gardes de la paire ; **ne pas combler le trou par elle seule**. `SceneMap::latest()` ne garantit pas
actuellement la rétention de la carte manquante (une autre peut l'avoir remplacée), il faudrait une
mémoire bornée d'une paire, clé/epoch/shot contrôlés. Cette variante est une proposition réfutable,
non implémentée ; la trace doit d'abord démontrer le mécanisme, puis un négatif occlusion/coupe et
une mesure de coût doivent la qualifier. Sans preuve, garder `PlateTrack::forget()` actuel, qui est
un refus géométrique sain. Les chronos de toute autre optimisation restent hors de cette
qualification d'image.
