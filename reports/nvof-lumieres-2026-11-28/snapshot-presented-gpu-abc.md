# Banc GPU minimal A/B/C — observateur du grade

29/11/2026. Plan **non exécuté** ; à lancer après le build groupé approuvé et
sous verrou GPU. Le patch `snapshot-presented-staging.patch` est maintenant
appliqué tel quel dans les dix fichiers du lecteur/tests ; `cmp` des dix fichiers
avec le candidat privé, `git apply -R --check`, `git diff --check` sur le périmètre
et `git apply --check` du packing décor indépendant : exit 0. Pas de build depuis
l'application.

## 1. Isoler le shader (trois images, cinq rendus maximum par instance)

Objectif : établir la sensibilité réelle de `2-area.hook`, indépendamment de
l'horloge du lecteur, et vérifier qu'une lecture de texture n'avance pas son
état. Adapter localement le harness `tests/unit/render/grade_gpu_support.h` :
`graded_image` détruit sa texture de sortie après téléchargement, donc extraire
dans le test une fonction `render_once` qui permet de garder la texture jusqu'à
la lecture. Garder le vrai `Grade::hooks()`, PQ, RGBA16 et le même shader, sans
remplacer la récurrence par le probe CPU. Pas de `steady` entre les images.
Fixer `set_video_fps(24)`, `params.peak=kPeak`, `params.shadows=0`, aucun LUT
ni guide, `sdr_tm=0`, `dither_params=nullptr` et `peak_detect_params=nullptr`
dans **toutes** les branches pour isoler le stockage de zone. Contrôler
`pl_renderer_get_errors().errors == PL_RENDER_ERR_NONE` après chaque rendu,
le device matériel réel (le harness permet aussi un backend logiciel), et
activer `KIRARI_TEST_VULKAN_VALIDATION=require` si la couche est disponible.

Mire `kSide × kSide` comme `grade_gpu_effects_test.cpp::halo` : fond uniforme en
RGB PQ de 20, 35, puis 27 nits (A,B,C) ; bande centrale 48 colonnes à 130 nits,
un carré 16×16 encore plus clair à 195 nits. Codes source de la mire via
`nits_to_pq`, alpha 65535. Le fond donne une variation douce sous le seuil
théorique `.12` ; vérifier la discrimination réelle, la carte calculée ne se
réduit pas au PQ de fond. Fixer ces valeurs avant le passage et archiver les
images d'entrée. Si la mire ne distingue pas le contrôle négatif, tester
ensuite la grille de fonds (10,20,15), (35,65,45) et bandes 90/160 nits comme
une **nouvelle** campagne de calibration documentée. Pas de choix a posteriori
des seuls pixels qui passent.

| Instance Grade/renderer neuve | Séquence | Sorties à garder |
|---|---|---|
| REF | render(A), render(B), render(C) | B, C |
| HIST | render(A), render(B), render(B) (ancien snapshot), render(C) | B au premier/deuxième rendu, C |
| OBS | render(A), render(B), download(B), download(B), render(C) | B et ses deux lectures, C |
| REF2 | render(A), render(B), render(C) | B, C (répétabilité) |

Pour chaque texture, même format et couleur ; la lecture est `pl_tex_download`
sur la texture B encore vivante (`host_readable`), aucune 2e invocation de
`pl_render_image`. Les séquences sont isolées et sérialisées sur le même GPU.
Témoin REF2 obligatoire : comparer SHA des RGB et max/p99 des écarts de codes,
noter alpha séparément. Gate :

- REF=REF2 sur B et C ; si non identique, déterminer la cause ou quantifier le
  bruit de répétition avant d'évaluer l'observateur. Ne pas élargir les seuils
  du grade existant pour faire passer le test.
- HIST C doit différer reproductiblement de REF C, au-delà du bruit du témoin ;
  noter fraction de pixels, max/p99, crops et luminance PQ en nits avec la
  même conversion. Si non, résultat non discriminant, pas de RED déclaré.
- OBS B lu deux fois = même codes exacts, OBS C = REF C ; pas de changement
  d'historique induit par le téléchargement. Le helper actuel lit déjà chaque
  sortie une fois, ce n'est pas gênant : un download supplémentaire ne rend
  pas une image. L'hypothèse d'absence de modification par lecture est ce que
  l'on vérifie. Les anciens écarts de +1.code de *rendus* successifs dus au
  `history+1` ne justifient pas d'écart entre deux lectures de la même texture.

Contrôle bonus court si nécessaire : HIST2 lit B par deux rendus supplémentaires
et donne une borne de sensibilité pour plusieurs snapshots d'un même PTS. Pas
d'inférence de performance à partir du coût de téléchargement du microbanc.

## 2. Quatre passages du vrai lecteur, mêmes PTS, 24 i/s

Ce test tranche le nouveau chemin `PlaceboScreen`, différent du test shader.
Préparer une seule petite vidéo BT.709 SDR 640×360, CFR 24 : 48 images A (2 s
d'échauffement), B à l'image 48, C à l'image 49, puis 24 images de fond C.
Etiqueter les pixels avec un minuscule compteur de frame dans un coin pour
distinguer les vraies sources, hors bande centrale mesurée. A/B/C ont les
mêmes formes que la mire GPU ; les codes SDR de fond (70,96,84) et la bande
claire 190 sont un point de départ, pas une affirmation de nits via le
pipeline SDR→HDR. Exporter en YUV420p BT.709 lossless (FFV1 ou H.264 lossless),
archiver SHA et `ffprobe -show_frames` des PTS. Respecter le time base réel
(par ex. 2.000 et 2.042 en MKV, pas un arrondi imposé par le test).

Tous les passages : écran HDR10 actif, même mode/résolution, même settings
isolés et grade utilisateur vrai. Reprendre la préparation d'environnement
et de profil HDR de `tools/bench/qualite/lumieres_gpu.py` ; ne pas réutiliser
un réglage persistant utilisateur modifié par un passage antérieur.
Pas de SPAN, RIFE, TemporalFix, NVOF ou guide dans **cette isolation**. Options
communes (à compléter par `--data-dir=...` fraîche copie et par les chemins
de votre binaire/vidéo ; mode test `--no-scene-map` volontaire) :

```bash
kirari play "$fixture" --debug --mute --no-resume --window=640x360 \
  --present=wayland --seconds=4 --no-upscale --rife=0 --no-scene-map \
  --no-effect-highlights --grade-at-screen --trt-cache-only \
  --data-dir="$profile" --stats="$run/present.tsv" \
  --snapshot="$run/test.pq.ppm" --snapshot-media-at="$pts" \
  --snapshot-frames="$count" --snapshot-video-only
```

| Passage | Armer à | Compte | Mode PPM |
|---|---|---|---|
| H-C | C | 1 | historique (options ci-dessus) |
| H-BC | B | ≥2 jusqu'à C exact | historique |
| P-C | C | 1 | ajouter `--snapshot-presented` |
| P-BC | B | ≥2 jusqu'à C exact | ajouter `--snapshot-presented` |

Chaque fichier est rattaché à sa ligne `instantané ... pts ... paire ... instant`
et à sa ligne `present.tsv`, pas à un numéro d'instantané supposé. Si B est
répétée plusieurs fois à l'écran, choisir un count suffisant pour atteindre
le premier C exact ; compter ces captures et les répétitions effectives.
Si une paire/PTS est manquante, si la séquence de vrais PTS avant C diffère,
si C lui-même est sautée, ou si un état écran/grade/redessin diffère, le passage
est **inconcluant**, à rejouer. Ne jamais substituer la source suivante.
Laisser la trace de refus/caps et la raison de l'absence de fichier. Vérifier
le log HDR10 PQ BT.2020 grade actif, aucune source prégradée, identités réelles,
et côté P les logs `codes écran`, profondeur et génération/époque/slot/signal.
Pas de captures multi-PPS comme observation neutre par supposition : elles
peuvent aussi modifier la cadence (readback/disque) ; contrôler les stats.

**Comparaisons à C :** H-C vs H-BC, tous deux dans l'ancien RGBA16 (dernier rendu
historique à C commun aux deux) ; P-C vs P-BC, même format de cible et profondeur
déclarée, avec `--snapshot-presented`. Répéter en ordre alterné, au besoin
une répétition C-only par mode pour mesurer la stabilité. Les H sont les
contrôles négatifs du double rendu. La porte obs est P-C=P-BC en codes écran
à C à état/PTS identiques (ou diagnostic de variance du témoin répété).

**Interdit :** comparer H-C et P-C en demandant identité 16-bit. Un PPM16
`rgb10a2` est une représentation injective des **10 bits** écran, pas RGBA16
de haute précision. Si une comparaison qualitative inter-mode est utile,
ramener explicitement les deux aux mêmes codes écran ou décoder en nits avec
provenance déclarée ; ce n'est pas l'oracle de non-mutation. P-C=P-BC à 10 bits
ne prouve pas par lui-même l'égalité interne du calcul FP32 : c'est pourquoi
le microbanc RGBA16 et son contrôle de sensibilité sont complémentaires.

Contrôle UI/subtitles : ajouter un sous-titre app visible et l'UI sur B dans
une campagne séparée. La vraie cible garde ces overlays, le PPM doit les
exclure. Une composition gardée déjà avec sous-titres donne un refus explicite
acceptable pour ce staging ; une réussite avec les pixels des sous-titres est
un échec. Tester la cible directe propre sans overlay, puis texture propre
avec blit si le format/caps réels le permettent. Pas d'affirmation de parité de
dither/composition/contexte swapchain sans ce test.

## 3. Après le contrôle minimal

Seulement après ces preuves, répéter les comparatifs grade préwarp/écran des
épisodes réels et contrôle quiet **avec traces de carte exacte identiques**
et clips continus. Réintroduire guide, calques, plaque et modèles de manière
explicite ; le test minimal sans NVOF ne prouve pas la fiabilité visuelle du
pipeline intégré. Garder l'ancien oracle et le repli sous grade préwarp tant
que Replay et composition ne sont pas qualifiés. Aucun changement de défaut.
