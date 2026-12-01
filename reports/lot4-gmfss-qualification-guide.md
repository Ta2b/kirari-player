# Lot 4 — exercice des voies GMFSS Union existantes

**Périmètre (CPU préparé, GPU non mesuré ici).** RTX 4070 Ti (SM 8.9), TensorRT 11.3.0 build 99, CUDA
runtime 13.5. La clé locale a été recalculée par `prepare::plan_build` sur le code Release courant, en
réutilisant l'UUID relevé par trtexec lors du lot 1 (la reproduction de la clé SPAN 720p du lot 1 est exacte).
Aucun chantier GMFlow, GridNet, IFNet ou nouvelle précision n'est rouvert.

## Plans et modèles locaux

Sources du paquet `build/lecteur-zml/src/app/models/rife` :

| Modèle | SHA-256 |
|---|---|
| `gmfss_fortuna_union_s05_pair.onnx` (demi-flot) | `7b8e76826304da62aaefd58fb6c9ae205bda0b6c1db67598ec8ff8fe72c921a6` |
| `gmfss_fortuna_union_fusion.onnx` | `8b50ad681f7c32ece405bd6a950f2e509931b0acc62f0064ef8efaa0b988e4b3` |
| `gmfss_fortuna_union_pair.onnx` (flot entier, hors banc initial) | `8a156ed4745a0bab614bb98eb7e9a55d0ab8b3cd745be9d996ec0f06f0bd7272` |

1080p remplie en 1920×1152, fusion/IFNet en 960×576. Les quatre dérivés et leurs manifestes sont
présents dans `~/.cache/kirari/modeles` ; les quatre plans exacts dans `~/.cache/kirari/engines` :

| Plan (clé locale `aji-v3-…engine`) | Taille | SHA-256 vérifié contre `.sha256` |
|---|---:|---|
| paire entière `6910bf1398905ddb6404817d13bf94044d8e78d0e075d5ed44fb4f5c85c6ca08` | 22,7 Mio | `38cfa763542bb7b8381253d10482657279d58ec8ee915c9ddbbda48defdf3cf8` |
| GMFlow extrait `1206ef13cc5cc919969421f474a893b0a32d9b8ebd43a54b71bc79391ccdfe89` | 20,1 Mio | `4bc668c9d2d4419598d3883fd3e94defcf48a840ddc7912b92fe96ffa6054106` |
| fusion entière `ecc934ab9fe847ecc2d89740bcbc1cb238a4e856d2772485258406d199a06c0a` | 29,4 Mio | `f5668ea49c3885d28d13abc8ede93bc3d493490efffb7465edcf79615592776b` |
| IFNet `bea66ef426e24207fd455f76e64fa71106a5208b505e3b366d6a793c2da6c967` | 24,1 Mio | `0fdc3f4a1bd154137dcf82521241da678c05d228cadaf4bc7e55fabc13c189a6` |

Le journal trtexec et le rapport Engine Inspector sont disponibles pour chacun. Les plans homonymes
plus anciens (notamment `47c0…` 970 Mio, `7b074…` 1921 Mio) ont d'autres clés de runtime/cache : ne pas
les substituer. Les trois premiers plans sont sans pavage L2 et l'IFNet au niveau 5 avec pavage, comme
demande le code courant. Pas de construction GMFSS nécessaire tant que ce périmètre ne change pas.

## Banc 1080p, ×2, GMFSS seul

`tools/bench/nvidia_gmfss_compare.py prepare` crée un profil isolé avec les quatre plans, les six dérivés
GMFSS, le paquet SPAN Balanced natif et les cinq morceaux TemporalFix demi-taille repris du profil lot2.
Il fixe et hache le binaire, le module, les modèles et le clip. Le profil initial effectivement préparé
était `/tmp/kirari-gmfss-lot4.nSCnIh`, avec clip-960.mkv (1920×1080, 24000/1001, SDR BT.709), intervalle
0–6 s et rendu fullscreen Wayland. Avec le schéma 2 du banc (preuve stricte des sorties et des PTS),
**préparer un nouveau dossier** pour le binaire Release effectivement reconstruit ; l'ancien manifeste
n'est pas réinterprété silencieusement. Une préparation sans nouvelles options reste le témoin initial SDR.

```sh
python3 tools/bench/nvidia_gmfss_compare.py prepare \
  --kirari build/chantier-nvidia/release-nvidia/src/app/kirari \
  --models build/lecteur-zml/src/app/models --video CLIP.mkv \
  --gmfss-cache CACHE_GMFSS_KIRARI --baseline-cache CACHE_KIRARI_TFIX_SPAN \
  --out /tmp/kirari-gmfss-lot4-nouveau --start 0 --seconds 6 --present wayland
python3 tools/bench/nvidia_gmfss_compare.py run --out /tmp/kirari-gmfss-lot4-nouveau --phase paths --telemetry
python3 tools/bench/nvidia_gmfss_compare.py run --out /tmp/kirari-gmfss-lot4-nouveau --phase reuse --telemetry
```

Pour la recette HDR comparée séparément, même préparation dans un **autre dossier**, avec
`--grade --system-hdr` et éventuellement `--scene-map`. Ces trois options restent identiques entre A/B et
sont inscrites dans le manifeste (SHA du manifeste dans chaque résultat). `--grade` modifie le réglage
isolé et `--system-hdr` laisse le choix système de sortie ; le banc exige **réellement** `HDR10 output
(PQ BT.2020)` et un grade actif (pas `grade unavailable` ni `grade off: HDR source`), sans repli SDR.
GMFSS ne bénéficie pas du grade avant le warp dans la chaîne actuelle ; ne pas interpréter ce résultat
comme l'activation du grade avant le warp. `--scene-map` exige des paires NVOF réellement lancées mais
toujours aucune substitution de la synthèse GMFSS par une image de caméra/RIFE. Aucun changement de
précision ni de facteur ; test distinct du SDR, pas une nouvelle option produit.

Le verrou commun est acquis par le script, ne pas l'imbriquer. Chaque phase fait chauffe A/B non comptée
puis ABBA (`--rounds 2` pour répéter), **cache seul** (`--trt-cache-only`). A/B partagent les réglages
CUDA, SPAN Balanced FP16 natif après interpolation, TemporalFix Light demi-taille, `--motion=gmfss --rife=2`,
demi-flot vrai, grade désactivé et no-scene-map dans le témoin SDR initial, pas de GMFlow rapide, pas de composition GMFSS ni
mélange RIFE. Phase paths : seul `--gmfss-native`/`--no-gmfss-native` diffère. Changer le moteur préféré
en `tensorrt` serait un mauvais témoin (SPAN et TemporalFix changeraient aussi). Phase reuse : seulement
`--gmfss-feature-reuse`/`--no-gmfss-feature-reuse`, sur voie native retenue. `--dense-span` lors d'une
nouvelle préparation permet le diagnostic sans reprise/tuile SPAN ; ce n'est pas le résultat par défaut.

Valider la recette réelle avant de comparer les chiffres : `GMFSS union : à chaque instant en 1920x1080`,
paire `s05` et compteurs pairs/fusions non nuls, aucun RIFE entre clés, caméra, repli de TemporalFix ou
construction. En natif, le garde intégré doit retenir **la paire et la fusion** ; noter le mélange
FeatureNet/MetricNet, le verdict IFNet/GridNet et le verdict GMFlow (attendu TensorRT au regard des
archives, mais ne pas l'affirmer sans le log). `GMFSS paire native, A reprise [sans copie]` prouve que
l'ablation touche du travail réel ; son absence en B et présence en A sont requises. Le témoin entier
porte les étapes `moteur 6×1152×1920` et `moteur 3×576×960`, pas les étapes `GMFSS paire/fusion native`.

Les logs au chargement comprennent les temps de morceaux et PSNR ; ce sont des témoins de sélection,
pas les chronos ABBA. Le fichier `gpu_stage`, les TSV et la télémétrie séparent paire (neuve/reprise),
splats, fusion, SPAN, p50/p95, délais p95/p99, retours Wayland, VRAM, température et fréquence GPU.
Le coût du réglage natif au chargement est à distinguer du service en lecture (il peut être répété
entre processus). Sous 23,976×2 la cible est 47,952 i/s confirmées ; la borne stricte du script exige
98 % de ce débit, 0 manque/0 perte, au moins 90 % des images neuves confirmées. Les dessins tenus,
coupes, fusions anticipées perdues et compteurs de travail peuvent expliquer un débit inférieur ;
ne pas confondre cette observation avec un gain de calcul. Les paires et fusions produites doivent
être comparables entre A/B avant d'attribuer un gain. À cette taille la chaîne combinée peut échouer
à la cadence même si le natif gagne : le vrai budget comprend paire + splats + fusion + 2 SPAN par
période source (et TemporalFix), pas seulement la fusion ; conserver les résultats négatifs.

Le contrôleur du schéma 2 reprend la lecture stricte du banc d'ablation : rattacher le `present_id`
de chaque présentation aux horodatages positifs du vrai `*.screen.tsv`, dédupliquer dates partagées,
archiver les PTS confirmés et distinguer pertes/abandons/soumissions. Ni un `feedback_id` du seul TSV
ni le débit de soumission ne remplacent ce retour. Le niveau effectif Wayland et la fréquence physique
doivent concorder avec le journal ; PTS dans la fenêtre demandée (début ±100 ms, durée ±250 ms), mêmes
bornes entre passages ±100 ms et au moins 90 % des PTS confirmés en commun. Un passage dont la recette
ou les retours sont invalides est conservé mais arrête la phase, y compris à la chauffe ; aucune valeur
de `deadline_pass` ne peut indiquer un succès si la validation échoue. La phase `reuse` n'est acceptée
qu'après un `paths` complet et valide, de même SHA de manifeste. Huit tests synthétiques CPU verts
(`python -m unittest discover -s tools/bench -p test_nvidia_gmfss_compare.py`) ; aucun test de lecteur
ni GPU de ces nouveaux contrôles n'a été exécuté dans ce sous-lot.

Qualité : le garde natif demande 45 dB au pire par sortie contre TensorRT, pas une preuve indépendante.
Avant promotion, exporter en FFV1 les deux recettes identiques sans contrainte temps réel (ajouter
`--keys=0.5:export-lossless=…mkv` à un lancement avec mêmes paramètres, comme le lot2). Contrôler
FFprobe format/couleur/timestamps et nombre d'images ; comparer les mêmes PTS avec PSNR par image,
erreur max/p99, lues aux traits, aplats, pans, occlusions et coupes. Pour la reprise FeatureNet, viser
bit-identique si calcul identique, sinon mesurer d'abord le bruit de répétition du même chemin (splats).
L'oracle CPU PyTorch/ONNXRuntime des outils `tools/gmfss/emul_pair_native.py`, `emul_mix_native.py` et
`tools/bench/qualite/gmfss_instants.py` reste utile sur des fixtures indépendantes et mêmes poids ;
le témoin TensorRT seul ne justifie aucun abaissement du garde. Pas de promotion sur un passage court.

## Suite Sharp1/C48 (inventaire CPU seulement)

Dans `models/onnx`, tous les modèles FP16 et paquets natifs `.span8` sont présents :

| Poids SPAN | SHA-256 source (préfixe) | Clé TRT 1080p (préfixe), disponibilité |
|---|---|---|
| Balanced C64 | `b308e93c3dda3c4f` | `e9d879f9d385…` présent dans le profil lot2 |
| Sharp1 Balanced C64 | `dde763c8202cfeba` | `fb67f82f69d0…` absent |
| Performance C48 | `7b804d87320f37b7` | `9d063f4cc97f…` absent |
| Sharp1 Performance C48 | `72246eded3aab52f` | `6d6f5e7ce3e2…` absent |

Les paquets `fp16c` des quatre poids sont présents dans le cache personnel ; Performance C48 normal
possède aussi `fp8c`. Le mot Performance dans le **nom des poids** C48 ne doit pas changer le cran
de précision : comparer d'abord FP16 sur les deux voies avec le même poids, notamment Sharp1 et C48.
Un changement de C64 vers C48 ou Sharp1 est une recette de qualité différente, pas une ablation de
backend. Construire les plans TRT manquants seulement si la campagne suivante est explicitement lancée,
avant le chrono et sous le verrou ; Engine Inspector et oracle indépendants obligatoires.
## Première lecture réelle ×2, 28/11 au soir

Profil schema2 `/tmp/kirari-gmfss-lot4-20261128-sdr-v2`, binaire Release `ca7fba6684e2cec44f8d44997164e5755edf86449e93684986b0b8a95ad06d96`, mêmes neuf plans/16 dérivés, SPAN Balanced + TemporalFix Light demi-taille et GMFSS seul demi-flot, 1080p → 4K, 165 Hz Wayland, six secondes, fenêtre 1280×720. `paths` deux chauffes puis première A/B mesurée ; le banc s'arrête avec exit1 au premier écart de PTS, comme prévu. Il ne produit pas de verdict ABBA comparable.

| Passage | Natif hybride (GMFlow TRT) | GMFSS entier TRT |
|---|---:|---:|
| Chauffe : images réellement visibles/s | 34,97 | 29,00 |
| Première mesure : images réellement visibles/s | 34,54 | 29,54 |
| Première mesure : instants manquants | 73 | 106 |
| Première mesure : couverture des retours | 99,04 % | 99,44 % |
| Première mesure : paire GPU p50 / p95 (ms) | 19,46 / 21,80 (FeatureNet repris) | 25,48 / 28,36 |
| Première mesure : fusion GPU p50 / p95 (ms) | 20,00 / 21,52 | 28,69 / 30,76 |

Le témoin natif garde réellement FeatureNet sur 91/105 paires, GMFlow reste TensorRT, fusion/IFNet CUDA retenus au chargement par les gardes locales. Le chemin entier réalise 85 paires/60 fusions vs 105/77 côté natif ; 149 PTS communs soit 84,18 % du plus petit passage, sous les 90 % requis. Les chronos d'étape ne concernent pas le même travail et ne sont pas une preuve de gain combiné. **Aucune voie n'atteint ici le ×2 réel (47,952 i/s)** ; même les chauffes ont des instants manquants. Une fusion native ~20 ms + paire réutilisée ~19,5 ms + splat/TFix/SPAN ne laisse pas la marge nécessaire sur cette recette, sans conclure abusivement que tous les temps s'additionnent (voies GPU possibles). Ne pas lancer `reuse` sur ce `paths` invalide ; le prochain test est un export FFV1 sans horloge, même source/coupe et exactement les mêmes PTS/quantité de travail, puis analyse indépendante. Les lectures HDR/grade et les hauts rafraîchissements restent distincts. Logs/JSON/TSV/télémétrie bruts dans le profil indiqué ; manifeste léger à archiver.

### Export de même travail (29/11 00:04), sans échéances

`build/chantier-nvidia/qualifier-export-combine.py --motion gmfss` reprend le profil SDR schema2 (SHA du binaire/module, des modèles, des plans et dérivés contrôlés, cache seul) et le témoin `lot2-combine-export-20261128/source-cut.mkv` de 24 sources 1080p, coupe et dessins tenus connus. Export sans horloge de lecture, mêmes TFix Light + GMFSS demi-flot ×2 + SPAN Balanced natif ; FFV1 4K yuv420p10le. Deux voies réellement confirmées dans la portion **export** du journal, 11 paires et 11 fusions GMFSS chacune, aucune passe RIFE, 47 images aux mêmes PTS (max erreur 0,5 ms, répétition exacte de coupe), fin de fichier. PSNR relatif min 69,19 dB entre les deux exports ; ne constitue pas l'oracle FP32 indépendant.

| Mesure de sortie export | Natif hybride | TRT entier |
|---|---:|---:|
| GMFSS paire p50/p95 (ms, 10 reprises côté natif) | 20,14/22,74 | 25,49/55,87 |
| GMFSS fusion p50/p95 (ms, 11) | 19,92/22,74 | 28,39/44,99 |
| Temps export journalisé (s, un passage) | 1,1 | 1,2 |

Un premier vrai témoin de **travail égal** favorise la découpe hybride sur ces stages, sans déduire de gain robuste de débit d'un seul passage ni de performance temps réel des dessins tenus. Archives légères `build/chantier-nvidia/lot4-gmfss-export-work-20261129/`, bruts vidéo dans `/tmp/kirari-gmfss-export-work-20261129`. L'expérience supplémentaire `--gmfss-reuse-ablation` compare les deux voies natives, seule la réutilisation FeatureNet change, exige exactement les mêmes 47 images et les mêmes empreintes des images décodées. Cela remplace la phase `reuse` de lecture non admissible, pas son éventuelle mesure temps réel.

### Ablation FeatureNet en export : travail égal, mais contraste numérique invalide

`lot4-gmfss-export-reuse-red-20261129`, même témoin et même binaire. 47 PTS identiques et coupe/EOF, 11 paires/fusions des deux côtés, 10 paires reprises vs zéro. Paire avec reprise p50/p95 18,95/21,39 ms, sans reprise 21,98/27,47 ms ; fusion 19,35/21,80 vs 19,76/22,32 ; durée export arrondie 1,0 s des deux côtés. Empreintes des images décodées **différentes** (PSNR relatif min 70,13 dB), exit1 comme prévu. Le choix automatique de précision a effectivement varié : MetricNet f16 et tête f32 côté reprise, MetricNet f16 côté no-reuse, queue fusion f16 vs f16 et tête f32, autres micro-routes possibles. Ce n'est donc pas un duel à arithmétique identique ; ni la différence de pixels ni ~3 ms de paire ne peuvent être attribués uniquement à FeatureNet. Prochaine preuve : même objet/même route qui alterne feature fraîche/réutilisée, oracle exact sur sortie intermédiaire et finale, puis benchmark sous route figée vérifiée. Ne pas abaisser la parité bit à bit pour cet ordonnancement et ne pas réactiver des noyaux GMFSS en pause.
