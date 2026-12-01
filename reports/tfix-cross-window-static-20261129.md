# TemporalFix S1 — dépendances réelles et candidats sans cache de flot

29/11/2026. Revue ONNX **statique**, aucune inférence ORT complète ni exécution
GPU pour cette analyse. Source locale `temporalfix_s1_v1.1_op18_fp16.onnx`,
SHA-256 `90deed0d4b672c918e112a760107455a9a1689db22b5b45311b23953ab3dd35f`,
opset 18, 1761 nœuds, une entrée FP16 `[1,21,H,W]`, sortie `[1,3,H,W]`.
Vérifié par ONNX 1.23.2 ; dérivés fusion1 de S1 demi-taille 540×960 du profil
`build/chantier-nvidia/lot2-drba-reprise-20261128/profil/.cache/kirari/modeles/`.
Les poids de B2/confiance ont été comparés bit à bit au source par le plan
extracteur ci-dessous. Périmètre S1 seulement, pas de conclusion GPU s2/s3.

## Pourquoi un cache de paire de flot/confiance ne gagne normalement rien

Chaîne réelle du modèle : `/Reshape` réorganise les sept images ; `/Gather_6`
et `/Gather_7` sélectionnent l'indice **3** (image et traits) ; `/Gather_8` et
`/Gather_9` sélectionnent `[0,1,2,4,5,6]`. L'initialiseur `onnx::Expand_182`
de `/Expand` contient les temps **FP16** :

```
-1, -0.66650390625, -0.333251953125,
+0.333251953125, +0.66650390625, +1
```

L'entrée bloc 0 `/aligner/Concat_57_output_0` assemble, en C :

- `0..2` RGB P8 du centre, `3..5` RGB P8 de l'appui ;
- `6..9` traits P8 du centre, `10..13` traits P8 de l'appui ;
- `14` temps signé du rang d'appui.

Le premier poids `model.aligner.blocks.0.conv0.0.0.weight` (48×15×3×3)
a des tenseurs **distincts** pour les sept canaux centre et les sept canaux
appui : différence maximale `2.1875` entre les sous-poids de rôle dans l'ordre
des canaux correspondants ; les 432 poids du canal temps sont non nuls.
Ainsi, le renversement centre↔appui et temps→−temps ne bénéficie d'aucune
symétrie évidente du calcul, et le flot vers A n'est pas une négation/inversion
exacte du flot vers B (occlusions et grille de référence changent aussi).

Les blocs 1/2 affinent à niveaux 1/4 et 1/2 sur le flot précédent, avec RGB
et traits de l'appui *warpés*, masque/attributs et temps. La tête
`/conf_head/Concat_output_0` dépend encore du même flot et des différences
absolues centre/appui, de sa norme et de t. Les poids du canal t sont tous
non nuls à l'entrée de chaque bloc et de la tête. La tête est en lot de six
appuis, mais ses Conv n'agrègent pas le batch : aucune dépendance entraînée
entre appuis à l'intérieur de cette petite tête. Le mélange final combine
les appuis ; la réciprocité de deux fenêtres ne simplifie pas cette opération.

En fenêtre de centre i, la clé d'un calcul de bloc/flot/confiance est au moins
`(id_centre, id_appui, rang/temps signé, epoch, génération, forme, modèle,
recette d'ingestion)`. Si les centres avancent i→i+1 et les sources sont
distinctes, **toutes les clés dirigées changent**. On retrouve certaines paires
non ordonnées dans l'autre sens, jamais la même clé. Par exemple dans la
fenêtre i, le calcul (i,i+1,+1/3) ; dans i+1, (i+1,i,-1/3). Une fenêtre de bord
peut réfléchir le même appui avec des t opposés ou différents, donc pas de
réutilisation par identité d'appui seule non plus. Un cache exact d'une fenêtre
recalculée avec mêmes identités et temps pourrait fonctionner, mais son taux de
hit n'est pas établi ; une répétition de dessin à un autre PTS n'est pas par
elle-même une preuve que les entrées et la recette soient bit-identiques.

Le code `upscale_temporal.cpp`, `temporal_window.cpp` et
`tfix_fused_engine.cpp::TfixEncoderEngine::enqueue` réutilise déjà la matière
source, l'encodeur et la pyramide par identité/réduction ; le poids réutilisable
avant les convolutions dépendantes de la paire n'a donc pas été oublié. Ne pas
ajouter un cache de tous les flots/confiances par paire sans mesure d'appels
réellement répétés et de durée de vie de la clé. La proposition de réutilisation
à venir porte sur le **travail interne partagé**, pas sur une carte ancienne.

## Travail et formes des blocs demi-taille

Calculé à partir des formes inférées ONNX des dérivés et du poids de chaque Conv :
MAC = N×Cout×Hout×Wout×Cin/group×Kh×Kw. Ce ne sont pas des FLOP/latences/DRAM
mesurés ; ni activations, ni colle, ni reformat comptés. Les Conv séparable
`dw (group=64/48)` puis `pw 1×1` restent séparés dans B1/B2 dérivés.

| Bloc | Entrée NCHW | Sortie | GMAC Conv |
|---|---|---|---:|
| encodeur/source | 1×3×540×960 | 1×4×540×960 | 0,728 |
| B0 | 6×15×68×120 | 6×11×17×30 | 1,251 |
| B1 | 6×26×135×240 | 6×11×34×60 | 0,899 |
| B2 | 6×26×270×480 | 6×11×68×120 | 2,368 |
| confidence | 6×25×270×480 | 6×1×270×480 | 12,989 |

Tête = 74,2% des MAC de fenêtre (17,507 GMAC). Son graphe réel est 3 Conv,
2 LeakyRelu : `25→32` 5,59872 GMAC, `32→32` 7,16636 GMAC, `32→1` 0,22395
GMAC. B2 premier Conv `26→24`, stride 2 : 1,09175 GMAC. Confirme statiquement
où sont les candidats de calcul, pas les goulets du pipeline réel.

## Candidat 1 : partage linéaire du centre, plutôt que cache de flot

`/conf_head/Concat` réunit 3 RGB centre, 3 RGB warpés, 3 abs(diff RGB),
4 traits centre, 4 traits warpés, 4 abs(diff traits), flow xy, norme et t.
Ainsi **les canaux 0,1,2,9,10,11,12 sont invariants sur le batch de six appuis**,
non leurs différences absolues. On peut décomposer la première convolution
de la tête `25→32` en une contribution linéaire de ces sept canaux (une fois
pour le centre) et une contribution des 18 autres (par appui), ajouter le
biais une seule fois, puis appliquer LeakyRelu. Ceci est une identité en
arithmétique réelle — **pas** une garantie bit-identique FP16/TensorRT, à cause
des sommes réassociées et éventuels arrondis d'intermédiaire. Aucun nouveau
cache de confiance ou repli supprimé.

Économie arithmétique idéale de la première couche :
`5.59872 G × (7/25) × (5/6) = 1.306368 GMAC`, soit 7,46% de la fenêtre
avant colle. Pas de gain sur les deux Conv suivantes (après non-linéarité et
mélange des rôles). Le même principe aux premiers Conv B1/B2 économiserait
respectivement ~0,082 et ~0,245 GMAC ; le B0 lit aussi l'appui non warpé et
peut factoriser les deux rôles par source. Cependant tout B0 premier Conv ne
coûte que 0,0793 GMAC : une cache inter-fenêtres de ses deux projections
(2×48×34×60 FP16 ≈0,392 Mo/source, 2,74 Mo pour sept) économise au mieux
0,067 GMAC par centre avec deux rôles amortis ; trop faible comme premier essai.

Pour la tête, ne pas commencer par matérialiser globalement la contribution
centre `[32,270,480]` : 8,29 Mo FP16, ou 16,59 Mo FP32 si éviter un arrondi,
plus 6 relectures (49,8–99,5 Mo logiques) et un épilogue supplémentaire ;
peut coûter plus que le travail économisé. Le challenger pertinent est la
tuile native/CTA multi-appuis qui calcule le morceau centre une fois dans les
registres ou la mémoire partagée et complète les appuis avant l'activation.
Mesurer avec les mêmes données et l'ordre de somme de référence ; registre,
shared memory, occupancy, et éventuelle baisse de débit sur les groupes de
six. Si la réassociation ne tient pas la porte de justesse, abandonner ce
candidat sans seuil relâché. Aucune parité par la seule algèbre.

Piste secondaire : le canal temps est une constante par appui, mais un padding
zéro fait varier sa contribution aux bords/corners. Une tuile qui calcule
`t*ΣW_t valide` (au plus neuf classes de bord) avant l'épilogue économise
~0,224 GMAC dans la tête seule, plus le trafic du plan t répété. Ce n'est pas
un simple biais uniforme ; l'expression change l'ordre de somme. À mesurer
**après** les meilleurs chemins tête, pas d'expérience patrimoniale large.

## Candidat 2 : fusion de tête à comparaison de layout égal

Le meilleur essai à court terme peut rester la tête entière, comme l'envisage
déjà `docs/tfix-plafonds.md`, car les deux intermédiaires réels
`[6,32,270,480]` représentent 49.7664 Mo chacun en FP16 : deux écritures et
deux relectures = 199.1 Mo logiques par fenêtre, même si une partie peut rester
en cache. Une tuile `25→32→32→1` (LeakyRelu entre chaque) n'a besoin que de
son halo local : rayon 3 à l'entrée, 2 puis 1 aux intermédiaires pour une zone
de sortie. Respecter le zéro **à chaque couche** hors image, y compris biais
et activation (ne pas calculer une activation de halo en dehors de l'image
puis la traiter comme une vraie donnée). Conserver le dtype/arrondi entre
couches, mêmes poids et même padding. La capacité de mémoire partagée et la
surface de halo peuvent annuler le bénéfice ; profiler par bloc et valider aux
bords impairs, pas seulement pleine tuile. L'agent runtime traite séparément
le HWC8 du plan TensorRT et l'élimination des reformats ; il constitue un
challenger obligatoire à layout égal avant de juger la fusion.

Ordre d'essai proposé : profiler Nsys vrai chemin (colle/B2/head/blend/reformats)
sur même chaîne ; construire/inspecter tête TensorRT forte typée LINEAR/HWC8,
puis challenger fusion de tête ou partage centre au format qui gagne réellement.
Sorties conf et B2 contre oracle fp32 indépendant, puis parité du flot,
confiance **et** RGB final sur mêmes PTS, coupes, tenus, occlusions ; ensuite
ABBA chaîne combinée. Aucun chiffre de débit déduit des GMAC.

## Extracteur de matière réelle (CPU, plan vérifié)

`tools/bench/span_native/prepare_tfix_block_inputs.py` réutilise
`prepare_rife_block_inputs.capture_model` et sa promotion `fp32.promote`.
Il expose les *entrées* des dérivés B2 et conf du graphe source FP32, puis
arrondit une fois au FP16 logique NCHW, pour `qualify_trt_linear --input-nchw`.
Ce n'est pas un dump du backend fusionné et ne prétend pas reproduire ses
arrondis intermédiaires ; ORT CPU et le même `.f16` sont en revanche une bonne
entrée commune pour comparer les deux moteurs sans différence de corpus.

`reports/tfix-s1-b2-conf-capture-plan-20261129.json` a été produit **sans
session ni inférence ORT**. Il atteste le SHA de la vidéo, du poids, des deux
dérivés, les poids des dérivés contrôlés contre le source, les noms/formes
des taps et les PTS. `source-cut.mkv` est 1920×1080, **YUV420p10LE BT709 TV**,
chroma left ; ne pas perdre quatre bits via un RGB24 préalable. Le décor
est converti RGB48 à taille native (FFmpeg, pas l'upsampler spline du vrai
ingest GPU), puis chaque source RGB pleine taille est arrondie FP16 et
réduite exactement par le `pool_kernel` : 

```
F16 pixels -> FP32 ((p00+p01)+p10)+p11 -> *0.25 -> F16
```

Pas de resize générique pour la demi-taille. Le tenseur source est formé des
sept frames chronologiques en RGB par frame, `[1,21,540,960]`, centre rang 3.
Premier indice 2, PTS **83,125,167,209,250,292,334 ms** ; avant la coupe
connue à 501 ms. Les décodeurs de grille et les métadonnées prélèvement sont
archivés ; la conversion FFmpeg RGB48, sans deband, n'est pas une promesse de
parité bit avec l'ingestion du produit.

Taille brute d'une fenêtre : B2 40.4352 Mo + conf 38.88 Mo = **75,64 Mio**.
Deux fenêtres sur les deux rôles dépasseraient 150 Mio : la garde interdit
ce cas ; deux fenêtres d'un seul rôle sont admises. Une deuxième fenêtre
confiance seule `--first 13` couvre le second segment, PTS 542,584,626,667,
709,751,792 ms (une seule coupe à 501 ms selon le manifeste source-cut).
Le cumul première B2+conf et seconde conf vaut 112,72 Mio. Aucune copie du modèle ou
raw RGB source sur disque. Les noms, formes, SHA des `.f16`, de chaque source
poolée et fenêtre concaténée sont écrits dans `manifest.json` lors de l'exécution.

Tests synthétiques CPU du contrat : **6/6 verts**, aucun modèle complet exécuté.
Commande après feu vert (enlever `--execute` pour vérifier seulement la forme,
empreintes, PTS et checker ONNX) :

```bash
py=/home/ta2b/ajp-nvof-venv/bin/python
model=build/lecteur-zml/src/app/models/temporalfix/temporalfix_s1_v1.1_op18_fp16.onnx
p=build/chantier-nvidia/lot2-drba-reprise-20261128/profil/.cache/kirari/modeles/temporalfix_s1_v1.1_op18_fp16-fusion1-window-half-540x960-90deed0d4b672c91
"$py" tools/bench/span_native/prepare_tfix_block_inputs.py --model "$model" \
  --piece "$p-bloc2.onnx" --piece "$p-conf.onnx" \
  --video build/chantier-nvidia/lot2-combine-export-20261128/source-cut.mkv \
  --first 2 --out /tmp/kirari-tfix-s1-b2-conf-first2-20261129 --threads 2 --execute
```

### Extraction réalisée après autorisation CPU

Les deux exécutions séquentielles (`nice -n 10`, ORT CPU EP 1.31.0, deux
threads intra-op, un inter-op, décodeur FFmpeg deux threads) ont réussi après
le feu vert. Aucune inference CUDA/TensorRT pendant ce travail.

| Dump logique little endian F16 NCHW | Octets | SHA-256 résumé | Non-finies | Min/max |
|---|---:|---|---:|---|
| `bloc2-first002.input.f16` | 40 435 200 | `3d4e98a81e99…` | 0 | -1,62793 / 1,21777 |
| `conf-first002.input.f16` | 38 880 000 | `7dab6c42e969…` | 0 | -2,24609 / 3,11914 |
| `conf-first013.input.f16` | 38 880 000 | `8b9062ac49db…` | 0 | -21,92188 / 30,90625 |

Les fichiers ont été relus indépendamment par mmap : formes exactes, tailles
et SHA identiques aux manifests, tous finis. Le second segment élargit bien
la plage des activations de confiance ; aucune conclusion de qualité de
réseau n'en est déduite. Total brut **118 195 200 B = 112,72 Mio**.

- Entrées physiques `/tmp/kirari-tfix-s1-b2-conf-first2-20261129/` et
  `/tmp/kirari-tfix-s1-conf-first13-20261129/` ; fichiers logs homonymes `.log`.
- Manifests préservés : `reports/tfix-s1-b2-conf-capture-first2-20261129.json`
  et `reports/tfix-s1-conf-capture-first13-20261129.json` (SHA complets,
  fenêtre et sources après pool FP16, PTS, commande decode et empreinte des poids).
- Première passe B2 : `--input-nchw .../bloc2-first002.input.f16` ; pour
  la confidence, répéter `--input-nchw` avec les deux `.input.f16` nécessaires.

Le coût et la justesse des candidats head/layout/B2 sur ces entrées restent
à qualifier GPU ; le CPU a seulement créé et contrôlé leurs entrées communes.
