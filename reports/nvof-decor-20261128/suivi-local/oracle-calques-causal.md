# Oracle réutilisable de composition multicalque : endpoints accessibles et milieu caché

29/11/2026. Suite de [segmentation et consensus](segmentation-consensus.md). **Aucun changement de runtime, aucun nouveau calcul lourd, aucune extraction réelle ou GPU dans cette tranche.** On veut une preuve qui décide s'il est justifié de construire un segmentateur causal, pas un autre réglage du masque NVOF sur les dix captures déjà négatives.

## Ce qui est séparé maintenant

L'ancien test de 408 patches avait les deux affines du vrai milieu, donc un avantage géométrique oracle. Le nouveau `oracle-calques-causal.py` a quatre voies séparées :

| Route | Géométrie | Propriété / visibilité | Permission du lecteur |
| --- | --- | --- | --- |
| `causal_full` | fit des endpoints A/B + éventuel seed antérieur | labels oracle A/M/B, visibilité mutuelle, sweep | aucune, borne haute du décor visible hors sweep |
| `geometry_oracle_full` | affine A→M et M→B des vraies paires | les mêmes labels/sweep | aucune, borne haute |
| `causal_permission` | fit endpoints A/B | idem | masque du vrai planificateur de cette paire espacée, si fourni |
| `geometry_oracle_permission` | affines oracle | idem | idem |

**Causal** qualifie ici le mouvement, pas les labels du milieu : même les labels sources sont oracle (annotation indépendante), et M fournit la visibilité vraie par définition de cet oracle d'occupation. Cette limitation est intentionnelle. Si la composition ne réussit pas même avec cette information supérieure, apprendre/segmenter automatiquement le masque ne suffira pas ; si elle réussit, le second chantier est de prédire ces labels et cette visibilité sans M. Le programme termine le fitting avant de charger le moindre label ou RGB de M ; le RGB de M n'est utilisé ensuite que pour mesurer l'erreur et afficher la vérité cachée. Changer sa couleur dans un test ne change aucun pixel de G. Un seed dont la dernière information est postérieure à A est refusé avant lecture de M.

### Fit accessible, non réglé sur le résultat Nia

- Coordonnées des centres continus, affine A→B dans les pixels natifs de travail 1920×1080, puis rebasée sur le crop SPAN ×2. Seed Nia issu uniquement de la paire antérieure finissant en A (`rejeu-deux-locaux.cpp` lit les paires successivement) et extrapolée au vrai intervalle PTS. Le seed est enregistré avec `source_ids` et `through_pts_us`, ou identité si absent. Aucune composition des affines passant par M dans ce chemin ; `A→t` utilise la même loi affine linéaire que le warp, `t=(PTS_M−PTS_A)/(PTS_B−PTS_A)`.
- Sur chaque calque oracle des deux endpoints : pistes de patches RGB 5×5, grille spatiale fixée, fenêtre ±3 pixels autour du seed et halo de visibilité supplémentaire. Le patch doit être texturé (écart-type d'un canal ≥4) et sa vraie vallée distincte doit être réfutée (coût RGB moyen meilleur ≤ la moitié du second minimum séparé, second ≥4). Affiner la vallée locale jusqu'au 1/16 de pixel plutôt qu'une parabole biaisée par l'échantillonnage. Cette recherche bornée **ne prétend pas réfuter un alias hors fenêtre** ; un seed incorrect ou un motif ambigu peut échouer. C'est un estimateur diagnostic nouveau et figé avant Nia, pas du NVOF ou LK runtime prétendument paritaire.
- Damier déterministe fitting/holdout spatial ; ≥12 appariements de chaque côté et rang affine complet, ajustement explicite puis retrait des résidus >0,5 pixel de travail. Holdout spatial : p95 de résidu affine ≤0,5 pixel, visibilité des patches sous l'affine finale, moyen/p95 de maxRGB bas-échelle des patches ≤4/12 codes (mêmes nombres diagnostiques précédents, ici sur moyenne d'un patch, **pas** la même preuve atlas). Le retour B→A est ajusté indépendamment par le même procédé ; fermeture aller-retour p95≤0,5. Rapport de l'attrition, des deux candidats et de leur résidu, même si le fit est refusé. Pas de G causal si fit rejeté. L'ajustement sur endpoints espacés ne dépend pas des anciennes paires de M et ne sélectionne pas un modèle sur le RGB caché.

### Composition oracle et bords

Les labels sont exclusifs : `1` grille, `2` décor lointain (ou autres identités positives), `0` acteur/occulteur, `-1` inconnu. Chaque pixel visible de M doit retrouver **la même matière dans les deux sources**, et ses 16 taps Catmull-Rom doivent tous appartenir à cette matière (pas de clamping en guise de visibilité). Visibilité dans une seule source ou matière inconnue ⇒ RIFE. Le sweep fourni séparément doit au moins contenir l'union des trois occupations observées de l'acteur ; il doit aussi comprendre le trajet conservateur entre les poses et les incertitudes, pas seulement ces silhouettes. L'outil ne suppose aucun z-order par vitesse. Une identité d'acteur suivant la même affine est toujours RIFE. Aucun pixel du sweep ou inconnu ne peut changer.

G est une moyenne affine uniforme `(1−t)A_w+t B_w`, alpha **binaire** par matière (pas de micro-alpha photo, pas de vote source). L'outil ne tente pas de cacher un mauvais raccord : il compte les injections hautes de couture du support (>12 codes) hors arête entre deux labels vrais différents ; les coutures à un bord matériel vrai sont rapportées séparément et leur erreur au vrai milieu mesurée, notamment p95/p99,9. Si un halo de protection coupe la matière périodique elle-même, la couture reste non prouvée. La permission optionnelle est distincte du sweep ; elle ne peut augmenter la visibilité commune. Pour les triplets Nia espacés, aucun rejeu planificateur direct n'existe encore : `permission:null`, voies permission déclarées **indisponibles**. Interdit de fabriquer la permission en composant les masques des deux paires adjacentes qui ont vu M.

## Test informatif minimal et held-outs figés

Premier triplet recommandé **f37→f39, f38 cachée**, parce que les tenseurs SPAN pleine largeur f37 et f38 sont déjà sur disque. PTS1266557000→1266640000, f38=1266599000, fraction **42/83**, seed seulement f36→37. La comparaison est donc une vraie source intermédiaire et non le PTS synthétique t5/7 sans vérité ; les captures GPU propres précédentes restent des témoins visuels indépendants.

Calibrage figé f35→37, f37→39, f39→41. Held-out 1 f70→72,72→74,…80→82 ; held-out 2 f90→92,…100→102. Conserver les entrées en annotation avant d'examiner les sorties ; pas de tri après résultat. Le manifeste de 15 triplets est généré depuis le TSV/PTS, sans aucun pixel extrait, et contient toutes les matrices/identités, PTS et chemins. Chaque paire consécutive partage l'endpoint et permet le transport du masque d'un milieu au suivant à travers cette vraie source commune (avec sa géométrie selon route). Les résultats sont séparés en calibration/held-outs ; il faut une séquence ≥3 triplets held-out positifs et changement ≤5% de l'union dans le domaine de mesure transporté commun sur chaque calque cible. Une paire vide n'est jamais une preuve de stabilité.

### Annotation de l'oracle réel, indépendante du résultat

L'annotation réelle est une **estimation humaine de la visibilité**, pas un oracle mathématiquement exact. Annoter sur les vraies RGB natives au même PTS, sans voir ni choisir le rendu G/RIFE ; sauvegarder un masque dense ou des polygones, inspecter les overlays. Tracer grille/panneaux physiques et contour de silhouette (incluant vêtements/cheveux/effets où ils intersectent le décor), nommer le second plan seulement où réellement identifiable, marquer les zones ambiguës `-1`. L'ordre des polygones suit les propriétaires visibles : vraie matière derrière d'abord, acteur et incertitude devant ensuite. Ne pas contourner une région de grille seulement parce qu'elle a un mauvais score, et ne pas remplir un rectangle autour de la ROI sans respecter les vrais bords. À la frange anti-alias et aux détails indécidables, préférer une bande inconnue explicitement conservatrice. Si le refus dépend uniquement de la bande inconnue d'une annotation approximative, ne pas conclure à une impossibilité mathématique : l'oracle **synthétique exact** et l'audit du contour restent nécessaires.

Format `f037.labels.json`, `f038.labels.json`, `f039.labels.json` :

```json
{"polygons":[
  {"label":1,"points":[[2,4],[18,4],[18,20],[2,20]]},
  {"label":0,"points":[[9,8],[12,8],[12,17],[9,17]]},
  {"label":-1,"points":[[8,7],[13,7],[13,8],[8,8]]}
]}
```

Exemple **synthétique**, coordonnées non valables pour Nia ; le fond par défaut est inconnu. Les coordonnées réelles sont celles des pixels natifs 1920×1080. `sweep-037-039.json` emploie le même format, label `1` pour la zone interdite ; tracer l'enveloppe conservatrice du mouvement continu entre les trois poses avec marge du filtre, pas seulement leur intersection. L'outil refuse un sweep qui n'englobe pas toutes les silhouettes annotées. Les formats `.npy` de labels/masques natifs sont acceptés si plus précis. Geler les annotations et les empreintes (manifeste, labels, sweep) avant les held-outs.

### Mesures et limites de ce premier rendu

- Même texture SPAN native reconstituée, crop pleine largeur y704–1080 (sortie 3840×752) avec halo ; évaluer un domaine intérieur fixé x24:1896/y736:1064, pas la frontière artificielle du crop. Aucun claim sur l'écran complet, le haut du personnage ou le décor loin hors crop ; pour un second plan réellement visible ailleurs, préparer un crop/full distinct avec ses labels. Les synthèses exercent deux affines différentes et un acteur traversant les deux.
- ROI source fixées : grille loin x90:315/y855:1005, près personnage gauche x640:830/y800:1020, droite x1280:1440/y800:1020. Rapport couverture sur le rectangle entier **et** part de la vraie matière connue hors sweep ; l'oracle ne gagne pas en retirant presque tout le dénominateur. Support connu mini128×96 pixels natifs et ≥50% de cette matière en G pur dans chaque ROI cible. Période gauche issue de la mesure antérieure, 14,8125 px natifs (29,625 px SPAN) ; corrélations et MAE Y par période sur pixels de matière appariés, perte tolérée ≤.01 vs RIFE. Ne pas imposer cette période à la grille droite en perspective.
- Comparer candidat et vrai RIFE dans les **mêmes** pixels éligibles de chaque ROI, moyen maxRGB strictement meilleur, p95 et p99,9 non pires ; rapporter max, valeurs en G et en RIFE sur le support retenu, zéro fuite/sweep, zéro couture haute hors vrai bord, p95/p99,9 du bord non pires. Une région vide ou sans support près du personnage est un refus, même si G est très bon au loin. Une seule calibration positive ne suffit jamais. Ajouter l'oracle spectral/phase multi-source existant et les autres scènes avant toute expérience runtime ; ce nouvel oracle est une preuve de composition/geometry, pas la qualification complète du lecteur.
- Témoin RIFE4.25 **direct** FP32 CPU au t réel depuis les endpoints seuls, puis warp Catmull-Rom sur les mêmes sources SPAN que G (résolution native, crop aligné, même espace SDR). Extension opt-in de `rife-oracle-milieu.py --exact-pts` : nouvel artefact nommé par fraction, contenant `left_id/right_id/t_num/t_den/pts_us` ; le lecteur d'oracle refuse les anciens `.npz` sans ces métadonnées. Aucun ancien .5 écrasé. Ce premier témoin correspond à la route directe, pas toute la politique runtime poses/triage ; si la preuve initiale est positive, challenger ensuite le meilleur RIFE poses/route effectivement utilisée, et comparer aussi la vérité non-SPAN séparément. On ne considère pas un gain de géométrie accessible comme acquis sur les 408 anciennes fenêtres.

## Commandes (seuls tests et génération du manifeste déjà exécutés)

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python \
  reports/nvof-decor-20261128/suivi-local/test_oracle_calques_causal.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python \
  reports/nvof-decor-20261128/suivi-local/oracle-calques-causal.py \
  --nia-template /tmp/nia-decor/oracle-annotations \
  --out /tmp/nia-decor/oracle-calques-causal-manifest-v2.json
```

Manifeste v2 déjà présent (ne pas écraser). **12 tests CPU minuscules verts**, ~0,36 s : affine endpoint reconstruite + holdout/retour, ambiguïté périodique refusée, fraction exacte et faux metadata, acteur/sweep (même affine et traversée de deux plans distincts), empreinte Catmull contenant acteur, disocclusion, couture intérieure haute et région positive à raccord sûr, non-linéarité temporelle où seule la géométrie oracle réussit, RGB caché modifié ne change pas le rendu causal, transport temporel et vraie porte held-out trois triplets du même groupe/planes (refuse masque vide ou passage entre deux fenêtres). Tests de négatifs, aucun calcul ORT. Préflight f37→39 déjà exécuté, refus attendu : 1 SPAN wide f39, 1 RIFE exact `rife-37-39-wide-pts-42-83.npz`, labels f037/f038/f039 et sweep manquants. Pas besoin de régénérer f37/f38 SPAN.

Pour contrôler l'état des entrées sans images ni fit :

```sh
PYTHONDONTWRITEBYTECODE=1 python reports/nvof-decor-20261128/suivi-local/oracle-calques-causal.py \
  --manifest /tmp/nia-decor/oracle-calques-causal-manifest-v2.json --left-id 37 --check-manifest
```

**Seulement après feu vert CPU du parent**, première préparation et annotation (aucun GPU ; ORT CPU est lourd, une exécution séquentielle) :

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 nice -n 10 python \
  reports/nvof-decor-20261128/suivi-local/oracle-calques-causal.py \
  --manifest /tmp/nia-decor/oracle-calques-causal-manifest-v2.json --left-id 37 \
  --annotation-preview-dir /tmp/nia-decor/oracle-annotation-previews-037
# Remplir les 3 JSON de labels et le sweep décrits ci-dessus ; recontrôler overlay dans un dossier neuf.
nice -n 10 /home/ta2b/.local/share/kirari-nvidia-tools/venv/bin/python \
  reports/nvof-decor-20261128/suivi-local/span-grillage-oracle.py --wide 39
nice -n 10 /home/ta2b/.local/share/kirari-nvidia-tools/venv/bin/python \
  reports/nvof-decor-20261128/suivi-local/rife-oracle-milieu.py --wide --exact-pts 37
OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 nice -n 10 python \
  reports/nvof-decor-20261128/suivi-local/oracle-calques-causal.py \
  --manifest /tmp/nia-decor/oracle-calques-causal-manifest-v2.json --left-id 37 \
  --out /tmp/nia-decor/oracle-calques-causal-037-039.json \
  --preview-dir /tmp/nia-decor/oracle-calques-causal-037-039-apercus
```

Le script ne force pas un code FAIL si l'hypothèse scientifique est réfutée : `quality_pass` / `heldout_gate` sont explicites, `complete:false` si une série est arrêtée après une partie des essais. Les sorties sont neuves et une série garde ses rapports au fil des triplets. L'aperçu compare le crop près acteur RIFE / causal / oracle / vérité cachée, sans post-traitement autre qu'arrondi RGB. La première calibration ne teste pas encore la régularité sur ≥3 ; n'étendre aux fenêtres held-out qu'après audit visuel/qualitatif, préparer les assets wide et flux exacts de tous les endpoints, garder labels et seeds fixés. Les scripts d'oracle ORT déjà utilisés peuvent prendre du temps et plusieurs Go de RAM : rester sous contrôle du parent, pas de lancement concurrent avec un banc.

### Décision pré-enregistrée

1. `geometry_oracle_full` refusé même sur synthèse exacte/contour vrai réel : ne pas faire croire qu'un meilleur détecteur seul résoudra le raccord. Investiguer séparation du premier plan/alpha ou alignement des sources par matière avant interpolation, avec oracle propre.
2. `geometry_oracle_full` accepté, `causal_full` refusé : blocage géométrie estimable, notamment accélération/corrélation ambiguë. Qualifier les affines endpoint-only (éventuellement NVOF direct sur endpoints, autre témoin indépendant), avant segmentateur.
3. `causal_full` accepté, permission indisponible/refusée : preuve de composition dans la borne oracle, **pas de runtime validé** ; produire le vrai rejeu direct du planificateur avec endpoints spacés et vérifier sa permission, ou mener un chantier d'occupation distinct conservant le sweep.
4. `causal_permission` accepté, et ≥3 held-outs stables sur les mêmes critères : une vraie preuve rend rentable le prototype de segmentation automatique causal multi-source. Il devra ensuite obtenir lui-même les labels/matières sans lire M, protéger les cas négatifs, autres plans/coupes/HDR/TFix et passer GPU. Pas de promotion sur le seul oracle.

Si les annotations réelles trop grossières ne permettent pas de distinguer les cas précédents, préciser l'incertitude et revenir à un fixture où l'oracle de visibilité est exact. Ne pas continuer une série de seuils locaux ajustés sur ces sorties.
