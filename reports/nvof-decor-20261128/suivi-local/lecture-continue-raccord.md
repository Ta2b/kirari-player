# Nia : revue de mouvement et mesure de raccord après capture continue

## Condition préalable et visionnage

N'utiliser `comparison.mkv` que si le `report.json` de `motion_capture_compare.py`
valide **timeline_qualified, playback_qualified et qualified**, avec les 167 ticks
exacts, le même SourceId/fraction A/B, les reçus Wayland de chaque PTS et le clip
FFV1 vérifié sans perte. Le `campaign.json` doit confirmer même SHA, même recette
CUDA, aucun repli, deuxième plan effectivement utilisé en B seulement. Si une
porte échoue, lire la cause (trou, doublon de pixels non identiques, mauvaise
projection, retour écran manquant), garder les PPM. Ne jamais concaténer les
intersections ou comparer une cadence inventée comme une vidéo continue.

Lire d'abord le clip entier deux fois à sa cadence nominale 48000/1001, A à gauche
et B à droite, sur le vrai écran, sans interpolation du logiciel de visionnage
ni zoom différent entre les bras. Puis relire en se concentrant séparément sur :

1. Tout panneau de grillage loin du personnage : contour du motif, vitesse
   uniforme, apparition/disparition de points clairs ou de vagues.
2. Le grillage à gauche/droite de l'acteur, les montants et la silhouette : traits
   qui décollent de leur plan, halo, bavure ou fantôme, zone découverte.
3. Le raccord vrai→synthèse→vrai : un motif net un instant sur deux n'est pas
   une stabilité. Vérifier aussi l'entrée/sortie de la prise et le mouvement de
   l'acteur, pas seulement un cadrage du décor choisi après visionnage.

Noter séparément la préférence A/B, la confiance, les PTS des pires défauts et le
type de défaut. Une deuxième lecture à 0,5× ou image-par-image sert ensuite à
localiser le défaut, pas à annuler le premier verdict à vitesse nominale.
Les captures sont 1280×720 physiques, SPAN interne 3840×2160 : ce compromis de
volume peut cacher un scintillement présent à 1440p/4K. L'absence de défaut dans
ce clip ne vaut donc pas validation à la résolution/cadence d'usage. Les 60 Hz
physiques attestent les PTS réellement présentés, pas le timing perceptuel ×7
à 165 Hz. L'expérience ×7 sans PPM reste séparée.

## Mesures figées avant lecture

Entrées : manifeste `frames.json`, PPM bruts (pas redimensionnés), table des PTS
sources exacte du `decode.log` historique, affines/masks conservés de
`/tmp/nia-decor/deux-locaux/nia7-local-gap/{ref.tsv,masks/}`. L'identité historique
des sources f37→f38 correspond à 1266.557→1266.599. Utiliser le **même modèle local
brut A** que `raccord-captures-propres.py::hypothesis_models` ; pas de refit sur le
RIFE interpolé ON/OFF, pas de choix de modèle par score de sortie. Distinguer
toujours A/B témoins de lecture des plans locaux A/B dans le fichier de modèles.
Vérifier les deux endpoints réels d'une paire capturés (identités et PTS du
manifeste), la fermeture de source sous modèle et l'appartenance/désocclusion
indépendantes. Si les endpoints des deux lectures diffèrent réellement, rapporter
ce biais et ne pas attribuer tout le delta synthétique à la parallaxe.

ROIs de départ préexistantes, adaptées par facteur 1/2 depuis les mesures 2560×1440
(coordonnées PPM de chaque bras, demi-ouvertes) :

| Région | ROI au PTS 1266.557, 1280×720 | Usage |
|---|---|---|
| Grille gauche loin acteur | x60:210, y570:670 | témoin principal de phase/moucheté |
| Grille proche acteur gauche | x320:400, même bande | test négatif propriété/sweep |
| Grille droite | x640:720, même bande | témoin second panneau, pas modèle A imposé |

Ces ROIs ne sont pas des masques autorisant le warp. Pour suivre une **matière**,
transporter la ROI par les affines cumulées, dilater l'exclusion de l'occlusion
par le rayon d'interpolation puis intersecter les pixels visibles et certifiés
aux deux extrémités et dans le sweep indépendant. Les mêmes coordonnées/masques
sont utilisées pour A et B ; aucun choix de patch selon les sorties. Les
sections où le support devient insuffisant, occupé, hors cadre ou où le modèle
change d'identité sont marquées non mesurables. Rapporter la couverture, sans
remplacer les zones refusées par une nouvelle ROI plus facile. Une ROI écran
fixe peut aussi être montrée pour le regard, mais pas comme une mesure de la
même matière transportée.

### Texture/phase, sur les zones de décor certifiées

Pour chaque triplet source (S_i), synthèse (I_i), source (S_{i+1}), employer
la fraction exacte du journal et l'affine source seule (pas une estime du
mouvement de l'intermédiaire). Échantillonner les deux sources suivant le même
modèle, produire un proxy géométrique (G_i) et les trois crops alignés. Ce proxy
est à la taille d'affichage : il n'est ni la vérité cachée ni une parité du
noyau interne. Garder la preuve de fermeture des deux sources séparée des
métriques contre le proxy.

- Corrélation/MAE de la périodicité de luma, période ~9,875 px horizontaux à
  1280 (ancienne 19,75 à 2560), ou période déterminée une fois sur la source de
  départ et conservée. Pas de resize vers 2560 ; adapter `texture_stats` pour
  échantillonner la période à cette échelle. Rapporter la puissance haute
  fréquence et RMS du Laplacien ; les seuils de fréquence en cycle/pixel des
  anciens essais 2560 ne se transposent pas directement en 720. Distinguer
  variance réelle du motif d'un bruit/trait nouveau.
- Pour chaque score texture (m), rapporter l'alternance
  (D_i=m(I_i)-(m(S_i)+m(S_{i+1}))/2) dans les deux bras. Un meilleur score absolu
  sur une synthèse peut être une régression de cadence si l'alternance augmente.
- Phase horizontale par rapport au proxy (G_i) : chercher seulement dans
  ±demi-période de la source, évaluer confiance de corrélation/ambiguïté avant
  dépliage. Rapporter le résidu phase, la vitesse en px/s et le second écart
  temporel (jitter), séparément des erreurs de source-source. Les phases
  ambigües sont inconnues, pas ramenées arbitrairement au zéro.
- Résidu RGB/luma après transport affine entre deux instants successifs, pour
  les transitions source→synthèse et synthèse→source séparément, versus le
  mouvement source-source. p50/p95/p99 et pires PTS, variations appariées ON-OFF
  et nombre de paires aggravées/améliorées ; une moyenne seule est insuffisante.

### Raccord/acteur, sur les zones de sûreté et leur frontière

Les pixels du trajet d'acteur/silhouette, découvertes non prouvées et propriété
inconnue restent témoins négatifs. Pour chaque PTS : maxRGB et p95 du delta
ON-OFF, plus variation spatiale du delta `|∇(ON−OFF)|` dans une bande de quelques
pixels autour du bord **indépendamment étiqueté**. Examiner le pire crop et les
deux voisins temporels. Vérifier les grandes composantes de delta qui franchissent
le contour/sweep ; aucune preuve de décor par simple absence de différence
photométrique. Une modification significative de l'acteur doit rester une
alerte/contre-exemple. Le chemin fused/separate peut modifier les derniers
arrondis FP16 ; ne pas traiter tout écart d'un code affiché comme fuite d'acteur.

Cela ne mesure pas exactement le terme de couture `|Δα| maxRGB|G−RIFE|` de notre
prototype : le vrai masque d'opacité/pixels du noyau et son sous-jacent RIFE ne
sont pas disponibles dans une capture finale, et parallax ON peut changer la
route fusionnée. Si le vrai clip présente une couture, localiser d'abord PTS,
paire/fraction et bandes ; ensuite seulement demander des sorties intermédiaires
ou trace de masque pour attribuer causalement l'erreur. Ne pas inférer un alpha
depuis deux images au prix d'une attribution non identifiable.

## Verdict

Les métriques sont des diagnostics appariés, pas une nouvelle porte d'activation.
Documenter séparément : (a) couverture chronologique/recette réelle ; (b) perception
de mouvement à vitesse normale ; (c) variation des scores de texture/phase et
raccord dans zones certifiées, avec inconnues et pires PTS ; (d) performances ×7
sans PPM. Toute bavure/phase intermittente visible ou régression des zones acteur
réfute la variante, même si une ROI loin de l'acteur s'améliore. Un gain sur ce
plan unique à 720p ne qualifie pas l'architecture atlas/grade/plaque ni un défaut
produit. Tester ensuite exactement les mêmes critères sur plan négatif HDR/lueur
et un autre panoramique si et seulement si la première passe est concluante.

État : protocole fixé avant capture réelle ; aucun nouveau rejeu lourd, aucune
mesure issue d'un clip qui n'existe pas encore.
