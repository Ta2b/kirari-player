# Calques : instant interpolé traçable et contrôle négatif de traversée

28/11/2026 — qualification CPU uniquement, aucune modification des seuils ni du défaut.

## Instantané sur la cadence média

Les anciennes captures prises à la date murale pouvaient toutes tomber sur des images source. Les diagnostics
`--debug --snapshot-interpolated --snapshot-media-at=1266.5` arment la capture immédiatement et sélectionnent
les `RingFrame` entre deux sources distinctes (`0 < t_num < t_den`, hors coupe et hors copie d'une image tenue)
dont le PTS média atteint ou
dépasse le seuil. Le log précise le PTS exact en microsecondes, les identifiants de paire et la fraction.
`--snapshot-frames=8` donne un ensemble de candidats au même PTS dans les deux passages ; une charge différente
peut sauter une image, donc comparer par intersection des PTS et des fractions, jamais par le numéro de fichier.
Les identifiants de paire servent aussi à vérifier la provenance au sein de chaque passage. Le filtre ne change
ni l'ordonnancement des frames, ni le rendu, ni la durée de vie du slot. Il inspecte l'image choisie par l'écran
au moment de sa composition, et ne constitue pas un retour du compositeur Wayland.

L'audit de provenance a révélé que `RingFrame::t_num/t_den` restait auparavant à 0/1 : le producteur
`RingStage` ne le remplissait pas. Le filtre sur sa seule structure n'aurait donc sélectionné aucune vraie
sortie. La fraction est désormais transmise par la production de l'étage, depuis les `OutputInstant` de
la grille rationnelle, et remappée comme le calcul dans le mode Smooth ; les sources et copies d'une source
conservent 0/1. L'OSD et l'avance image par image, qui lisaient déjà ces champs, voient aussi cette correction
de métadonnées. Les tests de l'étage sur RIFE ×2 et ×3 et Smooth vérifient le contrat du `RingFrame` livré,
en particulier la source tenue qui devient elle-même un instant de mouvement avec Smooth.

Pour le plan Nia Liston E07, reprendre les commandes conservées sous
`build/chantier-nvidia/nvof-nia7-grillage-lateral-20261128/parallax-visuel/`, dans de nouveaux dossiers d'instantanés
et de réglages isolés. Garder le début média à 1266 s, la même chaîne, la même cadence, le même PTS cible ; ne
changer que `--scene-parallax` et remplacer `--snapshot-at=2` par les deux options ci-dessus.

Preuves : compilation de syntaxe avec les options CMake courantes sur `placebo_screen`, `placebo_snapshot`,
`player`, `player_engines` et `player_run` ; 15 cas Catch2 / 317 assertions sur les options, le filtre et les
mesures. Compilation CMake (options de production `-Werror`, objets isolés à `-O0`) des 16 fichiers d'UpscaleStage
et RingStage, doubles et tests de l'étage : 44 cas / 1158 assertions RIFE, DRBA et Smooth sur CPU, liés aux
archives existantes (sauf objets ci-dessus et effect_book recompilé). Contre-épreuve : retirer uniquement les deux
affectations de fraction de RingStage dans une copie de compilation échoue comme attendu ; la sélection est vide
au lieu de 60, 100 et 180 ms. Format et `git diff --check` ciblés. Les journaux et commandes de ce banc sont sous
`build/chantier-nvidia/nvof-nia7-grillage-lateral-20261128/snapshot-fraction-cpu/`. Le rebuild intégral,
la capture GPU et la comparaison visuelle à PTS identiques restent au banc du lecteur.

## Deux affines : le balayage reste obligatoire

Le test Catch2 `calques : le trajet d'un acteur rapide reste à RIFE sur les deux plans` emploie le vrai
`plan_layer_planes` et la composition de référence CPU. Deux décors, caméra de 1 et 3 px de travail, grille
8 px, acteur de largeur 8 px qui se déplace de 80 px entre A et B. À t=¼, ½, ¾, les échantillons des deux
images sous une caméra décor voient du fond à 0,4 sur la trajectoire de l'acteur, bien que l'acteur doive
apparaître à l'instant interpolé. Le masque planifié conserve RIFE (sentinelle 0,123) sur la traversée dans les
deux plans, bilinéaire et cubique ; les zones décor sûres prennent bien 0,4. Le contrôle négatif force le
masque secondaire plein, sans changer la garde : le fond à 0,4 remplace l'acteur. 168 assertions vertes.

Un second contre-exemple CPU, gardant la règle de paire actuelle (luma), vérifie le défaut isoluminant :
source A `(1, 0, 0)`, source B `(0, 0.2126/0.7152, 0)`, même luma BT.709. Composition à t=½ avec masque
plein rend `(0.5, 0.14863, 0)` au lieu de conserver le résultat RIFE. Le contrôle RGB est donc indispensable
à la qualification d'une extension près d'un contour, et ne suffit pas à remplacer le balayage : le cas précédent
a des endpoints RGB identiques sous le warp. Aucun seuil global ni garde de la paire n'est modifié ici.

Ces contre-exemples doivent rester dans le banc des candidats de masque fin, à côté des occultations, des
changements de couverture et des RGB source à PTS appariés. L'agrandissement et la présentation GPU réelle
restent à qualifier ; une couverture supérieure sur la ROI ne prouve pas une image plus fidèle.

## Première capture GPU appariée — résultat négatif important

Release reconstruit, RTX 4070 Ti, même vrai plan latéral `1266–1270 s`, passage off/on reproduit dans `build/chantier-nvidia/nvof-nia7-grillage-lateral-20261128/fraction-1266-20261128`. Huit compositions interpolées de chaque côté ; cinq PTS et fractions exactement communs (et identifiants de paire identiques). Le nouveau filtre diagnostique fonctionne matériellement. Exemple `1266587000 µs`, paire 21→22, fraction 5/7 : comparaison `grillage-003.png` (haut OFF, bas ON). Le chemin ON introduit un **moucheté/aliasing marqué sur le motif du grillage** dans plusieurs régions, malgré les 85 paires avec calques contre 33 sans parallaxe. L'effet dépasse les contours de l'acteur ; ne pas confondre la couverture accrue avec une meilleure image. Les sous-titres et le toast UI sont présents dans les deux compositions, ne pas les utiliser comme métrique.

Il faut isoler le warp source haute résolution après SPAN, le mélange alpha pixel à pixel et les preuves photométriques de garde. Prochain témoin : capturer les deux véritables sorties source PTS `1266557000` et `1266599000 µs` sous même recette et rejouer le transport indépendamment. Ce défaut visuel interdit une promotion par défaut du parallaxe actuel, et l'expérience CPU de masque fin doit le résoudre plutôt que seulement étendre le masque. Les captures attestent la composition choisie, pas le retour Wayland de présence.
