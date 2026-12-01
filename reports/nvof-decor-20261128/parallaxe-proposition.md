# Décor défilant avec parallaxe — Nia Liston, épisode 7

## Cas réel confirmé par Tatoub

Le plan visé montre la jeune fille masquée de profil, le grillage au bas de l'image et le tableau flou derrière.
Le timecode dépend de l'édition : l'épisode ADN à 21:05–21:09 montrait un autre plan, qui reste un témoin négatif utile.
Le fichier AMZN local contient exactement le plan confirmé ; capture luma 960×540, PTS 1265,014 à 1271,020 s,
145 images et 144 paires NVOF (grille 4, medium, indices temporels, une direction + coûts), données locales
`build/chantier-nvidia/nvof-nia7-grillage-lateral-20261128/`. Le plan continu est f13→f120 ; les coupes l'encadrent.

Mesure indépendante CPU des régions hors personnage : le tableau de fond avance d'environ 1,69 pixel par paire
au flux, le grillage proche d'environ 2,95 pixels, déplacement horizontal à chaque paire. Le modèle global
varie avec le rythme du personnage ; par exemple paire 13, prédiction globale 1,425 contre grillage 2,95,
résidu local 1,605 px flux et ~51,6 % de pixels mobiles dans ce ROI ; paire 15, caméra 2,968 et 74/76 tuiles
stationnaires, mais leur historique garde la classe dessin. Ce n'est pas un défaut de détection d'un décor
immobile unique, mais une parallaxe et une instabilité du choix du plan dominant.

Rejeu HEAD du code réel : sur les 107 paires du plan continu, 62 rejetées pour résidu global de caméra ;
58/96 entre 1266 et 1270 s (60,4 %). Résidu des refus 0,501–1,617 px de travail, seuil existant 0,5.
Même les paires acceptées n'ont que 6–16 % environ de masque décor dans le ROI du grillage (vues, approximation),
et une part locale est encore rejetée par la garde photométrique. Les corrections de fiabilité actuelles ne
suffisent pas à représenter ce deuxième mouvement.

Lecture réelle 1266–1270 s, fenêtre SDR 1280×720, SPAN Balanced et RIFE 4.25 ×7, options de calques de
Tatoub dupliquées dans un profil isolé, sans TemporalFix (actuellement désactivée dans ces réglages).
Le témoin Release a 27 paires avec calques, 43 refus de modèle et 23 sans affinage à temps, 577 retours
Wayland ; le binaire des premières corrections a 24 paires avec calques, 42 refus de modèle, 16 sans
affinage et 548 retours. Un seul essai de chaque, pas d'ABBA ni de gain établi ; ils confirment que le
problème principal subsiste sans représentation multi-plans. `player-before.*` et `player-after-initial.*`
du dossier de données conservent les journaux, compteurs et timings.

## Orientation de la preuve

Ne pas relâcher le seuil de caméra globale : cela ferait déplacer le grillage à la mauvaise vitesse.
Conserver une carte et un modèle global pour les clients actuels (coupes, tri de mouvement, éclats, etc.).
Éprouver en complément un deuxième plan rigide vérifié sur l'image : masque distinct, affine/translation propre,
support texturé cohérent et persistant aux mêmes endroits, gardes de coupe, occlusion et photométrie conservées.
Les régions non prouvées conservent RIFE. Une translation cohérente ne prouve pas qu'il s'agit d'un décor :
un personnage rigide glissant est un contre-exemple obligatoire. La parité temporelle, et pas une simple
fraction de tuiles, doit décider.

Deux pistes de calcul : (A) exploiter les résidus locaux de LK (sx/sy, settled et structure) déjà produits pour
ajuster une seconde caméra, puis la vérifier sur les mêmes lumas ; (B) second fit robuste des vecteurs NVOF,
affinage LK par masque via l'API existante. A évite potentiellement une passe GPU supplémentaire mais son
résidu est estimé près du premier modèle ; B est plus coûteux et peut arriver tard. Les bancs CPU des agents
doivent comparer les deux, précisément sur le grillage et les contrôles négatifs.

Composition initiale : deux masques de tuiles exclusifs, chacun avec ses shifts affines a→t et b→t propres.
La primitive de calques existante autorise deux passes successives sur la même sortie, après RIFE ; on peut
rester sur les noyaux déjà qualifiés, avant de tester une fusion multi-plans si le coût l'exige. Deux masques
disjoints avec la règle bilinéaire `max(0,2g−1)` ne peuvent pas avoir tous deux un poids positif au même pixel.
La plaque de décor reste conservatrice (pas de réemploi sur le deuxième plan avec la caméra du premier) jusqu'à
preuve d'un cache par plan. Pas de promotion par défaut avant tests des coupes, occultations, tenues, effets,
zoom/rotation, vidéo réelle, puis mesures de la chaîne combinée. Un premier prototype CPU n'est pas encore une
correction visuelle livrable.

## Qualification réelle et retour utilisateur

Binaire Release recompilé avec l'option de recherche `--debug --scene-parallax`, désactivée par défaut.
ABBA sur quatre secondes du plan exact (`parallax-abba/`), même profil, mêmes moteurs et sortie SDR :

| Passage | Paires avec calques | Second plan publié/composé | Images composées | Retours confirmés | Manques |
|---|---:|---:|---:|---:|---:|
| Sans A1 | 39 | 0 | 228 | 662 | 15 |
| Avec B1 | 91 | 90 | 540 | 658 | 17 |
| Avec B2 | 92 | 90 | 546 | 660 | 15 |
| Sans A2 | 39 | 0 | 228 | 662 | 13 |

Les secondaires sont demandés 94 fois par passage, 93/94 revérifiés, seulement 2/3 preuves arrivées trop
tard. Les refus du modèle de caméra passent de 55 à 3 ; le résultat réel est donc très différent du simple
prototype CPU. Le débit reste proche sur ce passage, mais il ne s'agit pas d'une qualification HDR ni de
qualité image à image. Les captures ordinaires sont toutes des images signalées « source », insuffisantes
pour comparer une interpolation à même PTS. Pas de promotion par défaut.

Tatoub a observé le résultat en direct : nettement mieux, mais glissement encore irrégulier et décor près
du personnage encore interpolé normalement. Diagnostic CPU préliminaire : vitesse du deuxième plan très
stable sur le grillage (Δv RMS 0,0079 px flux, erreur RMS face à l'oracle local 0,00368 px, dérive cumulée
−0,125 px sur 107 paires), tandis que les masques changent de 3,43 % des tuiles en médiane après planning
contre 1,08 % pour le masque API. Couverture grillage médiane 95,62 % après planning. Un écart de masque
près de l'actrice est mesuré : paire 60 à y=456, couloir non traité élargi de 32/64 px du flux à gauche/droite
(64/128 px à la résolution source). La piste de meilleure valeur est donc une preuve de correspondance
plus fine près des contours, un transport de masque temporel et une vérification des occultations, pas
un lissage aveugle de la vitesse ni une relaxation du seuil. Le test d'ajout des aplats n'améliore presque
pas cette zone et accroît les flips : rejeté. La garde luma seule a un contre-exemple isoluminant ; contrôler
le RGB et l'occupation du personnage avant toute extension du masque. La plaque demeure primaire uniquement.

## Reprise CPU après observation du glissement irrégulier

Le rapport [suivi local](suivi-local/README.md) sépare le poids du secondaire de l'union réelle avec le primaire et confirme l'échec d'un raffinement spatial seul. Deux identités locales indépendantes (la carte globale reste intacte) constituent un meilleur challenger : 106/107 paires tableau vérifiées, RMS 0,0167 px flux à l'oracle, flips d'union médiane 15,32→5,39 %, couverture du tableau 9,99→54,97 %. La sélection est conditionnelle au refus initial du primaire et reste compatible avec les 1590 paires historiques rejouées ; le cas lueur démontre pourquoi un changement inconditionnel serait une régression. Le grillage a encore une garde RGB/luma élevée et les contours/occupations doivent être explicitement qualifiés. **Prototype CPU seulement, aucun changement runtime ni promotion.**
