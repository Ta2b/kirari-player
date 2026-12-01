# Grillage moucheté : preuve de phase, oracle RIFE et raccord régional

Suite du [suivi des plans locaux](README.md) et [des preuves RGB/occupation](occupation-photometrie.md). Aucun changement de noyau ou de chemin de lecture par ces essais CPU. Ne pas activer par défaut le parallax actuel : le défaut visuel ci-dessous est une régression réelle malgré la couverture accrue.

## Défaut confirmé sur le lecteur à PTS commun

Captures Release CUDA de l'agent principal : `build/chantier-nvidia/nvof-nia7-grillage-lateral-20261128/fraction-1266-20261128/`. `off-003.ppm` et `on-003.ppm` partagent exactement PTS **1266587000 µs**, paire 21→22, fraction 5/7, soit les vraies sources f37 (1266,557) et f38 (1266,599) du dump. `grillage-003.png` montre le moucheté de grille très net avec parallax ON. Les sources SPAN f37/f38 ont aussi été capturées GPU séparément sans RIFE (`source-span-endpoints-20261128/off-001.ppm`, `off-002.ppm`), même modèle/source sans TemporalFix ; la cadence de capture source diffère. Les PPM sont en 2560×1440 après rendu, non les surfaces internes 3840×2160. Subtitles/toast présents sur les captures initiales : les premières mesures sont limitées à une ROI sans texte x120:420,y1140:1340.

Le chemin réel `span_order=auto`, ×7 et sortie >1080 : SPAN ×2 de chaque source (102 passages dans le journal), RIFE mouvement puis warp des sources déjà SPAN. `layer_sample.cuh` et `ref/layers.cpp` calculent `out = RIFE + m × k_Y(A_warp,B_warp) × (G−RIFE)` par pixel, avec `k_Y` 4–12 codes et (G=(1-t)A_warp+tB_warp). La garde ne mesure aucune différence de phase entre RIFE et G. La présence d'un deuxième modèle interdit le warp fusionné (`LayerStage::warp_pair`), les deux plans se composent après RIFE.

Mesures dans la ROI réelle : corrélation du motif sous sa période horizontale ~19,75 px affichage **.9565 OFF → .6979 ON**, erreur de périodicité Y12,32→30,70 codes, énergie spatiale >.22 cycle/px 13,91→26,05 %. Le nouveau masque géométrique ne cause pas à lui seul la dégradation, le **mélange d'échantillons de phases différentes** la cause.

## Reproduction CPU du mécanisme

`span-grillage-oracle.py` applique le modèle AnimeJaNai Balanced FP16 livré promu FP32, ONNX Runtime **CPUExecutionProvider** à deux threads, sur un crop des vraies sources f37/f38 sans overlay. L'intérieur est identique bit pour bit au crop plus large (halo vérifié). `composition-span-grillage.py` utilise les affines du rejeu CPU, Catmull-Rom bornée, garde Y4–12 et remonte le RIFE OFF affiché à la grille interne pour estimer son mélange ; le delta est ensuite redescendu vers la capture (approximation du filtre rendu, pas parité pixel GPU).

- Delta réel ON−OFF Y MAE **61,83 codes** ; delta simulé **59,21**, corrélation 0,946 avec le vrai. Texture mouchetée reproduite visuellement (`/tmp/nia-decor/deux-locaux/span-grillage/comparaison.png`).
- α moyenne **.739**, α0 sur 14,0 %, α1 sur 53,9 %, variation moyenne .175 par pixel ; donc alternance locale massive même loin de l'actrice. Une garde RGB stricte seule n'améliore pas : périodicité estimée .693, transition .194.
- Les candidats **A seul, B seul et G pur** restent spatialement cohérents (corrélation à la période .981/.981/.985). Une érosion d'α par le minimum 9×9 ramène corrélation .926 mais opacité moyenne .075 ; min17/tile64 donne le RIFE quasi/intégral (aucune détention de seuil ni promesse de glissement).

Avec les vraies sources SPAN affichées, `phase-grillage.py` confirme : A et B déplacées sont en phase, corrélation Y .9835, MAE 4,95 ; G et OFF au même pixel sont anticorrélés (−.198), recalage relatif de G à OFF optimal ~−5,4 px horizontaux (corrélation .822 globale, .95–.99 dans trois fenêtres du haut). OFF n'est toutefois ni A ni B non déplacée (corrélation −.158/.089) ; motif périodique = plusieurs solutions, impossible d'affirmer la pose ou la vraie erreur du flot à partir du seul recalage. Le vrai ON se rapproche de la phase de G mais mélange localement l'autre phase. La reconstruction à partir des PPM source (garde approximée à 2560) corrèle au vrai delta .850. Le crop ORT SPAN contre les vraies sources affichées a corrélation ~.87, pas de décalage au zéro ; l'inférence/couleur/rendu CPU reste une approximation.

**Conclusion du mécanisme :** une région doit utiliser une seule reconstruction cohérente, pas une combinaison pixel par pixel de deux phases incompatibles. Ne pas simplement supprimer la garde : point-sampling/occlusion restent des contre-exemples. Le fallback cohérent RIFE est une correction de sécurité visuelle, pas la solution au mouvement irrégulier.

## Oracle indépendant pour qualifier G, et échec du seuil absolu

Il ne suffit pas que les deux extrémités s'accordent ni que le motif source soit joli. `validation-coherente.py` prédit la source cachée réelle f32…42 à partir de ses deux voisines, transportées par les deux affines propres. Les trois modèles candidats (G, A/B seul, ancre fixe) prédisent une vraie image SPAN FP32 indépendante. Seuil régional absolu fixé avant le test : moyenne maxRGB≤4 codes, p95≤12. **Échec réel** :

| Candidat | Moyenne maxRGB médiane | p95 | Corrélation Y |
|---|---:|---:|---:|
| G pur | 6,44 | 18,99 | .9908 |
| A/B seul | ~7,62 | ~22,8 | .987 |
| Ancre fixe f31 | 9,62 | 27,05 | .981 |

13/264 fenêtres64 passent isolément ; zéro des 24 positions passe les trois dernières sources ou les onze. Lanczos borné 3/4/6 ne réduit pas l'écart réel (p95~18,9) ; moyenne de 6 voisins p95~17,46/moyenne5,97, toujours refus. Néanmoins Lanczos améliore synthèse gaussienne anti-aliasée à t3/7 (p95 cubic13,79→9,4–9,9 ; vrai oracle), ce qui démontre la capacité de l'expérience à distinguer un défaut d'interpolation. Point-sampling reste fortement en échec (p95≥39). Pire : le holdout de la source _observée_ peut passer 24/24 même lorsque le vrai instant fractionnaire anti-aliasé ne passe aucun cas (p95~39–55). Le mouvement entier seul ne fournit aucune diversité de phase. Ces échecs ne sont pas réinterprétés comme une validation absolue.

## Comparatif à qualité égale avec RIFE 4.25

`rife-oracle-milieu.py` calcule le graphe RIFE4.25 entier FP32 à 1920×1088 centré, 11 plans v1, sorties flot `/Add_7_output_0` et masque `/Sigmoid_output_0` vérifiés. Il garde aussi la sortie image ONNX ; le warp native bilinéaire du même flot/mask reproduit cette sortie à RMS ~5e−6 normalisé. `comparatif-rife-coherent.py` rejoue le warp Catmull à la sortie du **même** SPAN que G, avec et sans la loi poses (historique des paires sautées). Les paires d'entrée sont espacées de deux images afin que la source au milieu soit une vérité temporelle indépendante. Comparaison CPU et cadence double du déplacement source, pas une assertion de débit ou de parité runtime/t=5/7 réel. Ni triage exact de la chaîne ni politique directe RIFE de la carte ne sont simulés ; les candidats plain/poses représentent deux routes crédibles du modèle.

Précision d'interprétation (29/11, relecture du script) : G utilise `inv(ms[i-1])` et `ms[i]`, les deux affines des vraies paires adjacentes au milieu caché. L'image cachée n'entre pas dans le RGB rendu, mais la géométrie est une **borne oracle** qui avantage G par rapport à la prédiction RIFE des endpoints. Les 408/408 patches prouvent le potentiel du transport avec cette géométrie, pas une capacité de fitting sans accès au milieu sur une paire espacée. Il faut une comparaison distincte à affine ajustée sur endpoints/historique autorisés seulement (et fraction de PTS exacte), notamment pour qualifier un futur segmentateur causal.

| Fenêtre | RIFE plain / poses, moyenne maxRGB | G, moyenne maxRGB | p95 G / RIFE plain | Patches G meilleur tous deux | G≤½ meilleur et p95≤meilleur |
|---|---:|---:|---:|---:|---:|
| f34,36,38,40,42 (calibration) | 44,26 /51,07 | **6,20** | 18,85 /143,99 | 120/120 | 105/120 |
| f71,73,75,77,79,81 (validation neuve) | 49,98 /61,98 | **5,93** | 18,94 /154,07 | 144/144 | 119/144 |
| f91,93,95,97,99,101 (validation neuve atlas) | 53,10 /59,08 | **7,12** | 21,04 /157,84 | 144/144 | 127/144 |

Sur la deuxième fenêtre, 19/24 positions passent les trois derniers milieux consécutifs et 5/24 les six ; sur la troisième 14/24 et 11/24. L'amélioration relative est donc réelle et reproductible sur ce plan, malgré l'échec absolu 4–12. Le masque appris de RIFE avec les *bonnes affines* est inférieur à la moyenne G fixe (moyennes 7,12/6,68/7,78) : ne pas ajouter un vote changeant de source.

## Porte indépendante du contenu source

Avant la nouvelle fenêtre f70–83, les critères source ont été figés : énergie native radiale >.35 cycle/px ≤15 % (calibrage synthétique positif 12,3 %, traits fins/point-sampling >26–51 %) ; au moins 4 phases distinctes (±.05) sur ≥5 images, plus grand gap circulaire≤.5 pixel ; contre-épreuve de phase sur les sources RGB, corrY≥.95 et RGB bas-échelle (boîte7×7 native) moyenne≤4, p95≤12 ; région et propriété/sweep valides. `porte-region-spectrale.py` : sinus bandlimited et grille gaussienne intégrée passent ; traits très fins, marches abruptes et point sampling refusés ; un sinus réel >Nyquist aliasé dans les basses échappe au spectre mais échoue en fermeture dès que les phases diffèrent ; s'il se déplace d'entiers, la diversité échoue ; isoluminance colorée échoue en RGB. Nia f70–83 échoue **uniquement** fermeture (max moyenne4,136, p95 9,24) ; seuil intact.

Nouvelle preuve, fixée avant f90–103 : ancre régionale _fixe_, moyenne des trois premières sources alignées, utilisée uniquement pour la preuve et jamais renouvelée avec les sources de validation. Les seuils restent les mêmes et le contraste stdY de l'ancre doit rester entre .9–1.1 de la source. Nia f90–103 : max moyenne3,990, p95 8,76, corrmin .9698, énergie2,62 %, gap.113/10 phases ; **passe de très peu**, tandis que l'ancre unique échoue4,385. Tous les négatifs synthétiques continuent d'être refusés. Lueur réel à deux mouvements : support rectangle commun trop petit (A11 tuiles, B bande 60 tuiles mais hauteur 48) ; primaire valide24/24, route deux locaux non choisie.

Contrôle de stabilité spatiale/temps, 8 fenêtres fixes de14 sources sur Nia. Sans ajuster le seuil :

| Zone native source | Fenêtres source atlas valides |
|---|---:|
| Intérieur grille gauche, loin (x90:315) | 7/8 (exception moyenne4,029) |
| Intérieur gauche milieu (x320:640) | 8/8 |
| Grille droite (x1280:1440) | 8/8 |
| Près silhouette à gauche (x640:800) | 0/8, p95 84–143 |
| Bord entrant (x0:220) | 0/8, ancre non visible |

Les régions sont des témoins d'évaluation, pas une sélection de rectangles à composer. Une région de grille devrait rester physiquement entière ou être séparée d'une autre par un vrai montant/silhouette ; introduire une couture à x arbitraire détruirait l'avantage. La présence d'une vraie occlusion reste un verrou, même face à l'excellent oracle relatif. L'atlas ne constitue pas ici une plaque secondaire de rendu.

## Raccord : prototype minimal CPU, résultats préliminaires

`raccord-region.py` rend le raccord explicitement sûr : sur une grille de petits blocs, une frontière est _interdite à couper_ si G et RIFE ne sont pas compatibles en RGB dans sa bande. Union-find regroupe les blocs solidaires ; G n'est autorisé que pour une composante entière, certifiée (et assez grande). Les bandes phase-alignées (maxRGB≤12 avec halo) peuvent être fondues côté G seulement ; une bande réellement peu texturée peut aussi servir si les _deux_ sources affines y sont concordantes et le balayage l'autorise, avec opacité/rampes bornées pour que l'injection reste ≤12. Une coupure physique explicite est un oracle dans les synthèses, jamais déduite de la seule absence de preuve dans le vrai clip.

Métrique de couture : terme de gradient dû au changement d'étiquette/poids, `|Δα| × maxRGB|G−RIFE|`, mesuré sur les arêtes de pixels. Une transition de phase peut injecter une texture étrangère même si alpha lisse sur quelques pixels. On rapporte p95, maximum, nombre d'arêtes >12 et changements temporels de poids après transport.

- Grille synthétique continue, permission seulement partielle : **zéro G**, zéro couture sur cinq frames ; la phase incompatible ne se coupe pas arbitrairement.
- Deux panneaux séparés par un montant réel solide/phase-aligné : 47–49,7 % de l'image traitée, erreur contre le vrai G dans la partie autorisée négligeable, zéro injection >12 sur cinq frames ; changement du masque transporté .84–1,66 %. Montant peu texturé avec couleur différente mais preuve source : test positif ; retirer preuve de propriété : refus.
- Acteur et couloir balayé : zéro poids sur actor. Si la composante périodique reste liée à une région interdite, elle retombe entièrement sur RIFE. Une coupure dure peut être testée avec une vraie frontière oracle, mais ne prouve pas qu'un algorithme réel l'a reconnue. Six tests unitaires passent.
- Vraie fenêtre supérieure f37 (captures initiales avec textes) : le mélange par pixel produit 46 130 arêtes >12 (p95 injection 162,7). Même avec support A optimiste, les graphes strict 8/4/2 et bande peu texturée 8/4 ne trouvent aucune composante complète : la région retombe sur RIFE. **Limite :** des sous-titres des sources apparaissent dans la reconstruction de cette fenêtre ; pas une qualification définitive du raccord réel.
- Simulation CPU propre, `raccord-cpu-clean.py` : SPAN FP32 du crop pleine largeur et RIFE entier direct à **t5/7**, ou estimé au milieu et extrapolé, ou poses avec paire précédente. La route directe est la plus proche de la phase OFF GPU en ROI sans texte : corrY au zéro .969 (milieu .945, poses .856), MAE Y14,24 codes (affichage approximé). Sur toute la grille 2560×320 et même sur la bande entière 2560×416, sans overlays, les graphes strict/plat avec permission A optimiste n'autorisent qu'un îlot à gauche extrême x0:40 sur grille8 (0,50 % de la grille, bbox trop étroite pour la preuve spectrale) ; grille4/2 ne trouve rien, aucun panel entier ni droite. **Le défaut de raccord subsiste donc dans le témoin CPU propre**, ce qui renforce le refus de portage. Une capture GPU propre reste le témoin final. Le panel physique gauche de la source f37 est continu entre le montant gauche oblique (~x0–20 natif) et le montant droit (~x795) ; les petites barres supérieures ne divisent pas le grillage. Le bord entrant ne dispose pas de l'historique de phase des sources, donc on ne peut pas maquiller cette absence par un rectangle artificiel.

**Décision provisoire :** preuve robuste de la meilleure phase G sur l'intérieur du grillage, mais pas encore d'une frontière automatiquement certifiée qui permette de l'utiliser sans couture au bord entrant/actor. Ne pas porter dans le runtime tant que cette dernière preuve manque. Le prochain prototype légitime est une sélection régionale indépendante opt-in, avec repli global cohérent et sans micro-alpha ni vote de source, seulement après une démonstration de raccord/propriété en vraie capture sans overlay. La garde Y4–12 normale reste inchangée ailleurs. Une qualification GPU du coût, SDR/HDR et des durées de vie restera nécessaire.
