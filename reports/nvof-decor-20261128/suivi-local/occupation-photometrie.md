# Garde couleur, traits fins et propriété du décor — CPU uniquement

Suite du [rapport des deux identités locales](README.md). Aucun port GPU, changement de seuil de rendu, ni activation par défaut. Les sources sont les mêmes 145 images RGB natives, Y réduit bit-identique au dump. Les résultats quantitatifs de grille sont hors SPAN/HDR ; vérifier aux mêmes PTS dans le lecteur avant promotion.

## Pourquoi une part du grillage retombe sur RIFE

La caméra locale du grillage mesure le bon mouvement sur les lumas floutées (RMS .00368 px flux à l'oracle). Cela ne rend pas chaque pixel des deux sources identique après reconstruction haute fréquence. Au milieu d'une paire, on décompose l'écart RGB natif à 1920×1080 sur une fenêtre complète du grillage (x80:720, y850:1000) et 106 paires :

| Diagnostic, médiane | Résultat |
|---|---:|
| Garde luma brute 4–12 codes | 30,08 % refus pondéré |
| Garde max RGB brute (diagnostic) | 41,81 % |
| Garde RGB sur différence signée floutée 3×3 / 5×5 / 7×7 | 19,79 / 7,51 / 2,69 % |
| Garde RGB sur le **module** de la différence moyenné 7×7 | 40,54 % |
| Gradient luma médian, pixels Y refusés ≥0,5 / autres | 89,27 / 29,91 codes |

Le signal est donc concentré sur les traits fins et oscille autour de leur intensité, pas un simple changement constant de luminosité. L'écart signé s'annule localement, le module ne disparaît pas. Cela explique une part du masque de transport qui retombe occasionnellement sur RIFE alors que le mouvement géométrique est précis. Ce n'est pas une preuve que les valeurs source après warp sont fidèles à une vraie image au milieu de la paire.

### Contre-épreuve de mouvement à résolution native

Pour tenter de réfuter cette explication, `affinage-rgb-grillage.py` réajuste **12 fenêtres locales indépendantes** sur 27 paires réparties sur le plan, directement sur le Y du RGB natif et non la luma réduite. Petite correction robuste Huber ±.75 px source ; Catmull-Rom borné ensuite pour score RGB. Les 324 fenêtres donnent dx médian +.03377 px (RMS .04128), dy +.00118 (RMS .00655), et garde Y 28,57→28,01 %, max RGB 40,48→39,74 %. Correction très insuffisante pour expliquer la garde. Ces corrections sont ajustées sur les mêmes extrémités : ce n'est pas un nouvel oracle temporel, mais un challenger plus libre de l'erreur de mouvement. Ne pas lisser ou réajuster arbitrairement le modèle du lecteur pour gagner ces fractions.

### Oracle indépendant d'une grille analytique

La FFT de la vraie texture (fenêtre y870:990,x80:720) situe les principales diagonales à fréquence horizontale ~.0675 cycle/pixel source, verticale ~±.067 ; deuxième harmonique visible. `photometrie-grillage.py` synthétise deux diagonales de cette fréquence, vitesse 5.9026 px source, 16 phases, une vraie image intermédiaire calculée par intégration 8×8 de la géométrie (8×8 contre 16×16 : écart max 1 code sur la variante gaussienne). Les poids chromatiques et épaisseurs sont des modèles, pas un ajustement de la grille réelle. Catmull-Rom borné produit les deux transports puis leur moyenne ; on vérifie cette moyenne contre la vraie image à t=.5.

| Source synthétique | Garde Y médiane | Garde max RGB | p95 erreur maxRGB du vrai milieu | p95 erreur sur pixels Y refusés mais flou RGB 7×7 accepté |
|---|---:|---:|---:|---:|
| Gaussienne, intégrée | 1,04 % | 1,98 % | 1,12 codes | aucun cas significatif |
| Gaussienne fine, intégrée | 5,12 % | 6,67 % | 1,19 codes | 1,74 code |
| Traits nets, intégrés | 14,77 % | 16,33 % | 9,94 codes | **11,65 codes** |
| Traits gaussiens fins point-échantillonnés | 16,09 % | 16,99 % | 44,42 codes | **62,09 codes** |

Dans le dernier cas, le flou seul ferait passer ~14 % de pixels qui étaient refusés par la garde Y brute. L'oracle est toujours l'image vraie **anti-aliasée**, y compris pour les entrées point-échantillonnées : on teste ainsi une source ayant perdu de l'information par aliasing. Un bon modèle de déplacement et une moyenne locale des différences ne suffisent donc pas à garantir le bon rendu des traits. Le remède « garde floutée » est **rejeté comme garde de rendu**. L'utiliser seulement comme indice de mouvement distinct, avec RGB brut et le balayage toujours conservés, est une piste de recherche.

Reproduction (CPU, racine du dépôt, raw en `/tmp/nia-decor`) :

```sh
OPENBLAS_NUM_THREADS=1 python reports/nvof-decor-20261128/suivi-local/photometrie-grillage.py
OPENBLAS_NUM_THREADS=1 python reports/nvof-decor-20261128/suivi-local/photometrie-grillage.py --alias-only
OPENBLAS_NUM_THREADS=1 python reports/nvof-decor-20261128/suivi-local/affinage-rgb-grillage.py 4
```

## Propriété et occlusion

Éprouver l'hypothèse « cette tuile appartient au plan A » indépendamment de l'ajustement Y8/LK. `preuve-propriete.py` emploie du RGB spatial à 960×540 (mêmes images, réduction area connue), cellules 8, échantillonnage tous les deux pixels ; comparaison propre affine, affine de l'autre plan et identité. L'hypothèse est refusée si les concurrentes marchent aussi. La preuve est répétée sur deux paires (A→B et A→précédente) et vérifiée dans l'autre sens B→A. À l'instant intermédiaire, chaque point source doit lui-même appartenir au plan : l'intersection des deux masques est transportée par les affines aux bonnes coordonnées. Elle ne modifie ni la garde brute de rendu (Y actuelle, maxRGB challenger séparé), ni le balayage des dessins.

La version absolue exige que 90 % des échantillons aient maxRGB≤4 sous le bon mouvement et que 25 % réfutent chacune des hypothèses concurrentes (maxRGB≥12), en réutilisant les proportions existantes `kMovingShare`, `kCheckCover`. Ce n'est pas un réglage du noyau du lecteur. Sur fond synthétique réellement rigide, elle prouve 91–92 % du fond ; le fond uniforme ambigu est rejeté. Aucun poids de propriété sur les acteurs tenus, suivant un autre mouvement, ou changeant seulement de couleur isoluminante. **Deux contre-exemples explicites** : l'acteur exactement entraîné par l'affine du fond est indistinguable (`~100 %` de son intérieur attribué) et l'acteur rapide qui traverse une zone où A/B voient tous deux le fond est invisible pour la preuve (`100 %` de sa silhouette intermédiaire couverte). Le balayage oracle de son trajet annule tous ces poids ; le test du planificateur réel sur traverse rapide vérifie séparément cette protection. La seule photo ne doit donc jamais autoriser à réduire le couloir.

Sur le vrai grillage, ce test absolu est trop strict : après flou RGB 3×3 ou 5×5 la couverture médiane tombe sous 1 % (contre 94–99 % du témoin). Il exclut quelques patches de l'actrice f95, mais exclut presque tout le vrai décor. **Rejet comme filtre global**, on ne détend pas les seuils pour le sauver.

### Propriété relative, distincte de la garde de rendu

Alternative (`--relative`) : au lieu de confondre l'appartenance avec la parfaite fidélité des échantillons, vérifier que l'écart maxRGB moyen sous le modèle propre est **au plus la moitié** de l'écart sous chacune des hypothèses concurrentes sur le patch (fraction ≥90 % visible, chaque alternative réfutée par ≥25 % des pixels à écart ≥12). Facteur 0,5 pris du principe `kLightKept` de l'image, pas d'une preuve de seuil général ; plusieurs échelles RGB sont comparées. Les pixels sont toujours pré-certifiés par le contrôle du modèle, la composition garde son test Y brut et son couloir de dessin. La moyenne de module RGB sur le patch ne s'annule pas par construction.

Les contrôles synthétiques restent discriminants : fond rigide 91,8–92,2 % ; fond plat, acteur tenu, autre mouvement et contre-exemple isoluminant, zéro poids sur l'acteur. Les cas acteur glissant à exactement la bonne vitesse et traversée rapide restent impossibles à résoudre par cette preuve : le balayage oracle retire leur poids. Ce test ne prouve pas une étiquette sémantique.

Nia, médianes des 106 paires f14–119 avant garde de rendu. Le filtre global n'est pas la bonne route, car une texture faible ou une surface où deux mouvements sont proches n'est pas discriminante. On évalue aussi un **ajout conservateur à l'ancienne couverture**, sans supprimer ses pixels ni ajouter hors du masque hybride LK : `g_plus = g16 + max(0,g8−g16) × preuve_propriété`. Ce calcul au milieu est une expérience de masque, pas une primitive GPU ni une qualité de rendu.

| Grille de propriété RGB | ROI | Ancien masque16 | Hybride8 initial | Hybride8 filtré entièrement | Ancien + seulement gains prouvés |
|---|---|---:|---:|---:|---:|
| Native réduction 0 | Grillage | 94,09 % | 98,85 % | 96,08 % | 98,47 % |
| Native réduction 0 | Gauche proche actrice | 30,02 % | 52,17 % | 38,02 % | 45,99 % |
| RGB3×3 | Grillage | 94,09 % | 98,85 % | 98,12 % | **98,85 %** |
| RGB3×3 | Gauche proche actrice | 30,02 % | 52,17 % | 40,21 % | **48,08 %** |
| RGB3×3 | Droite proche actrice | 100 % | 100 % | 75,53 % | **100 %** |
| RGB5×5 | Grillage | 94,09 % | 98,85 % | 1,39 % | 94,09 % |

RGB3×3 au flux (~6 px source) indique la propriété seule sur 99,83 % du grillage. ROI gauche, les gains seuls de l'hybride représentent 19,54 points médians ; 16,68 points gardent aussi la preuve relative et la propriété des deux sources. Le masque du prototype local sur f95 attribuait 0,585 % de poids de la petite annotation intérieure de l'actrice ; le filtre relatif le ramène à zéro. L'hybride8 initial y attribuait 0,087 %, le filtre le ramène également à zéro. Un seul exemple annoté, pas une vérité d'occlusion à tous les PTS.

**Décision provisoire :** favorable à une preuve de propriété relative _pour les extensions du masque seulement_, avec masque coarse de référence intact, garde brute et sweep inchangés. Elle ne règle pas la garde haute fréquence réelle du grillage. Ne pas appliquer le filtre comme remplacement global (perte à droite) ni promouvoir avant contraste de propriété sur d'autres plans de parallaxe, tests de bords/occlusions et mesure en sortie interpolée. Les cas synthétiques sont une limite de preuve explicite. Les flips de ce masque d'ajout transportés et sa garde RGB native effective restent à mesurer, ainsi que l'intégration dans la sélection de deux locaux et le coût GPU.

```sh
OPENBLAS_NUM_THREADS=1 python reports/nvof-decor-20261128/suivi-local/preuve-propriete.py
OPENBLAS_NUM_THREADS=1 python reports/nvof-decor-20261128/suivi-local/preuve-propriete.py --relative
```

Les résumés numériques `*-stats.json` gardent les variantes positives et négatives ; les résultats par paire sont sous `/tmp/nia-decor/deux-locaux`. Aucun raw vidéo supplémentaire ajouté au dépôt (tmpfs uniquement).

### Petits îlots non connectés au transport principal

Une protection complémentaire très légère ne demande ni NVOF ni warp supplémentaire : sur le masque déjà planifié du plan A, mesurer les composantes 4-connexes et ne garder que celles qui disposent de support suffisant (le seuil de diagnostic 16 tuiles16 est déjà la taille minimale d'ajustement). `composantes-plan.py` parcourt les masques sauvegardés, f14–119 :

| Taille minimale d'une composante | Grillage / gauche / droite, médianes brutes | Tableau attribué à A | Tuiles-paires A | Pixels bruts annotés actrice f95 |
|---|---:|---:|---:|---:|
| 0 | 100 / 35,71 / 100 % | 7,89 % | 54 093 | 963 |
| 4 | identiques | 4,74 % | 52 706 | 0 |
| 8 | identiques | 2,63 % | 52 187 | 0 |
| 16 | identiques | 0 % | 51 722 | 0 |

Sur ce cas, éliminer les îlots retire des motifs isolés que le mauvais rôle avait attribués au grillage, et les petits patches actor f95, sans réduire la médiane des trois ROI principales. Perte totale 4,38 % des tuiles-paires. Il s'agit des bits de grille, pas du poids bilinéaire ; une vraie région de fond étroite/isolée peut également être rejetée. Garder le critère en aire (une grille8 aurait 64 cellules pour la même aire minimale) et, pour les seuls ajouts, éprouver un ancrage de la composante fine sur une composante coarse déjà prouvée. Une composante qui relie acteur et fond reste un contre-exemple ; **jamais remplacer le test RGB relatif ni le balayage** par la seule connexité. Pas d'activation en production.

## Candidat géométrique combiné et flips de garde effective

`qualifier-extensions.py` rejoue les **106** paires à deux locaux : filtre petits îlots A, garde B exacte, ajouts fine8 uniquement si composante connexe ancrée sur A mature, exclusion des cellules B _avant_ calcul de connexité et exclusion du poids B _au pixel_, vérification des deux sources par propriété relative3×3 sur les nouveaux pixels seulement. Les vieux pixels A certifiés restent intacts hors petits îlots. Le milieu précédent est transporté au milieu courant par `M_courant,.5 ∘ M_précédent ∘ M_précédent,.5⁻¹`, pas par un simple décalage de masque. Cinq tests indépendants (conflit, ancrage, bords impairs, veto, repère).

| ROI | Deux locaux A témoin | Ajouts ancrés/propriété | A avec garde Y native témoin → vérifiée | Flip géométrie | Flip effectif Y |
|---|---:|---:|---:|---:|---:|
| Grillage | 96,20 % | 99,84 % | 70,46→72,87 % | 1,10→0,34 % | **32,36→32,74 %** |
| Gauche actrice | 31,21 % | 48,08 % | 24,11→37,37 % | 8,24→7,38 % | **16,05→19,41 %** |
| Droite actrice | 100 % | 100 % | 94,08→94,08 % | 0→0 % | 9,44→9,38 % |

Au f95 le poids A sur l'annotation interne actrice baisse .585→0 ; B conserve .43 % (ne pas confondre l'amélioration de A avec une preuve globale de silhouette). Le candidat avec une intersection temporelle supplémentaire des seuls ajouts perd du poids et **augmente** plusieurs flips : rejet. La zone globale échantillonnée est x32:736/y64:536, pas toute l'image.

La géométrie devient plus sûre et plus uniforme, mais la garde effective change encore fortement à chaque paire. Une preuve du masque seule ne résout pas la dégradation visuelle finale ; le [rapport région cohérente](region-coherente.md) en démontre ensuite la cause sur vraies captures SPAN. **Pas de promotion de ces extensions avec la garde de composition actuelle.**
