# Reprise CPU : identité et stabilité des transports de décor — Nia E07

28/11/2026, base Git `198ac94cc23f990f4ae01fbea207ec763e7d5450` et état de travail parallèle du chantier. **Aucun essai GPU ni chemin du lecteur modifié par ces variantes**. Le prototype parallax du lecteur reste désactivé par défaut.

## Diagnostic affiné

Plan continu f013→f120 (107 paires), Nia Liston E07 AMZN, luma de flux 960×540, travail 1920×1080.
Le deuxième mouvement déjà suivi sur le grillage est stable (RMS différence à l'oracle 0,003678 px flux ; RMS des changements de vitesse 0,0079 px). Lisser arbitrairement cette affine n'améliore pas sa référence indépendante : garder le modèle brut.

Le premier modèle, en revanche, couvre le tableau de fond à environ 1,69 px/paire, le dessin tenu et parfois le grillage. Son mouvement au centre du tableau a une erreur RMS de 0,365 px flux par rapport à l'oracle d'image (`../lateral/motion.tsv`), 0,515 px sur les 45 paires où il est planifié. Sur le plan continu, il est **accepté 45 fois sur 107** et change d'état présence/absence 51 fois. Une affine globale et des seuils plus tolérants ne résolvent pas cette oscillation.

Les masques ont été rejoués avec les vraies fonctions de planning. Le premier témoin, à 16 px du flux, a un cinquième bloc final primaire (la nouvelle sortie du rejeu contient les quatre anciens blocs inchangés). Chaque couverture ci-dessous est la médiane par paire, sur des pixels échantillonnés tous les deux pixels du flux, pondérée par le masque réel `max(0,2g−1)`. Les flips mesurent la masse qui change après transport inverse du masque de la paire précédente avec la propre affine de chaque plan. On distingue le secondaire seul de l'union primaire/secondaire. Il s'agit de masques *avant* garde photométrique, pas de la contribution de pixels effectivement rendue.

## Raffinement spatial et temporalité

| Variante | Union globale | Flip union | Secondaire gauche acteur¹ | Droite² | Grillage | Flip secondaire global |
|---|---:|---:|---:|---:|---:|---:|
| Témoin16 | 26,57 % | 15,32 % | 29,83 % | 100 % | 94,09 % | 3,35 % |
| Fine8 seule | 23,27 % | 15,80 % | 43,13 % | 88,05 % | 98,83 % | 2,94 % |
| Hybride16→8 | 29,00 % | 15,48 % | 51,93 % | 100 % | 98,85 % | 4,08 % |

¹ x320:415/y400:510 ; ² x640:720/y400:510. Grillage x40:360/y425:500. La grille fine replannifie aussi le primaire (érosion plus fine), ce que les chiffres d'union ne permettent pas d'attribuer exclusivement au changement secondaire. La fine seule perd des preuves texturées ; l'hybride n'hérite d'une tuile16 que si son contrôle8 du mouvement est acceptable et n'ajoute les autres que sur deux preuves. Sans amélioration de l'uniformité globale : **pas de promotion**.

Intersection conservative d'une preuve déjà planifiée avec la preuve précédente transportée (valeur de masque précédente au centre ≥0,5) : hybride8 couverture secondaire globale 21,03→17,42 %, flips 3,98→1,69 % ; gauche 51,93→44,47 %, flips 10,10→6,34 % ; droite 100→93,96 %, grillage 98,85→90,14 %. Deux intersections réduisent encore la couverture. Ce compromis est réversible mais reste une perte de couverture ; ne pas maintenir une tuile devenue douteuse pour supprimer un flip.

## Deux identités locales, sans réécrire la carte globale

Une deuxième hypothèse issue des résidus du premier transport converge à nouveau sur le grillage (97 paires de recouvrement), ou, après exclusion de son support, sur l'actrice (31 paires ; modèle presque nul ou fort cisaillement). Rejet. Le mode brut NVOF distinct non nul propose bien 1,6875 px et ~227–260 tuiles sans annotation ni ROI ; l'affinage retrouve le tableau, mais seules 26–31 tuiles satisfont la preuve de structure forte courante (<62 requises), donc zéro publication. Le mouvement de ce tableau flou n'est pourtant pas nul.

Challenger exploratoire `rejeu-deux-locaux.cpp` :

- garder la première hypothèse réf secondaire originale ; pour la seconde, exclure le support déjà expliqué et choisir le mode NVOF non nul le plus partagé (pas une recherche au centre du tableau) ; réaffiner sur les images ;
- la preuve forte LK est inchangée. Pour une tuile peu structurée, exiger conjointement texture existante, couverture, part mobile existante, vecteurs NVOF sûrs/cohérents, accord sous l'affine propre à `kFitBoundLow × hauteur/720`, écart image ≤`kStillDiff` et preuve précédente transportée. Ne pas simplement étendre aux aplats ; garder le nombre minimal de tuiles et au moins trois contrôles LK forts pour le résidu ;
- l'identité temporelle se vérifie aux quatre coins **de chaque tuile réellement prouvée** plutôt qu'aux coins extrapolés d'un écran que ce modèle ne couvre pas. La borne géométrique .5625 pixel flux est inchangée. Deux plans planifiés indépendamment avec les gardes existantes (dont les balayages de dessins), pas de plaque. Si ambiguïté de masque, retirer les deux ; la carte globale et ses autres clients ne changent pas.

| Variante | Paires tableau publiées/107 | RMS dx tableau | Union globale | Flip union | Union tableau | Flip tableau |
|---|---:|---:|---:|---:|---:|---:|
| Global + secondaire actuel16 | — | .365 px global | 26,57 % | 15,32 % | 9,99 % | 18,52 % |
| Deux locaux, identité coins écran | 83 | .01671 px | 31,56 % | 5,94 % | 52,95 % | 13,47 % |
| **Deux locaux, identité locale** | **106** | **.01670 px** | **32,75 %** | **5,39 %** | **54,97 %** | **11,88 %** |

Grillage 94,09→95,99 %, flip3,79→1,11 %. À droite de l'actrice 100 % et flip1,07→0 ; gauche 29,83→31,21 %, flip9,78→8,74 %. Cette variante traite la vitesse du tableau et la stabilité mais n'incorpore pas le raffinement8. Les moyennes et p95 sont dans `deux-locaux-stats.json` : la médiane n'est pas tout ; sur les 106 paires concernées, l'union brute perd 16,6 % des tuiles-paires totales du témoin parce qu'elle écarte un primaire momentanément très large. Ne pas l'annoncer comme accroissement de couverture partout.

Une inspection de f95 montre quelques certificats à l'intérieur de l'actrice. Une annotation manuelle conservatrice de 32 210 pixels intérieurs à cette image retrouve 3,0 % sous grille A et 1,9 % sous B ; il ne s'agit pas d'une vérité de silhouette à l'instant synthétique. Le témoin primaire couvre lui-même 65,5 % de cette annotation (pose possiblement tenue). Ce constat n'autorise pas de rendre des contours sans leur preuve : la correspondance rigide des extrémités ne garantit ni la sémantique ni une occlusion intermédiaire.

## Contrôle couleur natif

Décodage CPU `-ss 1265 -copyts`, 145 images de la même source. Les 145 plans Y du décodage area 960×540 sont **bit-identiques** au dump. On calcule les déplacements à t=.5 en repère des centres, Catmull-Rom borné, et les écarts RGB de la source 1920×1080 (avant SPAN, échantillon de pixels tous les deux pixels du flux). Les valeurs sont des fractions pondérées médianes de la garde 4–12 codes. Pas de vérité au PTS intermédiaire ; ni un banc du rendu SPAN/HDR.

| Région et modèle | Refus luma RGB BT709 | Refus max RGB si garde stricte | Masse isoluminante (Y≤4 et maxRGB≥12) |
|---|---:|---:|---:|
| Grillage témoin16 | 26,73 % | 37,84 % | 0,17 % |
| Grillage hybride8 | 26,66 % | 37,97 % | 0,17 % |
| Gauche, seuls gains hybride8 | 20,73 % | 30,41 % | 0,14 % |
| Grillage, deux locaux A | 26,59 % | 37,63 % | 0,25 % |
| Tableau, deux locaux B | **0,041 %** | **0,303 %** | **0,000 %** |

Sur tout B maxRGB refuse 0,369 % en médiane (maximum 1,752 %) et le risque isoluminant médian est nul (maximum 0,046 %). Dans le rectangle élargi de l'actrice, certains cas restent bien moins sûrs (max 28,07 % de refus maxRGB, faible masse). Le grillage conserve une garde importante même en RGB natif : **le refus n'est pas seulement dû au downsample**. Ne pas détendre les seuils pour masquer ce résultat ; une vérification de la qualité du warp sur les traits fins et un oracle d'occupation restent nécessaires. Les tests de l'autre agent calques montrent notamment qu'un acteur rapide peut être effacé par la seule garde RGB/Y lorsque les deux extrémités voient le fond : le couloir de déplacement doit absolument être conservé.

## Contrôles négatifs et choix de route

Rejeu CPU des dix clips historiques (1590 paires) : la seconde preuve locale supplémentaire est publiée **24 fois sur lueur et zéro sur les neuf autres**. Aucune coupe, aucun fondu ni tuile classée Effet n'est composée par ces deux plans. Lueur : le primaire étant déjà bon, utiliser inconditionnellement les deux preuves locales perd 16 925 tuiles-paires sur 36 716 (46 %). C'est un contre-exemple au changement systématique.

Règle exploratoire de sélection (rejeu après calcul des preuves, non implémentée) : n'entrer que si les deux plans sont planifiables **et** le primaire initial refusé ; rester tant que les deux restent présents et pas de coupe/fondu. Sinon comportement du témoin (un seul ou zéro plan supplémentaire). Sur Nia ce mode est choisi pour les 106 paires après amorçage, **zéro sur les 1590 paires historiques**, notamment zéro sur lueur. Ce résultat local ne démontre pas la généralité de la règle. Il indique une mitigation crédible du contre-exemple, avec repli exact pour les scènes historiques.

Contrôles synthétiques 10 séquences/38 paires : acteurs central et latéral (première preuve 2/3 chacun, zéro deuxième) ; exposition, fondu, halo fixe/pulsé, panoramique, image tenue, zoom et scène sans effet (zéro deuxième). Les acteurs demeurent des contre-exemples sémantiques ; la règle de route ne dispense pas des gardes aux frontières. Les cinq coupes de la carte historique publient zéro ; transmettre toujours aussi les coupes détectées par le lecteur.

## Reproduction

Tous scripts/TSV joints sont des diagnostics, pas des composants du lecteur ; raw et masques nombreux restent sous `/tmp/nia-decor`. Les deux C++ se compilent au côté de `scene_secondary_ref` (C++23 Release, CPU) et de `src/app/play/layer_plan.cpp`. Exemple :

```sh
cmake -S tools/bench/qualite/scene_secondary_spike -B /tmp/nia-decor/campaign-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/nia-decor/campaign-build --target scene_secondary_replay -j2
c++ -O3 -DNDEBUG -std=c++23 -Isrc reports/nvof-decor-20261128/suivi-local/rejeu-deux-locaux.cpp \
  src/app/play/layer_plan.cpp /tmp/nia-decor/campaign-build/libscene_secondary_ref.a -o /tmp/nia-decor/two-local
mkdir -p /tmp/nia-decor/deux-locaux/nia7-local-gap
/tmp/nia-decor/two-local /tmp/nia-decor/deux-locaux/nia7-local-gap/masks local-gap \
  < build/chantier-nvidia/nvof-nia7-grillage-lateral-20261128/nvof.tsv \
  > /tmp/nia-decor/deux-locaux/nia7-local-gap/ref.tsv
```

Le même binaire avec argument `raw` amène le seed sans preuve combinée, `combined` garde la continuité globale aux coins, sans argument compare le résidu du premier plan après exclusion. Les autres clips sont ceux du manifeste `../etendue/avant-overlap/manifest.json`, tâches locales dans `/tmp/nia-decor/qualification-etendue`. Le modèle et les masques du diagnostic fine8 se rejouent avec `rejeu-masque-fin.cpp` à partir de `/tmp/nia-decor/modeles-temporels/tous-modeles.tsv` (les affines non lissées du premier suivi), dimensions Nia fixes pour l'héritage 16. Le témoin `scene_secondary_replay` rejoint cinq blocs dans l'ordre : preuve, classes, secondaire final, primaire initial, primaire final. `mesures-*.py`, `intersection-temporelle.py`, `garde-rgb-*.py` lisent ces dossiers à la structure indiquée.

**Décision :** garder l'option parallax actuelle expérimentale. Priorité pour une amélioration future = qualification de deux identités locales conditionnelles (preuve indépendante RGB et occupation, cas lueur), stabilité du masque et garde du grillage. Ensuite seulement envisager un port GPU qui respecte les échéances et la sûreté des buffers. Affinages supplémentaires et coût lecteur non mesurés. Le helper CPU `scene_camera_check` autorise des grilles 16/8 à partir d'un modèle fixé sans prétendre l'avoir affiné ; test de référence en place, 888 assertions/3 cas vertes. Aucun seuil global abaissé.

La [contre-épreuve couleur et propriété](occupation-photometrie.md) confirme que la garde haute fréquence du grillage ne vient pas d'une erreur affine, réfute le flou comme garde de rendu et propose une preuve RGB relative seulement pour les extensions fines, avec les gardes et balayages inchangés.

Le [rapport région cohérente et raccord](region-coherente.md) documente la régression visuelle réelle à PTS commun, reproduit le mélange de phases sur CPU et compare G à RIFE sur vraies sources cachées. La supériorité locale de G est mesurée, mais la preuve absolue et les raccords réels restent insuffisants pour une activation.

La [porte suivante sur captures propres](protocole-captures-propres.md) fixe avant mesure les garde-fous de raccord physique et d'occupation, le critère d'amélioration utile de la grille et le lancement exact de la vidéo seule avec le nouveau mode snapshot. Aucun portage runtime anticipé.

Après les deux refus sur ces dix PTS (propriétaires distincts puis groupe non-A), la [conception segmentation/consensus temporel](segmentation-consensus.md) propose une alternative de visibilité multi-calque. Priorité à une expérience oracle de masques et de géométrie avec vrais milieux cachés ; aucun code produit ni nouveau calcul lourd. La preuve 408/408 précédente est une **borne à géométrie oracle**, pas une estimation causale à endpoints uniquement.

L'[oracle causal réutilisable](oracle-calques-causal.md) sépare maintenant cette géométrie de la visibilité vraie,
inclut un fit endpoint-only aller/retour et un témoin RIFE au t exact, quatre voies borne/permission et les
cas acteur/occlusion/raccord. 12 tests synthétiques verts ; manifeste Nia prêt, premier triplet réel à préparer
uniquement après disponibilité CPU, aucune qualification produit anticipée.

Nouveau retour Tatoub : [audit clignotement réel, plaques/caches et échéances](audit-calques-clignotement.md).
Le micro-correctif de sweep sur une classe décor contredite est RED/GREEN CPU mesuré, pas un correctif
de lissage. Architecture séparant textures sources immuables, atlas/matière et admission causale, protocole
clip complet à PTS exact (la capture continue reste à implémenter/qualifier) ; tests indépendants de timeline
et de refus d'un montage incomplet.
