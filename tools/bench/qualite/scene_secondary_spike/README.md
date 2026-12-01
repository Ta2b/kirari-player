# Essai CPU de plusieurs transports rigides

Lire `reports/nvof-decor-20261128/lateral/README.md` pour les résultats et leurs limites. Aucun défaut du lecteur n'est modifié par ces outils.

## Construire hors du build partagé

```sh
cmake -S tools/bench/qualite/scene_secondary_spike -B /tmp/scene-secondary-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/scene-secondary-build -j2
```

Aucun GPU nécessaire. La bibliothèque de référence et les deux exécutables sont indépendants du lecteur.

## Rejouer

Les tâches sont les TSV NVOF existants : largeur, hauteur, chemin a.y, chemin b.y, chemin flux. Le flux contient les vecteurs S10.5 grille 4 puis les coûts uint 8. Les images de travail sont au double du flux dans cet essai (`divisor=2`).

```sh
/tmp/scene-secondary-build/scene_secondary_replay < build/chantier-nvidia/nvof-nia7-grillage-lateral-20261128/nvof.tsv > /tmp/secondary-ref.tsv
/tmp/scene-secondary-build/scene_secondary_spike < build/chantier-nvidia/nvof-nia7-grillage-lateral-20261128/nvof.tsv > /tmp/secondary-nvof.tsv
/tmp/scene-secondary-build/scene_secondary_spike --checks --track < build/chantier-nvidia/nvof-nia7-grillage-lateral-20261128/nvof.tsv > /tmp/secondary-checks.tsv
```

`scene_secondary_replay` appelle l'API exacte `scene_secondary_request/verify`. `scene_secondary_spike` compare les graines NVOF, les décalages mesurés sous le primaire (`--checks`), puis le suivi de leur identité (`--track`). Ce dernier n'est pas un producteur qualifié : il fournit des mesures séparées. Ses colonnes `m0..m5` sont le modèle de déplacement normalisé de `SceneCamera` en pixels du **flux** ; `scene_secondary_replay.residual` est en pixels de **travail**.

Les ROI fixes diagnostiques, à960 ×540, sont grillage `[40:360,425:500]`, tableau `[40:340,135:295]`, personnage `[390:650,50:520]`. Elles ne servent jamais à choisir les modèles. La couverture par ROI compte les centres de tuiles.

## Contrôles et mesure indépendante

```sh
python tools/bench/qualite/scene_secondary_spike/controls.py /tmp/secondary-controls
/tmp/scene-secondary-build/scene_secondary_replay < /tmp/secondary-controls/actor/tasks.tsv
/tmp/scene-secondary-build/scene_secondary_replay < /tmp/secondary-controls/horizontal_actor/tasks.tsv
/tmp/scene-secondary-build/scene_secondary_replay < /tmp/secondary-controls/pan/tasks.tsv
/tmp/scene-secondary-build/scene_secondary_replay < /tmp/secondary-controls/static/tasks.tsv
/tmp/scene-secondary-build/scene_secondary_replay < /tmp/secondary-controls/fade/tasks.tsv
python tools/bench/qualite/scene_secondary_spike/motion.py build/chantier-nvidia/nvof-nia7-grillage-lateral-20261128 /tmp/motion.tsv
```

Le générateur écrit un **flux oracle**, jamais une prétendue mesure NVOF. `motion.py` mesure indépendamment des translations sur les images (NumPy, flou 3 ×3, recherche entière et ajustement robuste sous-pixel), sans réutiliser les vecteurs NVOF ou les fonctions de la référence C++.

Un acteur rigide passe les mêmes preuves qu'un décor rigide. La décision ne doit donc servir qu'à une interpolation locale protégée, jamais à la plaque, aux classes globales ou aux effets. Les tests de composition/contours restent nécessaires avant promotion.

## Campagne historique et garde sur les masques planifiés

`qualify_archives.py --archives DOSSIER --work DOSSIER_NEUF --binary EXECUTABLE` rejoue les dix archives historiques et conserve leurs empreintes. Pour réutiliser seulement des extractions déjà faites dans ce même dossier, ajouter `--reuse-extracted`. Utiliser des dossiers distincts pour comparer deux versions.

Le rejeu lie aussi le vrai `layer_plan.cpp`. Avec un dossier de masques en argument positionnel, il écrit quatre grilles uint8 par paire : masque API, classes globales, secondaire planifié, primaire initial. Les colonnes `primary_skip` valent0pour un primaire accepté, sinon `1+LayerSkip` ; `gap50/gap95/gapmax` sont en pixels de travail sur le masque publié.

`guard.py DOSSIER_CLIP SORTIE.json [--rgb DECODAGE_RGB24]` évalue la garde sur le masque réellement planifié à t=.5, avec Catmull-Rom et anti-ringing local. Le RGB facultatif sert de contre-épreuve d'isoluminance ; il n'ajoute aucune garde au lecteur. Les tâches, le RGB et les lumas doivent être strictement alignés. Résultats et limites : `reports/nvof-decor-20261128/etendue/README.md`.
