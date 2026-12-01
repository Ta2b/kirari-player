# Décor vérifié sous caméra malgré un échec NVOF

Témoin : `198ac94cc23f990f4ae01fbea207ec763e7d5450`. Travail du 28 novembre 2026.

## Correctif ciblé

`classify` traitait les tuiles sans correspondance NVOF avant leur vérification photométrique sous caméra. Une tuile immobile après une caméra connue pouvait devenir Effet, parce que son écart **brut** entre images était élevé et que son coût NVOF était élevé. Les motifs périodiques motivent le scénario ; leur implication dans le défaut Nia n'est pas démontrée.

La mesure suffisamment couverte d'une tuile immobile prime désormais sur le coût NVOF. Sa confiance vient de la part mesurée de pixels qui bougent. Les tuiles sans mesure, peu couvertes, avec recalage résolu ou avec des pixels qui bougent gardent les branches précédentes. Coupes, fondus, lissage, seuils, noyaux CUDA et orchestration sont inchangés.

## Preuves CPU

- Nouveau test de classification : échec avant le correctif (classe Effet au lieu de Décor), réussite après ; absence et couverture insuffisante restent prudentes.
- Test avec images synthétiques et affine connue : Lucas-Kanade et vérification CPU véritables, coût 250 injecté dans quatre tuiles ; décor reconnu malgré cet échec simulé de correspondance.
- Tests `scene_flow_test.cpp` et `scene_camera_test.cpp` compilés ensemble dans un exécutable CPU isolé : **823 assertions, deux cas, tous passent**. Les tests existants de bouche, lumière, bord net, coupe, fondu et lissage sont inclus.
- `clang-format-20 --dry-run --Werror` et `git diff --check` réussis sur les quatre fichiers modifiés.

Commande de compilation CPU :

```sh
c++ -std=c++23 -O1 -Isrc -I/home/ta2b/ajp-deps-main/include \
 tests/unit/kernels/scene_flow_test.cpp tests/unit/kernels/scene_camera_test.cpp \
 src/kernels/ref/scene_flow.cpp src/kernels/ref/scene_fit.cpp \
 src/kernels/ref/scene_camera.cpp src/kernels/ref/color.cpp src/kernels/ref/resample.cpp \
 /home/ta2b/ajp-deps-main/lib/libCatch2Main.a /home/ta2b/ajp-deps-main/lib/libCatch2.a \
 -pthread -o /tmp/nia-decor/test-build/scene-tests
/tmp/nia-decor/test-build/scene-tests '[scene_flow]'
```

## Rejeu Nia réel : résultat négatif pour l'hypothèse

Source locale ADN S01E07, séquence 1265–1269 s. Dump NVOF fourni par le chantier principal dans `build/chantier-nvidia/nvof-nia7-1265-20261128/` : 97 lumas 960×540, 96 flux grille 4/coûts, réglage medium. Le premier PTS est 1265,014 s. Aucun média téléchargé ou supprimé.

Rejeu avec `carte_rejeu --diviseur 2`, témoin HEAD exact et candidat, mêmes entrées et ordre ; 96 cartes de 60×34 tuiles. **Aucune classe ni confiance ne change** sur cette séquence. Le correctif ne démontre donc pas de résolution de l'ondulation du grillage.

| Périmètre | Incertain | Décor | Dessin | Effet | Décor sûr |
|---|---:|---:|---:|---:|---:|
| Image, 195 840 tuiles-paires | 2 040 | 183 610 | 10 078 | 112 | 181 454 |
| ROI x512:896, y64:256, 27 648 tuiles-paires | 288 | 25 383 | 1 977 | 0 | 25 091 |

La ROI large comprend une partie du personnage ; les tuiles Dessin ne sont pas toutes des erreurs de grillage. La première paire est une coupe ; 94 paires ont une caméra ajustée, dont 90 tenue. Ce passage montre surtout un plan fixe animé en trois, et non un panoramique continu. Les journaux bruts des deux rejeux sont joints ; `analyse.py` relit les cartes binaires temporaires `/tmp/nia-decor/maps-{before,after}`.

Une expérience complémentaire sur 11 paires ADN à 1266 s, en injectant artificiellement des coûts 250 dans la ROI, passe de zéro décor sûr avec le témoin à 268–288 tuiles sûres sur 288 avec le candidat. Cette injection démontre le mécanisme du correctif, **pas** les coûts NVOF réels de Nia.

## Limites et suite

Aucun noyau CUDA modifié ; aucune mesure de performance GPU revendiquée. L'amélioration visuelle de Nia reste non démontrée. Examiner la composition, la conservation du décor entre les dessins tenus et les fenêtres de disponibilité de la carte ; comparer au même PTS les sorties du lecteur avec et sans calques/plaque. Le rejeu CPU ne qualifie pas les retards réels de présentation ni les images SPAN/TemporalFix utilisées dans le lecteur.
