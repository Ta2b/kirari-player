# Orchestration des plans rigides locaux — 28 novembre 2026

## État de livraison

Implémentée et vérifiée sur CPU ; qualification GPU restante. Essai explicite
`--debug --scene-parallax`, sans réglage persistant ni entrée de menu. Sans cet argument,
aucun détecteur secondaire n'est construit, aucun affinage supplémentaire n'est lancé et aucun
plan secondaire n'est publié. `--no-scene-map` conserve son refus global de lancer la carte.

Le détecteur de `kernels/ref/scene_secondary.*` est un producteur de **transport rigide local**,
pas une reconnaissance sémantique de décor. Son adaptateur possède son historique et son candidat.
Le plan n'est jamais injecté dans les classes globales, les effets ou la plaque de décor par SceneMap.
Les consommateurs doivent conserver leurs protections de contours, occlusions et non-rigidité.
La qualification CPU indépendante du détecteur et de la composition appartient aux rapports de ces
modules ; les doublures décrites ici qualifient l'ordonnancement uniquement.

## Contrat et limites

- Une seule demande secondaire en vol. Le secondaire part après la caméra primaire affinée ;
  aucun départ anticipé secondaire n'est supposé sûr sans expérience des échéances.
- Une seule interrogation non bloquante à la fois. La carte globale est terminée même si le
  secondaire n'est pas prêt. Un refus ou une saturation du secondaire ne désactive pas le primaire.
- Publication seulement sur la même paire, même époque et même plan, avant sa première décision.
  Une vérification tardive peut nourrir l'historique du détecteur, jamais modifier une carte déjà rendue.
- Coupes, fondus, trous de paires, NVOF occupé, pertes de ticket, changement de grille ou d'époque
  invalident l'état secondaire. Masque de mauvaise taille, valeur non binaire, caméra/résidu non finis
  ou résidu négatif : aucune publication.
- Les journaux de fin distinguent affinages secondaires lancés, relus/vérifiés, cartes enrichies
  et preuves relues après décision. Ils ne prétendent pas mesurer une qualité ni un gain de débit.

La demande secondaire consomme des ressources de la file LK existante. Son coût GPU et son effet sur
les échéances du primaire restent à mesurer ; l'absence d'attente hôte ne prouve pas l'absence de contention.
Les cartes peuvent donc légitimement rester sans plan secondaire à l'échéance. Aucun défaut n'est promu.

## Défaut primaire découvert et corrigé

Une forme qui changeait sans nouvelle époque pouvait envoyer un départ anticipé avec le masque de
l'ancienne grille ; son refus ShapeInvalid éteignait ensuite LK pour toute la lecture.
La forme NCHW connue est désormais comparée avant le départ : changement de forme, nouveau plan de suivi.
Si cette information n'est pas disponible, **ShapeInvalid uniquement sur request_early** abandonne
ce départ et permet la demande exacte depuis les tuiles relues. Tout autre ShapeInvalid conserve
le refus normal. Les autres refus ne sont pas ignorés.

## Preuves de validation

Base HEAD observée : `198ac94c`, arbre de travail partagé et modifié ; ce résultat ne désigne pas un
commit immuable qualifié. Tests CPU isolés dans `/tmp/kirari-lights-qualification/` :

- TDD de l'orchestration : absence initiale de l'interface reproduite dans `scene-secondary-red.log`.
- Régression de forme avant correction : `scene-shape-red.log`, trois assertions/exception montrant
  la demande de l'ancienne grille et la perte du second affinage.
- Après correction : **12 cas, 312 assertions réussies**, y compris anciens tests de coupe/affinage
  tardif du primaire, résultats secondaires trop tardifs/périmés, coupe/époque/trou/forme, saturation
  NVOF/LK, refus, masque malformé, fondu et adaptateur réel sur panoramique unique.
- Compilation isolée avec `-Wall -Wextra -Werror`, `-Wno-missing-field-initializers` pour les contrats
  agrégés préexistants ; `scene-secondary-build.log`, `scene-secondary-tests.log`.
- Compilation de syntaxe de `chain_setup.cpp`, `upscale_start.cpp`, `options.cpp`, `options_usage.cpp`
  avec les commandes et définitions réelles du build lecteur : `parallax-wiring-syntax.log`.
- Vérification exécutable des options : défaut éteint, refus sans debug, activation avec debug,
  absence dans l'aide simple (`options-parallax`, `options-parallax-build.log`). La suite complète
  `options_test.cpp` n'a pas été exécutée dans ce passage isolé.
- Format C++ et diff sans erreur. Aucun test GPU ni build partagé lancé par cet intervenant.

## Mesures réelles rapportées par l'orchestrateur principal

Ces nombres sont ceux des passages antérieurs fournis pour le chantier, pas des mesures de cette
implémentation secondaire : latéral initial, **27/103 paires**, 43 rejets résiduels et 23 LK tardifs ;
après le premier correctif de fiabilité, **24/103**, 42 rejets résiduels et 16 non affinées.
Un seul passage bruité, périmètre imparfaitement homogène : aucune conclusion de gain.

Prochain essai utile : compiler le lecteur Release, alterner sans/avec `--debug --scene-parallax` sur
le plan latéral puis contrôles ADN, panoramiques, effets, coupes et occlusions. Relever publications
sur la paire exacte, retards, résidus, contours contre l'oracle indépendant, coût LK, VRAM et échéances.
Ne pas activer le défaut à partir du seul rappel sur le grillage.
