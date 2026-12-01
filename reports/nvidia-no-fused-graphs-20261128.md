# Ablation des graphes d'exécution fusionnés — diagnostic NVIDIA

`--debug --no-fused-graphs` est un diagnostic de séance, ni réglage de menu ni option persistée, éteint
par défaut. Il force les lancements CUDA directs des trois registres persistants `FusedGraphs` : RIFE
fusionné, fenêtre TemporalFix fusionnée et DistilDRBA fusionné. Il ne change ni la recette de calcul,
ni les poids, ni les entrées, ni l'ordre d'enqueue, ni le stream ni les synchronisations de la chaîne.
Le chemin direct est celui déjà utilisé au premier passage, en dépassement ou en repli de capture.

## Contrats et preuve du mode

Les essais normaux de qualification et de choix du code natif/TensorRT au chargement restent inchangés.
Ils utilisent parfois eux-mêmes les graphes persistants et chronomètrent les routes : les désactiver
avant le choix biaiserait l'ablation (le calcul retenu pourrait changer). Après ce choix, le backend détruit
les graphes du moteur, ouvre une période de compteurs propre et force son `GraphBook` en direct pour
toute sa durée de vie ; `clear()` (changement de zone) et les 2000 lancements de réessai habituels ne le
réactivent jamais. La qualification du bloc natif DistilDRBA par son registre local reste donc également
inchangée. L'encodeur TemporalFix n'a pas ce registre persistant.

L'option ne désactive **pas** les graphes CUDA de SPAN, GMFSS, GMFlow, des moteurs TensorRT entiers ou
des essais autonomes de choix de blocs, ni les mécanismes Vulkan. Ce n'est pas une ablation ou une preuve
de capture composite. Une recette qui ne charge aucun de ces trois moteurs ne mesure pas le diagnostic.

Le bit 17 de `BackendInit::trials` était libre ; il est défini hors des en-têtes de disposition ABI
(`gpu/cuda_trials.h`). Le lecteur demande explicitement cette capacité dans `kirari_backend_cuda_modes` ;
un module TensorRT ancien (y compris sans ce symbole) refuse `AbiMismatch` s'il ne l'annonce pas. Le mode
ordinaire reste accessible aux anciens modules dont la disposition est compatible. Comme pour cache-only,
la résolution de backends peut essayer un autre moteur : vérifier que le banc est bien sur le module
NVIDIA demandé et non un repli Vulkan. Aucune modification du format de cache ni des plans.

Le journal indique trois choses :

- backend : `TensorRT : --no-fused-graphs, ... après qualification ; autres graphes inchangés` ;
- chaque moteur : `--no-fused-graphs, exécution directe après qualification`, avec nombres de captures et
  rejeux **pendant le chargement** et annonce de remise à zéro (ne pas les confondre avec la lecture) ;
- à la destruction du moteur : `graphes CUDA désactivés, N lancements directs, 0 rejeux, 0 captures, ...`.
  Les refus et les débordements sont également nuls ; `N > 0` valide qu'il a réellement servi à la mesure.

Tests CPU ciblés : analyseur (red sans option, deux assertions échouées ; green après, 323 assertions/16
cas), registre de graphes (qualification préalable,
compteur remis à zéro, plus de 2000 lancements, `clear()`, idempotence) et masque de capacité (ancien module
refusé uniquement quand la nouveauté est demandée ; 9100 assertions/11 cas verts). Dix unités de compilation
app/backend en syntaxe avec les options CMake Release réelles (`-Werror`) passent. Journaux des tests sous
`build/chantier-nvidia/lot2-no-fused-graphs-20261128/`. Aucun essai GPU par ce lot ; qualification réelle
reste à faire sur le même binaire Release sous verrou.

## Protocole d'ablation reproductible

1. Éprouver A et B avec même lecteur Release, GPU, pilote, TRT, plans, clip, dimensions, SPAN/TemporalFix/RIFE
   ou DRBA, fréquence et mode de présentation, profil isolé. A : normal ; B : seule option supplémentaire
   `--debug --no-fused-graphs`. Vérifier au journal que la sélection de chaque bloc natif/TRT est identique
   avant le début de lecture ; sinon exclure ce passage (facteur de confusion), garder les preuves.
2. Comparer les images à PTS et fractions réellement égales avec capture diagnostique ou export de référence.
   À ordre/calcul identiques, exiger la bit-identité là où accessible ; préciser la représentation de capture
   et ne pas comparer uniquement deux noms de fichier. Mesurer séparément ouverture et premier instant : les
   essais de chargement sont volontairement communs, pas partie du chronométrage de régime.
3. Sous le verrou GPU, ABBA non profilé répété, température/fréquence/power, latences p50/p95/p99, retards,
   pertes, feedback confirmé/écarté, images nouvelles/reprises, VRAM. Garder les journaux de fin et les
   compteurs d'ablation nuls pour chacun des moteurs concernés. Une trace Nsight courte séparée vérifie
   disparition des `cudaGraphLaunch` de ces moteurs et maintien des autres, jamais un chronométrage final.
4. Couvrir seek, coupe, fin/début de lecture, changement de recette et saturation des slots pour confirmer que
   les chemins de repli, invalidation, libération et échéances sont conservés. L'expérience ne prouve rien
   sur la capture d'autres régions ni sur un autre GPU/OS.

## Deux expériences distinctes à suivre

**Bindings directs.** `TrtEngine::enqueue_plain` valide et lie chaque entrée/sortie (`setTensorAddress`) même
quand les pointeurs n'ont pas changé ; ne pas attribuer toute différence d'A/B à ce seul coût. Microbanc
identique, même contexte et stream : comparer enqueues directs avec liaisons ordinaires contre liaisons
préposées/persistantes sur adresses, forme, contexte et génération constants. Mesurer temps hôte de liaison et
enqueue, puis GPU séparément ; vérifier par alternance de deux jeux d'adresses et oracle bit à bit. Un cache
éventuel invalide aux changements de contexte, forme, zone/offset/époque et consommateur ; pas de nouvelle
synchronisation ou modification de cadence. Ensuite seulement comparer au même appel capturé, afin de séparer
le gain host-binding de celui des lancements CUDA.

**Capture composite.** Expérience séparée, qui envelopperait plusieurs phases déjà enfilées **sans déplacer**
un travail ni ajouter de lane. Choisir un sous-graphe stable (un état de session, fenêtre, paire ou instant),
enregistrer exactement ses dépendances et streams existants, y compris les événements de jonction si plusieurs
streams participent. Ne pas inclure décodeur/ring/interop ni déplacer une attente nécessaire avant qualification
du cycle de vie. Clé explicite des adresses, forme, recette, contexte/stream, génération d'arène, époque et
état de réutilisation ; invalider aux seek/coupes/changements de profil ou de slot. Tester deux adresses, une
alternance de paires, une saturation du ring et une erreur/repli avant la comparaison ABBA avec l'ordonnancement
direct et les graphes par moteur. Exiger parité vidéo, compteurs, Nsight et retours d'affichage réels. Le flag
présent n'active, ne désactive et ne qualifie pas ce futur graphe composite.
