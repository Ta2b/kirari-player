# Contrat d'exécution du lecteur RC11

Lecture statique de la source exacte `fb6b1b58d4d3054904bbaff3ec60e23b322b2168`, consultée dans le candidat RC11 isolé. Ceci documente la recette existante du lot 0 ; aucun nouveau plan sérialisé, changement de code ou test GPU n'est revendiqué.

| Exigence du plan | Contrat effectif dans RC11 |
|---|---|
| Recette commune | `src/app/play/chain_setup.cpp:266`, `prepare_chain`; appelé par `player_run.cpp:204` et `export_run.cpp:267`. |
| Sélection et replis | `chain_setup.h:101`, `ChainEngines` possède backend, moteurs, variantes, géométries, refus `rife_fused_refused`/`drba_fused_refused`, choix effectivement joué `played`, `stage_notes`, `loaded_engines` et contrat `opened`. |
| Exécution de la chaîne | `chain_setup.cpp:172`, `ChainEngines::upscale` fournit `UpscaleSetup` aux étapes : TFix et encodeur, SPAN, interpolation, formes, voies et slots. Le warp après SPAN est calculé selon les réglages et la forme, la reprise SPAN et l'encodage RIFE sont explicites. |
| Cadence et échéances | Le `MasterClock` est présent en lecture ; `late_fate`, `skip_held` et certaines anticipations de lecture y sont conditionnés. En export l'horloge est nulle ; le choix par plan n'y est pas implicitement transposé. |
| Surfaces et propriété | `chain_setup.h`, `held_decoded_frames` additionne surfaces source, ring, backend et fenêtres supplémentaires ; assertion de limite NVDEC. `ring_stage.h:32` maintient génération, images en vol, sorties bornées et accuses de libération de slot. |
| Fin de vie | `ChainEngines::~ChainEngines` draine le backend avant destruction des moteurs. `player_run.cpp:761` impose slots → threads → moteur → backend → ring ; `export_run.cpp:442,510` libère explicitement les slots. |

Ce contrat est inspectable dans les types et le journal d'ouverture, mais ne constitue **pas** le DAG sérialisé complet envisagé initialement : il manque un artefact agrégé des offsets, réservations VRAM, formats internes/strides et derniers consommateurs de tous les moteurs. Les formats internes et réservations appartiennent aux moteurs et ne doivent pas être dupliqués dans une seconde orchestration. Le rapport de qualification et les Engine Inspectors documentent les chemins effectivement testés.

Décision pour la release stable : conserver l'orchestration existante, ne pas introduire un moteur de planification parallèle uniquement pour matérialiser ce document. Si une future trace rend nécessaire une frontière supplémentaire, fournir un diagnostic au point de sélection/chargement réel et le qualifier avec les tests de durée de vie. Ce choix clôt l'inventaire documentaire, pas l'ambition complète d'inspection automatique.
