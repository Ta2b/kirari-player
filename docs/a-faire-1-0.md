# À faire avant la 1.0

Aucune release ni étiquette sans demande de Tatoub (les releases rapides aux jalons du plan sont accordées).

- **Le plan, dans cet ordre, jusqu'à 100 % vérifié** :
  1. le chantier UI/UX (rapport d'audit du 3 décembre) ;
  2. la fin de la refonte ([ADR 0017](adr/0017-runtime-et-arborescence.md)) : graphe compilé de la chaîne,
     verdict sans chrono, GMFSS dans le graphe, barre de construction TensorRT fidèle, puis les réglages
     recommandés et l'Auto revus carte par carte pour NVIDIA. Tout se fait sur le PC (CUDA). Pour la barre :
     trtexec ne donne aucune progression pendant le choix des tactiques ; l'API `IProgressMonitor`
     (`phaseStart(phaseName, parentPhase, nbSteps)`, `stepComplete`, `phaseFinish`, appelée depuis plusieurs
     fils) annonce le nombre d'étapes de chaque phase à son début, dont « Tactic Selection » sous « Building
     Engine », et permet l'annulation. Piste retenue : construire dans le processus (ou un petit exécutable à
     nous lié à nvinfer) avec ce moniteur, la barre suivant les étapes et non plus le temps attendu
     (`build_progress.h`) ; `phaseFinish` peut venir avant la dernière étape ;
  3. Vulkan au niveau du natif, en GLSL (rapport « Méthode Vulkan et Slang » du 3 décembre) : les recettes
     du natif portées (Winograd vertical, poids par tuile, colle fondue, barrières différées), coopmat2 sur
     NVIDIA, autotuner et liste blanche par pilote ailleurs ; un socle sans matrices coopératives (GTX 10/16,
     RDNA 1/2, Steam Deck : Winograd, FP16 empaqueté, produit scalaire INT8, sous-groupes) ; TemporalFix et
     GMFSS sous Vulkan ; l'Auto des autres cartes ; Slang par un essai borné seulement. Mesuré sur la carte
     NVIDIA de Tatoub, seule machine ;
  4. les éclats et lumières (détection et suivi) : la mémoire par bloc est faite (`hdr-anime.md`, « Suivi des
     émetteurs ») ; la détection (pente du pourtour, étincelles isolées, plafond par plan) attend un banc
     d'images étiquetées (lumières contre surfaces blanches) tiré des épisodes de Tatoub. Un premier essai de
     pente, sans effet sur une plaque plus large que trois blocs, est gardé en patch dans les notes « Éclats et
     lumières » ;
  5. l'export (grain AV1, `grain-av1.md`) ;
  6. une relecture finale de tout : ponytail sur tout le dépôt, tests complets (ci.yml entière), code,
     textes de l'interface, commentaires et documents.
- **Hors du plan** : les mesures Windows (banc Windows contre Linux, mpv-AnimeJaNai en DirectML) et le
  portable RTX 4050.
- **TemporalFix** : son coût dans la calibration de l'Auto ; sous Vulkan, sa mesure puis la fusion (`temporalfix.md`).
- **Licence des LUT** : source retrouvée, aucune licence ; autorisation écrite de l'auteur à obtenir
  (`data/luts/ATTRIBUTION.md`).
- **Recette** : les scénarios qui demandent un vrai GPU, un écran HDR ou VRR se jouent sur les machines de Tatoub
  à la fin ; la CI joue les cas `[e2e]` sous lavapipe.
