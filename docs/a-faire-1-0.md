# À faire avant la 1.0

Aucune release ni étiquette sans demande de Tatoub (les releases rapides aux jalons du plan sont accordées).

- **Le plan, dans cet ordre, jusqu'à 100 % vérifié** :
  1. le chantier UI/UX (rapport d'audit du 3 décembre) ;
  2. la fin de la refonte ([ADR 0017](adr/0017-runtime-et-arborescence.md)) : graphe compilé de la chaîne,
     verdict sans chrono, GMFSS dans le graphe, barre de construction TensorRT fidèle, puis les réglages
     recommandés et l'Auto revus carte par carte pour NVIDIA ;
  3. Vulkan au niveau du natif (mesuré en Vulkan sur la carte NVIDIA de Tatoub, seule machine), avec l'Auto
     des autres cartes ;
  4. les éclats et lumières (détection et suivi) ;
  5. l'export (grain AV1, `grain-av1.md`) ;
  6. une relecture finale de tout : ponytail sur tout le dépôt, tests complets (ci.yml entière), code,
     textes de l'interface, commentaires et documents.
- **Hors du plan** : les mesures Windows (banc Windows contre Linux, mpv-AnimeJaNai en DirectML) et le
  portable RTX 4050.
- **TemporalFix** : son coût dans la calibration de l'Auto ; le portage Vulkan (`temporalfix.md`).
- **Licence des LUT** : source retrouvée, aucune licence ; autorisation écrite de l'auteur à obtenir
  (`data/luts/ATTRIBUTION.md`).
- **Recette** : les scénarios qui demandent un vrai GPU, un écran HDR ou VRR se jouent sur les machines de Tatoub
  à la fin ; la CI joue les cas `[e2e]` sous lavapipe.
