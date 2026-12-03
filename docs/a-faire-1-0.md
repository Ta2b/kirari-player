# À faire avant la 1.0

Aucune release ni étiquette sans demande de Tatoub (les releases rapides aux jalons du plan sont accordées).

- **Le plan de la refonte** ([ADR 0017](adr/0017-runtime-et-arborescence.md)) : graphe compilé de la chaîne,
  verdict sans chrono, GMFSS dans le graphe, barre de construction TensorRT fidèle ; à sa fin, les réglages
  recommandés et l'Auto revus carte par carte pour NVIDIA. Les mesures sur le portable RTX 4050 sortent du plan.
- **Après le plan, dans cet ordre** : le chantier UI/UX (rapport d'audit du 3 décembre), puis Vulkan au niveau
  du natif (validé sur une carte AMD, avec l'Auto des autres cartes), puis l'export (grain AV1, `grain-av1.md`),
  puis les éclats et lumières (détection et suivi) et toutes les mesures Windows (banc Windows contre Linux,
  mpv-AnimeJaNai en DirectML).
- **TemporalFix** : son coût dans la calibration de l'Auto ; le portage Vulkan (`temporalfix.md`).
- **Licence des LUT** : source retrouvée, aucune licence ; autorisation écrite de l'auteur à obtenir
  (`data/luts/ATTRIBUTION.md`).
- **Recette** : les scénarios qui demandent un vrai GPU, un écran HDR ou VRR se jouent sur les machines de Tatoub
  à la fin ; la CI joue les cas `[e2e]` sous lavapipe.
