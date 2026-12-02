# À faire avant la 1.0

Aucune release ni étiquette sans demande de Tatoub (les releases rapides aux jalons du plan sont accordées).

- **Le plan de la refonte** ([ADR 0017](adr/0017-runtime-et-arborescence.md)) : graphe compilé de la chaîne,
  verdict sans chrono, mesures sur le portable RTX 4050 et mode silencieux, GMFSS dans le graphe.
- **Après le plan** : Vulkan au niveau du natif (validé sur une carte AMD), puis toutes les mesures Windows
  (banc Windows contre Linux, mpv-AnimeJaNai en DirectML).
- **TemporalFix** : son coût dans la calibration de l'Auto ; le portage Vulkan (`temporalfix.md`).
- **Grain AV1** : l'export, et le coût GPU (`grain-av1.md`).
- **Licence des LUT** : auteur et licence inconnus (`data/luts/ATTRIBUTION.md`).
- **Recette** : les scénarios qui demandent un vrai GPU, un écran HDR ou VRR se jouent sur les machines de Tatoub
  à la fin ; la CI joue les cas `[e2e]` sous lavapipe.
