# Complexité de release : lecteur et constructeur — 29/11/2026

Base `250f0e320f85bdaef2620bb8065912b0f893eccf`. Le journal complet de la règle contient **16 écarts** (et non 13, qui correspondait à un extrait tronqué). Huit fonctions lecteur/prepare ont été extraites ou simplifiées sans changer leur comportement, sans ajouter d'exception ni modifier `complexity-baseline.txt`.

| Fonction | CCN avant → après | Lignes après | Limite CCN |
|---|---:|---:|---:|
| `load_span` | 29 → 25 | 76 | 25 |
| `run_export` | 78 → 75 | 298 | 77 historique |
| `parse_play_options` | 79 → 73 | 141 | 77 historique |
| `play` | 120 → 119 | 445 | 119 historique |
| `prepare_span_fp8` | 27 → 24 | 68 | 25 |
| `run_chain` | 160 → 156 | 602 | 157 historique |
| `TrtexecBuilder::build` | 27 → 15 | 66 | 25 |
| `TrtexecBuilder::run` | 26 → 21 | 96 | 25 |

La sélection des variantes SPAN garde l'admissibilité (dont paquet de banc, tailles paires, HDR, repli et journal), les événements du lecteur sont traités dans le même ordre, la validation finale des arguments est isolée, la décision d'export n'est pas modifiée. Le constructeur sépare import signé et publication du timing cache ; garde de modèle modifié, erreur CUDA fatale, cache seul, suppression d'un candidat refusé et fallback sont inchangés. Les tailles de fichiers, journaux, format, chemins, getenv, commentaires, graphe des modules et diff passent.

## Vérification dynamique

- Release complète Werror, CTest ordinaire **2 635 réussites, 7 sauts, 0 échec**, 128,16 s.
- Constructeur et consommateur réels des quatre plans DistilDRBA, provenance stricte, import sans constructeur, 493 fraîches/452 confirmées, première image 3,096 s ; mauvais plan sous identité encodeur refusé avec repli (165/159) ; faux HWC8 refusé et vrai planaire repris (497/491). Les quatre Inspectors sont identiques au témoin et 8/8 sorties FP16 logiques exactes, aucune valeur non finie. Aucun noyau modifié ; test-signature uniquement.
- Export HEVC 10 bits 3840×2160 de la même source à 167,832 i/s, TFix Light + SPAN natif + DistilDRBA fusionné ×7, grade désactivé, 162 images et mêmes PTS, `framemd5` identiques SHA256 `e90ea5e11b92b3e549abbaf4239b91a5b6d47d3bf149550b065654d12165bcc8`. Conteneurs différents mais les sorties décodées exactes. Le premier test avait exigé NVENC et a échoué sur le témoin : ce binaire choisit Vulkan Video après refus VAAPI, donc la chaîne a testé le repli libplacebo dans les deux cas. Pas de prétention à une qualification du puits NVENC direct par ce banc.

## Reste à faire

Huit écarts GPU : `GmfssFusedEngine::try_native`, `RifeFusedEngine::try_native`, `Net::tune` CUDA, `rife_verdict::parse`, `TensorRtBackend::create`, `build_drba_fused`, `build_rife_fused`, `TfixWindowEngine::try_native`. La règle reste rouge jusqu'à leur correction. Ne pas élargir la baseline ; vérifier les noyaux et leurs preuves pour la TU CUDA, conserver les gardes et la qualification matérielle pour les autres.

Intégration locale **`d83c3d257fcb780c090e885582ab18261937d4af`**, branche propre, 8 fichiers exacts, patch SHA `71d395aec726b06fb3c98e4f8c1514eddb50ef6a5fc6ad71802d581a189587a2`, binaire `13794e7b…`/module `a30b3df8…`, archive `release-stable-d83c3d25`. Bundle vérifié SHA `f263d47fa86ef7a78e95fcf6fc5232e01288b3c31fbe4d332e2c8796c830ed9f`. Journaux, commandes, preuves, exports et scripts dans `release-complexity-app-250f0e32-20261129/`. Aucun push, tag ou merge.
