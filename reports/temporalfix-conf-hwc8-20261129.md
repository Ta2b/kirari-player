# TemporalFix S1 540×960 — tête confiance TensorRT 11.3 / 11.5

## Résultat mesuré

RTX 4070 Ti, runtime 11.3 de production et candidat 11.5.0.63 isolés par `LD_LIBRARY_PATH`, deux plans 11.5 à niveau builder 5/pavage 3 ; seule la disposition des entrées/sorties CHW ou HWC8 varie. Rapport brut, commandes, empreintes, plans et Inspector : `build/chantier-nvidia/tfix-conf-layout-20261129/`.

Oracle ONNX Runtime CPU FP32, mire et deux fenêtres de production, six appuis par entrée. Les trois plans ont passé toutes les barrières indépendantes et relatives ; les sorties FP16 **logiques sont bit-identiques** entre les trois sur toutes les entrées. La comparaison HWC8 compare uniquement les canaux réels, et compte séparément les lanes de remplissage non spécifiées par le contrat. Minima PSNR par appui : 68,58 / 53,89 / 61,37 dB ; aucun NaN ou Inf logique.

| Comparaison (tête seule, capture CUDA Graph, 1 000 itérations/passage) | ABBA 1 | ABBA 2 |
|---|---:|---:|
| 11.3 CHW → 11.5 CHW | 0,8699 → 0,8546 ms (−1,76 %) | 0,8735 → 0,8612 ms (−1,41 %) |
| 11.5 CHW → 11.5 HWC8 | 0,8586 → 0,6881 ms (−19,86 %) | 0,8618 → 0,6887 ms (−20,09 %) |

Sur le second comparatif, p95 HWC8 de 1,010 à 1,339 ms contre 1,258 à 1,529 ms CHW ; p99 de 1,375 à 1,465 ms contre 1,574 à 1,706 ms. Aucun coût de préparation, conversion ou blend n'est inclus. Le comparatif runtime seul ne franchit pas la règle de succès de 5 % ; HWC8 la franchit sur les deux ABBA.

## Décision

Candidat à l'intégration, **pas de promotion de production**. Examiner l'Inspector (bindings et reformats), qualifier la glue CUDA qui écrit HWC8 et consomme le canal de confiance sans interpréter le padding, puis mesurer avec le blend et l'encodage en régime réel. Ne pas reconstruire des plans de release sur 11.5 sans vérifier le runtime distribuable, les autres réseaux, l'ABI et tous les chemins de repli. Aucun changement de qualité ou de seuil.

Piste d'intégration minimale : `TfixWindowEngine::load_piece` refuse actuellement les pitches non nuls ; garder strict pour l'encodeur et les blocs CHW, autoriser seulement 32/8 pour la tête après contrôle des formes et Inspector. Dissocier le layout *confiance* du booléen `native_on_` dans `kernels::tfix_layout`, `TfixShape`/`tfix_shape`, `tfix::view`, `launch_tfix_conf`, et le consommateur `launch_tfix_blend` (ainsi que les taps de qualification dans `tfix_fused_native.cpp`). Ne pas transformer tous les blocs en HWC8 par effet de bord. Vérifier padding entrée zéro, sortie uniquement canal 0, capacité commune, cache/ABI/plan exact du runtime, puis comparer l'ancienne tête et HWC8 sur des fenêtres réelles et impaires supportées. Conserver le chemin CHW qualifié en cas de refus.
