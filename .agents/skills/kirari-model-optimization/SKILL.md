---
name: kirari-model-optimization
description: Transform and qualify SPAN, TemporalFix, RIFE, DistilDRBA and GMFSS ONNX models for Kirari with ModelOpt, Polygraphy, GraphSurgeon and TensorRT; use for quantization, graph splits, precision islands and equivalent graph rewrites.
---

# Optimisation des modèles vidéo Kirari

- Figer poids, source, SHA, licence, opset, I/O réelles, forme et conventions couleur/warp. Inspecter avant/après avec ONNX, GraphSurgeon, Netron ou Polygraphy ; ne jamais supposer le nom, le rang ou le type d'une entrée. Archiver script, dérivation et empreinte, sans éditer le poids source.
- Distinguer réécriture exacte, changement d'ordre, accumulation, quantification et nouveau modèle. TRT 11 est fortement typé ; utiliser des Cast/îlots FP32 et des Q/DQ explicites selon la version ModelOpt. Ne pas mélanger la comparaison FP16 et une expérience FP8/INT8/INT4 ; ne pas assimiler dtype à accumulation.
- ModelOpt AutoCast/quantification : vérifier capacités et API réelles (`--help`); calibrer avec des scènes anime représentatives, pas du bruit seul. Examiner saturations, couches sensibles, distributions, métrique/temps de cycle et prix des nouvelles conversions. Si CPU et GPU diffèrent, consigner le fournisseur ORT réellement exécuté.
- Qualification d'abord : oracle indépendant ORT CPU FP32 ou modèle original, mêmes entrées/PTS, sorties intermédiaires, PSNR par image, pire erreur, p99, NaN/Inf, contours/aplats/scintillement, grands mouvements/coupes/bords impairs. Bit-identique si le calcul est préservé. Ne pas baisser les seuils. Répéter à plusieurs formes et sous export.
- Ensuite seulement construire et inspecter le moteur avec `kirari-nvidia-qualification`, mesurer isolé → bloc consommateur → chaîne. Précision réduite seulement si qualité et échéances réelles gagnent. Les plans et oracles restent locaux ; garder les résultats négatifs, repli Vulkan et identité de cache par modèle/forme/précision/ABI.
