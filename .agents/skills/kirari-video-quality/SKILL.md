---
name: kirari-video-quality
description: Qualifier la fidélité vidéo de Kirari après un changement de réseau, de warp, de précision, de cache temporel, de rendu HDR ou d'ordre de traitements.
---

# Fidélité vidéo de Kirari

- Choisir l'oracle indépendant et les attentes du modèle dans `docs/banc-qualite.md`, puis reprendre les outils pertinents de `tools/bench/qualite/`. Aligner les images à PTS identiques, vérifier les formats et les métadonnées avec FFprobe et noter les différences de recadrage, padding, plage et transfert.
- Comparer bit à bit les transformations qui conservent exactement le calcul et son ordre. Pour une arithmétique modifiée, comparer sorties intermédiaires (flot en pixels, masque, RGB) et vidéo finale, avec seuils justifiés. Rapporter les pires images et rejeter les sorties non finies.
- Couvrir traits fins, aplats, panoramiques lents, mouvement sous-pixel, occlusions, poses tenues, coupes, début/fin de vidéo, bords impairs et les modes SDR/HDR concernés. Examiner le scintillement à cadence réelle et les écarts vrai/synthétique en plus des scores agrégés.
- Pour l'ordre warp/SPAN, conserver le même modèle, la même cadence et la même couleur. Consigner distinctement le score contre la vraie image et contre SPAN appliqué à la vraie image. Ne promouvoir une variante de lecture qu'après vérification de ses échéances au banc GPU.
