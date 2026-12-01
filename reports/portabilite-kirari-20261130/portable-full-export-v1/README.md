# Banc vidéo SPAN, RIFE et TemporalFix

[Lecture Wayland à ×2 avec TemporalFix](RESULTATS-LECTURE.md), [lecture HDR à ×2 sans TemporalFix](RESULTATS-LECTURE-HDR.md) et [lecture HDR en RIFE Auto Instantané sans TemporalFix](RESULTATS-LECTURE-HDR-AUTO.md).

Les six variantes utilisent SPAN Balanced C64 ×2, RIFE 4.25 ×2 et TemporalFix Light à demi-résolution, avec rendu 3840×2160 et grade désactivé. Les profils et leurs plans sont préparés sur CPU.

| Variante | Configuration |
|---|---|
| NVIDIA | TensorRT 11.5 et CUDA avec SPAN natif et chemin RIFE mouvement |
| Vulkan de référence | SPAN et RIFE entier du catalogue RC11, avec TemporalFix Vulkan privé pour exécuter les trois modèles |
| Vulkan optimisé | RIFE fusionné en mode image et colle TemporalFix factorisée |
| Slang, SYCLomatic, MLIR | Trois variantes du Vulkan optimisé qui remplacent chacune le pool d’encodage TemporalFix. La variante SYCL vérifie aussi l’activation d’Int64 sur le dispositif du lecteur. |

L’export FFV1 utilise une seconde de source, avec 47 images et leurs PTS vérifiés. Le script collecte les horodatages GPU des quatre étapes réseau retenues et vérifie les compteurs d’exécution. La lecture Wayland utilise l’extrait SNK E1 de 220 à 226 secondes. Elle relève les images fraîches confirmées, les pertes et les intervalles réels. Les tables conservent le temps GPU additionné des modèles et les temps opérationnels du lecteur. Les totaux GPU par étape peuvent se recouvrir et ne donnent pas la durée d’occupation de la carte entière.

Les fichiers `prepare.json`, `nvidia-prepare.json`, `restored-assets-v1.json` et `pool-profiles-v1.json` fixent les empreintes des programmes, des modèles et des caches. Les chemins de l’extraction temporaire RC11 ayant disparu, les 15 bibliothèques authentifiées sont à présent copiées dans le dossier privé du banc. Le catalogue des 16 modèles provient du stage RC11 persistant et correspond à l’inventaire publié. Les trois variantes expérimentales ont des profils reflink séparés. Les réglages de préférence de moteur sont vérifiés pour chaque variante.

Les deux scripts valident les six profils sur CPU lorsqu’ils sont appelés sans option. Ils exigent ensuite `--local-authorized` pour lancer les mesures GPU. Les résultats seront enregistrés dans `gpu-v1/` et `reader-gpu-v1/`.

Le banc utilise un passage par variante pour ce premier rendu complet. En cas d’écart faible ou de compteurs de modèles différents, comparer les captures et répéter en ordre alterné avant d’en déduire un gain. Le lecteur de référence est instrumenté avec TemporalFix privé car le chemin Vulkan public RC11 n’offre pas cette chaîne complète.
