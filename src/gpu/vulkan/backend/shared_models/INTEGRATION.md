# Modèles Slang et ncnn dans le lecteur Vulkan

Le module Vulkan conserve son nom, son interface et les réglages du lecteur. Il sélectionne les recettes spécialisées à l’ouverture de SPAN Balanced et de RIFE 4.25 si leur paquet est présent et si leur contrat de forme et d’appareil passe. Le dossier des moteurs fourni au backend contient `shared-models/span-balanced` et les paquets RIFE `shared-models/rife-425-loop` (colle compacte) ou `shared-models/rife-425` (colle d’origine). Chaque recette vérifie les poids, les shaders et le modèle qu’elle attend. Si les deux paquets RIFE sont présents, le lecteur essaie la colle compacte en premier. Si son empreinte est refusée, il essaie ensuite le paquet d’origine. Les modèles et formes hors périmètre empruntent la préparation Vulkan courante.

Le réglage de précision stricte garde la qualification de précision du Vulkan de référence. Si un chargement spécialisé refuse sa recette après construction, le lecteur relance une fois la préparation Vulkan de référence.

## Construire le module optionnel

```bash
KIRARI_DEPS_PREFIX=/home/ta2b/ajp-deps-main cmake --preset linux-release \
  -B build/kirari-bake/vulkan-shared-models-release \
  -DKIRARI_VULKAN_NCNN_SDK="$PWD/build/kirari-bake/rife-async-sdk-v2" \
  -DKIRARI_VULKAN_NCNN_BASE=/tmp/kirari-ncnn-adopt-src/portable-install
cmake --build build/kirari-bake/vulkan-shared-models-release --target kirari kirari_vk_backend_tests
```

`KIRARI_VULKAN_NCNN_SDK` désigne la bibliothèque et les en-têtes asynchrones. Le SDK de base complète un SDK livré sous forme d’overlay. CMake reconstruit un dossier unique d’en-têtes, puis vérifie la compilation et la liaison de l’adoption, de la soumission et de la retraite. Le chemin de bibliothèque est attaché au module de ce build. Sans valeur pour `KIRARI_VULKAN_NCNN_SDK`, le module est construit comme avant. Un cache sans paquet spécialisé conserve les files Vulkan habituelles même avec le module optionnel.

## Préparer les ressources

`KIRARI_CACHE` désigne le dossier `engines` du profil utilisé pour la qualification. Les dossiers de départ sont passés explicitement au script.

```bash
python3 -B tools/prepare/install_shared_models.py --cache-dir "$KIRARI_CACHE" \
  --span-package build/kirari-bake/span-native-graph/package-v2 \
  --rife-models build/kirari-bake/nvidia-to-vulkan-gpu-v2/rife-motion-425 \
  --rife-shaders build/kirari-bake/rife-glue-sample-loop-v1/shaders
```

L’amorçage assemble et vérifie les fichiers avant l’installation de chaque paquet, puis les publie en renommant le dossier préparé. Le shader livré par `--rife-shaders` détermine le nom du paquet. Pour la colle d’origine, pointer vers `build/kirari-bake/rife-motion-runtime/shaders-media-sparse-v2`. Les deux paquets peuvent coexister et une réexécution avec les mêmes octets réutilise le paquet installé. Le lecteur ne lit que les paquets dans le cache du profil. Les actifs techniques de qualification restent locaux à ce chantier.
