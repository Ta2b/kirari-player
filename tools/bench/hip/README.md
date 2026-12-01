# SPAN Balanced par HIP

Le module `kirari_backend_hip` permet de choisir HIP dans le lecteur sur une carte AMD ou NVIDIA dont le binaire a été livré. Il prend les graphes ONNX reconnus par le lecteur comme SPAN b8f64, en FP16 NCHW avec dimensions d'entrée paires. Il prépare les poids depuis le modèle d'origine. Les 36 lancements exécutent le réseau entier, du dégroupage RGB à l'image agrandie. Les autres graphes reviennent au moteur Vulkan du même backend.

Sur AMD sous Linux, le backend associe Vulkan et HIP par adresse PCI ou par UUID. Les images restent dans les allocations Vulkan importées par HIP. Les transferts de propriété et la synchronisation passent par le socle Vulkan du lecteur. ROCm 7.2 ne prenant pas en charge l'import des timelines Vulkan sous Linux, le travail HIP s'exécute sur un fil dédié après l'attente Vulkan. Chaque étape rend la main après synchronisation du flux HIP. Les poids sont envoyés au chargement. [API externe ROCm 7.2](https://rocm.docs.amd.com/projects/HIP/en/docs-7.2.3/reference/hip_runtime_api/modules/memory_management/external_resource_interoperability.html)

Activer `-DKIRARI_WITH_HIP=ON` avec `-DKIRARI_HIP_ROCM_PREFIX=/opt/rocm`. `KIRARI_HIP_ARCHITECTURES` contient les cibles RDNA 3/3.5 à compiler et vaut `gfx1152` par défaut. Le composant CMake `hip` installe le module et les HSACO. Sous Linux le module cherche `libamdhip64.so.7` dans les chemins système. Un ROCm compatible et un appareil AMD correspondant à Vulkan sont requis.

Sous Windows, sélectionner le préfixe des en-têtes de HIP 7 et passer au besoin `-DKIRARI_HIP_CODE_DIRECTORY=<dossier>` pour embarquer les mêmes `span-gfx*.hsaco` précompilés sous Linux. Le runtime `amdhip64_7.dll` est recherché dans le sous-dossier `hip` du module puis via System32. La voie Windows fait les deux copies de l'image par l'hôte et réutilise les allocations HIP d'une image à l'autre. Son code de transit a été compilé avec les mêmes avertissements stricts que le chemin Linux. Le build MSVC et la lecture Windows restent à vérifier.

Le banc indépendant peut exécuter le réseau sur une image NCHW FP16, après préparation du paquet FP16C par Kirari. Il vérifie les sorties finies et mesure la durée par événements GPU, poids et activations déjà résidents. Il utilise les mêmes noyaux et la même suite d'opérations que le lecteur. Une capture par le vrai lecteur reste nécessaire pour qualifier l'interopérabilité Vulkan.

```bash
ulimit -c 0
python3 -B tools/bench/hip/span.py \
  build/lecteur-zml/src/gpu/hip/span-gfx1152.hsaco \
  "$poids_fp16c" "$image_nchw" --width 1920 --height 1080 --sortie "$sortie_fp16"
```

Le code commun compile également en CUBIN via HIPCC sur NVIDIA. Dans cette variante, le fragment FP16 passe par CUDA WMMA et l'épilogue dépaquette les résultats par warp. Le lecteur utilise cette même voie lorsqu'un CUBIN est configuré pour le GPU NVIDIA. Sous Linux, il utilise les allocations Vulkan importées si le périphérique de rendu expose l'extension FD. Sinon, il effectue les mêmes deux copies par l'hôte que sous Windows.

Configurer `-DKIRARI_HIP_CUDA_ARCHITECTURES=sm89` pour la RTX 4070 Ti. Passer `-DKIRARI_HIP_CUDA_CODE_DIRECTORY=<dossier>` si ce dossier contient déjà `span-sm89.cubin`. Sans ce dossier, CMake appelle HIPCC, qui requiert ses en-têtes HIP et le toolkit CUDA. Pour un build exclusivement NVIDIA avec ces CUBIN déjà compilés, ajouter `-DKIRARI_HIP_ARCHITECTURES=`. Cette combinaison demande les en-têtes CUDA du toolkit, puisque le module utilise CUDA Driver. Elle ne cherche ni les en-têtes AMD ni le compilateur ROCm. Le lecteur charge le pilote CUDA du système.

```bash
rocm=${ROCM_PATH:-/opt/rocm}
cuda=${CUDA_PATH:-/opt/cuda}
HIP_PLATFORM=nvidia HIP_PATH="$rocm" CUDA_PATH="$cuda" "$rocm/bin/hipcc" \
  -D__HIP_PLATFORM_NVIDIA__ -isystem "$rocm/include" -x cu -arch=sm_89 --cubin \
  -O3 -std=c++20 src/gpu/hip/kernels.hip -o span-sm89.cubin
python3 -B tools/bench/hip/span.py span-sm89.cubin "$poids_fp16c" "$image_nchw" --cuda
```

Sur la RTX 4070 Ti, le binaire de qualification final a donné les mêmes 24 883 200 codes FP16 que Triton direct sur la capture 1080p, sans écart. Dans le microbanc résident il prend 34,98 ms en médiane et 37,41 ms au p95. [Mesures](../../../build/hip-integration/cuda-final.json) · [Comparaison des codes](../../../build/hip-integration/cuda-final-compare-triton.json)

Le HSACO AMD a été compilé et désassemblé pour `gfx1152`. Six points d'entrée contiennent des instructions `v_wmma_f16_16x16x16_f16`. La qualité, l'interopérabilité et le débit sur la Radeon nécessitent une exécution sur matériel réel.
