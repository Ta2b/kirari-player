# Réseaux vidéo proches de Kirari

## SPAN et convolution Vulkan qui exploitent réellement les matrices

### Takeaway

La piste externe la plus directement transférable est Tencent/ncnn. Son code public contient un vrai shader GLSL de produit matriciel Winograd avec matrices coopératives, mémoire partagée et pipeline, ainsi que la négociation de ses variantes. Le projet TNTwise prouve de son côté l’intégration d’un SPAN dans ncnn/Vulkan et sert de témoin, avec un périmètre différent d’AnimeJaNai dans le lecteur.

### Cited Findings

- Le moteur ncnn sélectionne pour les 3×3 stride 1 des voies Winograd F(2,3)/F(4,3), avec choix réel de M/N/K, taille de sous-groupe et accumulation FP16/FP32. Il réduit le déroulage si les limites de mémoire partagée, de threads ou de sous-groupes du périphérique l’exigent. Étudier les lignes 203–288. [Sélection CUDA-free Vulkan ncnn](https://github.com/Tencent/ncnn/blob/master/src/layer/vulkan/convolution_vulkan.cpp#L203)
- Son shader Winograd GEMM public (identifiant SPDX BSD-3-Clause dans le fichier) a des sous-tuiles par sous-groupe et workgroup, des fragments coopératifs, une double mémoire locale/partagée et des transferts préchargés. Les transformées d’entrée et de sortie existent comme passes séparées, donc les coûts intermédiaires sont inclus dans une comparaison de convolution complète. [Shader matériaux et boucles](https://github.com/Tencent/ncnn/blob/master/src/layer/vulkan/shader/convolution_winograd_gemm_cm.comp#L135) · [Plan Winograd ncnn](https://github.com/Tencent/ncnn/blob/master/src/layer/vulkan/convolution_vulkan.cpp#L703)
- TNTwise/SPAN-ncnn-vulkan publie des modèles SPAN 2×/4× et un CLI. Son code historique s'appelle `realesrgan.cpp`, utilise les allocateurs, commandes et extracteurs GPU de ncnn, et découpe l’image avec prépadding. Les transferts et attentes visibles dans le code le rendent utile comme témoin, avec un périmètre différent de notre lecture résident GPU. Les modèles fournis sont notamment SPAN ch48/ch52, donc il faut injecter exactement les mêmes poids et opérations Balanced pour chiffrer une avance. [README](https://github.com/TNTwise/SPAN-ncnn-vulkan) · [Implémentation hôte](https://github.com/TNTwise/SPAN-ncnn-vulkan/blob/master/src/realesrgan.cpp#L218)
- libaji v0.32.0 reste le concurrent direct vérifié. Ses convolutions implicites, la fusion du résidu et l’attention, le concat virtuel et la table de tuiles constituent un témoin direct. Les chiffres publiés du prototype sont principalement sur RTX 5090, et les résultats avant/après de son runtime ne sont pas des chiffres Kirari. Le même document traite NeoRTX comme un pack fermé et en donne des mesures de référence. [Noyaux](https://github.com/the-database/animejanai-inference/blob/v0.32.0/src/native/conv_kernels.cuh) · [Table de tuiles](https://github.com/the-database/animejanai-inference/blob/v0.32.0/src/native/conv.cu#L274) · [Protocole et NeoRTX](https://github.com/the-database/animejanai-inference/blob/v0.32.0/experimental/native-span/README.md)

### Inferences

- Pour SPAN C64/C48, étudier la réservation des tuiles ncnn sous contraintes de mémoire plutôt que recopier son moteur. Comparer comme témoins direct Slang, Winograd vertical Kirari et F(2,3) à trois passes façon ncnn. Mesurer transformées, GEMM et trafic intermédiaire ensemble sur un même filtre, des bords et les mêmes arrondis. Notre Slang courant demande des sous-groupes de 32 et une forme coopmat 16×16×16 FP16. [Contrat actuel du lecteur](../../src/gpu/slang/README.md#construire)
- Si la passe GEMM ncnn seule est excellente mais perd avec les transformées dehors, examiner son préchargement et son découpage sans adopter la décomposition complète. Le rôle de TNTwise est de fournir un point de comparaison de la famille de modèle, pas de justifier un remplacement de Vulkan Kirari.

### Gaps

- Aucun chiffre ncnn face à Kirari sur les mêmes poids, la même carte et la même chaîne de lecture n’a été trouvé. Aucune exécution GPU dans cette recherche.

## RIFE et GMFSS, du warp à la présentation

### Takeaway

Trois niveaux valent la lecture. nihui donne un warp Vulkan compact et du code résident ncnn. Libaji donne un concurrent CUDA RIFE et une autre granularité de spécialisations. FidelityFX expose des shaders d’interpolation et distingue explicitement la fabrication d’une image de son échéance de présentation.

### Cited Findings

- `rife-ncnn-vulkan` expose les shaders GLSL de warping par tenseur pack4. Le shader fait un échantillonnage bilinéaire manuel, indices voisins bornés au bord, traitement vectoriel de quatre canaux et sélection stockage/arithmetic FP16. Le modèle et les shaders sont enregistrés dans des commandes Vulkan dans le C++. Le guide liste notamment RIFE 4.0 et 4.6. Le CLI charge et sauvegarde des images, donc les chiffres ne constituent pas de preuve pour RIFE 4.25/4.22 lite en lecture réelle. [Warp pack4](https://github.com/nihui/rife-ncnn-vulkan/blob/master/src/warp_pack4.comp#L35) · [Code hôte](https://github.com/nihui/rife-ncnn-vulkan/blob/master/src/rife.cpp#L423) · [Modèles et CLI](https://github.com/nihui/rife-ncnn-vulkan#usage)
- Le RIFE natif de libaji sépare le rassemblement et la première convolution stride 2. Il plie le facteur beta des résidus dans poids et biais, et transforme la transposée suivie de DepthToSpace en quatre convolutions spécialisées selon la phase de ligne. Il capture son graphe CUDA pour les adresses d’entrée/sortie correspondantes. Ses shaders/noyaux de warp explicitent les arrondis FP16 à conserver et la sémantique GridSample bilinéaire, border, align_corners. Notre implémentation exploite déjà les phases et sait produire la colle à la volée pour certains blocs, donc l’idée originale consiste à comparer où matérialiser les données, avec le même niveau de fidélité. [Plan des blocs libaji](https://github.com/the-database/animejanai-inference/blob/v0.32.0/src/native/rife.cpp#L230) · [Poids par phase](https://github.com/the-database/animejanai-inference/blob/v0.32.0/src/native/rife.cpp#L279) · [Warp et arrondis](https://github.com/the-database/animejanai-inference/blob/v0.32.0/src/native/rife_kernels.cu#L3) · [Stratégies de colle Kirari](../../docs/rife-natif.md#ce-que-font-les-noyaux)
- FidelityFX SDK v1.1.4, choisi parce que le shader est effectivement lisible. La technique importe deux couleurs et des données du moteur de jeu, notamment profondeur et mouvement, puis construit un masque de désocclusion, reconstitue les vecteurs et applique l’inpainting. La documentation dissocie explicitement interpolation et présentation/cadencement. [Pipeline public](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/blob/v1.1.4/docs/techniques/frame-interpolation.md#algorithm-structure) · [Shader de désocclusion](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/blob/v1.1.4/sdk/include/FidelityFX/gpu/frameinterpolation/ffx_frameinterpolation_disocclusion_mask.h) · [Cadencement](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/blob/v1.1.4/docs/techniques/frame-interpolation-swap-chain.md)
- `vs-mlrt` donne un témoin de production des services CUDA Graph, sessions TRT, tailles de tuiles avec chevauchement et profils dynamiques. La boucle d’inférence contient un `cudaStreamSynchronize` après travail de tuile. Benchmark de chaîne comparable uniquement avec mêmes poids/résolution et mêmes transferts. [Interface](https://github.com/AmusementClub/vs-mlrt/blob/master/vstrt/README.md) · [Boucle de composition TRT](https://github.com/AmusementClub/vs-mlrt/blob/master/vstrt/inference_helper.h#L92)
- Le Softmax Splatting d’origine expose le scatter CUDA/CuPy avec accumulation et normalisation, utile comme référence indépendante. `port-gmfss-onnx` montre concrètement le découpage Fortuna en quatre graphes ONNX, avec passage OpenCL de splat à l’accumulation float via boucle CAS lorsque le pilote ne fournit pas d’atomiques float. Le meilleur résultat annoncé sur RX 7800 XT est 0,72–0,73 i/s en 1080p ×2 et reste un témoin de correction/portabilité, avec un modèle Fortuna différent du GMFSS Union de Kirari. [Softsplat de Niklaus et Liu](https://github.com/sniklaus/softmax-splatting/blob/master/softsplat.py) · [Port Fortuna et mesures](https://github.com/santiquiroz/port-gmfss-onnx#status) · [Scatter OpenCL](https://github.com/santiquiroz/port-gmfss-onnx/blob/main/driver/kernels/splat.cl#L10)
- NVIDIA expose l’API et le comportement de traitement des tampons GPU de Video Super Resolution et la bibliothèque FRUC avec exemples d’intégration. Streamline documente la présentation de DLSS-G. Les sources consultées documentent ces contrats et l’intégration, sans montrer les noyaux d’inférence de ces effets. [Contrat VSR](https://docs.nvidia.com/maxine/vfx/latest/Filters/VideoSuperResolution.html) · [FRUC](https://docs.nvidia.com/video-technologies/optical-flow-sdk/release-notes/index.html) · [Présentation DLSS-G](https://github.com/NVIDIA-RTX/Streamline/blob/main/docs/ProgrammingGuideDLSS_G.md)

### Inferences

- Prochain candidat Slang pour RIFE/DistilDRBA : un warp pack4 qui partage les indices et poids bilinéaires entre canaux, dans les tampons Vulkan existants. Comparer shader avec sampling matériel seulement si l’image et les conventions du modèle s’y prêtent, et obtenir la parité sur coins, flux négatifs, align_corners, padding et coordonnées fractionnaires. Qualifier le shader avec les activations FP16 précises et le temps d’un bloc complet.
- CUDA RIFE : pour la colle/conv stride 2, libaji confirme que séparer reste une option sérieuse. Tester une variante par phases et une matérialisée contre le chemin à la volée déjà en place sans présupposer que le concurrent fait une fusion qu’il ne fait pas.
- Pour FSR, étudier le test de cadence et la gestion occlusions à des fins de métrique. Les images vidéo finies n’ont pas les buffers de profondeur et vecteurs d’un jeu.

### Gaps

- Aucun moteur Triton externe et public de RIFE 4.25 ou DistilDRBA avec un noyau complet et un protocole comparable identifié pendant cette recherche. Ni le CLI ncnn ni le wiki vs-mlrt ne répondent à cette question.

## Architectures voisines qui changent le coût dès le graphe

### Takeaway

FSRCNNX-cuDNN est le meilleur exemple trouvé qui compare des opérations calculées dans un shader vidéo et sur cœurs tensoriels CUDA. ERANet montre une manière de construire un modèle plus simple au déploiement, au prix d’un changement de modèle.

### Cited Findings

- `Cryspia/fsrcnnx-cudnn` traduit les poids d’un shader libplacebo vers des graphes cuDNN. En NHWC, il groupe les poids des branches parallèles et décrit la fusion convolution+biais+PReLU, puis résidu. Il remplace le padding répliqué à chaque étage par un padding initial de sept pixels pour ce modèle et vérifie la permutation de phase de PixelShuffle. Sa référence combine des tests de parité face au shader d’origine et une mesure sur NVIDIA GB10 avec des outils différents pour ce shader et le chemin CUDA. Attention au FP8 naïf donnant des NaN dans ses essais. [Construction des graphes](https://github.com/Cryspia/fsrcnnx-cudnn/blob/main/src/fsrcnnx_cudnn/model/cudnn_runner.py#L291) · [Protocole et limitations](https://github.com/Cryspia/fsrcnnx-cudnn/blob/main/README.md#benchmarks) · [Chroma et coût des transitions](https://github.com/Cryspia/fsrcnnx-cudnn/blob/main/PERFORMANCE.md#krigbilateral-cuda-vs-glsl)
- `NevermindNilas/eranet` reparamètre un bloc multi-branche (Conv3XC style SPAN, skip 1×1, opérateurs de bord fixes) en un seul 3×3 dense à l’inférence. Son premier 1×1 sans biais permet de conserver les bords zéro lors du pliage. Les auteurs annoncent 69,8 i/s 1080p→4K pour ERANet N=12 TRT FP16 sur RTX 3090 (~116k paramètres). C’est un modèle différent, avec sa propre qualité. [Fusion et contrainte aux bords](https://github.com/NevermindNilas/eranet/blob/master/eranet.py#L91) · [Résultat et protocole](https://github.com/NevermindNilas/eranet#readme)
- `NanoVSR` replie aussi des branches 3×3/1×1/identité, supprime des concaténations dans la récurrence et vise ONNX/TensorRT sur Jetson Orin NX. [Implémentation et matériel](https://github.com/filippawlicki/nanovsr) · [Article](https://arxiv.org/abs/2607.10495)

### Inferences

- La leçon transférable de FSRCNNX est de mesurer épilogue, activations, pixel shuffle et franchissements d’API avec les mêmes poids avant de choisir quel moteur prend l’étape. Sa substitution de padding n’est défendable que si la sémantique du modèle et les opérateurs l’autorisent. Ne pas généraliser à la volée à nos SPAN à padding zéro et portes non linéaires.
- ERANet et NanoVSR relèvent d’un chantier futur d’architecture/entraînement. Sur nos poids SPAN figés, le bénéfice immédiat est de reconnaître des segments purement linéaires et de vérifier les bords lors du pliage, tandis que les ReLU et portes empêchent d’appliquer cette fusion à un bloc entier.

### Gaps

- Pas de parité qualité, de FPS écran ni de comparaison directe entre ERANet/NanoVSR et AnimeJaNai dans ces sources.
