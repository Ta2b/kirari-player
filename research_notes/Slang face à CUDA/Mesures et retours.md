# Slang SPIR-V, Vulkan et CUDA pour les convolutions et les GEMM

Recherche documentaire du 1er décembre 2026. Les valeurs sont des mesures publiées ou des traces locales existantes. Les latences réseau, les maxima GEMM et les débits de modèles de langage ont des périmètres distincts. Aucune mesure GPU nouvelle.

## Quelles comparaisons mettent Vulkan Slang et CUDA sur un même réseau de convolutions ?

### À retenir

Les deux comparaisons directes les mieux documentées montrent qu’un réseau Vulkan à matrices coopératives peut dépasser les voies CUDA évaluées. Les auteurs changent aussi le pavage, les mouvements de données ou les fusions, avec des effets assez importants pour inverser le classement d’un port Slang initial.

### Résultats sourcés

- **NVIDIA nvpro, OIDN sur RTX PRO 4500 Blackwell.** Windows 11, pilote 617.42, Vulkan 1.4.351, SDK 1.4.363.0, Slang 2026.17 et OIDN CUDA 2.5.1. Temps GPU médians de cinq passages alternés. CUDA puis Vulkan Slang donnent 8,56 puis 5,65 ms en 1080p `high`, 35,89 puis 24,39 ms en 4K `high` et 24,29 puis 13,67 ms en 4K `fast`. Une trace indépendante de la mesure principale retrouve l’avantage même en ôtant les intervalles entre noyaux CUDA. Pour le 1080p synthétique `high`, les erreurs relatives moyennes face à OIDN CPU sont respectivement de 0,000592 et 0,000341. [Protocole, précision et traces brutes nvpro](https://github.com/nvpro-samples/vk_oidn/blob/main/docs/validation_and_performance.md)
- **Historique du port OIDN.** En 1080p `high`, les auteurs passent de 8,19 ms en GLSL à 9,99 ms en Slang `[ForceUnroll]` avec `-O2`, puis à 8,61 ms en laissant le déroulage au pilote et à 7,50 ms avec `-O1`. À ce stade, leur compilation `-O3` prend 8,60 ms. Un regroupement ultérieur des phases sous-pixel et des poids en mémoire partagée procure d’autres gains. Les auteurs relèvent aussi un cas où une barrière de moins et davantage de préchargement ralentissent le réseau. [Série d’optimisations nvpro](https://github.com/nvpro-samples/vk_oidn/blob/main/docs/validation_and_performance.md#optimization-history-1920x1080-high-quality)
- **KIT, compilateur Vulkan de U-Net OIDN.** Dans leur tableau 2, en `balanced` 1080p sur RTX 4070, leur Vulkan prend 7,84 ms, TensorRT 12,74 ms et OIDN natif 11,79 ms. En 4K, les mêmes voies prennent 31,13, 50,37 et 49,40 ms. Le même programme Vulkan en 1080p prend 10,96 ms sur RX 7900 XTX face à 10,60 ms pour OIDN natif, 87,55 ms face à 50,98 ms sur RX 6800 XT, et 18,58 ms face à 8,02 ms sur Arc B580. Le RX 6800 XT utilise un repli sans matrices coopératives dans cette configuration. [Article et tableau 2](https://publikationen.bibliothek.kit.edu/1000195383/185641879), [code de l’expérience](https://github.com/kistenklaus/denox)
- **La fusion peut l’emporter sur l’occupation.** Pour leur exemple de convolution 67→64 sur RTX 4070, les auteurs relèvent 194 registres et 16,5 % d’occupation sous TensorRT contre 45 et 82,6 % avec leur convolution Vulkan. Le noyau Vulkan fusionné avec rééchantillonnage et concaténation passe à 127 registres et 33,0 % d’occupation, tout en ramenant le temps à environ 60 % des dispatchs Vulkan distincts. [Article KIT, figure 6 et tableau 3](https://publikationen.bibliothek.kit.edu/1000195383/185641879)

### Déductions

- La comparaison interne GLSL–Slang de nvpro fonde un essai à une variable sur les 16 C1/C2 de Kirari. Comparer d’abord `[ForceUnroll]` et `[unroll]` sous le même niveau d’optimisation et sous un pilote fixe. Comparer ensuite `-O3` à `-O1` avec le même attribut. Garder les formes, poids, barrières, fragments FP16 et sorties du montage SPAN `acc16`. La comparaison initiale stock GLSL puis Slang mesurait déjà un écart de l’ordre de 2 à 3 ms au niveau du réseau 4K, avec égalité des 24 883 200 mots FP16. [Résultats SPAN RTX](../../reports/portabilite-kirari-20261130/kirari-bake/span-slang-halo-network/results-rtx.json)
- Une baisse vérifiée des instructions par pixel, des registres, des spills ou du débit des accès peut expliquer un gain retrouvé. Une baisse du nombre statique d’`OpLoad` n’établit encore qu’une différence du SPIR-V. Le scénario concurrent est que le pilote a déjà éliminé ces lectures et que le placement des fragments ou l’adressage tient l’écart. [Candidat Kirari à constantes de spécialisation](../../reports/portabilite-kirari-20261130/kirari-bake/span-halo-acc16-attribution/README.md)

### Lacunes

Les comparaisons publiées portent sur OIDN et TensorRT avec leurs propres choix d’implémentation. Elles ne fixent aucun ratio pour SPAN Balanced sur RTX 4070 Ti, AMD ou Intel. L’écart Kirari reste à attribuer au code machine et à des mesures à parité.

## Que disent les GEMM et les mainteneurs sur la portabilité des matrices coopératives ?

### À retenir

La présence d’une extension ouvre un ensemble de formes. Le pilote réel, le type d’accumulateur, le pavage, la disposition des tenseurs et le coût d’alimentation des fragments déterminent la voie utile.

### Résultats sourcés

- **GEMM NVIDIA/Khronos.** Jeff Bolz publie un exemple `VK_NV_cooperative_matrix2`, tuiles workgroup 256×256×32 et FP16 sur RTX 4070, proche de 97 TFLOP/s pour un pic annoncé de 116 TFLOP/s. Le support de présentation ne donne ni mesure cuBLAS ni pilote exact. Le code est public. [Vulkanised 2025, diapositive 9](https://www.vulkan.org/user/pages/09.events/vulkanised-2025/T47-Jeff-Bolz-NVIDIA.pdf#page=9), [programme de mesure](https://github.com/jeffbolznv/vk_cooperative_matrix_perf)
- **GEMM Kompute.** Sur RTX 4080 Laptop 12 Go, CUDA 12.6, multiplication FP32 carrée 4096³, l’auteur mesure environ 8 % du débit de cuBLAS pour son GLSL naïf, 11 % avec tuiles en mémoire partagée, 32 % avec blocage des résultats dans les registres. Les matrices coopératives et le FP16 ne sont pas dans ce résultat. [Code et résultats de KomputeBench](https://github.com/uzoochogu/KomputeBench#results)
- **llama.cpp, même carte et même modèle.** Sous Linux et au commit `7ba604f`, Qwen3.6-27B Q6_K, `-p 512 -n 128 -r 3`, l’auteur du banc obtient sur RTX PRO 6000 2 232,6/61,17 tokens/s avec CUDA 13.3 et 2 168,5/59,47 avec Vulkan, en préremplissage/génération. Sur Radeon AI PRO R9700, il obtient 869,9/25,37 avec Vulkan RADV et 743,5/24,18 avec ROCm 7.1. Le pilote Vulkan exact manque dans cette série. [Commandes et mesures de première main](https://github.com/daimonionnn/multi-gpu-llm-toolkit/blob/main/doc/benchmarks.md#results-dual-linux-radeon-ai-pro-r9700--rtx-pro-6000-linux)
- **llama.cpp, effets de forme et du backend.** Un rapport RDNA 3.5 Radeon 8050S sous RADV Mesa 26.1.8 mesure 194,13 contre 106,21 tokens/s en préremplissage 128 tokens avec/sans coopmat, sans changement signalé pour la génération, sur Qwen3.8 27B UD-Q4_K_S. Sur Arc B60, un autre contributeur rapporte avec Llama2 7B Q4_0, Flash Attention activée et commit `45b6604`, 726,81/68,06 tokens/s en Vulkan KHR et 933,23/84,32 en SYCL, sous Debian. [Rapport Radeon](https://github.com/ggml-org/llama.cpp/issues/28843), [mesures Arc et options](https://github.com/ggml-org/llama.cpp/discussions/10879)
- **ncnn et RDNA2.** Sur RX 6700, un utilisateur mesure dix images RealESRGAN x4 Plus en 574,006 s avec coopmat et 16,988 s avec la même version et coopmat désactivé sous Windows 11. Sous Linux, les deux réglages prennent 21,993 et 22,139 s, chargement compris. Le mainteneur suspecte une émulation sur Windows et ajoute un contournement ciblé. [Discussion, tableaux et correctif ncnn](https://github.com/Tencent/ncnn/issues/6501)
- **Contrat Slang.** `CoopMat` mappe vers SPIR-V KHR et les extensions NV requises par certaines opérations avancées. Les propriétés Vulkan réellement énumérées donnent les types A/B/C/résultat, dimensions et portée. La portée workgroup de ce contrat requiert l’extension NVIDIA matrix2, alors que le chemin CUDA documenté par Slang utilise le sous-groupe. [Types Slang](https://docs.shader-slang.org/en/latest/external/core-module-reference/types/coopmat-04/index.html), [propriétés Vulkan KHR](https://docs.vulkan.org/refpages/latest/refpages/source/VkCooperativeMatrixPropertiesKHR.html)

### Déductions

- Les GEMM isolés donnent une borne de calcul et llama.cpp fournit des cas utiles à l’évaluation de la portabilité. Aucun des deux ne mesure les halos, le regroupement des canaux et le trafic entre couches de SPAN. Les résultats ncnn justifient un repli distinct du simple contrôle de capacité.
- Pour chaque pilote, l’unité de qualification est le tuple taille de sous-groupe, M/N/K, types A/B/C/résultat, disposition des buffers, dimensions d’image et épilogue. Comparer d’abord l’isolat avec son consommateur et vérifier ensuite le réseau.

### Lacunes

Aucun comparatif trouvé avec le même code Slang, le même réseau de convolutions et des backends natifs réglés de façon comparable sur les trois constructeurs. Le code et les paramètres des essais LLM permettent de répéter leurs mesures, avec une portée limitée au modèle et aux commandes publiés.

## Comment distinguer une différence de code machine d’un coût de scheduling Vulkan ?

### À retenir

Séparer SPIR-V, programme natif et activité GPU. Les données disponibles dépendent du pilote et des outils du constructeur, même si les points d’instrumentation de l’application peuvent être communs.

### Résultats sourcés

- **Vulkan standard.** `VK_KHR_pipeline_executable_properties` permet d’interroger les statistiques et représentations internes que le pilote expose pour un pipeline créé avec les flags de capture correspondants. Demander les types et formats réellement retournés. Les registres, les spills, un IR ou un désassemblage final peuvent être absents. Utiliser un pipeline de diagnostic séparé pour éviter de perturber le coût de compilation de la série chronométrée. [Statistiques](https://docs.vulkan.org/refpages/latest/refpages/source/vkGetPipelineExecutableStatisticsKHR.html), [représentations internes](https://docs.vulkan.org/refpages/latest/refpages/source/vkGetPipelineExecutableInternalRepresentationsKHR.html), [flags de création](https://docs.vulkan.org/refpages/latest/refpages/source/VkPipelineCreateFlagBits.html)
- **Compteurs et délais.** En Vulkan, les timestamps délimitent des intervalles commandés sur une file compatible. Les compteurs `VK_KHR_performance_query` sont énumérés par famille de files, peuvent imposer plusieurs passages et nécessitent le verrou de profilage. Un même chronométrage peut inclure des attentes selon la position des queries. [Spécification des queries](https://docs.vulkan.org/spec/latest/chapters/queries.html), [verrou de profilage](https://docs.vulkan.org/refpages/latest/refpages/source/vkAcquireProfilingLockKHR.html)
- **NVIDIA.** Nsight Systems expose les soumissions et l’activité Vulkan dans la chronologie. Nsight Graphics Shader Profiler cible le coût des shaders compute, avec échantillonnage d’instructions et de stalls selon plateforme/configuration. Vérifier la disponibilité du désassemblage pour le pilote et le mode de capture retenus. `VK_EXT_frame_boundary` peut déclencher une délimitation sans présentation dans les modes documentés. [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/), [Shader Profiler](https://docs.nvidia.com/nsight-graphics/UserGuide/shader-profiler.html), [SDK de capture](https://docs.nvidia.com/nsight-graphics/UserGuide/sdk.html)
- **AMD.** Radeon GPU Profiler présente les événements, les ressources VGPR/SGPR/LDS, l’occupation et, lorsque capturé, l’ISA et les données de chronométrage des instructions. RADV documente le déclenchement de captures Mesa avec `MESA_VK_TRACE` et ses options associées. [Manuel RGP](https://gpuopen.com/manuals/rgp_manual/), [variables Mesa](https://docs.mesa3d.org/envvars.html)
- **Intel.** ANV documente la collecte de stalls EU sur Xe2 et suivants à l’aide de `intel_monitor -e`, les dumps shader via `ANV_DEBUG=shader-dump` et la lecture avec `intel_eu_stall_viewer`. [Documentation ANV](https://docs.mesa3d.org/drivers/anv.html#shader-performance-analysis)

### Déductions

- Pour attribuer les 2 à 3 ms de SPAN, compter d’abord les instructions IR et comparer le nombre de MMA et de barrières. Capturer ensuite pour mêmes C1/C2 les registres, les instructions machine et, si disponibles, spills ou stalls, avant de mesurer les durées locales et réseau sans outil attaché. Une trace de file permet de tester l’explication concurrente par les attentes entre dispatchs.
- Un changement qui récupère du temps sans modifier le SASS de la section chaude conduit à vérifier couverture des variantes et découpage des timestamps. Un changement qui réduit les instructions mais laisse le réseau stable rejette cette réduction comme explication dominante dans ce test.

### Lacunes

La présence des statistiques exécutables et du code natif sur le pilote Linux exact de Kirari reste à vérifier. Les lectures statiques de SPIR-V déjà disponibles ne renseignent pas l’allocation finale des registres, ni le temps perdu dans les stalls ou les attentes.
