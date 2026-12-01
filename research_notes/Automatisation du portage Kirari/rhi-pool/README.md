# Slang RHI : vrai pool TemporalFix, diagnostic standalone et adoption queue0

Périmètre : RTX 4070 Ti/pilote 620.70.06, ancien pool TemporalFix demi-1080p, même arithmétique et fixture, aucun changement produit. Le shader `pool.slang` est une **réécriture explicite** de `tfix_pool.comp`, pas une traduction automatique CUDA ; mêmes 3 buffers uint packed, offsets, ordre somme FP32, `GLSL.std.450` Pack/UnpackHalf2x16. Les fixtures historiques 16×16, 22×18 et 960×540 sont authentifiées input/shape/packed SHA ; la sortie comparée est précisément la tranche pool CPU indépendante, pas la pyramide entière.

## Prévol et correction de contexte

- SlangPy 0.43.1 wheel officielle, RHI exact 1a976874…, Slang 2026.12, `libsgl.so` C++ exports ; aucune installation système ni gros build. `pool_rhi.cpp` compile C++23 Release `-Werror`, CPU shader compilé sous SPIR-V1.5, 4072 octets, capability Shader seule et `spirv-val vulkan1.2` vert. `pool_direct.cpp` réutilise le petit exécuteur Vulkan Kirari, résident.
- `gpu-v1`, première exécution RHI own, **768/768 codes exacts**, queue famille0/index0. Le compilateur de la vraie session RHI produit cependant SPIR-V **1.6 + VulkanMemoryModel**, contrairement au prévol CPU 1.5. Le runner s'est arrêté sur le validateur Vulkan1.2 avant de lancer le témoin direct ; aucun échec numérique et aucun changement de shader.
- `prepare_direct_v13.py` compile un overlay privé du témoin direct : `vulkan.h` seul change API1.2→1.3 et interroge/active explicitement la feature `vulkanMemoryModel` dans le contexte générique ; `network.h`, `data.h`, `plan.h` bit-exacts. `continuation-v13.json` atteste les SHA et réutilise la preuve RHI première, sans reroll. Validation du *vrai* SPIR-V1.6 sous `spirv-val --target-env vulkan1.3`, 4112 octets SHA `241a9a50807f017decce62d4a25649c34eb5d35392e0f854dad696e47b1fcd22`, aucune réécriture header/bytecode. Toutes les reprises RHI doivent émettre **ce même blob** ; le direct le consomme tel quel.

## GPU réel terminal (`gpu-v2-v13/summary.json`, exit0)

Six contrôles pool RHI own et direct Vulkan (3 fixtures ×2), bit-exacts à l'oracle, **même queue famille0/index0** et même SPIR-V issu de RHI. Les sorties de chaque chrono restent exactes. ABBA sur la forme 960×540 demi (source 1920×1080), allocations et données résidentes, 4 dispatchs warm, 2 batches de 32 timestamps par bras :

| Bras | GPU p50 | GPU p95 |
|---|---:|---:|
| A Vulkan direct | 8,192 µs | 9,216 µs |
| B Slang RHI | 12,288 µs | 12,288 µs |
| B Slang RHI | 12,288 µs | 12,288 µs |
| A Vulkan direct | 8,192 µs | 9,216 µs |

Toutes les médianes/p95 des deux batches de chaque bras sont égales aux valeurs ci-dessus. L'écart mesuré (~4,096 µs) est **diagnostique seulement** : RHI utilise des timestamps de portée/étage différents et `globalBarrier`, direct place une barrière compute RW ciblée. Les accès répliqués tiennent probablement en L2 ; ce n'est pas une borne DRAM ni une mesure de chaîne vidéo. Le service RHI d'un batch submit/wait vaut ~524–550 µs, incluant la warmup et la soumission, sans équivalent direct comparable. Ne pas conclure 50 % sur un modèle complet ou sur AMD/Intel.

**Adoption réelle distincte** sur petite fixture après les chronos (`adopt-16x16.log`) : une instance RHI propriétaire crée device et 3 buffers ; la seconde adopte les mêmes handles VkInstance/VkPhysicalDevice/VkDevice, retrouve strictement **la même queue0**, enveloppe les trois VkBuffers natifs sans recopier ni changer leurs handles, dispatch puis attente séquentielle. Le propriétaire lit sa sortie, 768/768 codes exacts. La copie de readback de validation est hors calcul ; aucune copie inter-runtime des buffers. C'est une vraie preuve d'adoption *queue0 standalone*, pas l'adoption du VkDevice/file de Kirari. Aucun contexte ou GPU AMD/Intel/Apple testé.

## Pourquoi pas encore le runtime de Kirari

Dans la révision exacte de RHI, `vk-device.cpp:1353` choisit graphics+compute et `:1784` récupère index0, même device adopté. Kirari emploie la famille2/file1 (libplacebo). Étendre `VulkanDeviceExtendedDesc` pour recevoir le handle/famille/index est faisable en quelques points de code, mais **insuffisant** : deux voies de soumission distinctes (`vk-device-queue.cpp:118`, utilisée aussi pour staging interne ; `vk-command.cpp:2076/2088`, submit/wait de commandes) nécessitent le verrou externe propriétaire, y compris création/destruction et appels internes. Il faut aussi déclarer précisément les features/extensions effectivement activées sur le VkDevice emprunté, préserver le ring/sem, et vérifier la durée de vie/état de chaque vue. Cela impose une petite fork RHI avec ABI modifiée, validation interop et non une conversion mécanique du code CUDA. Le chemin direct Recorder existant reste plus simple à maintenir ; RHI démontré viable pour un dispositif autonome ou un futur backend API différent, pas adopté par défaut.
