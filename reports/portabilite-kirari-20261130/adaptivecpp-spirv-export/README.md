# AdaptiveCpp Vulkan : exporter le JIT et l'exécuter dans le même VkDevice Kirari

## Verdict CPU, 30 novembre 2026

**L'export SPIR-V est déjà prévu par le cache JIT et ne nécessite pas de modification AdaptiveCpp.** L'exécution du binaire exact dans Kirari n'est toutefois pas un simple chargement de shader GLSL : le backend Vulkan AdaptiveCpp actuel compile vers une ABI de pointeurs physiques `PhysicalStorageBuffer64`, tandis que Kirari RC11 utilise des descripteurs de SSBO et n'active pas / n'expose pas cette ABI. Le chemin crédible est un petit adaptateur de pipeline et de buffers BDA, qualifié sur le même appareil et la queue existante, **sans runtime SYCL séparé dans la boucle lecteur**. Aucun GPU ou code produit lancé/modifié dans cette étude.

Sources primaires : checkout AdaptiveCpp `3ea7c6d3166a9a7bc6fd622e048fddfe1d82fa44` ([source exacte](https://github.com/AdaptiveCpp/AdaptiveCpp/tree/3ea7c6d3166a9a7bc6fd622e048fddfe1d82fa44)), [clspv source/API](https://github.com/google/clspv/blob/7d2f6f83443583d3572e2508e523b66a02816259/docs/OpenCLCOnVulkan.md), [Vulkan Buffer Device Address](https://docs.vulkan.org/guide/latest/buffer_device_address.html), [spécification allocation mémoire](https://docs.vulkan.org/spec/latest/chapters/memory.html). Le clspv CE précompilé réellement installé ici est le snapshot 2026-11-24, LLVM24.0.0git, distinct de la tentative de build du commit épinglé avec SDK23 (voir `../CLSPV-TOOLCHAIN-20261130.md`).

## Extraction du vrai produit JIT

Dans [`LLVMToCLSPV.cpp`](https://github.com/AdaptiveCpp/AdaptiveCpp/blob/3ea7c6d3166a9a7bc6fd622e048fddfe1d82fa44/src/compiler/llvm-to-backend/clspv/LLVMToCLSPV.cpp#L259), le translator écrit temporairement le module LLVM final en `.bc`, invoque le chemin clspv compilé dans `ACPP_CLSPV_PATH` avec `-x=ir --physical-storage-buffers -spv-version=1.5 --arch=spir64 -long-vector`, passe les limites `-max-pushconstant-size` et `-max-ubo-size` de l'appareil, puis lit **les octets SPIR-V bruts** de la sortie `.spv`. Adreno reçoit exceptionnellement `--pod-ubo --cluster-pod-kernel-args=0`. Les deux fichiers temporaires sont supprimés à la sortie du translator.

L'opt-in d'export sans patch, une fois le vrai programme SYCL compilé en `--acpp-targets=generic` (et sous réservation GPU séparée pour son exécution), est :

```bash
ACPP_VISIBILITY_MASK=vk \
ACPP_APPDB_DIR=/chemin/prive/export-acpp-db \
ACPP_RT_NO_JIT_CACHE_POPULATION=0 \
ACPP_ADAPTIVITY_LEVEL=0 \
ACPP_DEBUG_LEVEL=3 \
ACPP_HCF_DUMP_DIRECTORY=/chemin/prive/hcf \
ACPP_S2_DUMP_IR_FINAL=/chemin/prive/final.ll \
  /chemin/prive/programme-sycl
```

Le programme doit **sélectionner et vérifier** le backend Vulkan et la RTX explicitement : le masque n'élimine jamais OpenMP. `ACPP_ADAPTIVITY_LEVEL=0` est un choix de ce banc pour éviter l'adaptivité valeur/shape, pas une recommandation produit. Le retrait des arguments morts demeure possible pour un seul kernel, même dans cette configuration. Ne pas exécuter des phases GPU simultanées.

- [`kernel_cache.cpp` 611–675](https://github.com/AdaptiveCpp/AdaptiveCpp/blob/3ea7c6d3166a9a7bc6fd622e048fddfe1d82fa44/src/runtime/kernel_cache.cpp#L611) : `<appdb-dir>/<app-identité>/jit-cache/<binary-config-id>.jit` est **le fichier SPIR-V brut**, sans en-tête maison. Le log info de cache indique identifiant et chemin exact ; en froid le fichier est créé après compilation, avant construction de l'objet exécutable. Vérifier magic `03 02 23 07`, SHA, taille multiple de 4, `spirv-val --target-env vulkan1.2`. Aucun succès GPU ne découle de sa seule présence. `ACPP_APPDB_DIR` évite toute mutation du véritable profil utilisateur.
- [`filesystem.cpp` 209–280](https://github.com/AdaptiveCpp/AdaptiveCpp/blob/3ea7c6d3166a9a7bc6fd622e048fddfe1d82fa44/src/common/filesystem.cpp#L209) précise le répertoire par app et `app.v<format>.db`. `acpp-appdb-tool /chemin/app.vN.db -p` lit l'inventaire, les chemins `.jit` et les `retained_argument_indices`. Ne pas appeler `-c` (effacement).
- [`jit.hpp`](https://github.com/AdaptiveCpp/AdaptiveCpp/blob/3ea7c6d3166a9a7bc6fd622e048fddfe1d82fa44/include/hipSYCL/glue/llvm-sscp/jit.hpp#L42) : `cxx_argument_mapper` dérive les arguments scalaires de la fermeture C++ depuis HCF (`argument_original_index`, offset, taille), puis applique le masque d'arguments retenus enregistré par `compile_and_store_stats`. La réflexion SPIR-V est **post-élimination** : ne jamais supposer que ses ordinals sont directement ceux de la closure source. Pour un test, choisir deux USM pointers et deux scalaires réellement utilisés, puis vérifier leur mapping HCF/appdb. Ne pas sérialiser les valeurs de pointeurs GPU du processus d'origine.
- `ACPP_HCF_DUMP_DIRECTORY` stocke le conteneur HCF avec IR générique et métadonnées, pas le shader final. Les options `ACPP_S2_DUMP_IR_*` documentées [ici](https://github.com/AdaptiveCpp/AdaptiveCpp/blob/3ea7c6d3166a9a7bc6fd622e048fddfe1d82fa44/doc/env_variables.md) écrivent l'IR à un stade ; `FINAL` est juste avant le translator clspv. Un fichier peut contenir plusieurs sections `Begin/End AdaptiveCpp IR dump` : isoler le kernel/variant exact avant recompile. Le `.jit` reste la preuve de ce qui a réellement été produit.

## ABI effective et réflexion (preuve CPU)

[`vk_code_object.cpp`](https://github.com/AdaptiveCpp/AdaptiveCpp/blob/3ea7c6d3166a9a7bc6fd622e048fddfe1d82fa44/src/runtime/vk/vk_code_object.cpp) lire particulièrement `parse_kernel_names`/`parse_reflection` (451–580), `create_pipeline` (280–370) et `set_args` (376–426) :

- Nom d'entrée exact SPIR-V (manglé dans SYCL), ordinals, type `pointer` ou POD, stockage push constant ou UBO, offset et taille finaux. Les octets de chaque argument mappé sont copiés à l'offset reflété. Les pointeurs physiques sont des `VkDeviceAddress` 64 bits, pas des handles ni des pointeurs CPU. L'allocateur Vulkan AdaptiveCpp (`vk_allocator.cpp` 133–183, 259–275) utilise les flags BDA puis retourne cette adresse opaque comme USM pointer.
- `NonSemantic.ClspvReflection` contient aussi les SpecIDs de taille locale et parfois `SpecConstantSubgroupMaxSize`, à conserver. Le runtime peut sélectionner le sous-groupe requis et la taille locale en fonction de l'appareil (`vk_code_object.cpp` 308–369). Les groupes de dispatch sont distincts des dimensions d'invocations ; respecter le mapping x/y/z du vrai SPIR-V, pas nécessairement l'ordre source SYCL. Vérifier capabilities, alignements et limites de l'appareil.
- **Ne pas utiliser la seule sortie CSV `clspv-reflection` pour cette ABI.** Témoin local `abi_probe.cl` (OpenCL C, pas SYCL/JIT) compilé CPU avec CE LLVM24 et les mêmes flags principaux, `spirv-val` Vulkan1.2 PASS, SHA `ca9df19a834d19ef1127c24d31022b061d102b136d5f02b4470446e5e6ca0fb0` :

| Argument reflété brut | Ordinal | Offset | Taille |
|---|---:|---:|---:|
| source physical ptr | 0 | 0 | 8 |
| dest physical ptr | 1 | 8 | 8 |
| width POD | 2 | 16 | 4 |
| height POD | 3 | 20 | 4 |

`reflection.csv` du tool CE ne mentionne pourtant que width/height et les SpecIDs 0/1/2. Le fichier `abi_probe.spvasm` contient bien les deux `ArgumentPointerPushConstant`, les `OpMemberDecorate` cohérents et `PhysicalStorageBuffer64 GLSL450`, `Shader`, `Int64`, `PhysicalStorageBufferAddresses`. Le script **CPU** `inspect_spirv_jit.py <fichier.jit> --json <reflexion.json>` reprend les tuples du parseur AdaptiveCpp, inclut les pointeurs et refuse les autres records non pris en charge ; `abi_probe.reflection.json` prouve les quatre arguments et le bloc push 24 o, aucun UBO. Il ne reconstitue pas la closure HCF/appdb, qui doit être jointe à part. `--strip-output` peut produire une SPIR-V sans nonsemantic après extraction, si extension pilote nécessaire ; le témoin stripped a aussi passé `spirv-val`, sans présumer une parité GPU. Garder original + réflexion + variante séparés.

Témoin alternatif CPU : mêmes `abi_probe.cl`/flags, mais sans `--physical-storage-buffers`, produit `abi_probe.descriptor.spv` valide, bindings SSBO 0/1, push POD width/height 0/4, local spec 0/1/2 (`reflection-descriptor.csv`). C'est **un autre résultat du compilateur**, pas le binaire AdaptiveCpp exporté. Il suggère une piste de conversion ABI des noyaux simples à partir du vrai IR final, à tester proprement par `clspv -x=ir` avec la source exacte. Les passes `llvm-to-clspv.md` explicitent des contraintes sur pointers, address spaces et physical storage ; aucune garantie que le wrapper SYCL, les indirections ou les atomiques survivent à la suppression de l'option. Ne pas remplacer le binaire `.jit` par la variante sans preuve.

## Ce que Kirari possède et ce qui manque

Inspection du checkout RC11 exact (`build/chantier-nvidia/upgrade-11.5-20261130/rc115-stack-only-candidate/src/`) :

| Frontière | Kirari actuel | Contrat à ajouter ou vérifier |
|---|---|---|
| Device | `gpu/vulkan/compute/context_create.cpp` 291–303 active timeline, FP16, Int8/16, pas BDA ni shaderInt64. `app/play/placebo_open.cpp` `ComputeFeatures` contrôle la demande au device partagé libplacebo ; `VkContext::adopt` inspecte réellement la chaîne activée. | Activer BDA (`bufferDeviceAddress`) si support et `shaderInt64` si la SPIR-V le requiert (notre témoin en a besoin). Garde sur **enabled**, pas seulement available ; refus/fallback si absent, ne pas promouvoir cross-vendor sur une RTX. |
| Buffer/adresse | `compute/buffer.cpp` `kUsage`: SSBO+transferts. `compute/memory.cpp` 206: `VkMemoryAllocateInfo` sans flags BDA. `compute/functions.h` ne charge pas `vkGetBufferDeviceAddress`. | Allocation privée BDA dédiée ou classe/pool séparé opt-in, usage `VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT`, mémoire `VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT`, query `vkGetBufferDeviceAddress`. `Tensor.offset` s'ajoute à cette adresse, en vérifiant borne (`offset+size≤buffer`), alignement des accès et durée de vie. Une adresse d'un autre VkDevice/processus est inutilisable ici. Ne pas passer `Tensor.handle` au shader comme un pointeur. |
| Pipeline | `compute/pipeline.h/.cpp`: `PipelineDesc` accepte déjà SPIR-V externe, constantes 32 bits IDs contigus 0..n-1, point d'entrée fixé `main`, bindings SSBO/images contigus. | Petit pipeline privé avec nom exact et SpecIDs arbitraires, push size/offset reflétés, UBO si nécessaire (pas le premier test). Clé = SHA SPIR-V + entrée + layout + constantes + sous-groupe, pas seulement nom. Les zéro-descripteurs du témoin sont légitimes. |
| Queue/barrières | `compute/recording.h` `Recorder::dispatch` suit les ressources par **bindings** et readonly. Un accès BDA push ne déclare pas les `BufferView` à cet algorithme. | Première brique `Recorder::commands(callback)` conservatrice (barrières globales avant/après), même queue et timeline, pas de recouvrement multi-voies au départ. Plus tard déclarer explicitement plages lues/écrites sous-jacentes, garder allocations/ring vivants jusqu'au signal et mesurer impact. Pas besoin d'un autre runtime SYCL. |

Le shader nonsemantic nécessite un chemin compatibilité sur Vulkan inférieur à 1.3, suivant [clspv](https://github.com/google/clspv/blob/main/docs/OpenCLCOnVulkan.md#embedded-reflection-instructions) : sauvegarder la réflexion originale, `spirv-opt --strip-nonsemantic` (version locale) uniquement pour la variante pilote si nécessaire, valider avec le même oracle. Les autres capabilities (variable pointers, subgroup shuffle, push8/16, local memory) sont des gardes distinctes ; le petit test initial FP32 n'en demande pas. Aucun dispatch BDA n'est possible légalement sur des allocations actuelles non BDA simplement parce que la RTX supporte le feature.

## Prochaine expérience minimale, avant toute intégration

1. Parent compile son vrai noyau SYCL/port CUDA minimal (pool ou somme, deux pointeurs et scalaires bords), génère l'HCF et le `.jit` dans un profil distinct, archive source/IR/args/device/key et exécute sur AdaptiveCpp à la réservation. Garde numérique indépendante, exemple pool row-major H17 W31, sortie 8×15, valeurs exactes dyadiques, sentinelles et bords, dispatch arrondi 16×8 (ou dimension locale réellement choisie). Cette étape ne suppose pas de gain ni une traduction de code CUDA proposée comme déjà faite.
2. CPU : inspecter `.jit` via le script, vérifier nom/args/offsets/SpecIDs, mapper les ordinals à HCF/appdb et geler contrat (pas d'UBO ou de local dynamique au premier test). `spirv-val`; si nécessaire compiler la variante descriptor séparément du même IR final pour comparer. Conserver SHA et pas de relabel.
3. Implémenter un **petit exécutable privé** utilisant le même `VkContext`/`Recorder`/queue de Kirari, seul delta d'activation BDA+shaderInt64 et allocations BDA dédiées, pas de lecteur ni runtime séparé. Construire VkPipeline avec entrypoint et reflétés exacts, adresse de source/dest + scalaires ; vérifier la compatibilité des capacités. Lire sortie et canaris contre oracle CPU et sortie exacte AdaptiveCpp sur mêmes données. Pas de nouveau seuil, arrêt sur première divergence. Le témoin OpenCL CE direct est un plan de test CPU réaliste, pas une preuve de parité du vrai JIT.
4. Seulement si les deux sorties sont qualifiées : service résident exact même forme, local size, précision, préchauffage, temps de construction séparé et ABBA GPU/service vs GLSL stock/descriptor alternative. Inclure les reformats/copies si nécessaires, ne pas déduire zéro-copy tant que les buffers existants ne sont pas légalement BDA. Puis un seul consommateur Kirari réel sur device libplacebo (garde features adopt), tester queues/interop/cache. Sans cette dernière étape aucun changement de backend produit.

Conclusion : réutiliser AdaptiveCpp comme **générateur/offline JIT** est faisable et le fichier de sortie est exportable. La complexité réelle est l'ABI BDA et la preuve d'ordonnancement, plus les métadonnées post-JIT ; la route descriptor simple est une alternative utile pour les noyaux plats. Il n'y a pas d'injection automatique universelle de tous les kernels CUDA dans le pipeline actuel.

## Prévol du vrai pool traduit — les deux JITs exportés (nouveau fait)

Le propriétaire a qualifié le vrai résultat SYCLomatic/AdaptiveCpp Vulkan bit-exact sur 16×16, 22×18 et 960×540, puis une variante représentation half native sans modification du noyau traduit. Les deux `.jit` bruts ont été analysés ici : `actual-pool-v3.reflection.json` (`0272ba3e…`) et `actual-native-half.reflection.json` (`b849afa9…`). Ils passent `spirv-val vulkan1.2`, ont **le même** entry point manglé, `LocalSize 16 16 1` fixe, aucun SpecID, zéro descripteur, push 24 o. Les ArgumentInfo noms sont vides ; le mapping source/dest/height/width aux offsets 0/8/16/20 est prouvé indépendamment du nom par les deux disassemblages réels (`actual-jit-mapping-audit-v1.json` : field2 comparé à Y, field3 à X ; field0 converti en chaîne de lecture, field1 en chaîne d'écriture). Emulated requiert Shader/Int64/Int16/PhysicalStorageBufferAddresses ; native ajoute Float16 uniquement. Aucune variante réinterprétée.

Exécutable standalone `pool-bda-vk`, compile C++23 Release `-Werror` et prévol CPU complet vert, SHA `80a9a4bee35f195ec05b6e0db84b88c94ce019d62a46ffb36366a32d468384c3`. Il ne charge pas AdaptiveCpp, ne réécrit pas le JIT et n'appelle aucune fonction de production : reprend les petites primitives Vulkan du banc préexistant, device RTX UUID exact avec feature BDA/Int64/Int16, Float16 uniquement pour le JIT native. Deux buffers BDA dédiés et adresse de base +64 o, canaris source/dest des deux côtés et source intégrale inchangée. Oracle CPU **et** sortie réelle AdaptiveCpp antérieure identiques par SHA sur les six cas. Push `sizeof=24`, `offsetof` compilés, groupes ceil(W/16),ceil(H/16),1. Aucune supposition de compatibilité des buffers du lecteur actuel.

`run_bda.py --prepare` (déjà terminé, `bda-preflight-v1.json`) ; `run_bda.py --local-authorized quality` uniquement sur réservation RTX, 6 cellules/2 répétitions exactes ; ensuite `--local-authorized bench` uniquement 6/6 vertes, ABBA+BAAB emulated/native 960×540, 5 warmups et 32 samples par bloc, timestamps Vulkan et service host séparés, garde avant/après, fond desktop journalisé. Ce banc compare les deux shaders générés exacts dans le même exécuteur ; un comparatif direct vs runtime SYCL doit rester distingué des anciennes mesures non simultanées.

## Exécution matérielle des JITs bruts, sans runtime SYCL

**PASS 6/6** cellules direct BDA sur RTX : 16×16, 22×18 et 960×540 pour chacune des variantes, deux répétitions exactes (768, 1188, 1 555 200 codes half par cas), canaris avant/après les deux zones BDA et entrée complète inchangée. Aucun SPIR-V réécrit (les `.jit` bruts sont chargés directement). Le rapport `bda-quality-gpu-v1/summary.json` et les six journaux attestent l'exécution réelle ; ce n'est plus seulement faisable statiquement. Le test reste un VkDevice standalone, **pas** encore la création/adoption du lecteur Kirari et ses buffers.

**PASS 8/8** bras ABBA+BAAB directs, 128 échantillons par variante, même résolution/fixture, préchauffage cinq appels, sortie+gardes après chrono. `GPU_US` = timestamps device dans les batches résidents, incluant la même barrière de chaque dispatch ; `SERVICE_US` = soumission/attente hôte d'un dispatch enregistré (pas de copies ni compilation ni chargement). Reçu `bda-bench-gpu-v1/summary.json`.

| JIT brut | GPU p50 (µs) | GPU p95 | GPU p99 | Service p50 | Service p95 | Service p99 |
|---|---:|---:|---:|---:|---:|---:|
| Half émulé | 10,560 | 10,858 | 11,375 | 30,348 | 32,604 | 269,439 |
| Half natif | 8,256 | 8,469 | 9,088 | 27,913 | 28,897 | 30,003 |

Half natif réduit ici la médiane GPU de 21,8 % avec oracle bit-exact. Les queues hôtes ont des valeurs extrêmes sous bureau actif ; pas de claim de p99 au repos ni de reroll. Les anciens timings du runtime AdaptiveCpp sont d'autres campagnes, donc le delta de service « runtime versus direct » ne peut pas être attribué précisément à partir de ces données seules.

## Témoin Slang direct exactement comparable

Le shader Slang **déjà existant** du pool réel `pool-cpu-v3.spv` (SHA `ccafc1fc16e0d4bc1c4cd8a17fe83135beaa3b40fc35ca10a13dda38aaab3119`) est une réécriture explicite, non une traduction automatique. Il conserve les trois SSBO X/Y/S, entry `main`, local 128×1×1 et un thread par deux sorties half packées. `run_slang_control.py` génère un petit adaptateur de descripteurs isolé à partir du lanceur BDA, en vérifiant que boucle des samples/horodatage/post-garde est textuellement identique. Même VkDevice Vulkan1.3 et features activées que le bras natif BDA, même queue0, même fixture intégrale, même offset64 et canaris (garde alignement SSBO), mêmes données CPU/SYCL exactes. Aucune modification du lanceur BDA original ni des deux shaders. Préflight CPU `slang-control-preflight-v1.json`, exécutable SHA `656699912ce49655f0d2ee96e0c668f0f90c10828148b56e79d1c6db313423bf`.

**PASS 3/3** qualité Slang sur les mêmes formes, **PASS 8/8** bras Slang/native BDA ABBA+BAAB réels 960×540, 128 échantillons chacun, avant/après exacts, reçus `slang-control-quality-gpu-v1/`, `slang-vs-native-bench-gpu-v1/`.

| Route (même boucle) | GPU p50 (µs) | GPU p95 | GPU p99 | Service p50 | Service p95 | Service p99 |
|---|---:|---:|---:|---:|---:|---:|
| Slang descriptor existant | 9,984 | 10,229 | 10,903 | 30,039 | 233,165 | 510,604 |
| AdaptiveCpp native JIT BDA | 8,240 | 8,456 | 9,062 | 29,027 | 33,346 | 35,808 |

Le JIT natif gagne **17,5 % de p50 GPU** sur ce pool réel isolé à fidélité égale, ce qui justifie de garder la piste d'automatisation. Les valeurs extrêmes de service hôte Slang (bureau actif) ne constituent pas une preuve de meilleur ordonnancement intrinsèque du BDA. Aucun verdict sur la chaîne complète, la VRAM ou la qualification intermédiaire de toutes les architectures : pour intégrer, restent notamment le feature BDA du vrai device partagé libplacebo, allocation légale des buffers de Kirari, preuve des dépendances de queue, et validation d'autres familles de kernels/GPU. Pas de remplacement produit proposé à ce stade.

## Témoin MLIR même boucle — préparation CPU optionnelle

Le shader MLIR manuellement abaissé auparavant qualifié en 960×540 (`../polygeist-probe/large-cpu-v1/binaries/pool_serializer_pool_ex_pool.spv`, SHA `07f7a2eb5c07b90845c77f9c2a6b85c2bfa44cd162b561dfd6cd3db4dc31a4cf`) utilise deux SSBO (input statiquement 6 220 800 half, output 1 555 200 half), entry `pool` et taille locale16×16, zéro bloc push. Le script `run_mlir_control.py --prepare` (CPU vert) génère deux exécuteurs privés conservant la même boucle de mesure et les mêmes gardes : deux descripteurs pour MLIR, BDA native inchangée pour l'autre ; tous deux demandent les mêmes features (ajout `storageBuffer16BitAccess` requis par MLIR aux précédentes BDA/Int64/Int16/Float16, sans changement du code shader). La plage du descripteur input MLIR est exactement le préfixe 12 441 600 octets de **la fixture actuelle commune**, canaris et source intégrale vérifiés. Ce préfixe SHA `43e5b202…` et son oracle diffèrent de l'ancienne fixture MLIR (`8c8b5564…`) : nouvelle garde indispensable, pas un retest de l'ancien banc. Préflight `mlir-control-preflight-v1.json`, binaires `97c481e3…` et `cebe5b06…`. Aucun GPU pour ce contrôle optionnel ; si le propriétaire le réserve, `--local-authorized quality` (2 bras) puis seulement si verts `--local-authorized bench` (ABBA+BAAB). Le travail manuel MLIR n'est pas présenté comme transcription automatique CUDA.
