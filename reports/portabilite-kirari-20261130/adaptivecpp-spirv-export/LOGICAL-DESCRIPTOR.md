# SYCLomatic → AdaptiveCpp → SPIR-V Vulkan logique : preuve exacte

**Résultat : le vrai pool migré s'exécute sans AdaptiveCpp/SYCL au runtime et sans BDA (buffer device address), par deux SSBO et 8 octets de push constants.** Le shader physique de contrôle est reproduit octet pour octet depuis l'IR final JIT ; la seule option de compilation changée est l'omission de `--physical-storage-buffers`. Après normalisation du nom d'entrée, le calcul et les IDs de réflexion restent identiques. Aucune source du lecteur, du noyau migré ou du toolchain installée n'a été modifiée.

## Extraction et preuve de reproductibilité

Dossier privé `build/chantier-nvidia/portable-syclomatic-pool-20261130/adaptive-vulkan-ce-v1/logical-descriptor-v1/` (moins de 1 Mio). Le prévol CPU a utilisé `ACPP_HCF_DUMP_DIRECTORY` sur l'exécutable `pool-acpp-vulkan-native-half --help`, sous `ACPP_VISIBILITY_MASK=omp` (aucun GPU), puis `llvm-to-clspv-tool --ir` avec les bibliothèques **installées** dans `LD_LIBRARY_PATH`, `known-group-size-x=16`, `known-group-size-y=16`, `known-group-size-z=1`, `spirv-dynamic-local-mem-allocation-size=0`, `-device-name=NVIDIA GeForce RTX 4070 Ti`. Le HCF complet contient deux entrées (normal et offset) ; les deux SPIR-V offline sont validés CPU, mais **ne sont pas** l'IR exact JIT à une entrée et ne sont pas utilisés pour les résultats matériels.

L'exactitude est obtenue par un seul micro-run GPU 16×16, oracle déjà qualifié, avec un cache privé neuf, `ACPP_S2_DUMP_IR_FINAL=<dossier>/exact-final.ll`, `ACPP_DEBUG_LEVEL=3`, `ACPP_VISIBILITY_MASK=vk`. Le résultat est exact 768 codes, et le log `exact-runtime.log` enregistre les arguments réels transmis à clspv. LLVM20 `llvm-as exact-final.ll -o exact-final.bc` puis clspv CE LLVM24 (`e169824a...`) :

```sh
clspv -x=ir --physical-storage-buffers -spv-version=1.5 --arch=spir64 -long-vector \
  -o=physical-exact.spv -max-pushconstant-size=256 -max-ubo-size=65536 exact-final.bc
clspv -x=ir -spv-version=1.5 --arch=spir64 -long-vector \
  -o=logical-exact.spv -max-pushconstant-size=256 -max-ubo-size=65536 exact-final.bc
spirv-val --target-env vulkan1.2 logical-exact.spv
```

| Artefact | SHA-256 |
|---|---|
| `exact-final.ll` | `bf91bf28ef9e1f377ce093cafa26521e9a6abfa04dafcdf20dd9bc9b9d0e636a` |
| `exact-final.bc` | `acb98ce869ea43f77f4d61ebe4b82fef459c9652ee0f8eb56396e49a296e9dbe` |
| `physical-exact.spv` | `b849afa9fbb0ae29dfa000dd47cec2b7bc444b5cb9c8873dc4f8c028e9516fdd` |
| JIT original + JIT neuf du micro-run | **même SHA `b849afa9...`** |
| `logical-exact.spv` | `30d48cfb93d3b73fb0dd3bfc28af4834b45039c452d40c0a520879938e2ffcc8` |

Le shader logique présente `OpMemoryModel Logical GLSL450`, capacités `Shader`, `Float16`, `Int64`, `Int16` (plus aucun `PhysicalStorageBufferAddresses`), une seule entrée GLCompute, `LocalSize 16 16 1`, deux SSBO `DescriptorSet 0` : binding 0 source, binding 1 sortie, stride 2. La réflexion `NonSemantic.ClspvReflection.5` associe ordinals 0/1 à ces buffers, ordinals 2/3 aux push constants 4 octets aux offsets 0/4 (height/width, confirmé dans l'IR et l'accès shader). Aucun SpecID. Le runner vérifie les fonctionnalités 16-bit et active explicitement shaderFloat16, shaderInt16, shaderInt64, storageBuffer16BitAccess ; **bufferDeviceAddress reste VK_FALSE, aucun buffer addressable et aucun appel vkGetBufferDeviceAddress**.

## Qualification RTX — GPU sous les deux verrous

Runner dérivé mécaniquement du [runner Slang de contrôle](pool_slang_direct.generated.cpp), script [generate_logical_runner.py](generate_logical_runner.py). La boucle de chronométrage est **exactement la même** (assertion de texte) ; seules la géométrie de dispatch et l'ABI des descripteurs changent pour correspondre au shader. Release `c++ -std=c++23 -O2 -Wall -Wextra -Werror -Wno-missing-field-initializers -I. -I/home/ta2b/ajp-deps-main/include ... -lvulkan`, binaire SHA `1b41b7b73973daa56b43ec780456da4aafd3938d90d875fb5957bf23435ad264`. Aucune copie CPU dans la mesure GPU. Source et gardes de 64 octets vérifiées avant/après, double exécution par forme. Oracle CPU et ancien runtime SYCL sont préalablement comparés bit à bit.

| Forme sortie | Codes | Résultat logique sans BDA |
|---|---:|---|
| 16×16 | 768 | exact x2 |
| 22×18 | 1 188 | exact x2 |
| 960×540 | 1 555 200 | exact x2 |

Même GPU RTX 4070 Ti (UUID exact), mêmes fixtures. A = shader physique SHA `b849afa9...` avec runner BDA SHA `80a9a4be...`, B = shader logique SHA `30d48cfb...` avec runner descriptor ; 8 groupes ABBA+BAAB, chaque groupe 5 warmups, 32 services synchrones et 32 timestamps GPU. **8/8 contrôles après mesure exacts**, 128 échantillons par bras. Journaux bruts et télémétrie avant/après `abba-v1/`.

| ABI | GPU p50 / p95 / p99 µs | Service p50 / p95 / p99 µs |
|---|---:|---:|
| BDA physique | 8,224 / 8,595 / 9,301 | 29,355 / 35,548 / 37,567 |
| Logical SSBO | 8,224 / 8,458 / 9,079 | 28,084 / 33,403 / 241,675 |

Médiane GPU identique ; service médian ~4,3 % inférieur mais un outlier côté CPU rend p99 logical plus haut, bureau actif, pas de reroll. Conclusion : pas de taxe GPU observable pour supprimer BDA, sur ce seul noyau et cet appareil. Ni preuve AMD/Intel/Apple, ni cadence du lecteur, ni généralisation aux kernels CUDA complexes.

## Nom d'entrée `main` pour une future recette PipelineDesc

Le premier essai strictement limité à `OpEntryPoint` est **refusé par le validateur** : le nom de `Kernel` de la réflexion (%201) doit correspondre. L'artefact rouge `logical-main.spv`, SHA `4fc48ae4...`, est conservé et n'a pas été exécuté. Le script [normalize_entry.py](normalize_entry.py) avec `--reflection-name` met à jour les deux seuls littéraux, `OpEntryPoint GLCompute %20 "main"` et `%201 = OpString "main"`, en préservant tous les IDs, suffixes d'interface et autres octets. L'opération inverse reconstitue **le module source octet par octet**. `logical-main-reflected.spv` SHA `b57c6dcd7b3d7f0134e4277de3e743e387c4077126755dc92b5654915f51603f`, `spirv-val vulkan1.2` vert. **3/3 requalifiées bit-exactes, x2 + canaries, BDA=OFF**. Aucun chrono supplémentaire pour cette normalisation purement textuelle.

La recette offline fournit donc le nom d'entrée et les descripteurs compatibles avec la forme `PipelineDesc` de Kirari. Elle n'est **pas directement utilisable par le VkDevice RC11 actuel** : il active shaderInt16 et shaderFloat16/stockage16 mais pas shaderInt64 (`rc115-stack-only-candidate/src/gpu/vulkan/compute/context_create.cpp`, lignes 293–303). Ce dernier est réellement requis par les indices `long long` du noyau. Il faut une vérification/activation explicite avec fallback, ou une spécialisation d'index 32 bits prouvée séparément, avant intégration. Aucun pipeline du lecteur n'a été modifié. La voie de traduction est maintenant qualifiée pour ce noyau régulier, sans dépendance BDA ou runtime SYCL dans le lecteur ; le contre-exemple warp complet et les limites matérielles restent valides.

## Dernier maillon : exécution dans le vrai Recorder/PipelineCache RC11

**3/3 requalifiées dans le code Kirari RC11 exact**, sans adapter ses primitives ni modifier le lecteur. Témoin privé [pool_logical_recorder.cpp](pool_logical_recorder.cpp) construit avec le helper de `span-full-vulkan/prepare.py` (`compile_link`, mêmes en-têtes RC11 et commande de lien CMake, Release `-O3 -Werror`). Les archives liées sont `libkirari_vk_compute.a` SHA `b429d6ce...` et `libkirari_vk_backend.a` SHA `1d0b1560...`. Le binaire SHA `7946c5c236556a7a38e09d4ad97ec85f32fd6c87562f97306ab1b86fb9645980` contient bien les symboles `VkContext::adopt`, `PipelineCache::get`, `Recorder::dispatch` ; aucune dépendance dynamique AdaptiveCpp/SYCL/Vulkan directe (`VulkanLibrary::open_system` utilise le chargeur dynamique du socle). Le prévol et les commandes/logs sont archivés sous `logical-descriptor-v1/recorder/v2/`, scratch total ~1,5 Mio.

Le témoin crée un VkDevice **externe** : UUID RTX exact, famille compute 0, file 0 exclusive, timelineSemaphore, stockage16, Int16, Float16 et Int64 activés explicitement après interrogation matérielle ; BDA désactivé. Il transmet à `VkContext::adopt` la même chaîne de features que `vkCreateDevice`. Le contexte n'est pas propriétaire du device ; ses ressources meurent avant la destruction du device par le témoin. Les deux buffers Device sont créés par le vrai `MemoryAllocator`/`Buffer`. `PipelineDesc` reçoit directement les mots de `logical-main-reflected.spv` (SHA `b57c6dcd...`), deux SSBO et 8 octets de push, et `PipelineCache::get` réutilise le même pipeline/module. Un vrai `Recorder` empoisonne tout le tampon de sortie (`fill`, motifs `0x7e`), puis effectue un dispatch 16×16 avec une barrière dépendante. Le même enregistrement est soumis deux fois, attente timeline et readback via le vrai `download`, puis contrôle de l'intégralité de la source et des deux gardes de 64 octets.

| Fixture | Codes half | Verdict matériel |
|---|---:|---|
| 16×16 | 768 | bit-identique x2, gardes + source exactes |
| 22×18 (impaire en grille) | 1 188 | bit-identique x2, gardes + source exactes |
| 960×540 | 1 555 200 | bit-identique x2, gardes + source exactes |

Chaque cellule atteste `BDA=OFF Int64=ON cache=1 modules=1 dispatches=1 barriers=1 submissions=2`, et `source_readonly=0` : le shader logique n'est pas reconnu en lecture seule par l'analyseur SPIR-V de RC11 ; le Recorder prend donc le chemin conservateur (ne pas en déduire une écriture ni une optimisation de synchronisation). Toutes les cellules terminent exit0. [Harnais de prévol/qualification](run_logical_recorder.py) vérifie avant/après les SHA des deux archives, binaire/shader et trois fixtures/références, et prend les deux verrous RTX ; `preflight.json` SHA `2da23627edb5e9b9b67b51a36b63999411099d75b854cf7438e81b2be01ced73`, `gpu-quality-v1/summary.json` SHA `9e8de858dd0edcfe6f9f6a32045ce59a6e40a7e25de5cc9c6111d4fd16616435`.

Il s'agit d'une preuve de compatibilité des **primitives exactes** Kirari avec cet export, sur un device externe explicitement enrichi en Int64, et non d'une preuve que le device du lecteur active déjà Int64. Pas de changement d'ABI public, de runtime ajouté, de mesure de chaîne, ni de qualification AMD/Intel/Apple. Le test ne remplace pas un banc temporel, de presentation ou de ring si une véritable intégration doit suivre.
