# SYCLomatic → AdaptiveCpp → Vulkan : chaîne exécutée le 30 novembre 2026

**Blocage clspv levé.** Le vrai pool CUDA RC11, source SHA `315c50454d4ac833f2674ab292f9667912906f5470948a35b96116e19e4dce1d`, a été traduit automatiquement puis exécuté sur Vulkan/RTX 4070 Ti. Les trois fixtures sont bit à bit identiques à leur oracle indépendant. Pas de changement ni de dépendance de production Kirari.

## Outillage et provenance

- [État public des builds Compiler Explorer](https://lambda.compiler-explorer.com/compiler-build/clspv) : précédent succès du 24/11, [run officiel 45366858309](https://github.com/compiler-explorer/compiler-workflows/actions/runs/45366858309). L'archive publique `https://compiler-explorer.s3.amazonaws.com/opt/clspv-main-20261124.tar.xz` (100 248 968 octets) SHA256 `651eafe360f3738ab1b2545c218accf82deb2df10ebce6838ce390d474bc7188` contient le binaire clspv LLVM **24.0.0git** SHA256 `e169824a0e09ecab59d4b33f0541c1c68e1e6071929b4283f0cc964c05c415fe`. Seuls le compilateur et la réflexion ont été extraits ; pas de LLVM complet compilé. Ceci est un binôme différent du commit clspv exactement épinglé, validé ici expérimentalement.
- AdaptiveCpp source exacte `3ea7c6d3166a9a7bc6fd622e048fddfe1d82fa44`, archive SHA `a7117901f5d3bd395f2fc8e9251531944507652b38992e7dee3d97b48603526e` ; system LLVM20/Clang20 et lld20 privé, `WITH_VULKAN_BACKEND=ON`, CUDA/ROCm/OpenCL OFF. CMake accepte clspv CE. Le premier build 163/191 a refusé un header SPIR-V absent du SDK système, résolu avec `CPLUS_INCLUDE_PATH` pointant sur SPIRV-Headers pin `b824a462...` préexistant. Ninja 29/29 restants puis installation dans `build/chantier-nvidia/portable-adaptivecpp-vulkan-source-v1/install-vulkan-ce-v1`, module Vulkan SHA `a8e213d2de14d00ee541eafbb743df9052d0f5d8d9ae9bacedaec4b092f9b187`. Aucun paquet système modifié. Logs `configure-vulkan-ce-v1.log`, `build-vulkan-ce-v1.log`, `build-vulkan-ce-v2.log`, `install-vulkan-ce-v1.log`.
- Relancer SYCLomatic sur le même `.cu` avec `--no-dpcpp-extensions=free-function-queries` génère un `nd_item` standard à la place de l'extension Intel. SHA du fichier exact généré `7e677e0aaf196b71956612c6e90cd5be8c269555ff74811e39685acde782b5d9`. Le kernel et son lancement ne sont pas modifiés après migration. DPCT1010 signale toujours le retour d'erreur remplacé par 0 ; le harnais gère les exceptions.
- Le [pont hôte dpct](adaptive-vulkan-dpct/dpct/dpct.hpp) ne fournit que les trois symboles réellement utilisés et conserve l'événement de soumission. Le premier run a refusé à juste titre `device.has(fp16) == false`. Le code AdaptiveCpp exact retourne **toujours false** pour cet aspect (`include/hipSYCL/sycl/device.hpp:98`), malgré le backend qui vérifie et active les bits matériels Vulkan correspondants. Le [contrôle de capacités hôte](adaptive-vulkan-capabilities.cpp) interroge le contexte Vulkan réellement sélectionné et exige shaderFloat16, shaderInt16, shaderInt64 et uniformAndStorageBuffer16BitAccess ; refus s'ils manquent. Ne pas traiter cela comme une désactivation générale de garde. `acpp --acpp-targets=generic -O2 -fno-fast-math -ffp-contract=off -std=c++20`, exécutable final SHA `f67e2373dfdc20add6bbedc14d592a96d5cd845aaabe88ef6ab8268eba82879e`.

## Résultats réels

`build/chantier-nvidia/portable-syclomatic-pool-20261130/adaptive-vulkan-ce-v1/`, verrous GPU Kirari, seul backend GPU Vulkan et nom RTX vérifié. Les mêmes oracles du banc pool CUDA/RHI (pas de réécriture sur GPU) :

| Sortie | Codes exacts | Qualification |
|---|---:|---|
| 16×16 | 768 | bit-identique, JIT neuf |
| 22×18 | 1 188 | bit-identique |
| 960×540 | 1 555 200 | bit-identique |

Le JIT conservé `appdb-v3/apps/pool-acpp-vulkan-v3-16571603446737300289/jit-cache/753621575735328668.3723972687054274165.jit`, SHA `0272ba3eb322463429bcd1aa05121af980be9eb8c9b2b87e0590846e6b3df3df`, passe **spirv-val Vulkan1.2** ; SPIR-V1.5 `Shader`, `PhysicalStorageBufferAddresses`, `PhysicalStorageBuffer64 GLSL450`, `GLCompute` et réflexion raw. Aucun OpenCL `Kernel`. Demi-précision stockée en Int16 et conversion FP32 logicielle ici, pas `Float16` natif, ordre sans contraction. En revanche cette ABI BDA/per-push-constant n'est pas encore directement intégrée dans le Recorder Kirari.

ABBA réel 960×540, 4/4 exactes avant/après chrono, grade hors périmètre (microkernel). A = Slang SPIR-V exécuté directement dans le témoin Vulkan existant (2 batches 32 timestamp GPU chacun). B = code SYCLomatic dans le backend Vulkan AdaptiveCpp (32 événements synchronisés par bras, mesure GPU et service). Pas de transfert CPU pendant le chrono, mais conventions des timestamps et soumissions différentes : comparaison diagnostique, pas garantie de coût de chaîne.

| Bras | GPU p50/p95/p99 (µs) | Service p50/p95/p99 (µs) |
|---|---:|---:|
| A1 direct | 8,192 / 9,216 / 9,216 | non mesuré |
| B1 AdaptiveCpp | 11,392 / 11,502 / 11,564 | 41,161 / 43,713 / 43,984 |
| B2 AdaptiveCpp | 11,520 / 11,822 / 11,840 | 47,975 / 51,823 / 52,643 |
| A2 direct | 8,192 / 9,216 / 9,216 | non mesuré |

Conclusion provisoire : conversion automatique complète **démontrée pour un noyau réel régulier**, pas pour tous les kernels CUDA/PTX/MMA, pas AMD/Intel/Apple. En l'état le codegen est environ 40 % derrière le pool direct sur GPU, et le runtime crée son propre dispositif et sa file. Poursuivre la preuve d'exécution de son SPIR-V extrait directement en Vulkan et examiner le coût des conversions FP16 avant toute décision d'intégration. Garder la recette CUDA Graph→Vulkan et GLSL/Slang/MLIR pour les chemins déjà qualifiés.

## Variante de codegen FP16 natif (même noyau traduit)

La lecture du `half_representation.hpp` AdaptiveCpp explique l'émulation : `truncate_from(float)` et `promote_to_float(half_storage)` appellent les conversions logicielles même sur une cible qui dispose de FP16. Copie privée de ce header (original SHA `2820dc2142c8084809580e49de0d6c8c574ee3a492ede1cdc94b32910f275b26`) avec uniquement ces deux conversions remplacées par `static_cast<_Float16>`/`static_cast<float>` et bitcast du même stockage uint16. Aucun changement de code migré, du runtime installé ni de précision/ordre des sommes. Overlay SHA `a5e2a02204dd5043df32877864493911cfa38e2af3f156fdfa1bda69a7436d9d`, binaire SHA `6643d3821eb6c3bc7b11dc8d3a64dcc1cbedf7151ebacd28bdfc9c1b786825f6`. L'essai initial de préinclusion a échoué à cause de l'ordre des définitions SSCP ; le vrai build utilise l'overlay `-I` devant les `-isystem` d'origine, pas de préinclusion.

**3/3 mêmes oracles bit à bit**, dont dimensions impaires, 960×540. Nouveau JIT SHA `b849afa9fbb0ae29dfa000dd47cec2b7bc444b5cb9c8873dc4f8c028e9516fdd`, `spirv-val vulkan1.2` vert, `Float16` natif, 15 `OpFConvert`, 267 lignes désassemblées contre 345. Deux bras de même runtime, 32 échantillons chacun, ABBA, qualité post-mesure exacte :

| Bras | GPU p50/p95/p99 (µs) | Service p50/p95/p99 (µs) |
|---|---:|---:|
| A1 logiciel | 11,456 / 11,534 / 11,552 | 41,061 / 44,278 / 45,220 |
| B1 natif | 9,152 / 9,422 / 11,206 | 38,585 / 55,327 / 62,673 |
| B2 natif | 9,152 / 9,358 / 9,398 | 38,141 / 40,432 / 41,854 |
| A2 logiciel | 11,424 / 11,520 / 11,586 | 40,558 / 43,361 / 46,058 |

Médiane GPU 11,440→9,152 µs (−20 %), proche du direct Slang 8,192 µs et du CUDA natif 9,216 µs des expériences séparées. Pas de comparaison rigoureusement identique des conventions de chronométrage entre runtimes ; pas de portée générale pour le type SYCL `half`, dont le support amont est partiel. La preuve valide l'intérêt d'une traduction automatisée avec codegen réparable, pas une adoption du runtime ni la promotion globale du header modifié. Logs et shaders dans `adaptive-vulkan-ce-v1/abba-native-half/` et `pool-native-half.spvasm`.

Garde complémentaire indépendante [`adaptive-vulkan-half-edge.py`](adaptive-vulkan-half-edge.py) : 257×89, 68 619 pixels/codes sur 3 plans, chacun des **63 488 motifs binary16 finis** exercé en identité pool 2×2 (incluant sous-normaux et zéros signés), plus 5 131 mélanges de codes finis tirés de manière déterministe. Oracle NumPy FP32 même association, unique arrondi RNE FP16 final. Les deux vrais binaires Vulkan produisent **68 619 codes exacts chacun**, sans réduction de garde (`half-edge-v1/receipt.json`, `half-edge-software.log`, `half-edge-native.log`). Aucun NaN/Inf attendu ici ; leur politique reste un contrat distinct.

## Exécution directe des shaders générés, sans runtime SYCL

Les deux `.jit` bruts exportés (aucune réécriture du noyau) ont ensuite été chargés par un exécuteur Vulkan BDA autonome. Réflexion `NonSemantic.ClspvReflection` vérifiée, même entrée GLCompute, ABI push24 : deux pointeurs physiques 64 bits, height/width 32 bits ; workgroup fixe16×16×1. Vulkan exact supporte Int16/Int64 et les features spécifiques, `Float16` activé seulement pour la variante native. Deux répétitions sur chacune des 3 formes de chaque shader, 6/6 exactes avec oracles CPU et SYCL, offsets physiques non nuls 64 octets, canaris source/sortie intacts. ABBA+BAAB 8 bras exacts après chrono, 128 échantillons par variante dans la **même** boucle :

| Shader brut | GPU p50/p95/p99 (µs) | Service p50/p95/p99 (µs) |
|---|---:|---:|
| logiciel | 10,560 / 10,858 / 11,375 | 30,348 / 32,604 / 269,439 |
| natif | 8,256 / 8,469 / 9,088 | 27,913 / 28,897 / 30,003 |

Le gain GPU est −21,8% et la médiane de service −8,0%. Le p99 logiciel comporte des outliers hôte, pas de reroll. [Rapport et reçus directs](../../../reports/portabilite-kirari-20261130/adaptivecpp-spirv-export/README.md). C'est la preuve d'une chaîne de génération hors runtime de lecture : on peut utiliser SYCLomatic/AdaptiveCpp/clspv pour **produire** un shader classique, sans distribuer SYCL. Toutefois le BDA n'est pas activé dans le Recorder Kirari RC11, dont les buffers utilisent des descripteurs. Une voie de compilation logique/descripteurs est à vérifier avant de décider s'il faut modifier l'ABI des buffers du lecteur.

Contrôle supplémentaire **même boucle** (ABBA+BAAB, 128 échantillons par bras) : exact SPIR-V Slang descripteurs `pool-cpu-v3.spv` contre JIT natif physique, même fixture, VkDevice, garde et instrumentation, seule interface des arguments différente. Slang 3/3 exact, 8/8 bras exacts après chronos. GPU p50/p95/p99 Slang **9,984 / 10,229 / 10,903 µs**, SYCL natif **8,240 / 8,456 / 9,062 µs** (−17,47% p50). Service p50 30,039→29,027 µs ; outliers hôte importants sur Slang, ne pas conclure sur leur p99. Ce résultat porte sur le pool régulier et ce corpus RTX, pas sur la généralité Slang/SYCL. [Reçu du contrôle comparable](../../../reports/portabilite-kirari-20261130/adaptivecpp-spirv-export/slang-vs-native-bench-gpu-v1/summary.json).

## ABI logique : sans BDA ni runtime, trois gardes GPU exactes

Extraction de l'IR final réel avec `ACPP_S2_DUMP_IR_FINAL`, `llvm-as` LLVM20 puis clspv CE et les flags runtime reproduisent **bit à bit** le shader natif BDA b849afa9. En retirant seulement `--physical-storage-buffers`, la même IR génère `logical-exact.spv` SHA `30d48cfb93d3b73fb0dd3bfc28af4834b45039c452d40c0a520879938e2ffcc8`, SPIR-V1.5 Vulkan1.2 valide, `Logical GLSL450`, deux SSBO set0 binding0 (source)/1 (destination), push constants 8 octets (height0/width4), workgroup fixe16×16×1. **Vrai exécuteur Vulkan BDA explicitement OFF**, trois formes et deux répétitions chacune exactes (768,1188,1 555 200 codes, canaris et source intacts). Logs `adaptive-vulkan-ce-v1/logical-descriptor-v1/quality-*.log`. L'ABI logique se rapproche du Recorder Kirari, mais ce shader contient Int64 (index `long long`), non activé par le contexte RC11 ; il faudra une garde de capacités et un fallback ou une borne 32 bits prouvée avant intégration. L'entrée du shader doit également être normalisée en `main` pour `PipelineDesc` actuel. Chronométrage ABBA logique à venir ; ne pas lui attribuer le gain BDA déjà mesuré.

**Chronométrage ABBA+BAAB désormais passé, 8/8 gardes exactes, 128 échantillons par bras.** GPU p50/p95/p99 BDA **8,224/8,595/9,301 µs** contre logique **8,224/8,458/9,079 µs**. Service médian 29,355→28,084 µs ; le p99 logique inclut un outlier hôte241,675 µs, pas de reroll. Aucun coût GPU médian observable dû à la suppression de BDA sur cette fixture. La preuve valide l'export descripteurs sans runtime SYCL, pas le remplacement universel ni le support Int64 du lecteur actuel.

Normalisation du nom d'entrée `main` : seuls les littéraux `OpEntryPoint` et `OpString` de la réflexion Kernel sont changés ; changer uniquement le premier est refusé à juste titre par spirv-val. Réverse exacte octet pour octet, IDs/ABI/ordre des instructions de calcul inchangés. Nouveau SPIR-V SHA `b57c6dcd…`, Vulkan1.2 valide, 3/3 nouvelles fixtures GPU bit-identiques, canaris intacts, BDA toujours OFF. Cette convention est celle de `PipelineDesc` Kirari, sous réserve d'activer et vérifier `shaderInt64` et les autres features réellement nécessaires ; fallback GLSL sur les appareils incompatibles. Pas de modification du produit.

## Comparatif final du pool avec le vrai moteur NVIDIA natif

Demandé par Tatoub : [prévol et banc à quatre](../../../reports/portabilite-kirari-20261130/adaptivecpp-spirv-export/run_nvidia_portable_pool.py). Même préfixe 3 plans FP16 (12 441 600 octets, SHA `43e5b202…`), même oracle CPU et sortie SYCL exacte. Le cubin native SM89 RC11 (SHA `13d09198…`, ptxas 20 registres/0 spill) n'est pas recompilé, seul son harnais hôte utilise offset64, canaris et deux preuves exactes. Quatre passages équilibrés par candidat, 32 GPU +32 service par passage, cinq warmups, 4/4 gardes qualité et 16/16 postguards exacts. Vulkan utilise timestamps et fence, CUDA événements et synchronisation de stream ; même périmètre et même ordre, mais résolution/API non identiques.

| Route | GPU p50/p95/p99 µs | Service p50/p95/p99 µs |
|---|---:|---:|
| CUDA Kirari | 8,192/10,240/10,240 | 9,542/12,192/14,935 |
| SYCL logique, `main`, BDA OFF | 8,224/8,394/9,158 | 28,127/31,661/33,922 |
| Slang | 9,952/10,218/10,839 | 35,966/37,783/53,018 |
| MLIR | 8,192/8,448/9,103 | 28,657/35,565/122,139 |

Le calcul GPU CUDA, SYCL logique et MLIR se situe au même niveau à la résolution de ce test. CUDA garde ici l'avantage du coût de soumission/attente d'un microdispatch isolé (9,5µs service vs~28,1) ; pas d'extrapolation à un graphe Vulkan regroupant ses dispatchs ni à la chaîne complète NVIDIA. [Résultats bruts](../../../reports/portabilite-kirari-20261130/adaptivecpp-spirv-export/nvidia-portable-pool-bench-v1/summary.json).

## Contre-exemple concret : vrai warp CUDA complet

La même commande SYCLomatic standard a migré sans modifier la source `gpu/cuda/backend/warp_kernels.cu` RC11 et les headers réels, sept fichiers traités (exit0 ; `adaptive-vulkan-ce-v1/warp-migration-v1/migration.log`). Contrairement au pool, ce n'est pas un binaire utilisable : DPCT1050 laisse `dpct_placeholder` dans les accès image, `surf2Dwrite` reste non migré, DPCT1084 signale six conflits entre instanciations de templates, d'autres diagnostics concernent `__ldg` et le flot de contrôle des groupes. `acpp -fsyntax-only` avec les headers dpct exacts refuse leur dépendance Intel `sycl/info/aspects.def` ; même `icpx -fsycl` 2026.2 avec ces headers refuse `surf2Dwrite`, `dpct_placeholder` et les types non traduits. Pas de chrono ni de contournement de ce bloc : il faudrait adapter manuellement textures/surfaces et templates, et préserver le ring. Cela démontre que le chemin automatique ne permet pas de convertir **tous** les noyaux 1:1. L'approche Slang/GLSL et la recette Vulkan restent pertinentes pour les noyaux complexes, tandis que SYCLomatic est un outil de génération pour le sous-ensemble régulier.
