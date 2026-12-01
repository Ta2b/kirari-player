# CUDA C++ vers Slang — portage de noyaux, 30 novembre 2026

## Slang : est-ce un importeur CUDA C++ ?

### Takeaway

Non : le compilateur Slang fournit une chaîne de **sortie** CUDA/PTX, mais n'offre pas un frontend CUDA C++ général convertissant les noyaux en Slang/SPIR-V. CrossTL est un outil tiers qui implémente bien cette direction ; il constitue une piste de portage assisté réelle.

### Cited Findings

- Le compilateur Slang émet notamment CUDA C++ depuis son IR ; côté binaire PTX, il utilise NVRTC. Son mode pass-through permet aussi de soumettre du CUDA à NVRTC sans transformer le programme en IR Slang. [Documentation CUDA](https://docs.shader-slang.org/en/stable/external/slang/docs/cuda-target.html), [architecture du compilateur](https://docs.shader-slang.org/en/latest/external/slang/docs/design/overview.html).
- Slang propose des abstractions d'interopération *depuis* son langage vers le code cible, notamment `__intrinsic_asm` et `__target_switch` ; elles ne fournissent pas un mécanisme d'import de code CUDA portable. [Documentation officielle](https://shader-slang.org/slang/user-guide/a1-04-interop.html).
- Le projet tiers **CrossGL/CrossTL** importe CUDA/HIP et peut générer Slang via son IR basé sur CrossGL. Il dispose de mécanismes d'inventaire de dépôt et de génération avec diagnostics ; sa documentation indique que les adaptateurs hôte peuvent rester manuels. [README upstream](https://github.com/CrossGL/crosstl), [release v3.9.0](https://github.com/CrossGL/crosstl/releases/tag/v3.9.0), [source exacte](https://github.com/CrossGL/crosstl/tree/52c8879d0a023f757943283413208e345a54f854).
- CrossTL publie des tests de conformité et des diagnostics de refus ; son score de couverture n'est pas une qualification de Kirari, ni un benchmark GPU. Sa chaîne CUDA/HIP ne bénéficie pas d'un runtime CI exécutant ses sondes CUDA/HIP. [README, chapitre de conformité](https://github.com/CrossGL/crosstl#readme).

### Inferences

- Tester d'abord CrossTL sur les petits noyaux CUDA autonomes et garder le résultat comme brouillon de port ; la sémantique doit être requalifiée même lorsque le shader compile, notamment pour les paramètres hôte, strides, layouts et synchronisations.
- Le portage de noyaux CUDA locaux et le découpage/reconstruction des graphes d'inférence sont deux travaux distincts. Un moteur TensorRT sérialisé ou sa trace Inspector ne sont pas une source CUDA C++ de ces noyaux ; l'ONNX original et les implémentations propriétaires des opérateurs fournissent une autre voie de portage, à étudier séparément.

### Gaps

- Nul taux de conversion de Kirari n'a été mesuré ; aucune réouverture du chantier Slang NVIDIA historique. Aucun support de CUTLASS, CUB, TensorRT ou des kernels propriétaires du moteur n'a été vérifié par l'essai.

## Vérification locale de CrossTL : scalaire, mémoire partagée, warp et refus

### Takeaway

Trois noyaux CUDA C++ indépendants ont été effectivement traduits en Slang puis validés en SPIR-V Vulkan 1.2, sans lancement GPU. Deux autres ont été refusés explicitement. L'émission d'un warp complet se fait ici par mémoire partagée et barrières : ce n'est pas une preuve de vitesse, ni une copie fidèle des instructions matérielles.

### Cited Findings

- Version testée CrossTL **3.9.0**, tag v3.9.0 → commit `52c8879d0a023f757943283413208e345a54f854` ; SHA256 du wheel `c17d9e1c85f7654d567bce5c6176b15642f3ea470302c90cd002f4eea4cfd34c`, dépendance `gast 0.7.0` SHA256 `99cbf1365633a74099f69c59bd650476b96baa5ef196fec88032b00b31ba36f7`. Les deux empreintes ont été vérifiées après téléchargement des wheels PyPI publics, utilisés directement sous `PYTHONPATH`. [Paquet CrossTL sur PyPI](https://pypi.org/project/crosstl/3.9.0/), [gast](https://pypi.org/project/gast/0.7.0/), [source upstream pinée](https://github.com/CrossGL/crosstl/tree/52c8879d0a023f757943283413208e345a54f854).
- `slangc -version` : v2026.18.2 déjà présent dans `build/rd-slang/usr/bin/slangc`; pas de réinstallation/modification. `spirv-val` SPIRV-Tools v2026.4, cible Vulkan 1.2. Les entrées, sorties générées et procédure sont dans [le dossier de sondes](../../reports/portabilite-kirari-20261130/slang-cubecl/crosstl-probe/). L'exécution ne crée aucun GPU/runtime ; seules traduction, compilation et validation statique.

| Entrée CUDA | Traduction | Slang → SPIR-V | spirv-val | Inspection de la sortie |
|---|---|---|---|---|
| `scalar.cu` — affine et LeakyReLU avec borne | émise | 0 | 0 | 64 threads, 2 buffers en lecture-écriture, `cbuffer` pour `n` |
| `shared.cu` — copie en `__shared__`, synchronisation, somme de voisins | émise | 0 | 0 | `groupshared[64]`, barrière de groupe et deux `AllMemoryBarrier` |
| `shuffle_full.cu` — `__shfl_xor_sync(0xffffffffu, …, 1, 32)` | émise | 0 | 0 | tableau partagé 32, **deux** `GroupMemoryBarrierWithGroupSync`, pas de shuffle matériel |
| `shuffle_mask.cu` — masque bas 16 lanes, branche divergente | refusée | — | — | `CudaWarpIntrinsicUnsupportedError` |
| `inline_ptx.cu` — `asm volatile("brev.b32 …")` | refusée | — | — | `CudaImportRefused` : IR CrossGL sans assembleur inline |

Les tailles des groupes de travail sont fournies explicitement via `source_options={"threadgroup_size": (…,1,1)}`. Le code source et les diagnostics sont locaux ; les résultats ne portent que sur ce corpus, pas sur les poids ONNX ni le code natif du lecteur. Les entrées CUDA sont des sondes neuves sans dépendance Kirari.

### Inferences

- Les diagnostics explicites sont utiles : la réduction automatique du travail de réécriture est plausible pour les éléments simples, mais le port ne doit pas être une substitution aveugle.
- La mémoire partagée simulant un warp peut augmenter trafic LDS/SMEM et nombre de barrières ; le test de temps et de parité par carte reste indispensable. Le shader scalaire élargit aussi l'accès du buffer d'entrée à lecture-écriture, ce qui peut compliquer la synchronisation de ressources à l'intégration.
- Le comportement des primitives subgroup varie selon la taille de wave cible. En Slang, la taille s'obtient via `WaveGetLaneCount` ; un algorithme CUDA supposant 32 lanes n'est pas automatiquement équivalent sur tous GPU. [Référence WaveGetLaneCount](https://shader-slang.org/stdlib-reference/global-decls/wavegetlanecount-047b.html).
- Pour MMA, Slang a des API coopératives propres, mais elles réclament la vérification de la forme et des capacités effectivement supportées par le GPU et le backend. Il s'agit d'une adaptation algorithmique, pas d'un remplacement garanti de `mma.sync`, `ldmatrix`, `cp.async`, WMMA ou des templates CUTLASS. [Référence CoopMat](https://docs.shader-slang.org/en/latest/external/core-module-reference/types/coopmat-04/).

### Gaps

- Aucun résultat calculé par GPU, aucun chronométrage, aucune validation de ces sorties sur RDNA/Intel/Apple. Une compilation `slangc` et `spirv-val` vérifient la validité statique du module, pas la fidélité de son calcul ni ses performances.
- Aucun essai sur MMA/WMMA, allocations dynamiques, cooperative groups complexes, texture, `half2`, padding asynchrone, `complex<T>`, dimensions de blocs variables ni pointeurs aliasés. Ne pas extrapoler les trois succès.

## Alternatives directes ou indirectes

### Takeaway

La meilleure piste spécifiquement vers Slang est CrossTL. Les voies OpenCL/Level Zero/spirv-cross existent pour des objectifs adjacents ; ce ne sont pas des importeurs généraux CUDA → Slang.

### Cited Findings

| Voie | Direction réellement supportée | Périmètre et limite |
|---|---|---|
| [chipStar](https://github.com/CHIP-SPV/chipStar), [pipeline](https://github.com/CHIP-SPV/chipStar/blob/main/docs/Development.md) | CUDA/HIP via Clang et LLVM IR → SPIR-V OpenCL/Level Zero | Implémentation runtime différente du chemin Vulkan de Kirari ; l'IR SPIR-V du modèle Kernel/OpenCL n'est pas un shader Vulkan automatiquement exécutable. |
| [clspv](https://github.com/google/clspv), [guide Khronos](https://docs.vulkan.org/tutorial/latest/Advanced_Vulkan_Compute/05_OpenCL_on_Vulkan/03_clspv_pipeline.html) | OpenCL C → compute SPIR-V Vulkan | Le frontend OpenCL ne prend pas tout CUDA C++ en entrée. Une traduction préalable doit faire le travail de migration. |
| [CU2CL](https://github.com/vtsynergy/CU2CL), [publication du projet](https://vtechworks.lib.vt.edu/bitstream/handle/10919/19432/CU2CL.pdf) | CUDA → OpenCL source-to-source, prototype basé sur Clang | Ancien prototype ; l'association à clspv est une expérience proposée, pas une chaîne qualifiée, ni un import Slang direct. |
| [SPIRV-LLVM-Translator](https://github.com/KhronosGroup/SPIRV-LLVM-Translator) | LLVM IR ↔ SPIR-V | Le type de SPIR-V et le modèle de mémoire comptent : la conversion d'IR ne réconcilie pas automatiquement les lancements CUDA et les bindings Vulkan. |
| [SPIRV-Cross](https://github.com/KhronosGroup/SPIRV-Cross) | SPIR-V shader → GLSL/HLSL/MSL, réflexion | Ne traduit pas le CUDA source. Un shader Vulkan SPIR-V déjà valide peut fournir un brouillon HLSL/GLSL à reprendre ; ce n'est pas une restauration des abstractions du code original. |
| [VUDA](https://github.com/jgbit/vuda) | API hôte de type CUDA adossée à Vulkan | L'interface hôte et les shaders Vulkan sont distincts ; la bibliothèque ne garantit pas la traduction CUDA C++ de noyaux à elle seule. |

### Inferences

- Prioriser un port assisté de fonctions de calcul pur (élémentaires, warp bilinéaire, petites convolutions). Quand le code dépend de primitives NVIDIA, repartir des contrats mathématiques et décliner manuellement en primitives Slang/Vulkan. Utiliser l'IR de modèle séparément ; un « porteur CUDA » ne remplace pas un runtime d'ONNX.
- Le meilleur contre-argument à CrossTL est le coût de qualification et les régressions de performance dues aux abaissements génériques. L'expérience informative consiste à comparer CrossTL non modifié, traduction Slang revue et code Vulkan actuel, à mêmes layouts, précision et formes, sur deux familles de GPU, avec oracle indépendant et réchauffement identiques.

### Gaps

- Aucune preuve trouvée de convertisseur général garanti CUDA C++/CUTLASS → Slang capable de porter directement la chaîne Kirari et de conserver les optimisations NVIDIA. Les projets adjacents non testés restent des pistes.
