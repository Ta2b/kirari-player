# Portage de CUDA vers CubeCL

Recherche du 30 novembre 2026, CubeCL 0.11.4, tag `v0.11.4` (`d092bd99b1323d58c3c58c042da237b46bb17dfd`), distinct de ce que documente `main`. Aucun GPU sollicité.

## Existe-t-il un traducteur CUDA C++ ou PTX vers `#[cube]` ?

### Takeaway

Pas de convertisseur CUDA C++/PTX→CubeCL démontré ni d'importeur de PTX vers l'IR portable trouvé. CubeCL est un frontend Rust et un ensemble de backends ; ne pas lire son support CUDA comme un support de migration du code CUDA source.

### Cited Findings

- La chaîne publiée est `#[cube]` Rust → expansion Rust → IR CubeCL (Pliron) → LLVM/NVPTX, AMDGPU, CPU, MSL, SPIR-V ou WGSL, non l'inverse. Le lancement fixe les dimensions et spécialisations. — [README v0.11.4](https://github.com/tracel-ai/cubecl/blob/v0.11.4/README.md).
- Les compilateurs alternatifs `cuda-cpp`, `hip-cpp` et `wgpu-msl` sont des générateurs de langage depuis CubeCL ; `CudaCompiler` sélectionne C++ ou LLVM, pas un analyseur de CUDA C++ — [sources v0.11.4](https://github.com/tracel-ai/cubecl/blob/d092bd99b1323d58c3c58c042da237b46bb17dfd/crates/cubecl-cuda/src/compiler.rs).
- Le projet NVIDIA `cuda-oxide` propose le **sens opposé** : CubeCL IR → Rust `#[kernel]` ou dialecte Pliron → NVPTX ; le ticket #313 a été clos, ce qui ne démontre ni transformation inverse ni un produit portable prêt à employer. — [proposition officielle #313](https://github.com/NVIDIA/cuda-rust/issues/313).
- Les anciens traducteurs tels que CU2CL sont CUDA C → OpenCL, pas vers CubeCL ; étude d'un frontend Clang source-source. — [publication CU2CL](https://synergy.cs.vt.edu/pubs/papers/martinez-icpads11-cu2cl.pdf).

### Inferences

- Traducteur général CUDA C++/PTX vers `#[cube]` : non identifié ; pas équivalent à impossible. Une passe Clang limitée aux constructions ordinaires pourrait ébaucher du Rust, mais voudrait un runtime/ABI et une analyse de convergence ; coût de développement à mettre face au volume réel de noyaux.
- Une génération assistée du squelette Rust avec tests contre l'oracle existant est crédible. La traduction de l'algorithme, pas des instructions SM, est ce qui peut devenir portable.

### Gaps

- Recherches par `CUDA to CubeCL`, `PTX to CubeCL`, `CubeCL transpiler`, `external PTX`, `cuda-rust bridge`, `CUDA migration` : pas de projet maintenu publiant une démonstration source CUDA indépendante → CubeCL portable. Pas de preuve d'exhaustivité de l'écosystème.

## PTX, CUBIN et FFI : réutiliser le CUDA déjà écrit ?

### Takeaway

Oui, l'interopération de calcul CUDA externe est décrite. Elle ne rend pas ces instructions exécutables sur AMD/Intel/Apple et ne garantit pas l'intégration aux files et allocations de Kirari.

### Cited Findings

- Le README dit explicitement que le runtime CUDA peut exécuter le PTX d'un DSL externe via `cudarc`, sans passer par l'IR CubeCL. Le runtime compile aussi le CUDA généré et l'exécute à l'exécution. — [README](https://github.com/tracel-ai/cubecl/blob/v0.11.4/README.md), [runtime CUDA](https://docs.rs/crate/cubecl-cuda/0.11.3/source/README.md).
- La PR #1831 apporte l'assemblage PTX→CUBIN sur les threads de compilation, avec repli vers chargement du PTX si le binaire n'est pas utilisable. Fusionnée le 14 octobre 2026 ; c'est un changement de cache/compilation vers CUDA, non un relèvement de CUBIN dans CubeCL IR. — [PR #1831](https://github.com/tracel-ai/cubecl/pull/1831).
- Il existe un frontend assembleur qui inscrit notamment les registres, la pureté et les espaces mémoire lus/écrits dans `InlineAsmOp`. Cela permet des fragments spécialisés mais pas de portabilité mécanique de leurs instructions. — [frontend asm v0.11.4](https://github.com/tracel-ai/cubecl/blob/d092bd99b1323d58c3c58c042da237b46bb17dfd/crates/cubecl-core/src/frontend/asm.rs).
- La demande de passage de pointeurs de buffers arbitraires (#291) est toujours ouverte lors de la lecture API. Elle contient une esquisse `CudaResource::from_device_pointer`, pas une API stabilisée. Le fork tenferro-rs documente des ajouts FFI et l'absence de `ffi_interop` dans upstream v0.11.0 ; il vise aussi à reprendre les streams et la durée de vie dans son runtime. — [ticket CubeCL #291](https://github.com/tracel-ai/cubecl/issues/291), [migration tenferro #2116](https://github.com/tensor4all/tenferro-rs/issues/2116), [architecture appelant #2206](https://github.com/tensor4all/tenferro-rs/issues/2206).

### Inferences

- Pour garder le noyau CUDA existant : conserver l'entrée `CUdeviceptr` et le lancement CUDA actuel ou appeler via FFI sur NVIDIA ; ne monter le pont CubeCL que si son état runtime, sa stream et ses allocations sont explicitement intégrables. L'ancre ici reste la capacité CUDA, et non un résultat zéro-copy attesté.
- CUBIN est spécifique à une architecture NVIDIA ; PTX reste un langage virtuel NVIDIA, même si les backends résolvent des opérations similaires. Une fonction c++ `extern "C"` pour piloter la version existante via Rust est une liaison hôte, pas une traduction du noyau.

### Gaps

- Je n'ai pas vérifié de point d'entrée haut niveau stable pour injecter un `CUmodule`/CUBIN arbitraire dans une file CubeCL existante tout en lui imposant les slots et le sémaphore externe Kirari. Nécessite preuve de compilabilité puis interop réelle sur la version choisie.

## Quels noyaux et intrinsics peuvent être portés ?

### Takeaway

Les noyaux CUDA de glue/gather/warp et fusion élémentaire sont de bons candidats à une traduction sémantique. La convolution 3×3 TensorCore est un choix de tuilage, format et accumulation par cible, pas une substitution d'intrinsics.

### Cited Findings

- Modèle portable : `unit`=thread, `plane`=warp/subgroup, `cube`=block/workgroup ; `UNIT_POS`, `ABSOLUTE_POS`, `CUBE_*`, `PLANE_DIM`, `sync_cube` et les primitives `plane_*` jouent les mêmes rôles. NVIDIA a des planes de 32, AMD 32/64, CPU 1, donc largeur non universelle. — [README v0.11.4](https://github.com/tracel-ai/cubecl/blob/v0.11.4/README.md).
- Le tableau de fonctionnalités courant distingue CMMA CUDA/ROCm/SPIR-V et son absence WGSL, TMA et MMA block-scaled sur CUDA seul. CMMA expose des couples de tailles et types vérifiés via `client.properties().feature_enabled` ; Vulkan nécessite aussi les capacités de la carte. — [CubeCL feature matrix](https://github.com/tracel-ai/cubecl/blob/main/cubecl-book/src/core-features/features.md), [CMMA v0.11.4](https://github.com/tracel-ai/cubecl/blob/d092bd99b1323d58c3c58c042da237b46bb17dfd/crates/cubecl-core/src/frontend/cmma.rs).
- WGPU ne respecte pas encore la taille de subgroup demandée dans le ticket #1451 (WGSL/SPIR-V) ; le ticket cite un prototype Intel Xe qui exige une modification wgpu. — [ticket #1451](https://github.com/tracel-ai/cubecl/issues/1451).
- CubeK contient les kernels de matmul, convolution avec variantes im2col, attention, réductions, autotune, et des suites de tests. C'est du code réutilisable pour des calculs, pas un convertisseur CUTLASS. — [CubeK](https://github.com/tracel-ai/cubek), [guide de développement](https://github.com/tracel-ai/cubek/blob/main/GUIDE.md).

### Inferences

| Construction source Kirari | Portage possible | Attention |
|---|---|---|
| `threadIdx`, `blockIdx`, grille | constantes `ABSOLUTE_POS`, `UNIT_POS`, `CUBE_POS`, `CUBE_DIM` | strides NCHW/NHWC, bords, taille de cube |
| shared memory et `__syncthreads` | `SharedMemory` et `sync_cube` | ordre de barrière, divergence de cube |
| `__shfl*_sync`, réduction warp | primitives `plane_*`, mémoire de cube si nécessaire | largeur dynamique, masque actif, ordre et arrondi |
| `mma.sync`/WMMA | CMMA et CubeK avec sélection capacités | formes et accumulation, test de tuilages distinct par cible |
| `cp.async`, TMA, cluster, FP8/FP4 block-scaled | variantes conditionnelles si disponibles | conserver une variante simple pour les cibles sans la capacité |
| Warp bilinéaire | implémenter découpage/poids et bords explicitement | vérifier positions demi-pixel, bord/remplissage, ordre f32/f16 |

- Test informatif Kirari : un warp bilinéaire isolé FP16 avec sommes FP32, convolution 3×3 utilisant une stratégie CubeK déjà testée, fusion élémentaire avec mêmes formats et poids, puis seulement chaînes. Pour toute réutilisation GPU, vérifier partage buffer/queue et durée de vie avec le même ring, traces de transfert et p99 sans profiler. Ne changer ni le témoin CUDA ni l'actualité du repli Vulkan pendant la qualification.

### Gaps

- Aucune mesure sur GPU, aucune compilation d'un port Kirari CubeCL dans ce lot ; qualification de l'ABI C++/Rust, performance matérielle et maintenabilité restent ouvertes. CubeCL se déclare alpha : épingler une version, garder la capacité de désactivation et de repli. — [statut upstream](https://github.com/tracel-ai/cubecl/blob/v0.11.4/README.md).
