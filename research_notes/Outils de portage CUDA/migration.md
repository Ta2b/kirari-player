# Outillage CUDA C++ vers shaders portables

Enquête du 30 novembre 2026 ; trois niveaux distincts : extraction de sémantique depuis les sources, compilation dans un autre runtime, conversion de représentation. Aucun GPU lancé.

## Quels outils diminuent concrètement le coût du portage vers Slang ou CubeCL ?

### Conclusion

Clang LibTooling est la voie la plus directe pour extraire les contrats des noyaux CUDA de Kirari ; HIPIFY et SYCLomatic sont d'excellents instruments de diagnostic et des alternatives sémantiques, mais ils ciblent HIP/SYCL et non Slang/CubeCL. Il faut ensuite une couche de réécriture ciblée, testée par famille de noyaux, pas un transpileur généraliste.

### Résultats sourcés

- [LibTooling](https://clang.llvm.org/docs/LibTooling.html) exploite une base de compilation, des FrontendActions et ASTConsumers ; les [AST Matchers](https://clang.llvm.org/docs/LibASTMatchersReference.html) permettent d'extraire des déclarations, appels, attributs et expressions structurées. Pas nécessaire de réinventer un analyseur CUDA. Le [tutoriel](https://clang.llvm.org/docs/LibASTMatchersTutorial.html) illustre la construction d'une réécriture sourcée.
- [HIPIFY AMD](https://rocm.docs.amd.com/projects/HIPIFY/en/latest/index.html) offre une conversion syntaxique et API CUDA→HIP : hipify-clang comprend la syntaxe, hipify-perl effectue des substitutions plus simples. Les listes de correspondance d'API permettent d'identifier les appels supportés et les trous. Ce sont des références de migration, pas des générateurs de shaders Vulkan.
- [SYCLomatic (oneAPI)](https://github.com/oneapi-src/SYCLomatic) convertit des sources CUDA vers C++/SYCL via son outil c2s ; les diagnostics et transformations rendent visibles les dépendances au modèle de parallélisme CUDA. Le résultat cible SYCL, donc nécessite un runtime SYCL et n'est pas du Slang. Le bon contre-exemple à un transpileur maison est un port HIP/SYCL si le projet accepte cette autre dépendance.
- [Slang, cible SPIR-V](https://shader-slang.org/slang/user-guide/spirv-target-specific) documente les conventions et capacités spécifiques à la compilation SPIR-V ; c'est une cible de génération, non une source CUDA acceptée telle quelle. [CubeCL](https://github.com/tracel-ai/cubecl) est un langage de calcul structuré dans Rust avec ses abstractions de threads et de groupes, pas un compilateur de C++ CUDA existant.

### Mesuré localement (CPU uniquement)

- Clang 23.1.5, clang-query, spirv-val disponibles. Base de compilation existante `build/linux-prefix-cuda-release/compile_commands.json` contient `warp_lib.cu`. Le compilateur AMD HIPIFY local (`build/rd-hipify/opt/rocm-7.2.0/bin/hipify-clang`) s'annonce AMD LLVM 22.0.0git ; aucun téléchargement nécessaire.
- Sonde `reports/portabilite-kirari-20261130/ncnn-mnn/migration_ast_probe.cu` : analyse uniquement, sans GPU ni SDK. Commande :
  `clang++ -x cuda --cuda-host-only -nocudainc -nocudalib -fsyntax-only -Xclang -ast-dump reports/portabilite-kirari-20261130/ncnn-mnn/migration_ast_probe.cu`. Sortie 0 ; l'AST contient CUDAGlobalAttr, CUDASharedAttr, CUDADeviceAttr, les références séparées à `__syncthreads` et `__shfl_sync`. Journal archivé dans `logs/migration-ast.txt`.
- `build/rd-hipify/opt/rocm-7.2.0/bin/hipify-perl -examine src/gpu/cuda/backend/warp_lib.cu` : code retour 0, 29 références reconnues, 151 LOC, zéro warning. La table couvre notamment cudaStream_t→hipStream_t, conversion des demi-flottants et fonctions mathématiques ; cela ne démontre ni la compilabilité HIP ni la parité. Ce fichier porte également `__maxnreg__(128)`, un réglage de compilation NVIDIA spécifique que le comptage lexical sans warnings ne signifie pas portable.

### Inférences pour Kirari

1. Générer un inventaire AST machine-lisible : arguments et types/pointeurs, coordonnées/grille, mémoire partagée statique/dynamique, contrôles de flux autour de barrières, uniformité, intrinsics de sous-groupe/masques, asm/PTX, templates et appels CUDA runtime. Utiliser le prétraitement et la base de compilation de la version réellement construite, normaliser les options nvcc incompatibles avec Clang.
2. Réécriture explicite par primitives : indexation et frontières, float16 stockage/float32 accumulation, lecture bilinéaire et convolution, puis shared/subgroup. Les templates simples peuvent être instanciés dans l'extracteur ; ne pas aplatir les instanciations CUTLASS/CuTe en immense shader.
3. Produire un petit sous-ensemble Slang/CubeCL et un rapport des refus (PTX, synchronisation interbloc, launch group, mémoire dynamique, warp supposé 32, etc.). Les appels hôte et contrats Vulkan (layouts, sémaphores, ring) restent propriété de Kirari.
4. Expérience falsifiante : sur un warp générique réel, comparer la liste des invariants source→réécriture à l'oracle Kirari existant, inclure bords impairs et confidence/fallback ; qualifier d'abord syntaxe, capacités et ABI puis parité GPU et intégration ; aucune prétention de vitesse à ce stade. Le premier port doit aussi être comparé au shader Vulkan existant.

### Lacunes

Pas de démonstration d'un outil général CUDA C++→Slang ou CubeCL. L'AST minimale n'établit pas que le frontend sait parser tous les projets CUTLASS/CUDA 13, notamment les attributs/instructions propriétaires. Aucune transformation automatique réelle du warp n'a été tentée ; le coût d'outillage doit être comparé au coût du port manuel sur deux noyaux représentatifs.

## SPIR-V est-il un langage intermédiaire universel pour CUDA ?

### Conclusion

Non : le SPIR-V OpenCL/Level Zero n'est pas le SPIR-V Shader Vulkan sans conversion du modèle mémoire, des ABI de ressources et des capacités. Les chemins suivants sont des références utiles mais ne donnent pas une conversion directe d'un noyau CUDA vers le moteur Vulkan de Kirari.

### Résultats sourcés

- [chipStar](https://github.com/CHIP-SPV/chipStar) compile/exécute HIP/CUDA via SPIR-V mais son choix de backends documenté est OpenCL ou Level Zero. Ses mécanismes de cache et de diagnostic sont utiles ; ils ne livrent pas un VkCompute de Kirari.
- [clspv](https://github.com/google/clspv) transforme un sous-ensemble OpenCL C 1.2 via des passes LLVM vers des shaders SPIR-V Vulkan. C'est une possibilité grâce à une réécriture CUDA→OpenCL C explicite très limitée, pas la preuve d'une chaîne chipStar→clspv ni de la compatibilité du PTX.
- [SPIRV-Cross](https://github.com/KhronosGroup/SPIRV-Cross) réfléchit ou retraduit un module SPIR-V vers des langages hauts niveaux type GLSL/HLSL/MSL. Il ne rétrocompile pas le PTX, ne comprend pas les sources CUDA, et n'est pas un transpileur Slang/CubeCL à l'origine. [SPIRV-LLVM-Translator](https://github.com/KhronosGroup/SPIRV-LLVM-Translator) relie LLVM IR et SPIR-V ; ses modules doivent toujours respecter l'environnement d'exécution cible.
- [CUTLASS](https://github.com/NVIDIA/cutlass) et [CuTe](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/00_quickstart.html) sont des références d'algorithmes, layouts de tuiles, copies et calcul Tensor Core, spécialisés sur NVIDIA. [SPV_KHR_cooperative_matrix](https://github.com/KhronosGroup/SPIRV-Registry/blob/main/extensions/KHR/SPV_KHR_cooperative_matrix.asciidoc) fournit un mécanisme coopératif SPIR-V distinct. Les formes, types et extensions exposées par la carte doivent être vérifiés ; substituer directement un mma.sync NVIDIA n'est pas légitime.

### Inférences

- Le vrai gain de CUTLASS/CuTe pour un port consiste à reprendre l'organisation algorithmique (M/N/K, groupes de threads, accès, épilogue et accumulation) en utilisant les primitives de la cible, non à reproduire le SASS ou l'ABI de ses tuiles NVIDIA.
- L'inventaire de sources est complémentaire des outils de conversion ONNX. Un bloc de convolutions devrait d'abord être importé par un runtime portable, tandis que les petits warps/fusions et traitements d'image spécialisés peuvent profiter de l'extracteur AST ; aucun classement sans mesures.

### Lacunes

Aucun GPU, compilateur clspv, dpct, chipStar ou spirv-cross n'a été exécuté dans cette étape. L'intérêt pratique de ces voies dépend des GPU cibles, des extensions réellement disponibles et du coût des reformats/mouvements des données. Aucun outil cité n'assure le transfert des tactiques TensorRT ou des noyaux CUTLASS compilés.
