# SYCLomatic → DPC++ 2026.2.0 : vrai codegen, lancement cubin AOT

Périmètre exact : `build/chantier-nvidia/portable-syclomatic-pool-20261130/cuda129/translated/pool.dp.cpp`, traduction de la vraie colle CUDA RC11 `pool_kernel` (uniquement constexpr `kTfixImage=3` résolu avant migration). **Aucun changement du code traduit**. Le wrapper [`sycl_pool_host.cpp`](sycl_pool_host.cpp) inclut ce fichier original et ajoute uniquement sélection backend stricte, USM, vérification, chrono et gestion des exceptions (DPCT1010 avait remplacé `cudaGetLastError` par 0).

## Codegen réel CPU

Toolchain privé installé par le coordinateur DPC++ 2026.2.0 `2026.2.0.20261001`, `build/chantier-nvidia/portable-toolchains-v1/dpcpp`, sans modification système. Compilation de l'exact fichier migré avec `-fsycl -O2 -fno-fast-math -ffp-contract=off` et headers dpct du daily épinglé.

- `-fsycl-targets=spir64 -fsycl-device-only -fsycl-device-obj=spirv` produit réellement `pool.spv` SPIR-V1.4 (14K), valide `spirv-val --target-env spv1.4`, contenant `launch_pool`, additions FP32 et arrondi final RTE. **Non Vulkan** : validate Vulkan1.2 refuse Capability Addresses, et le module est `OpCapability Kernel`, `Physical64 OpenCL` (format Kernel pour OpenCL/Level Zero, pas Shader Vulkan). Le wrapper host `pool-sycl-spir64` link exit0, `--help` CPU.
- `-fsycl-targets=nvptx64-nvidia-cuda -Xsycl-target-backend=nvptx64-nvidia-cuda --cuda-gpu-arch=sm_89` en configuration **RDC par défaut** produit objet BC et le vrai exécutable `pool-sycl-sm89` (link exit0, `--help` CPU), PTX, fatbin SM89. Les tentatives précédentes `-S` device-only non supportée et `-fno-sycl-rdc` (`SYCL_EXTERNAL` dpct helpers) sont conservées rouges, aucun changement source. Les artefacts sont sous `dpcpp-codegen-v1/`.
- `cuobjdump -xelf` extrait **le cubin exact émis par DPC++**, SHA `28edc059f1fd0dfd60172a4213271ba644c7e2aa79df351ca2f2d1aaf458f939`. PTX ABI vérifiée : 4 paramètres `(u64 src, u64 dst, int32 height, int32 width)`, workgroups CUDA 16×16, `ctaid/tid` x/y comme source. 9 `add.rn.f32`, 3 `mul.rn.f32`, 3 `cvt.rn.f16.f32`. `ptxas -v` sur ce PTX : **SM89, 20 registres, 0 stack, 0 spill stores/loads, 0 shared/local**. Le cubin reconstitué n'a pas le même SHA metadata que l'émis, mais le relevé des instructions SASS normalisées est exact (112/112) ; le test GPU emploie bien **l'émis original**, jamais le reconstitué. Le témoin NVCC natif CUDA13.5 du même source original 16×16, `--fmad=false`, a les mêmes ressources et 96 instructions SASS. Prévol [`cubin-preflight.json`](cubin-preflight.json).

**Limite runtime :** le toolkit local ne livre que `libur_adapter_level_zero.so.0.12.0` et `libur_adapter_level_zero_v2.so.0.12.0` ; aucun adapter CUDA/OpenCL/HIP. Les [release notes officielles DPC++](https://www.intel.com/content/www/us/en/developer/articles/release-notes/oneapi-dpcpp/2026.html) confirment que les adapters CUDA/HIP ne sont plus distribués en binaire depuis 2025.3. On ne prétend donc pas avoir exécuté le wrapper SYCL sur RTX ou Intel, et on n'a pas lancé un gros build de runtime. Le code CUDA généré est néanmoins testable sans adapter en l'appelant directement avec le Driver API.

## RTX réelle : cubins natif vs traduit, 6/6 exacts

[`pool_cubin_driver.cpp`](pool_cubin_driver.cpp) est strictement un wrapper hôte CUDA Driver API, pas une réécriture du noyau. Charge le cubin exact, vérifie UUID RTX 4070 Ti ainsi que NUM_REGS=20/LOCAL=0/SHARED=0/BINARY_VERSION=89 au driver, alloue les mêmes buffers GPU, renseigne le layout 4 paramètres attesté et appelle le vrai symbole à géométrie 16×16. Même oracle pool CPU que le banc RHI/Vulkan précédent sur 16×16, 22×18 et 960×540 demi ; SHA input/shape/ref authentifiés. Aucune copie CPU dans les chronos.

`gpu-cubin-v1/summary.json` terminal exit0 : **6/6 sorties bit-exactes**, mêmes copies après les chronos, aucune extension de seuil. ABBA sur 960×540 demi (source 1920×1080), 4 warmups puis 2×32 événements CUDA par bras :

| Bras | p50 GPU (2 batches) | p95 GPU (2 batches) |
|---|---:|---:|
| A CUDA natif | 9,216 / 9,216 µs | 10,240 / 10,240 µs |
| B cubin traduit DPC++ | 9,216 / 9,216 µs | 10,240 / 10,240 µs |
| B cubin traduit DPC++ | 9,216 / 9,216 µs | 10,240 / 10,240 µs |
| A CUDA natif | 9,216 / 9,216 µs | 10,240 / 10,400 µs |

Le backend traduit ne montre aucune perte mesurable sur le **pool simple** dans la dispersion/résolution de ce banc et cette RTX. Un build Triton CPU nice/j3 tournait en arrière-plan (GPU réservé exclusivement), mesure événements GPU descriptive ; ni service CPU du runtime SYCL ni performance lecteur, ni preuve GPU Intel/AMD/Vulkan. Le C64 avec inline PTX/MMA reste non migré. La preuve valide l'intérêt de la traduction automatique de noyaux réguliers sans PTX, pas l'intégration de DPC++ comme runtime Kirari.
