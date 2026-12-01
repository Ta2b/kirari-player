# Port manuel d’une tuile de convolution du RIFE natif

La sonde reprend le chargement de tuile et l’accumulation du RIFE natif, avant biais, activation et écriture FP16. Le script [extract.py](extract.py) prélève `Geometry`, `smem_col`, `load_nhwc` et `accumulate` dans le fichier de production. Il exige le nombre exact d’occurrences de chaque substitution. Le [reçu](provenance.json) donne les lignes, le SHA-256 du fichier de travail et ceux des fragments. Le [témoin CUDA](native.cu) instancie directement ces fonctions du lecteur avec les mêmes trois géométries que la [sonde portée](probe.cpp).

| Primitive du CUDA natif | Port calculable en SYCL standard |
|---|---|
| `__cvta_generic_to_shared` | Index typé dans l’espace local, conservé en unités FP16 |
| `cp.async.cg` 16 octets avec zéro et attente du groupe | Huit copies de demi-mots ou huit zéros, puis barrière avec visibilité locale |
| `__ldg` des fragments de poids | Lecture normale dans le stockage global immuable |
| `ldmatrix.sync.aligned.m8n8.x4.shared.b16` | Quatre paires de demi-mots par voie, dans le même ordre de fragments |
| `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` | Échange des fragments en mémoire locale, puis produits FP16 et accumulations FP32 scalaires par voie logique de 32 |

Le port conserve le halo, la permutation paire/impaire du pas 2, la lecture NHWC ou Blocked8, le parcours et le préchargement logiciel des taps, ainsi que l’ordre des poids repaquetés. Les voies logiques utilisent une barrière de workgroup et restent indépendantes de la taille du sous-groupe matériel. [PTX ISA NVIDIA](https://docs.nvidia.com/cuda/parallel-thread-execution/).

| Variante, tuile de sortie 4×32×16 | Valeurs CPU | Écarts | Registres CUDA sm_89 |
|---|---:|---:|---:|
| Pas 1, NHWC | 2 048 | 0 | 62 |
| Pas 2, NHWC, préchargement | 2 048 | 0 | 54 |
| Pas 2, Blocked8 | 2 048 | 0 | 55 |

L’oracle évalue la convolution dense par coordonnées, en FP64, à partir de valeurs dyadiques exactement représentables en FP16. AdaptiveCpp 25.10 sur le périphérique CPU OpenMP concorde exactement sur les 6 144 sorties. La compilation NVCC du témoin d’origine a produit les trois noyaux sm_89 sans stack ni spill. [Parité CPU](cpu.log), [ptxas](nvcc.log).

Le traducteur hors ligne AdaptiveCpp a compilé la même image LLVM vers [SPIR-V physique](rife-tile.vulkan.spv). Clspv a aussi compilé cet IR en [SPIR-V logique](rife-tile.logical.spv), avec `VariablePointersStorageBuffer`, Int64, Int16 et Int8. Les deux passent `spirv-val` en environnement Vulkan 1.2. La taille locale est 128 et la mémoire locale configurée à 32 Kio. [Réflexion des descripteurs](rife-tile.logical.reflection.csv), [traduction](acpp-clspv.log), [validation logique](spirv-val-logical.log).

Cette tuile couvre Acc FP32 et des fixtures synthétiques sur CPU. Les modes d’accumulation FP16 et mixtes, les épilogues, les transitions entre couches, la parité avec le MMA sur GPU et les performances de la chaîne restent à vérifier. Les barrières et le produit scalaire établissent la sémantique du remplacement, sans preuve de son coût sur GPU. Aucun noyau du lecteur n’a été modifié. Pour reproduire compilation, parité CPU et export hors ligne, lancer `bash ../reproduce.sh manual-rife` depuis ce dossier.

## Sonde Vulkan sur NVIDIA

La préparation hors GPU s’exécute avec `bash prepare_gpu_probe.sh`. Le code reprend les utilitaires Vulkan existants pour l’allocation et les barrières. Il demande un périphérique NVIDIA par nom exact, contrôle les limites et active les capacités requises. Le shader à descripteurs du cas pas 1 a été isolé de l’IR, ramené à une entrée `main` et dépouillé de ses instructions de réflexion après vérification de son ABI. Les 3 SSBO au set 0 correspondent à l’entrée FP16, aux poids CUDA repaquetés et à la sortie FP32. Les push constants contiennent, en 4 entiers de 64 bits, les offsets et tailles des deux tranches locales `{0, 4896, 9792, 768}`.

Le banc exécute une seule tuile avec `timeout 30s ./gpu_probe ./gpu-fixture 'NVIDIA GeForce RTX 4070 Ti'` sous réservation GPU. Il contrôle bit à bit 2 048 scalaires face à une convolution FP64 indépendante, et les 64 octets de garde de sortie. [Empreintes des données et du shader](gpu-fixture/fixture.json), [réflexion](gpu-fixture/stride1.reflection.csv), [source Vulkan](gpu_probe.cpp).

Sur la RTX 4070 Ti, la sonde Vulkan logique du RIFE natif a vérifié la tuile NHWC de pas 1. Les 2 048 valeurs FP32 sont bit à bit identiques à l’oracle FP64 et les 64 octets de garde sont intacts, avec BDA désactivé. [Journal GPU](../../../../build/chantier-nvidia/graph-recipe-probe/sycl-rife-vulkan-v1/parity.log).

La sonde a exécuté le cas pas 1 sur la RTX 4070 Ti. Les 2 048 valeurs concordent bit à bit et la garde reste intacte, avec BDA désactivé. [Journal GPU](../../../../../build/chantier-nvidia/graph-recipe-probe/sycl-rife-vulkan-v1/parity.log).

`bash prepare_stride2.sh` prépare les variantes NHWC avec préchargement et Blocked8. Elles utilisent le même code de sonde Vulkan, les quatre constantes `{0, 14040, 28080, 768}` et des entrées/binaires vérifiés séparément. Chaque variante se lance avec `./gpu_probe_cases ./gpu-fixture/VARIANTE 'NVIDIA GeForce RTX 4070 Ti' shader.spv`. [Fixture NHWC](gpu-fixture/stride2-ahead/fixture.json), [fixture Blocked8](gpu-fixture/stride2-blocked8/fixture.json).
