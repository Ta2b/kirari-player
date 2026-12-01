# Comparatif en lecture Wayland — 30 novembre 2026

RTX 4070 Ti, Linux, pilote 620.70.06, écran mesuré à 165 Hz. Même passage de l’épisode 1 de *Shingeki no Kyojin* à 220–226 s. SPAN C64 Balanced ×2 en 4K, RIFE 4.25 ×2, TemporalFix Light sur réseau demi-taille, grade désactivé. Les profils et modèles sont attestés, les caches sont chauds. Les cadences sont calculées sur les retours du compositeur pour les images neuves.

| Chaîne | i/s confirmées | Intervalle p95 (ms) | Instants manquants | Images abandonnées | GPU modèles (ms) | Étapes GPU instrumentées (ms) | Passes SPAN | Passes RIFE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NVIDIA TensorRT/CUDA | **45,19** | 42,42 | **0** | 0 | **1 952** | **2 189** | 139 | 126 |
| Vulkan témoin | 21,61 | 96,97 | 146 | 0 | 5 899 | 6 027 | 123 | 16 |
| Vulkan optimisé | 24,46 | 54,55 | 129 | 0 | 5 746 | 5 893 | 139 | 17 |
| Vulkan optimisé + pool Slang | 23,37 | 60,58 | 135 | 0 | 5 812 | 5 946 | 133 | 24 |
| Vulkan optimisé + pool SYCLomatic | 24,33 | 54,56 | 129 | 0 | 5 779 | 5 923 | 138 | 24 |
| Vulkan optimisé + pool MLIR | 24,36 | 54,55 | 129 | 0 | 5 778 | 5 926 | 139 | 18 |

Les totaux additionnent les intervalles enregistrés. La première somme contient les quatre étapes modèle. La deuxième ajoute les étapes nommées du backend, en excluant les agrégats `rôle …` qui les comptent déjà. Des intervalles peuvent se recouvrir. Ces sommes ne représentent pas l’occupation de la carte entière et ne comprennent pas toutes les opérations de décodage et d’affichage. Les volumes exécutés diffèrent, notamment parce que le lecteur Vulkan saute beaucoup d’instants RIFE pour tenir l’horloge. Les sommes sont descriptives de chaque lecture.

| Médiane GPU par étape (ms) | TemporalFix encodeur | TemporalFix fenêtre | SPAN | RIFE |
|---|---:|---:|---:|---:|
| NVIDIA TensorRT/CUDA | 0,13 | 2,29 | 9,05 | 2,09 |
| Vulkan témoin | 1,28 | 10,51 | 27,88 | 57,41 |
| Vulkan optimisé | 1,31 | 9,82 | 27,88 | 19,13 |
| Pool Slang | 1,17 | 9,63 | 28,11 | 19,77 |
| Pool SYCLomatic | 1,29 | 9,82 | 27,86 | 19,08 |
| Pool MLIR | 1,28 | 9,71 | 27,89 | 19,20 |

Le RIFE fusionné portable fait passer la médiane de 57,4 à 19,1 ms dans cette lecture. SPAN à lui seul représente 3,90 s sur les 5,75 s de modèles du Vulkan optimisé et reste la plus grosse étape. Les trois substitutions du pool TemporalFix produisent une cadence proche du Vulkan optimisé sur ce passage. Elles ne démontrent aucun gain de lecture. Le témoin Vulkan utilise lui aussi TemporalFix privé pour aligner les trois modèles, les variantes pool ne portent qu’un noyau, et les chemins RIFE NVIDIA et Vulkan diffèrent. Aucune conclusion de fidélité visuelle globale ou de compatibilité physique AMD, Intel ou Apple ne découle de cet essai.

Les deux premières lectures NVIDIA avaient chacune un encodage et une fenêtre TemporalFix encore sans horodatage au relevé de fermeture. Les 45,02 et 45,28 i/s confirmées de ces passages sont observées. Le tableau reprend le passage où le lecteur de banc attend la fin GPU **après** la lecture, puis collecte les horodatages. Celui-ci compte 162 encodages, 156 fenêtres, 139 SPAN, 126 RIFE, et confirme 270 des 271 images neuves. Les 11 fichiers d’empreintes des plans ont leurs dates de dernier usage mises à jour, les empreintes, tailles et inodes sont égaux, et les moteurs sont inchangés.

Les deux séries de résultats bruts sont [les lectures Vulkan](reader-gpu-v1/summary.json) et [la lecture NVIDIA complète](reader-gpu-v1-nvidia-drain/summary.json). Les outputs FFV1 lancés pendant la première tentative de comparaison ont été retirés. Les mesures de ce rapport proviennent de la lecture uniquement.
