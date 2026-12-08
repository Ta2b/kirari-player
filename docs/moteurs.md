# Moteurs des réseaux

Le lecteur fait tourner SPAN ou ArtCNN (agrandissement), TemporalFix (stabilisation) et l'interpolation (RIFE,
DistilDRBA, GMFSS) sur l'un de deux backends, choisis au premier lancement ou dans Vidéo > Général et gardés
dans `settings.toml` ([ADR 0018](adr/0018-sortie-de-tensorrt.md)).

| Backend | Cartes | Code |
|---|---|---|
| **CUDA** | NVIDIA RTX (Turing et après, avec cœurs Tensor) | `src/gpu/nvidia`, module `kirari_backend_cuda` |
| **Vulkan** | toutes ; le seul pour AMD, Intel et les GTX 16 | `src/gpu/vulkan`, module `kirari_backend_vulkan` |

Une NVIDIA RTX prend CUDA, toute autre carte Vulkan. Vulkan est aussi le secours : quand le module CUDA ne
s'ouvre pas, et quand le verdict refuse ses noyaux. Un noyau natif qui rate sur une carte est un bug à corriger,
pas une raison de garder un autre moteur. Un ancien `settings.toml` qui dit `tensorrt` se lit comme CUDA ;
`<données>/backends/tensorrt` est purgé au lancement.

## CUDA : nos noyaux seuls

Le module ne lie ni TensorRT ni aucune bibliothèque de NVIDIA hors cudart, en statique : chaque réseau passe par
nos noyaux (`src/gpu/nvidia/nets/<réseau>`), sans construction de moteur au premier lancement. Les convolutions
partagent `kernels/conv` (`conv_native`). RIFE et GMFSS y prennent des formes fixes (préréglages de la
RTX 4070 Ti en 1080p, sinon la forme de référence), sans banc ni contrôle des bits (GMFSS : `nets/gmfss/conv_shape.cu`, son
banc est retiré) ; seul le chemin générique de
DistilDRBA règle chaque couche au chargement, par un banc qui exige les mêmes bits que la forme de référence. Un
modèle sans noyaux natifs est refusé au chargement.

- **SPAN** : FP16 natif (Winograd vertical), compilé pour `75-real;86-real;89-real;120` ; ~8,3 ms en 1080p → 4K
  sur RTX 4070 Ti. Turing par `mma` m16n8k8 sans `cp.async` (justesse vérifiée, vitesse non mesurée sur une
  RTX 20) ; Ampere et Blackwell déduits, non mesurés (`nvidia_generations.cpp`).
- **ArtCNN** (`nets/artcnn`) : 6,27 ms cités en 1080p → 4K, sans trace ni recette, à mesurer sous nsys. Les
  sept convolutions par `conv_native`, puis un noyau pour la fin de l'enveloppe RGB ; le lecteur passe une copie
  « .artcnn » de l'ONNX.
- **RIFE, DistilDRBA, GMFSS, TemporalFix** : natifs seuls, colle et fins fondues dans les convolutions,
  graphes CUDA.

### Verdict des noyaux

À l'ouverture, le SPAN chargé sous CUDA passe une image entière à la taille de travail (aplats, traits fins,
dégradé, bruit) ; sa sortie se compare à celle du même modèle sous Vulkan en mode référence
(`gpu::kReferenceKernels` : le direct de chaque couche, sommes en float). Sous 30 dB de PSNR, le noyau est jugé
faux : toute la chaîne passe sur Vulkan, avec un avis à l'écran et au journal. Le verdict se garde par carte,
pilote, module, modèle et taille (`kernel-verdicts.tsv`) ; il se coupe par `--no-kernel-check` ou la case
Avancé « Check the kernels », allumée par défaut, qui coupe aussi les vérifications de Vulkan (plus bas). Code : `src/app/play/engines/kernel_verdict.h` et
`src/app/play/live/chain_verdict.h`, qui note ses écarts à l'ADR (synchrone, chaîne entière, SPAN seul).

### Réservé à la RTX 4070 Ti

Deux chemins ne tournent que sur la RTX 4070 Ti, la carte du poste de mesure, allumés d'office et sans option
(`src/chain/plan/reference_card.h`), gardés en plus à sm 8.9 et à leurs tailles mesurées :

- **Warp RIFE 4K compact** (`kTrialPackedWarp`) : les deux sources du warp cubique rangées en RVB par pixel, en
  ×3 et plus ; environ 1 % plus rapide, 127 Mo de mémoire vidéo en plus.
- **Splats GMFSS directs** (`kTrialGmfssDirectSplats`) : les splats écrits directement dans l'entrée du GridNet
  natif, à 960 × 576.

D'autres choix de noyaux réglés sur elle sont gardés par ses traits, 60 SM (et sm 8.9 pour la plupart), et non
par son nom : DistilDRBA (`ada_60_sm_`, `nets/drba/coarse.cu`, `tail.cu`), les masques de tuiles de GMFSS en
1080p (GridNet et FeatureNet à 960 × 576, `nets/gmfss/conv_plan.cu`), la colle de RIFE (`nets/rife/net.cu`), le
MLP compact de GMFlow (`nets/gmflow/mlp_net.cu`) et la seconde convolution de SPAN b5f48
(`nets/span/native16.cu`). La colle de DistilDRBA en 1080p (`hot_glue_`, `hot_xor_`, `cold_glue_`,
`nets/drba/engine.cpp`) vaut sur toute Ada.

Les étendre à une autre carte demande sa mesure ABBA et une image identique au bit près.

## Vulkan

Le graphe ONNX est abaissé en shaders GLSL (`src/lower`) : convolutions directes, Winograd et matrices
coopératives (FP16 ; INT8 par tuiles ou produits dot4 pour un graphe Q/DQ INT8, le cran Performance de SPAN ; les
produits dot4 sur essai seulement, `--vk-int8-dot4`, jamais mesurés sur une carte sans matrices ; le VkDevice du
lecteur demande `shaderIntegerDotProduct` à libplacebo là où le pilote l'a),
choisies au chargement par les tables pré-réglées de la famille de la carte (`tune/presets.h`, tirées
par `tools/vk/presets_from_cache.py` des caches de `tools/vk/presets/`), vérifiées contre le noyau direct puis par
la porte de bout en bout. Rien ne se mesure au chargement, table ou non : une couche que ni le cache ni la table
ne connaissent prend les rangs de la voisine (Ampere et Blackwell : Ada ; RDNA 3 et 4 : RDNA 2), puis le choix
déduit de la famille (`tune/deduced.h`, déduit et non mesuré : le premier candidat matriciel sur une carte à
matrices coopératives ; sans elles, Winograd en fp16 empaqueté pour les conv 3 × 3 comme ncnn, puis le direct
empaqueté à deux pixels). Mesurer chaque couche coûtait des minutes par réseau et, à 1080p, plus de 20 Go de
mémoire vive (chaque variante sondée gardait sa sortie entière, rendue depuis). La table Ada (50 couches à 1080p :
SPAN Balanced, DistilDRBA, TemporalFix s1) vient du cache de la RTX 4070 Ti de Tatoub. `kirari --vk-autotune`
mesure, tables écartées ; le journal dit au démarrage quelle table sert. « Check the kernels » décochée
(`--no-kernel-check`), ni la vérification des couches ni la porte ne jouent, et seules les variantes aux sommes en
float restent candidates, puisque plus rien ne juge une perte de précision (artefacts à part). À l'ouverture, le backend retire
de son cache les artefacts d'un autre format, ou de cette carte sous une autre version de son pilote ou un autre
abaissement, que plus rien ne relit (`purge_stale_artifacts`, `net/build.h`). La garde de release refuse une étiquette stable dont les tables sont
d'une version d'abaissement antérieure. GMFSS (ses deux graphes entiers, splats par nos shaders) et TemporalFix
(fondu par morceaux, `nets/tfix/fused_engine.h`, le graphe à cache de l'encodeur en secours) y tournent aussi. Le
FP8 est retiré partout : un ONNX à Q/DQ FP8 est refusé à la lecture.

- **`--vk-float-twins`** (essai, 22 décembre) : les réglages proposés seulement en fp16 empaqueté (plusieurs
  pixels, sous-groupe exigé, découpe de K) le sont aussi en sommes float, que la porte stricte de RIFE et
  DistilDRBA garde (`net/conv_float_twins.h`) ; à juger par ABBA de DistilDRBA 720p sur une RX 6500 (22 i/s
  depuis la porte stricte, 50 avant).
- **`--vk-coopmat-m8`** (essai, 31 mars 2027) : la variante `coopmat_m8` (tuiles 8 × 16 × 16 des XMX d'Intel
  Xe2 sous ANV, `net/conv_m8.h`) n'est plus proposée par défaut : elle n'a jamais tourné sur une B580 ni un
  Lunar Lake. À juger par la parité puis un ABBA SPAN 1080p sur l'une des deux ; sans mesure à la date, elle
  se supprime.
- **`--vk-weights-columns`** (essai, 31 décembre) : sur RDNA 3 et 4, les poids des variantes coopmat et `cN_wino`
  rangés en colonnes dans chaque tuile 16 × 16 (`matrix_weights_columns`, `B_COLS`) ; même sortie au bit près.
  Compilé par ACO (Mesa 25.2.8, appareils RADV nuls), non mesuré : `c64_wino` 2 × 2 à porte sur gfx1152 passe de
  1 664 lectures de 2 o et 3 586 instructions vectorielles à 208 lectures de 16 o et 2 333 pour 224 WMMA (2 × 4 :
  256 → 160 VGPR, 4 → 6 vagues) ; `coopmat` de 551 à 288 par étape. À juger par ABBA de SPAN et DistilDRBA sur la
  Radeon 860M, cache d'autotune vidé. Sur RDNA 3, les réglages `cN_wino` à plus de deux tuiles de sortie par
  sous-groupe ne sont plus proposés (1 116 et 211 VGPR déversés à 64 et 48 canaux).
- **Recettes de l'abaissement** (essais, 31 janvier 2027 ; inventaire des recettes du natif CUDA, C2, C3, C8),
  éteints par défaut, chacun sur matrices coopératives seulement, artefacts et cache de l'autotuner à part (clé
  suffixée), table de la famille gardée : l'essai remplace le rang de la table ou le choix déduit par sa variante
  (`tune/deduced.h`, `trial_choice`), que la vérification de la couche et la porte jugent comme le reste.
  **`--vk-tile-weights`** (C3) : le jumeau « _tb » d'un `coopmat` (poids par tuiles de 16 × 16, `fddc5ad4c`),
  même sortie au bit près ; banc Slang : C64 0,99 → 0,58 ms. **`--vk-wino-cn`** (C2) : `cN_wino` d'abord pour
  chaque 3 × 3 de C → C, et ses formes d'essai : 96 canaux (la queue de DistilDRBA, `nets/drba/tail.cuh` sous
  CUDA : 0,85 → 0,70 ms) et les sommes en float (`c<C>_wino_f32`, 16 à 96 canaux), que la porte stricte de
  RIFE, DistilDRBA et TemporalFix garde. **`--vk-store16`** (C8) : l'épilogue de `coopmat` par la mémoire
  partagée (sommes float16, PRelu, porte, tuiles incomplètes) écrit huit canaux d'un coup, même sortie au bit
  près (−7 % mesuré sur `c64_wino`). Non mesurés : à juger par ABBA de SPAN b8f64 et b5f48 1080p → 4K et de
  DistilDRBA 1080p sur la RTX 4070 Ti, Vulkan forcé, avec et sans chaque essai ; ce qui gagne devient le défaut
  (puis les tables se relèvent).
- **`KIRARI_AB_VK_F16P_FLUSH=16|32|64`** (variable de banc, 31 décembre ; plus de bit d'essai libre) : le direct
  en fp16 empaqueté vide ses sommes vers le float tous les N canaux au lieu de 8 (un accident du chemin `uvec4`, l'en-tête disait 16) ; la boucle d'une prise de 64
  canaux passe sur RDNA 2 de 896 instructions à 704, 608 et 560 (ACO, navi24). Précision jugée par la porte de
  l'autotuner et celle de bout en bout ; à juger par ABBA de SPAN Équilibre 720p sur une RX 6500 XT (DistilDRBA,
  en porte stricte, n'emploie jamais `direct_f16p`).

Mesuré sur RTX 4070 Ti en 1080p (décembre 2026), CUDA entre parenthèses : SPAN b8f64 15,8 ms (natif 8,3 ms) ;
RIFE 4.25 10,9 ms la paire (natif 3,8 ms) ; fenêtre TemporalFix pleine taille 15,8 ms, peut-être d'avant sa
version fondue sous Vulkan, à refaire (natif 6,1 ms au plancher, 8,6 ms en médiane sous charge ; les 7,1 ms
d'avant dataient de ses convolutions sous TensorRT, recette non notée). Jamais essayé sur une vraie carte AMD ou
Intel. Le chantier « Vulkan au niveau du natif » est le point 3 du plan (`a-faire-1-0.md`).

## Essais de l'ordonnancement

Une ligne par essai, au registre `src/app/play/player/trial_options.h` ; mêmes images au bit près, seul l'ordre
sur l'appareil change. Sans `--lanes`, toute la chaîne passe par une seule file CUDA.

- `--span-early` (31 décembre 2026) : SPAN de b part à l'arrivée de la paire, avant ce que la suivante enfile
  (sous DistilDRBA, la fenêtre de TemporalFix de c, 8,7 ms) ; le grade avant le warp suit sur la voie du warp.
  Sur une voie, SPAN part seulement pendant l'attente d'un emplacement.
- `--interpolate-first` (31 décembre 2026, CUDA) : la file de l'interpolation devant celle de
  l'agrandissement, puisque le warp après SPAN sort six images sur sept ; sans effet sans `--lanes`.

## Essais des noyaux de TemporalFix (CUDA)

Mêmes images au bit près, éteints par défaut ; le journal du chargement de la fenêtre les nomme. Tests
`[tfix_trials]` de `kirari_backend_cuda_tests`, dans `ctest -L parite`.

- `--tfix-tile48` (31 décembre 2026) : les six couches à 48 sorties (la conv. de pas 2 du bloc 0 ; la conv. de
  pas 2 et les quatre résiduelles du bloc 2) prennent la tuile de 48 canaux de `conv_kernel` (celle de la queue
  de DistilDRBA) au lieu de trois tuiles de 16 qui relisaient chacune l'entrée ; 0,1 à 0,2 ms par fenêtre
  attendus [déduit]. Le décompte de six est mesuré (RTX 4070 Ti) ; le test en attendait cinq.
- `--tfix-conf-fused` (31 décembre 2026) : le flot du bloc 2 rangé à part (4 octets par point au lieu d'un
  point de 64 lu par `conf_kernel` et `blend_kernel`), l'entrée de la tête au pas de 24 (la tête refait le
  temps et les zéros, 149 Mo au lieu de 199 en pleine taille 1080p), le flou de `conf_kernel` lu par paires ;
  0,3 à 0,5 ms par fenêtre attendus [déduit]. Les 12 collectes de l'image déplacée restent : les images sont
  en plans, une collecte par canal.

## Essais des noyaux CUDA

Une ligne par essai, au registre `src/app/play/player/trial_options.h`, éteints par défaut, à juger au
31 décembre 2026 sur la RTX 4070 Ti.

- `--span-l2-discard` (`kTrialSpanL2Discard`, `kirari_span_fp8_run --l2-discard`) : après la porte de chaque
  bloc, `discard.global.L2` sur les lignes de T1, T2 et de l'entrée X que plus rien ne lit
  (`nets/span/band_plan.h`, `l2_discard.cuh`), au lieu de leur réécriture en mémoire à l'éviction (1,23 Go par
  image selon le modèle du L2, gain déduit de 0,5 à 1,5 ms). Image entière en bandes seulement, sm 8.0 et plus ;
  même sortie au bit près. Mesure : `ncu --metrics dram__bytes_write.sum` sur `vertical::convolution`, puis
  ABBA du banc et de la lecture.
- `KIRARI_AB_WARP_PAN_ONCE=1` (variable de banc, `kTrialEnv`, lue à la création du backend CUDA) : `pan_global`
  une fois par paire, gardé tant que ni a ni b n'est réécrite, au lieu d'une fois par warp (31,7 µs sur un SM
  chacun) ; même estimation. Lancement : `KIRARI_AB_WARP_PAN_ONCE=1 kirari --debug …`.
- `KIRARI_AB_ORDERED_REDUCTIONS=1` (variable de banc, même lecture) : les sommes de `pair_diff` et de
  `frame_stats` en deux passes à ordre fixe (`io/ordered_sum.cuh`), pour une lecture rejouable au bit près ;
  elles bougent d'un arrondi (relatif ~1e-16 pour la paire, ~1e-7 pour l'analyse du grade).

Le balayage des bandes (queues de vague, 990 blocs pour 180 places à 128 lignes) se fait au banc :
`kirari_span_fp8_run --fp16 --winograd-unrolled --bench 200 --band N` (`--winograd-unrolled` : la forme du
lecteur, que `--winograd-vertical` ne prend pas).

## Livraison

Le module CUDA est dans l'archive Linux et Windows (`package-linux.sh`, `package-windows.ps1`), à côté de
`kirari_backend_vulkan`, et se reconstruit à chaque release : cudart lié en statique (redistribuable selon le
CUDA EULA, annexe A), `libcuda`/`nvcuda.dll` du pilote, aucun fichier de NVIDIA. `check-production-package.py` et
`windows/cuda-imports.ps1` le vérifient (aucun import NVIDIA hors `nvcuda.dll`). Kit de construction :
`tools/deps/linux-cuda.sh`, `tools/deps/windows-cuda.ps1`. Pilote NVIDIA 580.65 (Linux) ou 580.88 (Windows) au
moins, le minimum de CUDA 13.

## Retirés

- **TensorRT** (ADR 0018) : moteurs construits au premier lancement, paquets `trt-*` téléchargés, empreinte du
  module, `engines.lock` et index `engines-nvidia.lock`, fichiers `nvidia-vendor`, `trt-package.yml` et la tâche
  `nvidia` de la veille, le partage natif/TensorRT par morceau, SPAN INT8 et FP8 de TensorRT, la case
  « Toujours utiliser CUDA natif » (#1290). Les mesures passées sous TensorRT restent des mesures.
- **MIGraphX, OpenVINO, Windows ML** (0.10.0) : aucune mesure ne les montrait devant Vulkan. Core ML, HIP, Slang,
  Triton et ZML restent sur les branches `dev/*`. Un ancien `settings.toml` qui les avait choisis passe à Vulkan
  sans bruit. N'en rebrancher un qu'après une mesure face à Vulkan sur la carte visée.
