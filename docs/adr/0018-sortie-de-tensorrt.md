# 0018 — Sortie de TensorRT

Statut : acceptée, mise en œuvre (4 décembre 2026) : étapes 1 et 3 à 10 faites, suivi dans
`a-faire-1-0.md` ; écarts ci-dessous. Amende l'ADR 0017 : §1 (`kernels` sert aussi au verdict du lecteur), §2
(`gpu/nvidia/trt` disparaît), §3 (« Moteur par architecture » et « Verdict »), §7 (workflows) et la conséquence
« les autres générations gardent TensorRT ». Sources : `docs/a-faire-1-0.md` point 3 bis, inventaire et étude
« Réglage automatique » du 4 décembre (hors dépôt, `cuda-seul/`). Lecture du code à `d69e853e7`, sans GPU.

## Contexte

Le mode « Toujours utiliser CUDA natif » (`video.always_native_cuda`, `ExperimentalSettings::rife_cuda_direct`)
fait déjà RIFE, DistilDRBA (toutes tailles, #1133), GMFSS et TemporalFix sans moteur TensorRT. Hors de ce mode,
chaque mélange natif est validé au chargement contre un moteur TensorRT construit (`verdict/rife_native_trial.cpp`,
`verdict/gmfss_trial.cpp`, `nets/tfix/tfix_fused_native.cpp`) : c'est ce qui impose TensorRT, son paquet, son
téléchargement, sa construction au premier lancement et quatre workflows. SPAN natif ne tourne que sur sm 8.9 et
12.0 (`kirari_span_kernel_target`, `src/gpu/nvidia/CMakeLists.txt`) ; ArtCNN et SPAN INT8 n'ont pas de chemin
natif.

Décisions de Tatoub, prises comme données : CUDA natif seul sur NVIDIA, Vulkan en secours ; un noyau natif qui
rate sur une carte est un bug, pas une raison de garder TensorRT ; le mode direct devient le seul ; parité contre
des références float exactes, image entière à sa taille, une fois par carte, pilote et version, coupable par une
option ; SPAN INT8 retiré sous TensorRT (revu plus bas : il revient sous Vulkan) ; le natif bat TensorRT partout (petits blocs de RIFE ; DistilDRBA 720p,
1,0–1,1 ms contre 0,8) ; ArtCNN natif ; SPAN natif sur Turing (mesuré) et Ampere (déduit) ; le menu dit
« Backend » (« Moteur »), choix « CUDA (NVIDIA) » et « Vulkan » ; le travail NVIDIA d'abord, le retrait du paquet en
dernier.

## Décision

### 1. Forme du dépôt

**Nom.** `EngineId::TensorRt` devient `EngineId::Cuda` (`src/core/engines.h`, 141 occurrences dans 28 fichiers,
tests compris), `caps.name` passe de `"tensorrt"` à `"cuda"` (`tensorrt_backend.cpp:405` ; 20 comparaisons dans
`src/app`), le module `kirari_backend_tensorrt` devient `kirari_backend_cuda` (18 fichiers le nomment : CMake,
`ci.yml`, `package-linux.sh`, `pr_bench.sh`, tests), `tensorrt_backend.*` devient `backend.*` comme le prévoit
l'ADR 0017 §2, `tests/unit/backend_tensorrt` devient `tests/unit/backend_cuda`, le canal de journal `tensorrt`
devient `cuda`. `kBackendAbi` monte.

**Relecture des anciens fichiers.** `settings.toml` lit déjà `"cuda"` comme TensorRT (`settings_engine`,
`src/core/settings.cpp:67`). On inverse : `"tensorrt"` se lit comme `EngineId::Cuda`, on écrit `"cuda"`. Une
version d'avant qui relit `"cuda"` le prend pour son TensorRT : un retour en arrière garde le choix. Le cas
« les anciens moteurs migrent » de `tests/unit/core/settings_test.cpp` reçoit `"tensorrt"` et vérifie `Cuda` à la
lecture et `"cuda"` à l'écriture. `calibration.toml` et le banc Auto mesurés sous TensorRT (`engine = "tensorrt"`,
`machine_calibration.cpp:437`, `auto_bench.cpp:102`) ne valent plus pour le natif : ils comptent comme « autre
moteur » et l'Auto garde son estimation, avec le texte qui existe déjà. Au premier lancement, la purge de
`data_dirs.cpp` retire `<données>/backends/tensorrt/` et le cache des moteurs TensorRT, avec une ligne de journal.

**Ce qui quitte `src/gpu/nvidia`.** `trt/` entier ; les fichiers qui incluent `NvInfer` (`nets/{rife,drba,gmfss}/engine.*`,
`nets/gmfss/pair_engine.cpp`, `nets/gmfss/backend_fused.cpp`, `nets/tfix/tfix_fused_engine.*`,
`nets/tfix/tensorrt_tfix_fused.cpp`, le chemin TensorRT de `nets/span/backend.cpp`, `verdict/gmfss_trial.cpp`) ;
`nets/drba/guard.cpp` (empreintes de plans TensorRT) ; les essais qui comparent à TensorRT
(`verdict/rife_native_trial.*`, `verdict/gmfss_{fused,pair}_trial.cpp`, les fenêtres d'essai de
`nets/tfix/tfix_fused_native.cpp`) ; le choix du mélange par morceau (`nets/rife/mix_choice.*`, `nets/gmfss/mix.*`,
modules `cuda_rife_mix` et `cuda_native_mix`) ; les clés d'Artifact des moteurs fusionnés (`verdict/keys.*`, module
`cuda_fused_keys`). `sched/tensorrt_lanes.cpp` devient `sched/lanes.cpp`, `kernels/warp/tensorrt_warp.cpp` devient
`kernels/warp/warp_ops.cpp` : ils ne parlent qu'à CUDA. Dans le CMake : `kirari::dep::tensorrt`, l'empreinte de
trtexec, `KIRARI_TRTEXEC*`, `kirari_tensorrt_local_assets`, `KIRARI_TENSORRT_ROOT` ; dans
`tools/release/versions.env`, les lignes `TENSORRT_*`.

**Verdict.** Un seul mécanisme dans `verdict/` : chaque réseau chargé passe une image entière à la taille de
lecture et se compare à sa référence en double de `src/kernels` (`kernels/ref`), ou à une référence GPU en float
exact (sommes f32, sans Winograd ni FP16) là où le processeur dépasse le budget. Le verdict se garde sous la clé
carte × pilote × version des noyaux × forme, comme `verdict/rife_native_verdict.h` le fait déjà. Le verdict tourne sur un fil à part
pendant que la lecture a commencé : le natif sert tout de suite, et un refus bascule le réseau sur Vulkan, le dit
au journal et à l'écran. La référence couvre l'image entière (choix de Tatoub :
la vérification doit être exacte, puisqu'une option la coupe) ; une référence par fenêtres n'entre que mesurée et
soumise à Tatoub. L'option qui le coupe est `--no-kernel-check` (ligne de commande)
et une case de l'onglet Backend en Avancé, allumé par défaut. `verdict/span_fp8_check.cpp` (dérivation FP8 chronométrée contre
TensorRT) prend le SPAN FP16 natif comme temps de référence.

**`src/prepare` : dissous.** Il fait aujourd'hui quatre choses sans rapport (90 fichiers, 10 200 lignes de `.cpp`) :

| Rôle | Fichiers | Sort |
|---|---|---|
| construire un moteur TensorRT | `builder`, `trtexec_command`, `trtexec_progress`, `trt_build_args`, `cache`, `cache_io`, `cache_purge`, `identity`, `key_lock` (pour le cache), `prebuilt_plan`, `drba4k_prewarm`, `certified_115_identity`, `gmfss_fusion_certified`, `model_source` (contrôle avant construction) | supprimés |
| découper et réécrire un ONNX | `onnx_scan`, `onnx_split`, `onnx_dims`, `onnx_frames`, `onnx_outputs`, `onnx_cache`, `onnx_build`, `protobuf_fields`, `split_index`, `rife_split`, `drba_split`, `tfix_split`, `derived_files` | vers `lower/onnx/`, à côté de `lower/onnx_reader` et `lower/protobuf` qui font déjà la lecture ; Vulkan (`gpu/vulkan/backend`) et `app/play/engines` s'en servent |
| couper un graphe pour TensorRT | `gmfss_pair_split`, `gmfss_fused` (IFNet et GMFlow extraits « que TensorRT construit ») | supprimés une fois IFNet et GMFlow natifs en direct ; à vérifier au retrait |
| lire les poids pour les noyaux natifs | `rife_native`, `gmfss_native`, `gmfss_pair_native`, `gmfss_grid`, `gmfss_pair_grid`, `gmflow_*` | vers `gpu/nvidia/nets/<réseau>/`, leur seul lecteur, ou `lower/` quand Vulkan en a l'usage |
| utilitaires | `sha256`, `utf8`, `process*`, `key_lock`, `log.h` | vers `core` : `sha256` rejoint `core/sha256_blocks.h`, `utf8` rejoint `core/utf8_path.h` (doublons), `process` (banc, mises à jour, tests e2e) et `key_lock` (reprise de lecture) vers `core_os` |

Raisons : réduit, `prepare` ne garderait que des découpes ONNX que `lower/` sait déjà lire, et son nom ne dirait
plus rien ; trois de ses utilitaires doublent `core` ; ses lecteurs de poids n'ont qu'un client chacun. Le module
disparaît du CMake, du graphe de `check-module-graph.py` et de l'empreinte. La dissolution est une suite de
déplacements, témoin identique au bit (étape 9).

**`trial_options.h`.** Partent : `--no-span-native`, `--no-rife-native`, `--no-gmfss-native`, `--no-tfix-native`
(repli sur TensorRT), `--no-rife-hwc8` (E/S des blocs TensorRT, `gpu::kTrialRifeHwc8`), `--trt-cache-only`,
`experimental.drba_native_tail` et `KIRARI_AB_DRBA_NATIVE_TAIL` (queue native dans la voie mixte, qui disparaît).
Les bits libérés de `gpu/backend.h` restent réservés, comme les précédents. Restent, à leur date : les essais SPAN
FP8 (`--span-native-edges`, `--span-fp8-native-blocks` : natif contre natif), RIFE (`--rife-encode-all`,
`--rife-at-slot`, `--rife-warm`, tous trois retirés depuis par la décision Q8 de `decisions.md`) et `--no-gmfss-feature-reuse`.

### 2. Livraison

**Ce que lie le module natif.** Sans TensorRT, `kirari_backend_tensorrt` (`src/gpu/nvidia/CMakeLists.txt`) lie
`kirari::dep::cudart` = `CUDA::cudart_static` (`cmake/Dependencies.cmake:47`), `CUDA::cuda_driver` (`libcuda`,
fourni par le pilote, jamais livré), les en-têtes CUTLASS (`third_party/cutlass`, BSD-3) et NVTX3 (en-têtes seuls),
plus notre code : `gpu`, `core`, `core_log`, `kernels`, `gpu_span_fp8`, `prepare` (dissous, §1) et spdlog
statique. Aucun appel à cuBLAS, cuDNN, nvrtc, NPP ni nvJPEG dans `src` ; seuls les fichiers TensorRT incluent
`NvInfer`. `CUDA_NVRTC_VERSION` de `versions.env` ne sert à rien aujourd'hui (la compilation à la volée de
l'ADR 0017 §9 n'est pas faite).

**Licence.** Le CUDA EULA (édition 13.4, mise à jour du 26 janvier 2026,
<https://docs.nvidia.com/cuda/pdf/EULA.pdf>) permet, § 1.1.1 et 1.1.2, de distribuer les parties redistribuables
« incorporées sous forme de code objet » dans une application qui a « une fonction supplémentaire substantielle »,
que seule l'application utilise, sous des conditions compatibles avec l'accord. L'annexe A cite pour le CUDA
Runtime `libcudart_static.a` (Linux) et `cudart_static.lib` (Windows). Notre module y répond, et c'est déjà le cas
aujourd'hui : le paquet `trt-*` livre ce même module, cudart compris. À revérifier sur le texte du kit 13.5
épinglé, et la notice BSD-3 de CUTLASS entre dans les licences livrées. La règle « aucun fichier de NVIDIA dans
nos archives » tient : un code objet lié n'est pas un fichier de NVIDIA.

**Le module entre dans nos archives.** Plus de téléchargement, d'`engines.lock` de moteur, d'`engines-nvidia.lock`
ni de release `trt-*`. L'archive grossit du binaire de cinq architectures (`75;86;89;120` réelles, 120 virtuelle) :
taille à mesurer à l'étape 7. Le module se reconstruit à chaque release : la règle « toute modification de
`src/core`, `src/gpu`, `src/kernels` ou `src/prepare` demande un nouveau paquet » disparaît de GUIDE.md.

Partent du dépôt :

- `tools/release` : `trt-package.sh`, `trt-fingerprint.sh`, `attach-nvidia-linux.sh`, `attach-nvidia-windows.ps1`,
  `nvidia-index.sh`, `check-nvidia-index.sh`, `check-engine-archive.{py,sh}`, `check-vendor.py`, `vendor-index.py`,
  `vendor_range.py`, `test_vendor_builder.py`, `nvidia-vendor/`, `preflight/` (Docker du paquet NVIDIA),
  `make_prebuilt_bundle.py`, `test_prebuilt_bundle.py` ; les lignes `TENSORRT_*` de `versions.env` ;
  `tools/deps/linux-tensorrt.sh` et `windows-tensorrt.ps1` deviennent `linux-cuda.sh` et `windows-cuda.ps1` (kit
  CUDA seul) ;
- `src/app/play/engines` : `engine_install`, `engine_downloads`, `engine_online`, `release_refresh`,
  `engine_vendor`, `engine_vendor_deb`, `engine_versions`, `engine_retry`, `engine_tools`, `engine_space`,
  `engine_build`, `prebuilt_bundle`, `span_int8`, et leurs tests ; `core/model_index` perd ses entrées de moteur ;
- `docs/signature-des-releases.md` perd les paquets `trt-*`, leur immuabilité, l'index signé `engines-nvidia.lock`
  et la tâche `nvidia` de la veille ; la signature du manifeste des mises à jour reste.

### 3. Interface et réglages

| Ce qui change | Où | Sort |
|---|---|---|
| page Vidéo > « Engines » (« Moteurs ») | `kPages`, `settings_panel.cpp:50` | devient « Backend » (« Moteur ») |
| liste « Backend » | `settings_engines.cpp:145` | deux choix, « CUDA (NVIDIA) » et « Vulkan » ; « Backend » se traduit « Moteur » (aujourd'hui « Moteur de calcul », `i18n_fr_menu.cpp:198`) ; l'infobulle qui parle de construction TensorRT est réécrite |
| « Always use native CUDA » | `settings_engines.cpp:161` ; clé `video.always_native_cuda` | retirés |
| « Install folder » | `settings_engines.cpp:73` ; clé `video.engines_dir` | retirés |
| « Install more engines… », écran des moteurs | `settings_engines.cpp:172`, `ui/engine_screen.cpp` | retirés |
| « Built engines » et « No engine built yet. » | `settings_engines.cpp:184` | retirés : la liste ne lisait que les journaux de trtexec (`*.build.log`), jamais les plans Vulkan |
| barre et écran de construction (« Building a compute engine… », « Serializing the engine », « Engine built », « Waiting for another build of this engine », « Engine build cancelled… ») | `engine_build`, `ui/build_history`, écran de chargement | retirés |
| messages d'installation (« TensorRT is not installed… », « TensorRT needs the NVIDIA driver… », « downloading the engine archive ») | `ui/`, `engines/` | retirés ou réécrits pour CUDA |
| « · Direct CUDA » dans la chaîne affichée | `chain_setup.cpp:75` | retiré (seul mode) |
| « GMFSS with Always use native CUDA only » | menu d'interpolation | retiré |
| SPAN INT8 de TensorRT et les variantes ONNX `-fp8-` (Q/DQ), `-fp32-` | `engines/span_int8.*`, `chain_choices.cpp` | retirés (#1254) ; le cran Performance de SPAN devient l'INT8 Q/DQ `-int8-` sous Vulkan seul (#1256, réponse 5) |
| cran Performance de l'interpolation, absent du menu (clé cachée `interpolation.precision`, `motion_precision` de `chain_settings.h` ; `*_fp8.onnx`, `sibling_tiers`, `caps.fp8` ; note DistilDRBA « les moteurs fusionnés demandent la précision Équilibre ») | `chain/plan/model_choice.cpp`, `chain_choices.cpp` | retiré (#1241), puis le réglage entier (`motion_precision`, cran Qualité compris : aucun graphe « _fp32 » n'a été livré non plus) ; la clé devient inconnue, ignorée : aucun RIFE FP8 n'a jamais été livré (écarté par `tools/fp8/build_interp_fp8.sh`), et les DistilDRBA FP8 facultatifs, jamais téléchargés, sont plus lents que le DistilDRBA fusionné ; partent aussi `tools/fp8/` (interpolation) et `tools/release/publier-modeles-fp8.sh` |
| écran « Moteur » de l'assistant | `WizardStep::Engines`, `ui/wizard.h` | retiré : CUDA est choisi seul sur une carte qui le prend, Vulkan ailleurs ; `kWizardSteps` passe à 4, et un `first_run_step` plus haut reprend au dernier écran (règle déjà écrite dans `wizard.h`) |

Chaque texte retiré quitte son entrée de `i18n_fr_*.cpp` (`i18n_fr_menu`, `i18n_fr_settings`, `i18n_fr_system` et
les autres qui les portent), et `i18n_test.cpp` le vérifie.

**Compatibilité de `play.toml`.** Les clés retirées (`video.always_native_cuda`, `video.engines_dir`,
`experimental.drba_native_tail`) deviennent inconnues : la lecture les ignore, comme toute clé inconnue. Le
fichier reste en version 2. Un test de `tests/unit/app/settings_persist_test.cpp` relit un `play.toml` v2 écrit par
la version d'avant (`always_native_cuda = false`, `engines_dir` posé, `drba_native_tail = false`,
`interpolation.precision = "performance"`) : lecture sans refus, réglages connus intacts, la clé du cran
d'interpolation ignorée.

### 4. Étapes

Chaque étape se fusionne seule, le lecteur jouant à chaque fois ; le témoin de l'ADR 0017 §7 (nsys, quatre chaînes,
`tools/bench/clips.toml`) se rejoue à la fin de chacune. Mesures en `linux-release`, RTX 4070 Ti, et RTX 2070 Super
là où c'est dit.

| # | Étape | Mesure |
|---|---|---|
| 1 | Verdict contre `src/kernels` (§1), image entière, cache, `--no-kernel-check` ; TensorRT encore présent, mais plus comme oracle | durée du verdict à froid par réseau et par taille ; au-delà de 2 s par chaîne (ADR 0017 §3), référence GPU float ; parité `ctest -L parite` |
| 2 | Petits blocs de RIFE plus rapides en natif ; DistilDRBA 720p garde son natif tel quel (1,0–1,1 ms contre 0,8 : 0,2 à 0,3 ms sur un étage de quelques ms, pas un chantier) | `trt_abba.py`, trois séries ABBA, natif au moins égal à TensorRT par passe |
| 3 | ArtCNN natif | parité, ABBA contre TensorRT et contre Vulkan |
| 4 | SPAN natif sur Ampere : fait sans mesure (cible `86-real` du FP16, actif pour que d'autres cartes l'essaient). Turing (`mma` m16n8k8, sans `cp.async`) vient juste après les étapes 2 et 3, mais ne bloque pas la sortie : en attendant son natif, il passe par Vulkan (choix de Tatoub) ; la variante amende « pas de variante RTX 20 sans `cp.async` » de l'ADR 0017 §3. SPAN FP16 natif allumé sous Windows (`package-windows.ps1` le laisse éteint, faute de qualification sous MSVC) | 2070 Super : parité, ABBA contre TensorRT ; Ampere déduit, compilé en CI ; Windows : parité et ABBA sur la 4070 Ti |
| 5 | Le mode direct devient le défaut sur toutes les générations (`always_native_cuda` est éteint par défaut aujourd'hui, et TensorRT construit alors les six morceaux de RIFE même là où le natif les remplace) ; un refus va à Vulkan, plus à TensorRT ; le secours TensorRT de TemporalFix en mode direct (`chain_temporal.cpp`) part ; SPAN INT8 retiré | témoin ; temps du premier lancement ; 2070 Super |
| 6 | Module sans TensorRT : code du §1 retiré, essais du registre retirés, plus de lien à `nvinfer` ; le module voyage encore par le canal `trt-*` existant, sans fichier NVIDIA à télécharger | le module se charge sans TensorRT installé ; témoin |
| 7 | Livraison : module dans les archives Linux et Windows, retrait du téléchargement, de l'écran des moteurs, de l'assistant « Moteur », des workflows et outils du §2 et du §5 ; une préversion pour le vérifier | taille des archives ; durée des releases ; installation neuve et mise à jour depuis la version d'avant (purge, relecture de `settings.toml`) |
| 8 | Renommage du §1, mécanique | témoin identique au bit |
| 9 | Dissolution de `src/prepare`, déplacements seuls | témoin identique au bit ; `check-module-graph.py` |
| 10 | Documents : `moteurs.md` réécrit, GUIDE.md, `signature-des-releases.md`, `a-faire-1-0.md`, statut de cette ADR | — |

Les étapes 1 à 4 sont le travail NVIDIA, d'abord ; 6 et 7, le retrait, en dernier. L'étape 6 précède la 7 parce
qu'un module lié à `nvinfer` ne se charge pas sans TensorRT installé. Le renommage vient après le retrait pour ne
pas renommer du code qui part.

### 5. CI et releases

Durées relevées sur les lancements de ci.yml et release.yml du 26 novembre au 3 décembre 2026 (`gh run view`).

**ci.yml.** Ses parties restent `coeur`, `lecteur_linux`, `windows` et `cuda` ; seule `cuda` change.

| Tâche | Aujourd'hui | Après |
|---|---|---|
| `cuda`, « Lecteur Linux (CUDA et TensorRT) » | 15 à 41 min (22 en médiane), dont 24 min de construction de `linux-prefix-cuda` ; « Place sur le disque » (55 s, pour la roue TensorRT de près de 4 Go) et « CUDA et TensorRT » (30 s) | « Lecteur Linux (CUDA) » : kit CUDA seul (`linux-cuda.sh`), plus de nettoyage du disque, plus de sources TensorRT ni de `prepare` à compiler ; reste une tâche à part, parallèle à `lavapipe` (nvcc pour cinq architectures y est le plus long) ; clang-tidy du backend gardé |
| `windows-cuda`, « Windows (CUDA et TensorRT, MSVC) » | 10 à 43 min (13 en médiane) : « CUDA et TensorRT » 76 s, construction 7 min, puis le module avec CUTLASS 6 min | « Windows (CUDA, MSVC) » : kit CUDA seul ; une seule construction, le module avec CUTLASS étant celui qui part dans l'archive |
| caches | `ccache-player-cuda-*`, `sccache-windows-cuda-*` | gardés, renommés avec la tâche |

Le gain en CI est faible : environ 2 min par lancement (téléchargements et nettoyage), plus la compilation de
`trt/`, des moteurs et de la part TensorRT de `prepare` (déduit, non mesuré). La tâche ne fusionne pas avec
`lavapipe` ni `windows` : l'ajouter en série allongerait le lancement de 15 à 25 min.

**Releases.** Le gain est là : les paquets TensorRT sont sur le chemin critique.

| Workflow | Aujourd'hui | Après |
|---|---|---|
| `trt-package.yml` | 11 à 30 min, appelé par `release-linux.yml` avant le paquet du lecteur ; groupe `trt-package-linux` | supprimé |
| `release-linux.yml` | job `tensorrt` (16 à 23 min) puis `package` (9 à 15 min) en série ; étape « Index TensorRT » | un seul job `package` qui construit le lecteur et le module (`KIRARI_WITH_CUDA=ON`), même ccache ; plus d'index ni de vérification `check-vendor.py --lock-only` |
| `release-windows.yml` | `trt-check`, puis `tensorrt` (16 à 57 min, groupe `trt-package-windows`, cache `sccache-release-windows-trt-*`, entrées `tensorrt` et `span_fp16`) avant `package` (15 à 61 min) | un seul job `package` avec le kit CUDA ; `trt-check`, `tensorrt`, leurs entrées, leur cache et leur groupe partent |
| `release.yml` | « Linux et Windows en parallèle, chacun avec son paquet TensorRT » ; publication de `engines-nvidia.lock` et de sa signature | plus de paquet ni d'index NVIDIA ; `check-release.sh` et `check-built-sums.sh` gardent les archives du lecteur |
| `release-rapide.yml` | « paquets TensorRT construits et publiés s'ils manquent » | ce passage part |
| `release-guard.yml` | dérogation aux tests matériels comparée par l'empreinte TensorRT (`hardware-waiver.sh`) | la dérogation compare `git diff` de la préversion de référence sur la liste `judged` de `hardware-waiver.sh` (noyaux, backends, `src/onnx`, `src/media`, `src/chain`, construction et modèles ; vide exigé) ; nouvelle garde des tables (ci-dessous) |
| `veille.yml` | tâche `nvidia` (mercredi 05:43, roues de pypi.nvidia.com) | supprimée avec son horaire ; `dependances` suit `CUDA_*` de `versions.env`, plus `TENSORRT_*` |
| `release-macos.yml`, `ci-image.yml`, `qualite.yml`, `rules.yml` | — | inchangés (`check-release-scripts.sh` perd les scripts retirés) |

Chemin critique d'une release, d'après ces durées : Linux de 25–38 min à environ 10–20 min (le paquet plus la
compilation du module, à mesurer) ; Windows de 31–118 min à 15–70 min environ. Le module se construit dans le job
du paquet : il doit entrer dans la même archive, et un job à part que le paquet attendrait remettrait la série.

**Secrets.** Aucun ne sert qu'à TensorRT : `AJP_RELEASE_TOKEN` publie toujours les releases, `AJP_UPDATE_KEY`
signe le manifeste des mises à jour, `AJP_AZURE_*` le code Windows. L'acceptation de la licence TensorRT à la
poussée d'une étiquette (`release-windows.yml`, en-tête) ne vaut plus que pour le kit CUDA.

**Garde des tables Vulkan.** `release-guard.yml` refuse une étiquette **stable** (ni `-beta` ni `-rc`) quand une
table de `tune/presets.cpp` porte une version d'abaissement inférieure à `kLoweringVersion`
(`gpu/vulkan/backend/net/lower.h`) ou une autre version des candidats que celle du code. Un script de
`tools/release` lit les deux, sans appareil. Une table vide compte comme jamais mesurée. Une préversion passe sans ce
contrôle, et la Release rapide aussi, stable comprise : elle est faite pour publier sans tests ni contrainte. Aucun test dans ci.yml : les
tables se remesurent sur les cartes de Tatoub, pas en CI. Les tables CUDA par `sm_XY` de l'étude, quand elles
existeront, entrent dans la même garde.

## Écarts

La mise en œuvre du verdict (étape 1, #1285) s'écarte du §1 sur trois points, notés dans
`src/app/play/live/chain_verdict.h` et repris dans `a-faire-1-0.md` :

- il tourne à l'ouverture, avant la lecture, et non sur un fil à part une fois la lecture commencée. Gardé
  sur mesure (RTX 4070 Ti, pilote 620.85.02, 15 décembre, un passage par cas) : à froid, 1,07 s en 1080p (la
  plus grande entrée du SPAN ×2) sur 3,5 s du lancement à la lecture, 0,72 s en 720p ; au lancement suivant,
  rien (2,2 s), le verdict étant gardé sous carte × pilote × module × modèle × taille. C'est sous le seuil de
  2 s par chaîne (étape 1 ci-dessus, ADR 0017 §3) ; un fil à part ajouterait la bascule en pleine lecture pour
  au plus une seconde, une fois par taille après chaque pilote ou version ;
- un refus envoie toute la chaîne sur Vulkan, pas le seul réseau refusé : la bibliothèque du lecteur est une
  pour toute la chaîne ;
- seul SPAN est jugé ; RIFE, DistilDRBA, TemporalFix et GMFSS ne le sont pas encore (entrées multiples, pas de
  manifeste Vulkan pour GMFSS).

La référence est la sortie du même modèle sous Vulkan en mode référence (`gpu::kReferenceKernels` : le direct
de chaque couche, sommes en float), seuil 30 dB, plutôt que `src/kernels` au processeur.

`src/prepare` n'est pas dissous comme le §1 le prévoit (étape 9) : sa part TensorRT est supprimée (#1291) et le
reste devient `src/onnx`. Les lecteurs de poids, déplacés dans `gpu/nvidia`, ne se seraient plus construits
qu'avec CUDA, et la CI sans GPU aurait perdu leurs tests (choix de Tatoub).

## Risques

- **Turing et Ampere.** Si SPAN natif ne rattrape pas TensorRT sur la 2070 Super, les RTX 20 perdent en vitesse,
  sans repli plus rapide que Vulkan. Ampere n'est que déduit : sa première mesure viendra d'un utilisateur.
- **Cartes jamais vues** (Ampere, Blackwell hors RTX 50 de Tatoub, portables) : un refus du verdict envoie à
  Vulkan, plus lent. C'est un bug à corriger, mais l'utilisateur le vit avant nous ; le journal et le rapport
  matériel doivent dire quel nœud a refusé.
- **Coût du verdict** sur l'image entière en double au processeur : plusieurs secondes par réseau à la 4K
  (déduit) ; la référence GPU float est le repli, à écrire pour les réseaux lourds.
- **Taille** des archives et du kit CUDA sur le runner Windows de release.
- **Licence** : lue sur l'édition 13.4 de l'EULA ; le kit livré est 13.5.
- **Retour en arrière** coûteux après l'étape 6 : le code TensorRT reste dans l'historique git.
- **Tests matériels** : toujours sur le seul poste NVIDIA de Tatoub ; la CI compile sans exécuter.

## Réponses de Tatoub (4 décembre 2026)

1. Option de verdict : ligne de commande et case Avancé, allumée par défaut.
2. Cran Performance de l'interpolation : il n'a jamais servi (pas de RIFE FP8 livré) ; retiré avec le reste du §3.
3. Garde des tables : une étiquette stable sans table est refusée par `release-guard.yml` ; la Release rapide ne
   la passe pas.
4. GTX 16 : Vulkan seul.
5. FP8 retiré partout ; l'INT8 de SPAN gardé sous Vulkan pour les cartes faibles, sans porte de qualité ni mesure
   (option de vitesse, Équilibre en repli) : `<nom>-int8-<sha16>.onnx` livré à côté du SPAN, noyaux dot4 et tuiles
   INT8 (#1256, #1257). Les mentions du FP8 de SPAN ci-dessus (`span_fp8_check`, essais `--span-native-edges`,
   `--span-fp8-native-blocks`, `gpu_span_fp8`) partent avec le FP8 natif de CUDA.

## Conséquences

- Un seul moteur NVIDIA, sans construction au premier lancement ni téléchargement ; l'assistant perd un écran.
- `src/prepare` disparaît, `src/gpu/nvidia` perd `trt/`, les moteurs, les essais contre TensorRT et les mélanges.
- Quatre workflows ou jobs de paquet partent (`trt-package.yml`, `tensorrt` et `trt-check` de Windows, la veille
  `nvidia`) ; plus d'empreinte de module ni de release `trt-*`.
- `src/kernels` devient l'oracle du lecteur autant que des tests.
- Une carte NVIDIA où un noyau rate tombe sur Vulkan jusqu'au correctif.
