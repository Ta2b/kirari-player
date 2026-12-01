# NVIDIA sous Linux, jusqu'à la RTX 4070 Ti

Ce guide suit l'audit « NVIDIA Linux » (`/mnt/project-files/audit/audit-nvidia-linux.html`, constats
LN-01 à LN-20). Il dit ce que le lecteur fait seul sur une carte NVIDIA, ce qui se construit sur la
machine, et ce qu'il reste à mesurer.

## Deux voies

- **Vulkan** : livrée à tous. Décodage Vulkan Video, réseaux en shaders (matrices coopératives,
  préréglages Ada pour SPAN 720p et RIFE 4.25 dans `tools/vk/presets/`).
- **TensorRT + CUDA + NVDEC** : la voie de performance maximale. Nos releases ne redistribuent pas
  les binaires de NVIDIA. L'appli les **télécharge chez NVIDIA** (les roues
  de pypi.nvidia.com et le petit paquet Debian du constructeur) après l'acceptation de la licence à l'écran des moteurs : notre paquet ne
  porte que le module et le lecteur n'en tire que les fichiers utiles à la carte (libnvinfer, le
  lecteur ONNX, les ressources de l'architecture du GPU, NVRTC, trtexec), par plages HTTP, chacun vérifié par
  son SHA-256 (`[[vendor_file]]` d'engines.lock ; `tools/release/vendor-index.py` les écrit). Sans
  index (une release sans paquet NVIDIA), la construction sur la machine reste possible.

## Construire la voie TensorRT sur la machine

Prérequis : kit CUDA 13.5 (13.5.0 épinglé pour le paquet), TensorRT 11.5.0.63 et pilote récent. Les archives,
les roues et le constructeur brut exacts sont épinglés dans `tools/release/versions.env` et les locks NVIDIA.

```
export KIRARI_DEPS_PREFIX=...                       # préfixe des dépendances (tools/deps/linux-from-source.sh)
cmake --preset linux-prefix-cuda-machine         # CUDA sm_89, -O3, LTO, x86-64-v3 (CPU récent)
cmake --build --preset linux-prefix-cuda-machine
```

`linux-prefix-cuda-release` reste le préréglage sans LTO ni `-march`. Le préréglage « machine » ne
change rien aux noyaux GPU : il accélère les threads source et préparation. Pour une autre carte,
changer `KIRARI_CUDA_ARCHITECTURES` (`89-real` pour la 4070 Ti).

## Ce que le lecteur fait seul sur une carte NVIDIA

| Réglage | Effet | Désactivation |
|---|---|---|
| Voie CUDA de l'agrandissement en haute priorité (LN-04) | le GPU lui donne la main en premier | aucune, toujours active |
| `CUDA_DEVICE_MAX_CONNECTIONS=32` (LN-05) | une file matérielle par flux au lieu de 8 partagées | poser une autre valeur dans l'environnement |
| VA-API non essayé sur NVIDIA propriétaire (LN-14) | pas d'échec à chaque ouverture | aucune |
| Smooth Motion grisé sans RIFE (LN-15) | évite la lecture calée | |
| Resizable BAR journalisé et affiché au premier lancement (LN-09) | « Resizable BAR actif, 12 Go » ou avertissement | |
| Télémétrie NVML dans l'OSD, touche Tab (LN-10) | horloges, P-state, puissance, température, PCIe, écrêtage ; avertit si les horloges sont basses sous charge | |
| Versions minimales du pilote : RTX HDR 550, Smooth Motion 580.82.07 | avertissement au journal | |
| SPAN en basse précision (ADR 0007, suspendue) : les préréglages et l'Auto calibré jouent SPAN en FP16 ; le FP8 CUTLASS (RTX 40, sm 8.9) se choisit à la main dans la liste des modèles (« … · FP8 »), INT8 TensorRT s'il passe sa porte | paquet préparé en silence, pris à l'ouverture suivante ; reçu v2 par architecture | choisir un modèle sans « · FP8 » |

### SPAN basse précision par famille (chantier 10)

| Famille | Voie | État |
|---|---|---|
| RTX 40 (Ada, sm 8.9) | FP8 CUTLASS | codé, à mesurer sur la 4070 Ti |
| RTX 50 (Blackwell, sm 12.0) | FP8 CUTLASS, mêmes noyaux compilés pour 120 | refusé par `supported_device` tant qu'il n'a pas tourné sur une RTX 50 (A37-01) : vérifications de `span-fp8-cutlass.md` |
| RTX 30 (Ampere, sm 8.6) | INT8 TensorRT déjà branché ; INT8 CUTLASS (10.5) seulement s'il ne tient pas ≤ 0,75 × FP16 | à mesurer (10.1) |
| RTX 20 (Turing, sm 7.5) | INT8 TensorRT ; noyaux Turing (10.6) seulement s'il ne tient pas ≤ 0,80 × FP16 | à mesurer (10.1) |

## Image : composition finale (LN-06, LN-08)

Onglet HDR/Image des paramètres, « Composition finale » :
- **Filtre vers la fenêtre** : défaut de libplacebo, EWA Lanczos, EWA Lanczos net. Utile quand la
  chaîne ne produit pas la taille de l'écran (par exemple 1440p vers une dalle 4K).
- **Débander les aplats et dégradés** : adoucit les marches des aplats d'anime.
Sans effet sur l'export. Clés `play.toml` : `[picture] scaler`, `deband`.

## DistilDRBA en 4K : flot à l'échelle 0,5

L'auteur de DistilDRBA conseille un flot de 0,5 au lieu de 1 en 4K. Le lecteur prend
`distil_drba_v2_lite_s05.onnx` (plans remplis à un multiple de 128) dès que la hauteur d'estimation
atteint 2160 lignes, et le graphe entier sinon ; l'un sert de repli à l'autre, et le journal le dit. Aucune
bascule dans l’environnement (règle du projet) : le seuil est `kDrbaHalfFlowHeight`. Il était à 1440 lignes
sans mesure ; la mesure sur processeur est dans `docs/banc-qualite.md` (« DistilDRBA, demi-flot »). **Reste à
mesurer sur la RTX** : temps par paire des deux graphes à 1440 et 2160 lignes (`--stats`).

Le demi-flot de DRBA s'exporte par le workflow `Exporter les modèles d'interpolation` (Actions), qui peut le
joindre à la release `models-interp-1` ; `tools/release/fetch-models.sh` l'ajoute alors aux paquets. GMFSS
Fortuna est retiré du lecteur (0.10.0) : ses graphes ne sont plus exportés ni joints.

## Crans de précision

SPAN (`image.span_precision`, variantes `-fp8-` et `-fp32-` écrites par `tools/span/quantize_span.py
--precision`), RIFE et DistilDRBA (`interpolation.motion_precision`, graphes `_fp8.onnx` et `_fp32.onnx` à côté du
modèle) ont trois crans : Performance (FP8), Équilibre (FP16) et Qualité (FP32). Mesure à retenir : un SPAN
Balanced aux Q/DQ posés à la main tourne 15 % plus lentement en FP8 (19,90 ms) qu'en FP16 (17,34 ms) sur une
4070 Ti ; le script de quantification refuse donc d'écrire une variante FP8 qui ne va pas au moins 5 % plus vite.

## Paquet TensorRT indépendant de l'étiquette (depuis la 0.6)

Le paquet TensorRT (notre module) ne change presque jamais d'une release à l'autre ; le joindre à chaque étiquette,
puis relancer Release Linux pour que son index entre dans l'`engines.lock`, coûtait plus de 30 minutes par release (v0.5.1).
Il est donc versionné par **l'empreinte de ses entrées** (`tools/release/trt-fingerprint.sh` : le code que le module lie,
les définitions CMake, la recette des dépendances et de l'image, l'empaquetage, l'index NVIDIA ; pas `src/app`, `src/audio`,
`src/render`, la documentation ni les tests ; le `CMakeLists.txt` racine sans sa ligne VERSION, `CMakePresets.json`, CUTLASS et l'image du préflight) et
vit dans la release fixe `trt-<empreinte>` du dépôt des releases.

La CI le construit elle-même sur un runner jetable, sans carte : `release-linux.yml` appelle « Paquet TensorRT Linux »
(`.github/workflows/trt-package.yml`) avant le paquet du lecteur. S'il manque pour l'empreinte courante, ce workflow
compile le module avec le kit CUDA, prend trtexec brut dans le paquet Debian NVIDIA à l'empreinte épinglée
(`tools/deps/linux-tensorrt.sh --trtexec --raw-vendor`, `versions.env`), vérifie son SHA et les dépendances dynamiques,
puis publie notre module seul avec le verrou exact du constructeur
dans `trt-<empreinte>`. La release Linux reprend ensuite son index ; une release finale sans TensorRT Linux échoue. Les
tests sur GPU restent au poste NVIDIA. Le poste peut toujours construire le paquet lui-même :

```
tools/release/trt-package.sh --check   # dit si le paquet de l'empreinte courante existe (code 0) ou manque (code 3)
tools/release/trt-package.sh           # le construit (préflight Docker) et le joint à trt-<empreinte>, une seule fois
```

Le préflight vérifie avant Docker le constructeur déjà acquis (`KIRARI_TRTEXEC`, facultatif). Sans ce chemin,
si le SDK local n'a que l'ancien constructeur, il acquiert le petit `.deb` épinglé et monte le seul `trtexec` brut
vérifié en lecture seule, sans modifier le SDK. L'image Docker de préflight garde ses couches : seule une modification de `versions.env` ou de
`tools/deps/linux-from-source.sh` la reconstruit (c'est ce qui a coûté ~30 minutes à la 0.5.1), et ces deux fichiers font
justement partie de l'empreinte : le paquet et l'image changent ensemble, jamais l'un sans l'autre. L'ancienne méthode (paquet
joint à l'étiquette elle-même) reste lue en second.

## Joindre le moteur TensorRT à une étiquette (ancienne méthode, poste NVIDIA)

Le paquet TensorRT d'une release ne porte que notre module ; trtexec, libnvinfer, le lecteur ONNX, NVRTC
et les ressources du constructeur de la carte se tirent de chez NVIDIA (`tools/release/nvidia-vendor/`).
Le constructeur brut est vérifié au build puis au téléchargement, sans `patchelf` ni gestionnaire de paquets système.
Il se construit sur un poste NVIDIA et se joint à la release avant l'étiquette ; la CI fusionne ensuite son
index dans l'`engines.lock` de la release :

```
# Depuis la 0.5, le paquet se construit dans le conteneur de préflight (image reconstruite d'abord, contrôle de portabilité intact) :
#   tools/release/preflight/nvidia-package.sh <worktree à l'étiquette> v0.3.0 <sortie>
# À la main, sur un poste dont les bibliothèques sont celles d'Ubuntu 24.04 :
# Préparer le SDK avec tools/deps/linux-tensorrt.sh --trtexec --raw-vendor <dossier> ; utiliser son TensorRT.
KIRARI_WITH_CUDA=ON KIRARI_TENSORRT_ROOT=$HOME/kirari-sdk/tensorrt KIRARI_PACKAGE_NVIDIA=1 KIRARI_DEPS_PREFIX=... \
KIRARI_RELEASE_REPO=<dépôt des releases> KIRARI_RELEASE_TAG=v0.3.0 tools/release/package-linux.sh <dossier>
tools/release/attach-nvidia-linux.sh <dossier> v0.3.0               # contrôle seulement
tools/release/attach-nvidia-linux.sh <dossier> v0.3.0 --publish     # crée la release si besoin et joint
git tag v0.3.0 && git push origin v0.3.0                            # la CI fusionne et joint le reste
```

Le script refuse une archive qui contient des fichiers NVIDIA, un index qui ne nomme pas cette archive à cette
étiquette et dans ce dépôt (hachage et taille compris), ou sans l'entrée `[[vendor_file]]` exacte du constructeur. Le paquet ne doit pas
changer entre la construction et l'étiquette : son SHA-256 est dans l'index. Le test caché
`kirari_app_tests "[.package]"` (`KIRARI_PACKAGE_DIR=<dossier>`) installe le paquet avec le vrai code du lecteur,
fichiers de NVIDIA tirés pour de bon (~0,74 Go pour une carte sm89).

## Réglages de départ pour la 4070 Ti

| Réglage | Valeur |
|---|---|
| Moteur | TensorRT (build `linux-prefix-cuda-machine`), Vulkan en repli |
| Profil au premier lancement | 1 (1440p, RIFE ×3) |
| Facteur RIFE | ×3 ; ×4 en scènes calmes |
| Hauteur de travail | 720p |
| HDR | route native + grade Éclatant (Maxine retiré) |
| Vrai noir | Auto |
| Cadence fixe | à activer si l'OLED scintille en VRR |
| Smooth Motion | désactivé |
| BIOS | Above 4G Decoding et Resizable BAR actifs |
| Pendant la lecture | fermer le navigateur qui décode en NVDEC ; mesures reproductibles : voir tools/bench/banc.sh |

## Horloges pendant la lecture

À 24 i/s, le GPU dort entre deux paires et le pilote baisse ses horloges : 1790 MHz relevés en lecture contre
2825 MHz au banc (`docs/span-fp8-cutlass.md`). Une paire à mouvement fort qui suit une scène calme démarre donc à
bas régime, au moment où le budget est le plus serré (piste N1 de la deuxième passe TensorRT). Le lecteur ne peut
pas verrouiller les horloges lui-même : NVML (`nvmlDeviceSetGpuLockedClocks`) et `nvidia-smi -lgc` demandent root,
et PowerMizer ne se règle que sous X11. Pour une séance, ou pour essayer :

```sh
sudo nvidia-smi -lgc 2600,2600   # horloges SM fixées jusqu'au prochain reset ou redémarrage
sudo nvidia-smi -rgc             # retour au réglage du pilote
```

La consommation monte d'environ 70 W pendant la lecture. La ligne « GPU … » de fin de lecture (télémétrie NVML)
dit les extrêmes d'horloge relevés : on y voit si la lecture a tourné à bas régime.

## Mesures à faire (audit, §Mesures)

E1 : état du BAR (le lecteur l'affiche maintenant). E2 : Vulkan contre TensorRT, bureau au repos
(`--stats`). E3 : plafond ×3/×4, navigateur fermé. E4 : horloges pendant 2 min de ×3 (la ligne GPU
de l'OSD le montre). E5 : trace Nsight Systems de 20 s en ×3, avec `CUDA_DEVICE_MAX_CONNECTIONS` par
défaut puis à 8. E6 : SPAN INT8 contre FP16.

Présentation (chantier 6, `docs/adr/0011-presentation-en-boucle-fermee.md`) : P1, A/B
`--present=open` contre `--present=auto`, avec et sans `--no-vrr`, `KWIN_LOG_PERFORMANCE_DATA=1` comme
vérité indépendante, en `--stats` (colonnes `visible_us`, `vsync_k`). P2 : `--ring-watcher` (réveils de main
par `grep ctxt /proc/<pid>/task/<tid>/status`). P3 : `--precise-wait`. P4 : `--audio-pll` (σ de `lag_us`).
P5 : `--vsync-index` à 60 Hz fixe, 10 min, aucune alternance. P6 : `--present=wayland`, ordre du retour
contre le commit avec `WAYLAND_DEBUG=1`. Le journal donne à la fermeture le niveau retenu, les présentations
revenues et perdues, les files pleines, la fréquence mesurée.

## Pas encore fait

LN-02/03/12/20 sont des mesures ou des modèles (INT8 de RIFE, flux optique matériel). LN-11 (famille
de files de calcul dédiée) et LN-16 (préréglages Vulkan pour d'autres modèles) attendent les mesures E2 et
E5 ; LN-17 (présentation horodatée) est écrit derrière `--present` et attend P1. LN-18 (blanc de référence de KWin) demande
`color-management-v1` ou libdisplay-info. La vitesse de lecture demande un étirement audio sans
changement de hauteur (le régulateur de dérive est borné à quelques millièmes).

## Contre-audit NVIDIA Linux (N1 à N14)

Traités : N1 (cudaMemGetInfo et NVML lus à 2 Hz par un fil à part, plus sur le fil d'affichage), N6
(le partage du contexte primaire ne teste que le mode d'ordonnancement), N7 (`hold()` attend la plus
ancienne image tenue), N10 (l'avertissement Resizable BAR ne sort plus sous TensorRT).

Non traités, à lire sur la carte ou trop risqués sans compilation CUDA : N2 (`cudaDeviceSynchronize`
et `cudaFree` en cours de lecture : mesure M4 d'abord), N3 (TrueHDR en 8 bits : mire de dégradés), N4
(Spline36 tronquée à 32 prises : seulement un avertissement), N5 (drapeau d'allocation dédiée de
l'import), N8 (seuil PSNR de l'autotuner), N9, N11 à N14.
