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
matrices coopératives, et sur une petite grille où il lance moins de 768 sous-groupes, le réglage qui les lance,
découpe de K comprise (`matrix_fill_first`, `net/conv_matrix.h` : le bloc 0 de RIFE 4.25 en 1080p, 192 canaux à
34 × 60, n'en lançait que 128, à 0,10–0,27 ms par couche contre 0,018 ms en natif) ; sans elles, Winograd en fp16 empaqueté pour les conv 3 × 3 comme ncnn, puis le direct
empaqueté à deux pixels). Mesurer chaque couche coûtait des minutes par réseau et, à 1080p, plus de 20 Go de
mémoire vive (chaque variante sondée gardait sa sortie entière, rendue depuis). La table Ada (50 couches à 1080p :
SPAN Balanced, DistilDRBA, TemporalFix s1) vient du cache de la RTX 4070 Ti de Tatoub ; la table RDNA 2 sous RADV
(61 couches à 1080p : DistilDRBA, RIFE 4.25, TemporalFix s1, sans SPAN) de celui d'une RX 6500 (Navi 24, Mesa
26.2.8). Mesuré sur cette carte en lecture, TemporalFix + DistilDRBA ×2 en 1080p : 168 et 186 images manquées en
20 s au choix déduit, 2 et 2 avec le cache de son autotune, dont la table est tirée (fenêtre 23,2 → 15,6 ms, DistilDRBA 15,5 → 13,5 ms). Un envoi au
GPU reste sous 2 s, délai d'amdgpu et de Windows avant la réinitialisation de la carte : la porte joue le réseau
par tranches (`NetEngine::run_stepwise`), l'autotuner borne les passes d'une soumission (`time_passes`), et rien
ne s'écrit au cache après une perte. `kirari --vk-autotune`
mesure, tables écartées ; le journal dit au démarrage quelle table sert. La table Ada ne couvre ni RIFE (ses
blocs 1 et 2 n'y sont que parce que DistilDRBA a les mêmes formes) ni TemporalFix en demi-taille, le défaut :
leurs couches prennent le choix déduit (relevé des signatures sans GPU, 14 décembre 2026). Le test caché
`[.releve_table]` (`table_capture_test.cpp`) relève en une commande la table d'une carte, chaque réseau de la
lecture construit à l'autotuner entier, aux recettes du lecteur. « Check the kernels » décochée
(`--no-kernel-check`), ni la vérification des couches ni la porte ne jouent, et seules les variantes aux sommes en
float restent candidates, puisque plus rien ne juge une perte de précision (artefacts à part) : SPAN b8f64 en
1080p passe de 15,4 à 26,6 ms en lecture (RTX 4070 Ti, pilote 620.85.02). À l'ouverture, le backend retire
de son cache les artefacts d'un autre format, ou de cette carte sous une autre version de son pilote ou un autre
abaissement, que plus rien ne relit (`purge_stale_artifacts`, `net/build.h`). La garde de release refuse une étiquette stable dont les tables sont
d'une version d'abaissement antérieure. GMFSS (ses deux graphes entiers, splats par nos shaders) et TemporalFix
(fondu par morceaux, `nets/tfix/fused_engine.h`, le graphe à cache de l'encodeur en secours) y tournent aussi. Le
FP8 est retiré partout : un ONNX à Q/DQ FP8 est refusé à la lecture.

- **Jumeaux en sommes float** (par défaut depuis le 12 décembre 2026, ancien essai `--vk-float-twins`) : les
  réglages proposés seulement en fp16 empaqueté (plusieurs pixels, sous-groupe exigé, découpe de K) le sont
  aussi en sommes float, que la porte stricte et la vérification décochée gardent (`net/conv_float_twins.h`) ;
  le choix déduit y prend quatre pixels sur une 3 × 3 et huit quads sur une 1 × 1. Chaîne TFix + AnimeJaNai
  Balanced + RIFE 4.25 en `--vk-no-matrix`, vérification décochée, RTX 4070 Ti (deux passes) : SPAN 161,1 et
  161,4 → 111,4 et 113,8 ms, fenêtre TemporalFix 29,9 et 29,8 → 26,3 et 26,9 ms, RIFE 19,4 et 19,3 → 16,6 et
  16,9 ms. Non mesuré sur RDNA 2 (DistilDRBA 720p sur une RX 6500 : 22 i/s depuis la porte stricte, 50 avant).
- **Conv par tuiles** (par défaut sans matrices depuis le 13 décembre 2026) : le choix déduit prend la
  variante `tiled` (`net_conv.glsl`, `KIRARI_CONV_TILED`, sommes en float) dès 32 canaux d'entrée : un groupe
  de travail calcule 32 à 128 pixels de sortie à la suite pour 16 à 64 canaux, K avancé par paquets de 16
  canaux d'un tap en mémoire partagée. Petites grilles : quatre quads et huit tranches de K jusqu'à 32 × 32
  (64 canaux au moins), huit quads sur 128 invocations jusqu'à 240 × 136 (dès 32 canaux depuis le 13 décembre
  2026 : les autotunes de la RX 6500 et de la RTX 4070 Ti y prenaient déjà les tuiles, 48 → 96 en 120 × 68 et
  32 → 64 en 240 × 136 ; parties fixes des têtes de DistilDRBA comprises, déduit) ; au-delà, deux quads par invocation,
  seize quads pour 48 canaux de sortie au moins, huit sinon. RTX 4070 Ti en `--vk-no-matrix` (deux passes) :
  DistilDRBA v2 lite en 1080p, porte stricte, 6,70 → 3,50 et 3,81 ms par passe (corps de bloc 107 → 40, 145 →
  62, 215 → 92 µs) ; chaîne TemporalFix + AnimeJaNai + RIFE 4.25 en lecture, cache neuf : SPAN 110,8 et 110,6
  → 77,5 et 77,1 ms, fenêtre TemporalFix 25,35 → 22,8, RIFE 11,7 et 11,8 → 10,6 et 10,5. Parité de chaque
  réglage contre l'interpréteur (`net_conv_tiled_test.cpp`), porte de bout en bout aux mêmes dB. Non mesuré sur
  RDNA 2 ni Intel. Les tables pré-réglées et les caches de l'autotuner, relevés sans elle, ne la proposent pas :
  version des candidats inchangée (c13). Sans matrices, l'autotuner essaie aussi des blocs de 12 quads là où
  ils couvrent la sortie sans perte et 16 non (48 et 96 canaux : 96 calculés au lieu de 128 dans les blocs 2 de
  DistilDRBA, 0,245 ms par couche sur la RX 6500 en rc.45) ; version « c13q12 » des appareils sans matrices,
  table RDNA 2 relevée en rc.46. Les 1 × 1 y passent aussi, leurs canaux comptés à part
  (`pointwise_channels`, 13 décembre 2026) : TemporalFix en fenêtre 1080p, RTX 4070 Ti en `--vk-no-matrix`,
  en lecture, profil par dispatch, 48 → 48 en 6 × 135 × 240, 0,86 → 0,084 ms, et 64 → 64 en 6 × 68 × 120,
  0,093 → 0,026 ms (fenêtre 19,4 ms au déduit contre 14,55 à l'autotune) ; l'autotune de la RX 6500 les met
  aussi aux tuiles. Celles de SPAN : déduit, non mesuré. Sous un quad de canaux de sortie (la confiance de
  TemporalFix, 32 → 1), ni tuiles ni quatre pixels : le direct à un pixel (13 décembre 2026). Les tuiles y
  perdaient sur les deux cartes (RTX 4070 Ti : 1,16 ms contre 0,65 en Winograd ; RX 6500 : le direct à un
  pixel seul dans les trois premiers de l'autotune) ; ACO y estime le direct à un pixel six fois moins cher
  que les tuiles. Les sorties comptées sont celles de la Conv avant un DepthToSpace fondu : la dernière
  couche de SPAN (48) passe à seize quads, déduit.
- **Table d'abord à précision réduite** (13 décembre 2026) : en sommes float seulement (porte stricte,
  vérification décochée), sur une petite grille (jusqu'à 256 × 256 pixels de sortie), une couche dont la table
  pré-réglée met en tête une variante à précision réduite prend le choix déduit, pas le rang float suivant,
  classé contre elle seule. DistilDRBA en 1080p avec matrices, cache neuf, RTX 4070 Ti : 4,7 → 2,5 et 2,6 ms à
  instant seul (3 × 3 192 → 192 en 30 × 17 : 335 → 68 µs). Sur toutes les grilles, la règle doublait SPAN (19,4 →
  38,0 ms) ; limitée, la chaîne TemporalFix + SPAN + RIFE reste à 17,7 / 19,5 / 7,1 ms. La table Ada reste à
  relever : ses rangs float du bloc 2 de DistilDRBA (88 µs) perdent contre le choix déduit (37 µs).
- **Matrices sur les petites grilles** (13 décembre 2026) : le choix déduit avec matrices prend `coopmat
  2,2,0,0,0,2` (deux tuiles de M, deux sous-groupes, deux tuiles de sortie par groupe) jusqu'à 256 × 256 pixels
  de sortie dès 64 canaux d'entrée, plutôt que la découpe de K en tête. RTX 4070 Ti, porte stricte :
  DistilDRBA en 1080p 2,53 → 2,07 ms à instant seul (192 → 192 en 30 × 17 : 68 → 33 µs), RIFE 4.25 fusionné
  6,57 → 5,83 ms ; chaîne TemporalFix + SPAN + RIFE en lecture, cache neuf, inchangée (RIFE 7,05 → 6,91 ms).
  Une couche que la table Ada règle garde son rang de table (le bloc 2 de DistilDRBA y perd 0,5 ms : table à
  relever).
- **Conv par canal** (13 décembre 2026) : une Conv en profondeur (un canal d'entrée par canal de sortie)
  sur float16 en Nhwc16 prend la variante `depthwise` (`net_conv.glsl`, `KIRARI_CONV_DW`, sommes en float),
  seule proposée : chaque invocation calcule quatre canaux d'un pixel, les invocations voisines les canaux
  voisins, d'où des lectures de 8 octets contiguës. Le noyau direct, un canal par groupe de travail, lisait 2
  octets par pixel et ne gardait qu'une somme sur quatre. TemporalFix en 1080p, RTX 4070 Ti, en lecture, cache
  neuf, deux passes : 64 canaux en 6 × 120 × 68, 257 → 50 µs ; 48 canaux en 6 × 240 × 135, 578 → 115 µs ;
  fenêtre 17,7 → 14,8 et 14,9 ms avec matrices, 22,8 → 20,05 et 20,0 sans. Parité de chaque réglage contre
  l'interpréteur (`net_conv_depthwise_test.cpp`).
- **RIFE fusionné : le dernier bloc ne calcule que le flot et le masque** (14 décembre 2026) : la fin ne lit
  que 20 des 52 canaux de Y du dernier bloc (flot et masque aux quatre phases du DepthToSpace) ; son morceau est
  construit la ConvTranspose finale coupée à ces 20 sorties (`net/head_split.h`, `keep_output_channels`), qui
  allège ses quatre Conv de phase et leur regroupement en pleine résolution. Octets de sortie identiques.
  RTX 4070 Ti, banc caché, instant seul, 3 paires ABBA : avec matrices 5,29 → 5,01 ms ; sans matrices
  8,59 → 8,16 ms.
  DistilDRBA fusionné de même (14 décembre 2026) : son bloc 2 ne garde que les 20 canaux que lit sa fin
  (`kDrbaFusedReadChannels`, recette D8 du CUDA, `nets/drba/tail.cuh`). Sous lavapipe, mêmes PSNR qu'avant à
  10⁻⁴ dB près, contre le DistilDRBA entier et contre l'interpréteur (`[.drba_fused]`). Gain déduit, non
  mesuré : la dernière couche du bloc 2 coûtait 0,58 à 0,73 ms sur la RX 6500 ; elle calcule 20 sorties au
  lieu de 52 (un peu plus avec matrices, sorties arrondies au multiple de 16).
- **RIFE fusionné : Y écrit par le réseau rangé comme le lit la colle** (14 décembre 2026) : les blocs 0 à N-2
  écrivaient Y en plans (Concat des phases et DepthToSpace, `phase_space`), que `rife_fused_pack.comp`
  recopiait rangé par pixel. Leur ConvTranspose finale range désormais elle-même ses canaux par phase de
  DepthToSpace (`net/head_split.h`, `output_by_phase`) ; un SpaceToDepth, annulé par la réécriture en Conv par
  phase (`lower::cancel_space_pairs`), met les quatre phases spatiales sur les canaux d'une sortie Nhwc16
  (`outputs_as_nhwc_external`), où chaque Conv de phase écrit en place. RTX 4070 Ti, pilote 620.85.02, avec
  matrices, un passage profilé A/B : RIFE 4.25 3,704 → 3,567 ms par image (GPU 3 468 → 3 292 µs), 4.22 lite
  3,680 → 3,577 ms ; mêmes PSNR (69,40 et 66,78 dB contre le RIFE entier). Audit ISA Mesa (RDNA 2, RDNA 3,
  DG2) : colles à +1 à 3 % d'instructions, sans débordement.
- **RIFE fusionné : colle rangée par pixel, colle et tête du dernier bloc fondues** (14 décembre 2026) : la
  colle lisait ~157 valeurs de 2 octets éparses sur des plans pour chaque point de X (le CUDA les relève en
  mémoire partagée) ; les sources du warp (image et encodage, 7 canaux) sont rangées par pixel une fois par
  paire et chaque Y_k par phase de DepthToSpace (aujourd'hui par le réseau), lus en mots de 8 et 16 octets
  (mêmes valeurs, octets identiques). La première Conv du dernier bloc et sa LeakyRelu passent dans sa colle
  (`rife_fused_glue_conv.comp`, sommes en float, sans matrices : toutes les cartes) : X (134 Mo en 1080p)
  n'est plus écrit ni relu, et la fin lit le flot accumulé rangé à part (0,33 → 0,06 ms). Le morceau du bloc
  est construit sans sa tête (`net/head_split.h`, `drop_head`), dont le moteur lit les poids dans l'ONNX.
  L'avant-dernier bloc, fondu de même en FMA, y perdait (0,48 → 0,78 ms). RTX 4070 Ti, banc caché
  `[.rife_fused_banc]`, 1920 × 1088, instant seul, 3 paires ABBA : avec matrices 5,95 → 5,53 ms (≈ 6,05 avant
  le rangement) ; sans matrices 9,22 → 9,00 ms. Le rangement des sources coûte ~0,3 ms par paire (une image
  sur trois : 5,47 → 5,51 ms). CUDA natif en lecture 3,0 ms. Pas mesuré sur une carte AMD ou Intel.
- **DistilDRBA fusionné : tête du bloc 2 faite par la colle, par matrices** (14 décembre 2026) : avec matrices
  (sous-groupes de 32), la première Conv du bloc 2 (109 → 48, pas de 2) et sa LeakyRelu passent dans sa colle
  (`drba_fused_glue_conv_matrix.comp`), comme la colle `conv_glue` du CUDA (nets/drba/tail.cuh) : X_2 (480 ×
  272 × 112 canaux) n'est plus écrit ni relu. Une fenêtre de 33 × 9 points de X_2 par tuile de 16 × 4 sorties
  est remplie en mémoire partagée par tranches de 16 canaux ; les sommes des 48 canaux fixes de la paire sont
  gardées pour un appel D6, qui ne refait que les 61 suivants. RTX 4070 Ti, un passage profilé A/B : entrée du
  bloc 2, 264 → 129 µs (paire neuve) et 192 → 106 µs (instant seul) ; banc à instant seul 1,27 → 1,18 ms.
  Contre la colle puis la Conv en double : 89,4 dB, chaud égal au froid au bit près ; chaîne contre le DistilDRBA
  entier −0,65 à +0,12 dB. Audit ISA Mesa (RDNA 3) : 256 VGPR sans débordement, 24 Ko partagés. Sans matrices,
  inchangé.
- **DistilDRBA fusionné : fin avec Z en mémoire partagée** (15 décembre 2026) : comme `finish_kernel` du CUDA,
  un groupe de 16 × 16 pixels lit une fois les points de Z qu'il agrandit, au lieu de vingt lectures par pixel.
  Sortie au bit près. RTX 4070 Ti, un passage, banc à instant seul : mouvement 0,998 → 0,986 ms, image 1,054 →
  1,051 ms. La fin mouvement du CUDA fait 23,5 µs au même banc (graphe nœud par nœud) : l'écart reste ailleurs.
- **DistilDRBA fusionné : bloc 2 sommé en float16 avec matrices** (15 décembre 2026, choix de Tatoub) : comme la
  queue du DistilDRBA natif CUDA (nets/drba/tail.cuh), le bloc 2 sort de la porte stricte sur une carte à
  matrices (`BackendOptions::drba_tail_strict` le garde pour les bancs) ; ses Conv passent en c96_wino_f16, 26-27
  µs au lieu de 32-33. RTX 4070 Ti, banc à instant seul, mouvement 0,998 → 0,930 ms, paire neuve 1,272 → 1,221 ms ;
  en lecture, un passage, 1,56 → 1,54 ms (médiane) à une horloge plus basse (2070 → 1980 MHz). Contre
  l'interpréteur float, 62,22 → 62,20 dB à tau 0,5. Sans matrices, inchangé (3,26 ms en porte stricte, 3,24 la
  queue permise : rien à gagner).
- **DistilDRBA : Winograd de la queue à 16 colonnes par groupe** (15 décembre 2026) : `c96_wino_f16`, les huit
  Conv du corps du bloc 2, prend des groupes de 16 × 2 × PAIRS pixels au lieu de 32 (`cn_wino_tile_width`),
  comme les blocs de 16 × 2 de nets/drba/tail.cuh : en 1080p (120 × 68), 272 groupes au lieu de 136 pour 60
  SM. RTX 4070 Ti, banc à instant seul, un passage : 26-28 → 24-25 µs par couche (214 → 197 µs les huit),
  fenêtre 0,933 → 0,928 ms. PSNR identiques au dix-millième. Le CUDA reste à ~14 µs par couche.
- **Arrondi float16 des noyaux fusionnés sans ldexp ni division** (15 décembre 2026) : `half_rounded`
  (`src/kernels/glsl/half.glsl`) multiplie par 2^(10 - e) puis par son inverse, écrits par leurs bits. Mêmes
  valeurs que numpy float16 sur 24,6 millions d'entrées, sorties RIFE, DistilDRBA et TemporalFix au bit près sous
  lavapipe. RTX 4070 Ti, un passage : RIFE 4.25 3,47 → 3,21 ms par passe (colle conv-matrice 468 → 329 µs, fin
  245 → 201 µs) ; DistilDRBA instant seul 0,933 → 0,925 ms en mouvement, 1,006 → 0,966 ms en image (fin 58 → 46
  µs) ; TemporalFix pleine taille 7,46 → 7,40 ms. ACO (RDNA 3) : fin de DistilDRBA 519 → 509 instructions.
- **DistilDRBA fusionné : la fin fait deux lignes par invocation** (15 décembre 2026) : comme
  `finish_motion_pairs` du CUDA, une ligne paire et la suivante lisent les quatre mêmes points de Z (t = 4 ou 8)
  et partagent les interpolations horizontales ; t en constante de spécialisation, flot sans arrondi redondant (r
  × t est exact). Sorties au bit près sous lavapipe. RTX 4070 Ti, un passage : fin mouvement 45,5 → 28,1 µs (CUDA
  23,5), image 93 → 83 µs ; fenêtre image à instant seul 0,974 → 0,958 ms, mouvement dans le bruit. Audit ISA
  Mesa, instructions par pixel : mouvement 509 → 268 (RDNA 3), 408 → 218 (RDNA 2), 497 → 268 (DG2).
- **Tuiles à halo de pas 2 : les têtes de bloc de RIFE et de DistilDRBA** (15 décembre 2026) : les tuiles à
  halo de `net_conv_coopmat.glsl` lisent le pas 2, chaque ligne de la fenêtre rangée colonnes paires puis
  impaires comme la tuile d'entrée des noyaux CUDA (`conv.cuh`), et les neuf prises y lisent leurs tuiles A au
  pas d'un pixel. Le choix déduit les prend (une tuile de M sur quatre sous-groupes, deux tuiles de canaux par
  groupe, `strided_halo`) dès 48 canaux d'entrée et sous 2^14 pixels, devant la table Ada relevée sans elles.
  RTX 4070 Ti, pilote 620.85.02, `linux-release`, un passage, profil par dispatch dans le réseau : RIFE 4.25 en
  1080p, sept Conv de pas 2 158,1 → 131,4 µs (64 → 128 en 34 × 60, 31,7 → 12,3 ; CUDA 12,3), fenêtre sans
  encodeur 3,059 → 3,035 ms ; DistilDRBA, cinq Conv 123,5 → 87,0 µs, instant seul 1,000 → 0,967 ms en image et
  0,935 → 0,900 en mouvement ; TemporalFix 2,097 → 2,080 ms en demi-taille, inchangé en pleine taille. Sur
  toutes les petites grilles, elles perdaient sous 48 canaux et dès 2^14 pixels (`docs/decisions.md`). RDNA 3
  (drm-shim) : le réglage choisi sans débordement, 52 Kio de mémoire partagée à 32 canaux par paquet.
- **Tuiles à halo d'un seul paquet de canaux : une fenêtre en mémoire partagée** (15 décembre 2026) : quand un
  paquet de KC canaux prend toute l'entrée (32 canaux du bloc 4 de RIFE 4.25), le second tampon de la fenêtre
  n'était jamais écrit mais retenait sa mémoire partagée : 33 Kio par groupe au lieu de 18 pour la tuile 2 × 4,
  trois groupes par SM au lieu de cinq sur une Ada. Même calcul, même sortie. RTX 4070 Ti, pilote 620.85.02,
  `linux-release`, un passage, profil par dispatch : corps du bloc 4 de RIFE 4.25 en 1080p 329,7 → 278,5 µs
  (41-42 → 34-36 µs par Conv, CUDA 35,3-35,6), les autres blocs à ± 3 µs ; fenêtre sans encodeur 3,028 →
  2,977 ms en image, 2,976 → 2,925 en mouvement ; DistilDRBA et TemporalFix inchangés.
- **RIFE fusionné : blocs par matrices, queues par phases et tête de l'avant-dernier bloc dans sa colle** (15
  décembre 2026, clé « fin-matrices ») : avec la fin par matrices, les morceaux des blocs 0 à N-2 s'arrêtent à F
  (Nhwc16) et `rife_fused_project_matrix` fait leur ConvTranspose 4 × 4 de pas 2 en un dispatch (une phase
  spatiale par groupe, un sous-groupe par phase du DepthToSpace, chaque tuile de B lue une fois pour quatre
  lignes, Y écrit rangé comme le lit la colle), au lieu des quatre Conv par phase du morceau. La première Conv
  de l'avant-dernier bloc, réduit de 2, passe dans sa colle (`rife_fused_glue_conv_matrix.comp`) : quatre
  invocations voisines par point de X, une par point que moyenne le Resize d'entrée, sommés dans l'ordre de
  x_at par échange dans le sous-groupe. Le 14 décembre, un fil y enchaînait les quatre points et la colle
  passait de 291 à 498 µs (perdu). RTX 4070 Ti, RIFE 4.25 en 1080p, `[.rife_fused_banc]`, un passage par
  version, instant seul : queues des blocs 0 à 3 256,2 → 135,4 µs (CUDA 136,9) ; colle et tête du bloc 3
  341,5 → 280,9 µs (CUDA `glue_staged` 208,6) ; fenêtre sans encodeur 3,204 → 3,061 ms. Parité sur la carte :
  4.25 contre l'interpréteur 57,78 → 57,89 dB et 69,65 → 69,71 ; 4.22 lite 66,89 → 66,99. RDNA 3 (drm-shim) :
  projection 120 VGPR, colle réduite 192, sans débordement.
- **RIFE fusionné : la colle par matrices tient une moitié de X à la fois** (15 décembre 2026) : comme
  `glue_staged` du CUDA, `rife_fused_glue_conv_matrix` calcule les canaux 0 à 15 de X (warps, instant, masque),
  fait la Conv sur K = 0 à 15, puis les canaux 16 à 31 (attributs, flot) et la Conv sur K = 16 à 31 : 32 octets
  par point de la tuile au lieu de 64, 19,3 Kio par groupe au lieu de 31. Mêmes valeurs, mêmes sommes dans le
  même ordre (flot écrit pour la fin identique au bit à la colle FMA). RTX 4070 Ti, pilote 620.85.02, un passage,
  profil par dispatch : colle et tête du bloc 3 de RIFE 4.25 280,3 → 271,4 µs (4.22 lite 261,1 → 254,0), bloc
  4 inchangé au bruit près ; 48 et 58 registres sur NVIDIA. RDNA 3 (drm-shim) : 192 → 120 VGPR, 8 → 12 vagues
  par SIMD, sans débordement.
- **RIFE fusionné : la fin par matrices lit chaque tuile de poids une fois pour quatre lignes** (15 décembre
  2026) : une tâche par phase et par tuile de 16 canaux de Y (huit sous-groupes) sur les quatre lignes de F de la
  tuile, au lieu d'une par ligne et par phase : quatre fois moins de lectures de B, mêmes sommes dans le même
  ordre. RTX 4070 Ti, RIFE 4.25 en 1080p, un passage : fin 200,4 → 169,5 µs (CUDA 100,7) ; fenêtre sans encodeur
  3,235 → 3,197 ms. RDNA 3 : 192 VGPR sans débordement, comme avant.
- **DistilDRBA fusionné : la ConvTranspose finale du bloc 2 par phases** (15 décembre 2026) : avec matrices, le
  morceau du bloc 2 s'arrête à son entrée F (Nhwc16) et `drba_fused_project_matrix` la calcule par phases, comme
  la projection du CUDA (nets/drba/tail.cuh) : quatre prises utiles par phase, deux tuiles de 16 sorties pour les
  20 canaux que lit la fin, sommes en float, un sous-groupe par phase sur quatre lignes de F (chaque tuile de
  poids lue une fois pour les quatre). La Conv 3 × 3 de 80 sorties qu'elle remplace tournait en coopmat_tb_acc16 à
  64 groupes pour 60 SM. RTX 4070 Ti, un passage : 33,8 µs (41-43 en porte stricte) → 21-22 µs (CUDA 15) ;
  fenêtre à instant seul, mouvement, 0,915 → 0,878 ms. Contre la ConvTranspose en double 86,8 dB ; chaîne contre
  l'interpréteur inchangée (62,20-62,23 dB à tau 0,5). Audit ISA Mesa (RDNA 3) : 168 VGPR, sans débordement.
- **TemporalFix fusionné : la colle relève le bloc d'avant une fois par groupe** (15 décembre 2026) :
  `tfix_fused_glue` copie en mémoire partagée la région du niveau précédent que ses 16 × 16 points lisent (11
  × 11 points au plus, le niveau précédent ayant au plus 0,6 fois les points), puis interpole de là, au lieu de
  quatre lectures globales par point et par canal. Sortie au bit près sous lavapipe, en plans comme par pixel.
  RTX 4070 Ti, un passage : colle du niveau 2 841 → 690 µs, du niveau 1 149 → 129 µs ; fenêtre pleine taille
  7,40 → 7,30 ms, demi-taille 2,12 → 2,10 ms. Audit ISA Mesa : 48 VGPR sur RDNA 3, 32 sur RDNA 2, sans
  débordement ; Intel, registres vivants 111 → 66 (Tiger Lake) et 98 → 67 (DG2), cycles 63 598 → 53 142 et
  60 836 → 50 970.
- **TemporalFix fusionné : entrées des Conv écrites point par point** (15 décembre 2026) : avec matrices, X_0 à
  X_2 et l'entrée de la tête sont rangés par pixel au pas de 16 ou 32 canaux ; `tfix_fused_first`, `_glue` et
  `_conf` les écrivaient canal par canal, 2 octets au pas du point. Ils gardent les canaux d'un point par paires
  et l'écrivent en blocs de 16 octets, comme le CUDA (`store_point`). Sortie au bit près sous lavapipe, en plans
  comme par pixel. RTX 4070 Ti, banc `[.tfix_fused_banc]`, un passage : fenêtre 1080p 11,96 → 7,46 ms en pleine
  taille, 3,38 → 2,13 ms en demi-taille (CUDA 6,21 et 1,70) ; colle du bloc 2 2,82 → 0,82 ms, entrée de la tête
  3,06 → 1,20 ms (CUDA 1,60), première étape 73 → 14 µs. Audit ISA Mesa : colle 48 → 60 VGPR sur RDNA 3, sans
  débordement ; en plans (RDNA 2, Intel) inchangée.
- **Entrées larges en Nhwc16 sans matrices** (13 décembre 2026) : sans matrices aussi, une entrée de 64
  canaux au moins que seules des Conv lisent est recopiée en Nhwc16, où la Conv par tuiles la prend (avec
  matrices, toute entrée l'était déjà). DistilDRBA v2 lite en 1080p, `--vk-no-matrix`, RTX 4070 Ti, en
  lecture, cache neuf, deux passes : 3,49 et 3,49 → 3,34 et 3,32 ms par image (tête du bloc 1, 0,174 → 0,022 +
  0,084 ms ; du bloc 2, 0,459 → 0,128 + 0,253 ms). Les entrées de TemporalFix et de RIFE, plus étroites,
  restent en plans : copiées, elles y coûtaient 0,3 ms chacune.
- **DistilDRBA fusionné : canaux fixes de la paire gardés d'un instant à l'autre** (13 décembre 2026) : sur un
  appel D6 (même paire, autre instant), la colle des blocs 1 et 2 en Nhwc16 n'écrit plus les canaux 0 à 55
  (images et encodages réduits), restés dans X_k depuis l'appel précédent ; le CUDA garde de même les sommes de
  ces canaux (nets/drba/tail.cuh, cache). RTX 4070 Ti, avec matrices, banc à instant seul 1,87 / 1,85 / 1,87
  → 1,81 / 1,80 / 1,81 ms ; en lecture, ABBA de 10 passes, 1,85 → 1,83 ms (médianes, première passe écartée).
- **DistilDRBA fusionné : X_1 et X_2 écrits en Nhwc16 par leur colle** (13 décembre 2026) : la colle des blocs
  1 et 2 (drba_fused_glue.comp, XHWC = 1) range X_k par pixel au pas de 112 canaux dans un tampon à part, que la
  tête du bloc lit sans copie (nhwc_input) ; l'abaissement ajoutait une copie de 109 canaux (0,045 ms en
  240 × 136, plus en 480 × 272). RTX 4070 Ti, en lecture, ABBA : bloc 2, 1,98 → 1,88 ms ; bloc 1, 1,89 →
  1,87 ms (banc 1,86 → 1,82). Sans matrices aussi depuis : la copie y était faite (109 canaux, au-dessus du
  seuil de 64), 0,130 ms au bloc 2 et 0,022 ms au bloc 1 ; une entrée de moins de 64 canaux (RIFE,
  TemporalFix) reste en plans. Sans matrices, cache neuf, choix déduit, 3 paires ABBA : 2,96 → 2,82 ms.
- **DistilDRBA fusionné : tête des blocs coupée, partie fixe une fois par paire** (13 décembre 2026) : la
  première Conv de chaque bloc est coupée en deux morceaux (net/head_split.h) : la partie fixe, sur les 48
  canaux des images et encodages réduits de X_k (kDrbaFusedFixedChannels), écrit ses sommes sans biais dans
  un tampon gardé ; la suite lit les canaux restants et reprend ces sommes en résiduel (fuse_residuals), avant
  biais et activation. La partie fixe n'est jouée qu'une fois par paire : un appel D6 (même paire, autre
  instant) la saute, comme le CUDA garde ses sommes (nets/drba/tail.cuh). La colle des blocs 1 et 2 écrit X_k
  en Nhwc16 dans deux tampons, 48 canaux fixes et 61 suivants au pas de 64 ; la suite les prend arrondis à 64,
  à poids nuls, pour les noyaux qui somment par tranches de 16 canaux (tête du bloc 2 sans matrices 0,24 →
  0,13 ms au profil). RTX 4070 Ti, 1080p, cache neuf, choix déduit, 3 paires ABBA : sans matrices 2,84 →
  2,63 ms ; avec matrices 1,70 → 1,70 ms (sans gain net, au bruit près).
- **Winograd vertical d'abord sur les grandes grilles** (13 décembre 2026) : sous Target::wino_cn (NVIDIA
  à matrices), cN_wino en sommes float16 (la porte de SPAN fondue) passe devant le choix déduit, tuiles à halo
  comprises, à 64 canaux aussi, `1,4` en tête ; en sommes float, les tuiles à halo restent devant. SPAN b8f64,
  RTX 4070 Ti, en lecture, vérification des noyaux cochée : 540p 4,51 → 3,63 ms ; en 1080p, la table Ada prend
  déjà c64_wino (15,5 ms), qu'une carte hors table prend maintenant au lieu des tuiles à halo (19,4 ms, forcées).
  TemporalFix et RIFE inchangés. Le SPAN natif CUDA (8,7 ms) fait de même et passe en plus ses couches par
  bandes, encore en L2 : en Vulkan, la même conv sur une image 4 fois plus petite ne gagne que ~11 % par pixel.
- **Halo et canaux découpés sur les très petites grilles** (13 décembre 2026) : avec matrices, une 3 × 3 de
  128 canaux d'entrée au moins sur une petite grille, au plus 2^18 pixels × canaux, prend `coopmat 1,4,0,0,1,2`
  (le jumeau aux poids par tuiles s'il est permis), devant la table Ada : une ligne de 16 pixels par
  sous-groupe, quatre sous-groupes, la fenêtre en mémoire partagée, deux groupes par tuile de pixels qui se
  partagent les canaux de sortie, comme les noyaux « resident » de DistilDRBA en CUDA (profil nsys : corps des
  blocs 0,40 ms en CUDA contre ~1,0 en Vulkan). DistilDRBA en 1080p, RTX 4070 Ti, en lecture, cache neuf : 2,25
  → 1,99 ms (ABBA de huit passes ; 128 → 128 en 60 × 34 et 192 → 192 en 30 × 17, 0,385 et 0,321 → 0,356 et
  0,223 ms pour neuf couches) ; CUDA 1,03 ms. 192 canaux en 60 × 34 (RIFE 4.25) y perdaient (0,512 → 0,650 ms) :
  hors de la règle ; RIFE et la chaîne inchangés.
- **Tuiles à halo sur les grandes grilles** (13 décembre 2026) : avec matrices, une couche hors de la table
  pré-réglée sur une grande grille (au-delà de 256 × 256 pixels de sortie, 16 canaux d'entrée au moins) prend
  `coopmat_acc16 4,8,0,0,1,0,1,1` (sommes float16 permises) ou `coopmat 1,4,0,1,1,0,1,1` (sommes float), et
  ces tuiles à halo restent devant cN_wino. TemporalFix s2 en 1080p (hors de la table Ada), RTX 4070 Ti, en
  lecture, cache neuf, deux passes : 3 × 3 de 25 et 32 à 32 canaux en 6 × 960 × 540, 3,00 et 1,90 → 1,43 et
  1,41 ms ; 32 → 1, 1,53 → 0,94 ms ; fenêtre 14,85 → 12,18 et 12,21 ms ; RIFE 4.25 6,8 → 6,6 ms ; SPAN, réglé
  par la table, inchangé. Sur RDNA 3 et 3.5, la même tuile en sommes float : ACO y déverse 41 à 181 VGPR en
  sommes float16, rien en float (compilé sous drm-shim, `[.isa_audit]`, non mesuré).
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
- **Recettes de l'abaissement** (inventaire des recettes du natif CUDA, C2, C3, C8), posées par défaut sur
  matrices coopératives (`take_lowering_recipes`), artefacts et cache de l'autotuner à part (clé suffixée), table
  de la famille gardée : la recette remplace le rang de la table ou le choix déduit par sa variante
  (`tune/deduced.h`, `trial_choice`), que la vérification de la couche et la porte jugent comme le reste.
  **Écritures de 16 octets** (C8, `Target::store16`) : l'épilogue de `coopmat` par la mémoire partagée écrit huit
  canaux d'un coup, même sortie au bit près. **Poids par tuiles** (C3, `Target::tile_weights`) : le jumeau « _tb »
  d'un `coopmat`, même sortie au bit près. **`cN_wino` d'abord** (C2, `Target::wino_cn`, NVIDIA seulement) pour
  chaque 3 × 3 de C → C sauf à 64 canaux, avec les formes à 96 canaux (queue de DistilDRBA) et à sommes en float
  (`c<C>_wino_f32`) que la porte stricte garde. Mesure (ABBA `banc.sh`, RTX 4070 Ti, pilote 620.85.02, Vulkan
  forcé, 1080p → 4K, 3 tours, médianes) : écritures de 16 o SPAN b8f64 −12 %, b5f48 −7 % ; poids par tuiles
  SPAN neutre, DistilDRBA −13 % ; `cN_wino` b5f48 −6 %, TemporalFix −10 à −12 %, DistilDRBA −5 %, mais SPAN
  b8f64 +33 % (d'où l'exclusion des 64 canaux). Déduit, non mesuré : le gain des deux premières hors NVIDIA, où
  elles sont posées aussi (même sortie, moins d'accès mémoire) ; `cN_wino` reste hors NVIDIA jusqu'à une mesure.
  Les trois ensemble, porte coupée : SPAN b8f64 −9,6 %, b5f48 −12,5 %, TemporalFix −10,6 % ; porte stricte : SPAN
  b5f48 −47 % (`c48_wino`). Sous la porte stricte vérifiée, `cN_wino` d'abord faisait échouer la porte de bout en
  bout sur trois morceaux de TemporalFix sur cinq (encodeur 78,9 dB contre 86,1), renvoyés aux noyaux de
  référence (+11,8 %) : il n'y est plus proposé (`lowering_trial_target`, `tune/autotune.h`), et TemporalFix
  revient à 22,7 ms contre 22,8 sans recette. Les tables pré-réglées restent à relever avec les recettes.
- **`KIRARI_AB_VK_F16P_FLUSH=16|32|64`** (variable de banc, 31 décembre ; plus de bit d'essai libre) : le direct
  en fp16 empaqueté vide ses sommes vers le float tous les N canaux au lieu de 8 (un accident du chemin `uvec4`, l'en-tête disait 16) ; la boucle d'une prise de 64
  canaux passe sur RDNA 2 de 896 instructions à 704, 608 et 560 (ACO, navi24). Précision jugée par la porte de
  l'autotuner et celle de bout en bout ; à juger par ABBA de SPAN Équilibre 720p sur une RX 6500 XT (DistilDRBA,
  en porte stricte, n'emploie jamais `direct_f16p`).
- **Produits float16 par paires** (par défaut sous RADV ; `KIRARI_AB_VK_F16_DOT2`, 31 janvier 2027 : `0` les
  éteint, `1` les force en GLSL sous le pilote AMD) : les Conv en tuiles et en direct (x en float16, non
  quantifiées) à somme float (`net_conv_tiled_dot2_f16`, `net_conv_dot2_f16`, `OpFDot2MixAcc32VALVE` de
  `VK_VALVE_shader_mixed_float_dot_product` par `GL_EXT_spirv_intrinsics`). Poids en float16 rangés par paires de
  canaux au chargement, cin complété à un nombre pair (`conv_weights_pairs`) : réarrangés dans le noyau, des
  poids uniformes coûtaient autant d'instructions scalaires que de produits. RADV seul l'expose (Mesa 26.3.1 : RDNA 2 sauf Navi 10, RDNA 3 et 4).
  ACO (cale navi21) en fait des `v_dot2c_f32_f16`, sans débordement : la boucle de 8 canaux du direct Nhwc16
  passe de 281–292 instructions (256 `v_fma_mix_f32`) à 135–143 (128 produits), l'étape de 16 canaux des tuiles
  de 980 à 501, le canal du direct Nchw (entrée de TemporalFix) de 76 à 39. Mesuré (ABBA, RX 6500, Mesa 26.2.8,
  tuiles seules) : DistilDRBA 1080p −13 % seul, −22 % derrière TemporalFix, SPAN 1080p −28 %, ArtCNN C4F32
  −34 %, porte à 0,1 dB près (C4F32 75,4 → 74,7 dB). Le ×2 des boucles ne s'étend pas à l'image : les tuiles ne
  pesaient que la moitié de DistilDRBA, et chargements, barrières et autres passes restent. L'estimation
  statique d'ACO (« Inverse Throughput ») suppose huit tours par boucle : elle compte la queue scalaire comme le
  corps et se trompe dès que les canaux par tour changent ; comparer les boucles. Winograd reste en sommes float :
  en paires, ses transformées arrondies au float16 faisaient refuser trois réseaux par la porte (rc.44,
  `docs/decisions.md`). Hors de spirv-opt et
  spirv-val (`KIRARI_SPIRV_UNCHECKED`) ; parité sous lavapipe par la variante GLSL (`…_dot2g_f16`,
  `fma(float(a.x), float(b.x), fma(float(a.y), float(b.y), s))`), même rangement. Sous un pilote AMD autre que
  RADV (Adrenalin n'expose pas l'extension), `1` prend cette variante : amdllpc (RGA 2.15, gfx1102 et gfx1152)
  la fond en `v_dot2acc_f32_f16`, ACO non ; amdllpc refuse RDNA 1 et 2. À mesurer sous Windows sur une Radeon
  860M avec `--vk-no-matrix`.
- **`KIRARI_AB_VK_PIPELINE_STATS=1`** (outil de diagnostic, 12 décembre 2026) : chaque pipeline Vulkan écrit au
  journal les statistiques de son compilateur (`VK_KHR_pipeline_executable_properties` : registres, mémoire
  locale, partagée), avec ses constantes de spécialisation. Il a montré que le direct à deux pixels rangeait ses
  accumulateurs en mémoire locale sur NVIDIA (160 octets, trois fois plus lent) : le choix déduit ne le prend
  pas (dérouler les boucles de `net_conv.glsl` l'évitait mais ralentissait SPAN sans matrices de 2,5 %).
- **Audit hors carte du code machine** (`[.isa_audit]`, `[.isa_audit_candidats]`, `tools/vk/isa_audit.py`,
  13 décembre 2026) : les mêmes statistiques pour chaque pipeline de la lecture et chaque candidat des grandes
  couches, compilés sans carte par ACO (cale amdgpu de Mesa : RDNA 2 à 4) et brw (cale Intel : Xe-LP, Arc A,
  Xe2). Trouvé ainsi et corrigé : sommes float16 de coopmat déversées sur RDNA 3, tableau de sommes en scratch
  dans l'épilogue en registres (RDNA 3 et 4), direct en sommes float à quatre pixels débordant sur Intel Gen12.
  Des chiffres de compilation : ils écartent un débordement, ils ne classent pas deux choix.
- **Fin d'ArtCNN fondue** (`fuse_luma_chroma`, `net_luma_chroma.comp`, 13 décembre 2026) : la recette du CUDA
  (`nets/artcnn/net.cu`). La couleur R'G'B' − Y', son Resize bilinéaire ×2, le Clip de la luma, l'Add et le Clip
  final passent en un seul passage, une invocation par pixel d'entrée, en float jusqu'à l'unique arrondi float16
  de l'écriture. ArtCNN passe de 15 dispatchs à 9. Mesuré avant (RX 6500, Mesa 26.2.8, rc.40, C4F16 1080p → 4K) :
  ces passages prenaient 8,4 ms sur 24,3 (Resize 3,19, Sub et Add 2,15, Concat 2,03, Clip 1,04). Déduit, non
  mesuré : la fin lit R'G'B' et la luma agrandie et écrit la sortie, environ 80 Mo en 4K, moins de 1 ms aux
  144 Go/s de la carte, soit environ −7 ms. ACO (cale navi21) : 40 VGPR, aucun débordement, 24 vagues par SIMD.
  Parité : les deux ArtCNN livrés contre l'interpréteur sur le graphe d'origine, chaque candidat de chaque couche
  (lavapipe).

Mesuré sur RTX 4070 Ti en 1080p (décembre 2026), CUDA entre parenthèses : SPAN b8f64 15,8 ms (natif 8,3 ms) ;
RIFE 4.25 10,9 ms la paire (natif 3,8 ms) ; fenêtre TemporalFix pleine taille 15,8 ms, peut-être d'avant sa
version fondue sous Vulkan, à refaire (natif 6,1 ms au plancher, 8,6 ms en médiane sous charge ; les 7,1 ms
d'avant dataient de ses convolutions sous TensorRT, recette non notée). Jamais essayé sur une vraie carte AMD ou
Intel. Le chantier « Vulkan au niveau du natif » est le point 3 du plan (`a-faire-1-0.md`).

## Ordonnancement

Toute la chaîne passe par une seule file CUDA, sauf GMFSS seul, qui garde ses trois voies (mesure,
agrandissement, interpolation, dans cet ordre de priorité) ; `--one-lane` le ramène à une file pour profiler.
`--lanes` et `--interpolate-first` sont retirés par mesure (décision Q8 de `decisions.md`).

Sous Vulkan, le backend adopte l'appareil de libplacebo et prend la deuxième file de sa famille graphique, sinon
de sa famille de calcul (`placebo_open.cpp`). Sur NVIDIA, la deuxième file de la famille de calcul coûte 29 %
(DistilDRBA) à 49 % (RIFE 4.25) de plus au même travail que la première ou que la deuxième de la graphique (RTX
4070 Ti, pilote 620.85.02, `[.files_banc]`, décembre 2026) : le lecteur y tournait jusque-là.

Ce banc tourne sans rien d'autre sur la carte. En lecture, sous le grade, la chaîne de Tatoub (TemporalFix,
SPAN b8f64, RIFE 4.25) tombe de 113–115 à 36–41 i/s sous Vulkan, contre 148 et 139 sous CUDA ; les convolutions
à matrices de TemporalFix y doublent leur temps par dispatch, les autres noyaux non (RTX 4070 Ti, pilote
620.85.02, `544e60b6c`, navigateur fermé). Le grade de l'écran seul, sans grade avant le warp, en fait autant
(TemporalFix 12,5 ms par fenêtre contre 7,9 sans grade), et une file de plus apparaît sous nsys avec lui :
environ 24 soumissions par seconde de 0,44 ms. Les réseaux sur la famille de calcul (deuxième file, ou première
sous le verrou de libplacebo) ne guérissent pas le grade (35,7–43,0 i/s contre 35,7–36,3) et ralentissent
autant sans lui : TemporalFix 12,4 ms contre 8,6, 46–54 i/s contre 116 (`a5240873a`) ; essai retiré
(`docs/decisions.md`).

La famille de calcul ralentit aussi les réseaux qui tournent à côté d'elle : libplacebo y envoyait ses passes
de calcul (`async_compute`, vrai par défaut), qui sont celles du grade. Gardées sur sa file graphique
(`placebo_open.cpp`, essai `KIRARI_AB_PL_ASYNC_COMPUTE` passé par défaut), la lecture de Tatoub passe, grade
compris, de 35,1 et 35,6 à 106,4 et 102,4 i/s en mouvement (+193 %), TemporalFix de 12,2 à 8,5 ms par fenêtre ;
sans grade, de 115,2 et 116,1 à 117,3 et 117,5 i/s (RTX 4070 Ti, pilote 620.85.02, `940768df8`, ABBA de 15 s,
navigateur fermé). Le grade coûte encore 10 % (104 contre 117 i/s), contre 6 % sous CUDA. Les familles de calcul
restent créées pour les moteurs quand la famille graphique n'a qu'une file (AMD, Intel), où l'effet reste à
mesurer.

## TemporalFix natif (CUDA)

Quand la colle du niveau 2 et la tête sont fondues, le flot du bloc 2 est rangé à part (4 octets par point) et
l'entrée de la tête passe au pas de 24 (la tête refait le temps et les zéros) ; sinon, le chemin entrelacé au pas
de 32. Mêmes images au bit près (test `[tfix_compact]` de `kirari_backend_cuda_tests`, dans `ctest -L parite`) ;
décision Q8 dans `decisions.md`.

## Essais des noyaux CUDA

Une ligne par essai, au registre `src/app/play/player/trial_options.h`, éteints par défaut, à juger au
31 décembre 2026 sur la RTX 4070 Ti.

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
