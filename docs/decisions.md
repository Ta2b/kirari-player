# Décisions

Une ligne par décision ; le détail est dans l'historique git (étiquette `archive/docs-avant-tri`) et dans les
commits cités. Une piste écartée ne revient que sur un fait nouveau, mesuré.

## En vigueur

| Décision | Depuis |
|---|---|
| Un seul HDR : le grade anime ; sortie HDR ou SDR qui suit le système ; pas de profils ; menu à la manière de Dolphin | ADR 0012 |
| Le lecteur s'appelle Kirari Player (`kirari`) | ADR 0016 |
| Refonte en quatre étages (nets, kernels, io, chain) ; plan et cibles | ADR 0017 |
| RTX HDR, Maxine et TrueHDR retirés : le HDR vient du grade, le même partout | ex-ADR 0001 |
| SPAN une fois par image source ; le warp déforme les images agrandies | ex-ADR 0002 |
| Un seul mode Auto, Rapide : ni multiplicateur ni cadence visée (`free_rate.h`) ; cadence Maximale par défaut sur écran fixe (Stable avant décembre 2026) | ex-ADR 0003, 0010 |
| SPAN à la plus basse précision qui passe la porte de qualité | ex-ADR 0007 |
| Anneau RGBA16 (RGB10A2 en essai, `--ring-rgb10a2` : la porte de banding de l'ADR 0008 n'est pas mesurée) ; grade exact dans l'anneau | ex-ADR 0008, 0009 |
| Présentation en boucle fermée par un correctif de libplacebo, pas une swapchain maison | ex-ADR 0011 |
| Vérification Ed25519 maison gardée (vérification seule, vecteurs RFC 8032 et Wycheproof) | ex-ADR 0013, 0014 |
| La chaîne suit la source : pas de grade sur une source HDR, pas d'interpolation hors des cadences d'anime, jamais plus que la 4K | novembre 2026 |
| Une image déjà gradée dans l'espace de la cible HDR10 ne passe plus par la détection de pic de libplacebo (rendu p99 21 → 0,6 ms) | décembre 2026 |
| Grain AV1 toujours retiré au décodage, remis par l'écran ; curseur à 100 % par défaut | #1108, 2 décembre 2026 |
| Branches au nom clair, sans chiffres ni nom d'outil ; anciennes branches en étiquettes `archive/*` | 2 décembre 2026 |
| Graphe compilé de la chaîne avant Vulkan ; Vulkan au niveau du natif après la fin du plan ; mesures Windows à la toute fin | Tatoub, 2 décembre 2026 |
| Plan élargi : UI/UX, fin de la refonte, Vulkan, éclats et lumières, export, relecture finale ; mesures Windows hors plan (`a-faire-1-0.md`) | Tatoub, 3 décembre 2026 |
| Vulkan reste en GLSL : les recettes du natif s'y portent ; Slang seulement par un essai borné (à recette égale, +8 à +19 % de temps mesurés sur RTX 4070 Ti), son SPIR-V passé par spirv-opt ; s'il entre, les sources `.slang` sont livrées et compilées à la construction, jamais de SPIR-V déjà compilé. Le match se joue sur le noyau le plus lourd de SPAN avec toutes les recettes du natif ; repères pour en juger (pas un verdict automatique, la décision se reprend sur les résultats) : au plus 2 % plus lent sur trois séries ABBA, la famille Winograd FP16, INT8 et FP8 en au moins 30 % de lignes de moins sans `#define` de variante, slangc épinglé dans la construction Windows. Match joué sur SPAN (Winograd complet, porte fondue, même réglage, spirv-opt) : GLSL 18,25 ms, Slang 18,90 ms (+3,5 %, plus lent à chaque série, même précision) ; GLSL gardé ; un socle sans matrices coopératives | Tatoub, 3 décembre 2026 |
| Blanc des surfaces en Auto : deux fois le blanc SDR du système ; remplacé le 10 décembre : réglé en % du pic de l'écran, de 20 à 100 %, 40 % par défaut (70 % délavait les couleurs), Auto retiré | Tatoub, #1143, 3 et 10 décembre 2026 |
| Grade HDR : détection des émetteurs retirée (carte par blocs, étincelles, lueurs, mémoire, peau des visages) ; le grade ne change que les couleurs, point par point. Elle posait des taches et lueurs blanches (export avec émetteurs à 0 : image propre). Un détecteur se refera de zéro | Tatoub, 10 décembre 2026 |
| Couleurs étendues (BT.709 vers P3, dernière passe) toujours entières, sans curseur : le grade HDR profite du gamut de l'écran ; couper le grade rend les couleurs de la source | Tatoub, 10 décembre 2026 |
| Accueil : liste « Reprendre » (six vidéos, temps restant), lue sans toucher au disque ; un fichier absent se dit au clic, sans être retiré seul ; seuils de reprise inchangés (comme Kodi et Jellyfin) | 3 décembre 2026 |
| RIFE 4.26 et 4.25 lite retirés du code, des paquets, des bancs et de la CI (hors menu depuis novembre 2026, joignables par `--rife-model` seul) ; un `play.toml` qui les nomme tombe sur 4.25 ou 4.22 lite (`interp_retired.h`). Aucune mesure GPU : retrait de modèles inaccessibles | 8 décembre 2026 |
| Export : grain AV1 retiré au décodage et remis par libplacebo comme à l'écran ; pas de paramètres de grain portés dans le fichier (SVT-AV1, NVENC, AFGS1) | 3 décembre 2026 |
| TemporalFix natif : le flot du bloc 2 rangé à part et l'entrée de la tête au pas de 24 (ex-`--tfix-conf-fused`), seul chemin quand la colle et la tête sont fondues. ABBA Q8 (RTX 4070 Ti, pilote 620.85.02, `linux-release` de `1ef85abcc`, CUDA, SPAN + TemporalFix + RIFE + grade HDR, clip `rezero-tenues-coupes`, 3 tours ABBA de 15 s ; 165 Hz tenus) : fenêtre 7,84 → 7,53 ms (−4,0 %), total neutre, aucune perte | Q8, 8 décembre 2026 |
| Secours retirés, leur défaut seul gardé : reprise de SPAN et tuiles (ex-`--no-span-reuse`, `--no-span-tiles`), annonce de l'encodage à RIFE et passes à l'arrivée (ex-`--rife-encode-all`, `--rife-at-slot`), instant des poses au flot sous RIFE (ex-`--no-pose-field`, clé `experimental.pose_field` ignorée), veilleur d'écriture, attente à la µs, PLL de l'horloge audio, choix par vblank (ex-`--no-ring-watcher`, `--no-precise-wait`, `--no-audio-pll`, `--no-vsync-index`). Chacun lance sans erreur et son défaut tient sur la RTX 4070 Ti (même recette que Q8) ; les anciennes commandes se lisent sans effet | Q8, 8 décembre 2026 |
| SPAN de b enfilé à l'arrivée de la paire en lecture (ex-`--span-early`). ABBA Q8 (RTX 4070 Ti, pilote 620.85.02, `linux-release` de `1ef85abcc`, CUDA, SPAN + TemporalFix + RIFE + grade HDR, clip `rezero-tenues-coupes`, 3 tours ABBA de 15 s ; 165 Hz tenus) : SPAN 9,48 → 8,91 ms (−6 %), 5,07 → 5,01 ms par image, 1 perte GPU sur 6 passes | Q8, 8 décembre 2026 |
| Vulkan : écritures de 16 octets et poids par tuiles des `coopmat` partout sur matrices coopératives (même sortie au bit près), `cN_wino` d'abord sur NVIDIA sauf à 64 canaux (ex-`--vk-store16`, `--vk-tile-weights`, `--vk-wino-cn` ; bits 6 à 8 réservés, `kBackendAbi` 79). ABBA `banc.sh` (RTX 4070 Ti, pilote 620.85.02, RelWithDebInfo de `6856dead6`, Vulkan forcé, `rezero-mouvement` 1080p → 4K, 3 tours de 20 s) : SPAN b8f64 −12 % et b5f48 −7 % (16 o), DistilDRBA −13 % (tuiles), b5f48 −6 %, TemporalFix −10 à −12 %, DistilDRBA −5 % (`cN_wino`), qui perd +33 % sur b8f64 | Vulkan, 8 décembre 2026 |
| Limiteur de flashs : un gain unique pour toute l'image, à l'affichage, d'avance, sur toute source et toute sortie, transition d'IRIS (moyenne de l'image, un quart de l'écran changé, lumière de la source, rouge, séquences longues) ; un gain par case, le champ de 10° de WCAG, le contraste de Michelson et la lumière du grade, essayés le même jour, prenaient le mouvement pour des flashs (Sintel : 490 s sur 888) ; le plafond du grade à 250 nits est retiré ; IRIS d'EA reste un oracle hors ligne, pas une dépendance (SDR seul, détection seule, OpenCV) | Tatoub, 10 décembre 2026 |

## Pistes mesurées et écartées

| Piste | Mesure | Date |
|---|---|---|
| Réserve d'avance (calcul en avance quand le GPU a de la marge) | Négative : le mode Rapide consomme déjà la marge, la réserve doublait l'ingestion | décembre 2026 |
| Winograd sur nos convolutions de RIFE et GMFSS | Aucun gain mesuré ; reste un cran de précision, pas une forme | décembre 2026 |
| Poids à l'avance Kc16 | Aucun gain | décembre 2026 |
| Sommes promues de SPAN natif (chaque mma en f16 depuis zéro, total en f32) | 14,39 ms et 71,5 dB contre 14,74 ms et 77,9 dB en f32 (b8f64, RTX 4070 Ti) ; détail dans `docs/span-native16.md` de l'étiquette `archive/docs-avant-tri` | novembre 2026 |
| Warp à l'affichage (réseau une fois par paire, warp au vsync) | En pause : pas de gain mesuré face à la chaîne actuelle | décembre 2026 |
| Tuiles d'aplats (agrandissement simple sur les aplats) | Aucun gain retenu au banc | décembre 2026 |
| Tête de TemporalFix native | Aucun gain | décembre 2026 |
| Synthèse CUDA du grain AV1 | Doublait libplacebo sans gain (#1102, #1103) | décembre 2026 |
| SPAN en FP8 (noyaux CUTLASS sur RTX 40, matrices FP8 sous Vulkan) ; le FP8 retiré partout, l'INT8 gardé pour les petites cartes | b8f64 : ×1,14 pour 50,8 dB contre 67,9 en FP16 natif ; b5f48 : ×0,52 (RTX 4070 Ti, pilote 620.73.04, ABBA ×3) | Tatoub, 4 décembre 2026 |
| Flux optique matériel NVIDIA (NVOF) : guide de RIFE, carte de la scène, calques, plaque de décor | Vecteurs faux de 11 à 45 px au-delà de 45 px de mouvement ; décision de tuiles trop bruitée ; plaque à traits fantômes. Code sur `dev/nvof` | novembre-décembre 2026 |
| Décor glissé par la caméra (calques sans NVOF) | Abandonné par Tatoub | 2 décembre 2026 |
| Mélanges RIFE + GMFSS | Cadence variable en lecture (code au commit `4b7e15a6`) | 29 novembre 2026 |
| Calcul différentiel de SPAN par tuiles exactes | 97 % des tuiles changent ; 1 % de gain exact | ADR 0017, annexe M1 |
| Exécution en profondeur (plusieurs couches par tuile) | Gain estimé 15-25 %, sous le seuil de 25 % | ADR 0017 §8 |
| Moteur TensorRT unique pour toute la chaîne ; graphe CUDA par image | Impossible avec coupes et dessins tenus ; 0,15 % de gain | ADR 0017 §8 |
| Mégakernel persistant, CuTe DSL | Nos noyaux sont gros et déjà en graphes ; rien de mesuré sur Ada | ADR 0017 §10 |
| Parcimonie 2:4, NvFRUC, assembleur à la main, retouche du code machine, AVX2 imposé, PGO | Réentraînement, licence, maintenance, aucun gain sur le goulot | ex-ADR 0015 |
| MIGraphX, OpenVINO, Windows ML, DirectML | Rien ne les montrait devant Vulkan | 0.10.0 |
| `--span-b-ahead` : SPAN de b pendant l'attente du premier emplacement | ABBA Q8 (RTX 4070 Ti, pilote 620.85.02, `linux-release` de `1ef85abcc`, CUDA, SPAN + TemporalFix + RIFE + grade HDR, clip `rezero-tenues-coupes`, 3 tours ABBA de 15 s ; 165 Hz tenus) : SPAN 9,46 → 9,46 ms, neutre ; `--span-early` le remplace | Q8, 8 décembre 2026 |
| `--rife-warm` : la passe du milieu d'une paire calme reprend les blocs grossiers de la paire d'avant | ABBA Q8 (RTX 4070 Ti, pilote 620.85.02, `linux-release` de `1ef85abcc`, CUDA, SPAN + TemporalFix + RIFE + grade HDR, clip `rezero-tenues-coupes`, 3 tours ABBA de 15 s ; 165 Hz tenus) : RIFE 2,67 → 2,59 ms, total −1,4 %, dans le bruit, pour une perte de qualité jamais mesurée. `Engine::next_warm` (et son chemin dans le moteur Vulkan, ainsi que `BackendInit::filtered_warp`) retirés (`kBackendAbi` 80) | Q8, 8 décembre 2026 |
| `--measure-lane` : les mesures relues par l'hôte sur la voie de mesure à une seule file | ABBA Q8 (RTX 4070 Ti, pilote 620.85.02, `linux-release` de `1ef85abcc`, CUDA, SPAN + TemporalFix + RIFE + grade HDR, clip `rezero-tenues-coupes`, 3 tours ABBA de 15 s ; 165 Hz tenus) : neutre | Q8, 8 décembre 2026 |
| `--tfix-tile48` : les couches à 48 sorties de TemporalFix natif en une tuile de 48 | ABBA Q8 (RTX 4070 Ti, pilote 620.85.02, `linux-release` de `1ef85abcc`, CUDA, SPAN + TemporalFix + RIFE + grade HDR, clip `rezero-tenues-coupes`, 3 tours ABBA de 15 s ; 165 Hz tenus) : fenêtre −1,9 %, total neutre | Q8, 8 décembre 2026 |
| `--rife-calm-model` : un RIFE plus léger (4.22 lite) pour le milieu des paires calmes | ABBA Q8 (RTX 4070 Ti, pilote 620.85.02, `linux-release` de `1ef85abcc`, CUDA, SPAN + TemporalFix + RIFE + grade HDR, clip `rezero-tenues-coupes`, 3 tours ABBA de 15 s ; 165 Hz tenus) : 157 → 154 i/s en mouvement, 14 pertes GPU | Q8, 8 décembre 2026 |
| `--span-l2-discard` : les lignes mortes du SPAN natif abandonnées dans le L2 (`discard.global.L2`) | ABBA Q8 (RTX 4070 Ti, pilote 620.85.02, `linux-release` de `1ef85abcc`, CUDA, SPAN + TemporalFix + RIFE + grade HDR, clip `rezero-tenues-coupes`, 3 tours ABBA de 15 s ; 165 Hz tenus) : SPAN +2,4 % | Q8, 8 décembre 2026 |
| `--marginal-service` : le Rapide budgété sur le coût fixe d'une paire et le coût d'une image | ABBA Q8 (RTX 4070 Ti, pilote 620.85.02, `linux-release` de `1ef85abcc`, CUDA, SPAN + TemporalFix + RIFE + grade HDR, clip `rezero-tenues-coupes`, 3 tours ABBA de 15 s ; 165 Hz tenus) : −1,4 % d'images par seconde | Q8, 8 décembre 2026 |
| `--lanes` : trois voies de calcul (mesure, agrandissement, interpolation) hors GMFSS seul | ABBA Q8 (RTX 4070 Ti, pilote 620.85.02, `linux-release` de `1ef85abcc`, CUDA, SPAN + TemporalFix + RIFE + grade HDR, clip `rezero-tenues-coupes`, 3 tours ABBA de 15 s ; 165 Hz tenus) : 157,6 → 149,7 i/s en mouvement. Une seule file hors GMFSS seul, qui garde ses trois voies (−3,6 % par instant) ; `--one-lane` reste pour profiler | Q8, 8 décembre 2026 |
| `--interpolate-first` : la file de l'interpolation devant celle de l'agrandissement, sur plusieurs voies | ABBA Q8 (RTX 4070 Ti, pilote 620.85.02, `linux-release` de `1ef85abcc`, CUDA, SPAN + TemporalFix + RIFE + grade HDR, clip `rezero-tenues-coupes`, 3 tours ABBA de 15 s ; 165 Hz tenus) : 150,1 → 155,5 i/s sous `--lanes`, encore sous la file unique (157,6) ; bit 26 réservé, `kBackendAbi` 78 | Q8, 8 décembre 2026 |
| Moteur HIP pour AMD | Mêmes unités matricielles que Vulkan ; seulement si une mesure sur RX 7000/9000 montre Vulkan en retard de 20-30 % | 2 décembre 2026 |
| Vulkan sans matrices coopératives : ConvTranspose en une Conv par phase ; Winograd à 4 tuiles par invocation, ou 2 tuiles à 2 quads | Lavapipe seulement : phases 1,0 à 1,7 fois plus lentes que la Conv unique sous Winograd (Concat et DepthToSpace en plus) ; tuiles en plus 3 à 5 fois plus lentes (registres). À remesurer sur une GTX ou une RDNA 2 | décembre 2026 |
| Index des événements de sous-titres (les parcours de `change_us` et du calme de `clear_screen`, à chaque image) | Boucle isolée en -O2 (Xeon 2,3 GHz) : 3,9 µs par image à 1 000 événements, 35 µs à 10 000, 257 µs à 50 000, sur le fil des sous-titres ; libass parcourt déjà tous les événements dans `ass_render_frame` et deux fois dans `ass_step_sub` | décembre 2026 |
| Vulkan : Winograd en produits float16 par paires (`v_dot2_f32_f16`, transformées V et U arrondies au float16) | Porte de bout en bout refusée sur la RX 6500 (rc.44, Mesa 26.2.8, `--vk-no-matrix`, cache neuf) : encodeur de TemporalFix 79,0 contre 84,1 dB aux noyaux de référence, bloc 2 78,9 contre 80,3, encodeur de DistilDRBA 80,4 contre 84,2 ; les trois retombaient aux noyaux de référence. Winograd reste en sommes float | 13 décembre 2026 |
| Vulkan : rangs des tables relevées sous les essais pris tels quels, sans jumeau tb devant ; pas de poids par tuiles au choix déduit sous 1 024 pixels ni dès 192 canaux | ABBA ×3 avec matrices (RTX 4070 Ti, pilote 620.85.02, `linux-release` de `0eed24f90` contre `91986bab7`) : RIFE 4.25 4,368 → 4,412 ms, 4.22 lite 4,341 → 4,569, DistilDRBA 1,274 → 1,662 ; hors table, 4.25 en 1280 × 768 2,290 → 2,420. Les découpes de K, justes et cinq fois plus rapides au nœud seul (64 à 136 × 240 : 148 contre 769 µs), perdent dans le réseau (DistilDRBA 192 à 17 × 30 : 20 → 68 µs par couche) : un banc au nœud seul ne choisit pas une découpe | 14 décembre 2026 |
| Vulkan : noyau dédié de la première Conv de l'encodeur de RIFE (3 → 16, pas 2, lue sur les plans RGB, `rife_fused_encode_head`) | Un passage A/B (RTX 4070 Ti, pilote 620.85.02, `linux-release`) : la couche 90 → ~60 µs, mais RIFE 4.25 4,356 → 4,348 ms et 4.22 lite 4,336 → 4,333 avec matrices (l'encodeur ne tourne qu'une fois par image source), rien sans matrices ; un shader, un chemin du moteur et une forme hors table pour 0,2 % | 14 décembre 2026 |
| Vulkan : tuiles à halo des matrices, fenêtre suivante et poids du produit suivant lus d'avance en registres (petites tuiles, 4 tuiles de sommes et 8 paquets de fenêtre au plus) | Un passage avec matrices (RTX 4070 Ti, pilote 620.85.02, `linux-release` de `fb885a811` contre `b2cee1605`), sorties identiques au bit : RIFE 4.25 3,972 → 4,178 ms, 4.22 lite 3,987 → 4,003, DistilDRBA 1,268 → 1,583 ; corps du bloc 1 de RIFE (128 → 128 en 34 × 60) 24 → 41 µs par couche, alors que l'audit Mesa (navi31) y donnait moins de VGPR et de latence : sur NVIDIA, la lecture d'avance coûte plus qu'elle ne cache | 14 décembre 2026 |

## Fonctions retirées

| Retiré | Remplacé par |
|---|---|
| Clés `interpolation.rife_fused`, `drba_fused` et `warp_order` de `play.toml` (ni écran ni option) | Le défaut partout : moteurs fusionnés et ordre Auto ; un ancien fichier se relit, clés ignorées |
| HDR adaptatif et sa calibration, méthode HDR à choisir | Le grade anime, sortie qui suit le système |
| Profils (Ctrl+1 à 9) | `play.toml` garde la dernière chaîne, `user.toml` ne garde que `[keys]` |
| GMFSS Fortuna base, fusionné, FP8, demi-flot | GMFSS union seul, flot entier |
| RIFE 4.26 et 4.25 lite (menu, puis code, paquets et bancs) | Le plus proche (`interp_retired.h`) |
| TensorRT : moteurs construits, paquets `trt-*`, empreinte du module, index `engines-nvidia.lock` | Backend CUDA à nos noyaux seuls, livré dans l'archive, verdict contre Vulkan (ADR 0018) ; « tensorrt » de `settings.toml` se relit comme CUDA |
| Smooth Motion du pilote NVIDIA | Notre interpolation tient le débit ; la couche du pilote vise les jeux. Un ancien `play.toml` se relit |
| Queue composée du GridNet de GMFSS (`experimental.gmfss_folded_tail`, bit 15 des essais), banc des convolutions natives de GMFSS (`conv_tune.cu`, transposée groupée 192 → 128), essais `KIRARI_AB_GMFSS_FOLDED_TAIL`, `GRID_RING` et `UP192_GROUPED` : rien ne les lançait plus depuis le retrait de la vérification de la queue (commit `2515ba3bb`), le lecteur créant ses réseaux sans banc | Les formes fixes (`nets/gmfss/conv_shape.cu`), seules lancées déjà avant ; l'essai `KIRARI_AB_GMFSS_JOIN_PHASES` et les jonctions restent. Un ancien `play.toml` se relit, la clé ignorée |
| `upscale_advice`, le conseil « activé ou désactivé » de l'agrandissement, que plus aucune infobulle ne citait (et ses deux entrées de traduction) | `model_advice` et `work_height_advice`, qui disent déjà « agrandissement désactivé » en Économe |
| `PacketQueue::discard_before`, que l'audio n'appelait plus à son Flush | L'époque de chaque paquet, jugée à sa sortie de la file (`AudioPlayer`, sous-titres) |
| `media::default_attempts`, l'ordre d'essai des décodeurs matériels « par défaut » que seul son test lisait | `decoder_attempts` (`live/chain_facts.cpp`), selon le moteur et la carte |
| `core::usage_name` | `kUsageNames`, lu en place par `settings.cpp` |
| `span_fp8::size_supported` | `size_refusal`, que les noyaux natifs appellent déjà (vide : taille prise) |
| `BackendCaps::needs_host_sync` (`kBackendAbi` 76) : faux dans les deux modules, lu par personne | `Backend::wait` attend côté GPU partout |
