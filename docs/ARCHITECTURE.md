# Architecture

Le lecteur part des réglages de `play.toml` (`PlaySettings`, `src/app/play/settings/settings.h`) : `app` en tire la
chaîne (`chain_setup.cpp`), ouvre les moteurs et lance les threads ; les autres modules exécutent ce que la
chaîne leur demande. `core` garde les briques partagées (cadence, choix des moteurs, raccourcis, fichiers). Le
profil TOML v5 y reste pour ses types (règles, modèles) ; `resolve()`, le `Plan` et `Capabilities` sont retirés.

## Modules

Un dossier de `src/` = un module = une cible CMake `kirari::<nom>`, déclarée par
`kirari_add_module` avec ses dépendances. Le graphe est acyclique : `app` dépend de
tout, rien ne dépend de `app`. `kernels` est une feuille ; `media`, `subs`,
`audio`, `lower` et `gpu_span_fp8` ne dépendent publiquement que de
`core_types` (et `media` de `kernels`, dont il lit la règle SD et l'analyse d'image).

| Module | Responsabilité | Thread |
|---|---|---|
| `core` | Cadence, choix des moteurs (`engines.h`), raccourcis (`keys.h`), écriture atomique (`file_sync.h`), chemins UTF-8, taille et cadence de la source (`source_info.h`) ; les types du profil v5 | main |
| `core_types` | Contrats entre modules : `types.h`, `inbox.h`, `messages.h`, `frame.h`, `thread.h`, `gpu_device.h`, `ring.h` | aucun |
| `core_log` | Canal de journal de chaque module, puits installés par `app` | aucun |
| `av` | Le texte d'un code AVERROR de FFmpeg (`av_error.h`), en-tête seul : `core` ne lie pas FFmpeg | celui de l'appelant |
| `media` | Démultiplexage, décodage matériel, horodatage | source |
| `gpu` | Ring de sortie, backends chargés à l'exécution (`backend.h`, `kernel_ops.h`) | thread du lecteur qui les appelle |
| `lower` | Représentation interne des réseaux ONNX, du moteur Vulkan (import ONNX, passes, interpréteur CPU de référence) | celui de l'appelant |
| `gpu_span_fp8` | Paquet de poids du SPAN entier en FP8 (noyaux CUTLASS du backend TensorRT, `docs/span-fp8-cutlass.md`) | celui de l'appelant |
| `prepare` | Construction des moteurs TensorRT (`trtexec`), cache des moteurs, découpe des ONNX | thread « install » ou celui de l'appelant |
| `audio` | Décodage audio, sortie SDL3, horloge | audio |
| `subs` | Rendu libass en atlas bornés | subs |
| `render` | Composition libplacebo, grade, sous-titres, OSD | main |
| `export` | Encodage matériel ou SVT-AV1, mux MKV, MP4 ou MOV avec les pistes choisies à la lecture (SDR seulement) | export |
| `app` | Boucle SDL3, swapchain (libplacebo), commandes, interface, threads | main |
| `kernels` | Spécification des noyaux, référence CPU FP32, demi-flottants | aucun |

Chaque thread n'attend que sa boîte `Inbox`, bornée par type de message.

### Graphe des cibles

Une flèche va d'une cible vers ce qu'elle lie ; « privé » ne se propage pas.

```
core_types ─────────────────────────────── (bibliothèque standard seulement)
core_log ── spdlog
av ──────── FFmpeg (en-tête seul)
core ────── core_types · privé : toml++
kernels ─── (feuille)
subs ────── core_types · privé : libass, core_log
audio ───── core_types · privé : av, FFmpeg, SDL3, core_log
media ───── core_types, kernels · privé : av, FFmpeg, Vulkan, core (écriture atomique), core_log
lower ──── core_types · privé : kernels, core_log
gpu_span_fp8 core_types
gpu ─────── core, kernels
prepare ─── core, gpu · privé : toml++, core_log
render ──── core, subs
export ──── core_types, kernels · privé : av, FFmpeg, Vulkan, core_log
app ─────── tout, dont core_log
```

`lower` lit les demi-flottants de
`kernels/ref/half.h`, la seule implémentation du dépôt.

## Contrats entre modules

Les contrats vivent dans `core_types`, sans dépendance : chaque module les
inclut sans tirer FFmpeg, Vulkan ni spdlog.

### Images décodées (`core/frame.h`)

`media` livre des `DecodedFrame` ; `FrameData` décrit leurs plans sans exposer
FFmpeg. Mémoire hôte : `host_plane` et `host_stride`. Mémoire GPU : `native_plane`
(`CUdeviceptr`, `VkImage`, `ID3D11Texture2D*`…) et, pour la mémoire linéaire
CUDA, `native_pitch` en octets (0 pour une image opaque ou hôte). L'attente avant
lecture est `ready_event` : un `CUevent`, ou le sémaphore timeline de l'`AVVkFrame`
sous Vulkan, dont `ready_value` donne la valeur (0 pour un `CUevent` ou sans
attente). Une image Vulkan à plusieurs `VkImage` est refusée : une seule attente
par image.

Une image Vulkan se lit entre `begin_vulkan_access()` et `end_vulkan_access()`,
sous le verrou de l'`AVVkFrame` : le décodeur peut garder l'image comme référence
et la relire pendant que le lecteur la tient. La soumission attend `wait_value`,
part de la disposition et de la file notées dans l'image, et signale
`signal_value` ; `end_vulkan_access()`, appelé juste après `vkQueueSubmit`, note
la nouvelle valeur et la nouvelle disposition (rien si rien n'a été soumis).
`ready_value` n'est qu'un instantané de la livraison. Une `FrameData` qui ne
redéfinit pas l'accès Vulkan le refuse (`FormatUnsupported`). L'accès dit aussi
comment l'image a été créée (`usage`, `flags`, `format`) : échantillonnable à
format mutable, au format multiplan de NV12, P010 ou P016, un backend en lit les
plans en place par des vues d'un plan ; sinon il la copie une fois dans un tampon
qu'il relit pour les opérations suivantes sur la même image (mesure, remplissage
RIFE, ingestion), tant que l'image vit.

### Horodatage inconnu

Un pts inconnu vaut `kNoPts` (`std::numeric_limits<std::int64_t>::min()`, la
valeur d'`AV_NOPTS_VALUE`) partout où un pts tient dans un `std::int64_t` :
`DecodedFrame`, `media::Packet`, `RingFrame`. `media` traduit `AV_NOPTS_VALUE`
en `kNoPts` ; jamais un 0 inventé, même après un flush. Un module qui préfère
`std::optional` (`core/cadence`) passe par `known_pts()` et `pts_or_unknown()`,
les deux seules conversions ; `stamp_of()` en fait usage pour la cadence. Un
calcul sur un pts écarte d'abord `kNoPts`.

### Paquets audio et sous-titres (`media/source.h`, `media/packet.h`)

Le thread source lit le fichier et décode la vidéo dans la même boucle : une file
annexe pleine arrêterait aussi la vidéo. Jusqu'à ce que `gpu` accepte la première
image d'une époque (démarrage, ou seek exact qui décode et jette jusqu'à la cible),
la source n'attend jamais une file annexe : un paquet refusé attend dans une
réserve FIFO par piste, plafonnée en octets (`SourceLinks::reserve_bytes`) et
vidée au Flush et au Seek ; au-delà, refus `PacketBacklog`. Ensuite, une file
pleine fait attendre son `Credit`, ce qui cale la lecture sur l'horloge audio. En
retour, `audio` et `subs` retirent leurs paquets à leur propre rythme, jamais selon
la vidéo ni la première image. Une `PacketQueue` se borne en durée et en octets,
pas en nombre de paquets (TrueHD, rafales ASS). Vulkan ne décode par défaut que
les codecs Vulkan Video (H.264, HEVC, AV1, VP9) ; les décodeurs FFmpeg par compute
shaders (FFV1, ProRes…) demandent `DecoderOptions::vulkan_compute`. Sous TensorRT,
le décodage logiciel prend ce que NVDEC refuse (H.264 10 bits des fansubs, VP9
profils 1 et 3) : un repli avant la première image rouvre le décodeur en logiciel
sur tous ses threads et rejoue les paquets déjà envoyés, et le backend envoie ces
images par un tampon épinglé sur une file de transfert (`host_upload.h`).

### Départ de la lecture (`app/play/session/session.cpp`)

Au démarrage et après chaque seek, la session choisit la première image de l'époque puis la rend ; l'horloge
(`Stages::play`) ne part de son pts qu'une fois ce rendu fait (`Session::shown_at`). Le premier rendu compile
les shaders de libplacebo et du pilote : plus d'une seconde sous lavapipe sans cache, pendant laquelle une horloge
déjà partie aurait fait sauter autant d'images. `--seconds=S` compte depuis ce même instant, et quitte : c'est
un arrêt demandé, l'épisode suivant du dossier ne s'enchaîne pas (A13-14).

### Appareil de rendu (`core/gpu_device.h`)

`app` crée l'appareil de rendu (la swapchain est celle de libplacebo, `placebo_open.cpp`) et le décrit par
`GpuDevice` : API, identifiants
PCI (le fabricant s'en déduit par `vendor_from_pci`, jamais du nom), nom, UUID de
16 octets, LUID sous Windows, version du pilote. Sous Vulkan, `VulkanDevice` porte
ce que libplacebo et FFmpeg demandent pour partager un `VkDevice` : handles
opaques, `vkGetInstanceProcAddr`, version d'API, extensions et fonctionnalités
activées, familles de files, files graphique, calcul et décodage vidéo, et le
verrou `lock_queue` / `unlock_queue` qu'un module prend autour de chaque
soumission. La file de calcul décrite est celle des moteurs : libplacebo n'emploie
que la première file de chaque famille, et les moteurs prennent la suivante quand
l'appareil en a une (sous Linux, ANV en expose deux par `ANV_QUEUE_OVERRIDE`), ou une
autre famille sous MoltenVK ; le verrou n'est alors pas donné. Sans file libre, ils
partagent celle de libplacebo sous son verrou, et le réseau d'un autre runtime y est
fait de façon synchrone : aucune soumission n'y attend un signal que l'hôte donnera
plus tard, qui retiendrait l'affichage. `DeviceUuid` n'a qu'une définition, partagée
par `media` et `gpu`.

`app` prête ce même appareil à FFmpeg (`app/play/screen/vulkan_share.h`, un
`media::HwDeviceSource`) : l'écran le crée avec les extensions et les files Vulkan
Video, et FFmpeg y décode et y encode. Le décodeur Vulkan Video rend alors des
images que le backend Vulkan lit en place (`VulkanImageAccess`), sans copie hôte ;
VA-API et les autres API sans partage restent copiées. À l'export, quatre chemins
évitent la relecture hôte quand ils le peuvent. Sous TensorRT, quand NVENC encode
à la taille de la chaîne, l'étage gpu écrit chaque image en P010 ou NV12 tramé
directement dans une image du pool de l'encodeur (`KernelOps::write_yuv`,
`app/play/export/export_sink.h`) : ni ring, ni libplacebo, ni copie. Sinon NVENC lit des
tampons Vulkan exportés vers CUDA (`media::CudaDriver::import_memory`), l'encodeur
Vulkan Video reçoit ses propres images rendues dans leurs plans
(`placebo_export_vulkan.cpp`), et tout autre encodeur lit ou charge des tampons hôte.
C'est pourquoi Vulkan Video passe en tête sur une AMD, et sur une Intel quand l'appareil du
rendu lui est prêté, avant AMF et Quick Sync (`export/encoder_choice.cpp`).

### Backends (`gpu/backend.h`, ABI 29)

Chaque backend est une bibliothèque chargée à l'exécution. La frontière passe des
types C++ (`std::string`, `std::function`, `std::expected`) : le backend se
construit avec la même bibliothèque standard que le lecteur. Le chargeur lit
`kirari_backend_abi()` et `kirari_backend_layout()`, puis `check_backend_abi()` refuse
une autre version ou une autre empreinte binaire (`AbiMismatch`) avant d'appeler
`kirari_backend_create(kBackendAbi, &init)`. L'empreinte `kBackendLayout` couvre la
taille et l'alignement de chaque type qui traverse la frontière et la bibliothèque
standard (libstdc++ et son ABI de `std::string`, libc++, STL de MSVC et son CRT) :
elle trahit des en-têtes changés sans changement de `kBackendAbi`. Les quatre
points d'entrée sont `noexcept` (sous MSVC, une exception sortie d'une fonction
`extern "C"` est un comportement indéfini) ; `BackendAbiFn`, `BackendLayoutFn`,
`BackendCreateFn` et `BackendDestroyFn` typent les adresses lues par `dlsym`.

`BackendInit` porte l'appareil de rendu, le dossier de cache, le journal du
backend et l'adresse où écrire le refus quand la création échoue, valable le temps
de l'appel. `enqueue()`, `signal()` et `wait()` rendent l'erreur de l'API
(`enqueueV3`, `vkQueueSubmit`, perte de l'appareil) en refus nommé. Un backend
alloue ses tenseurs (`alloc_tensor`, un `TensorBuffer` qui libère à sa
destruction) et expose par `kernels()` les noyaux de `kernels/spec.h` sur ses
tenseurs (`gpu/kernel_ops.h`) : ingestion YUV vers RGB planaire,
rééchantillonnage Spline36, bilinéaire ou Area, remplissage mod-64 et recadrage de
RIFE, warp et mélange à l'instant t, écriture d'un slot du ring en RGBA16 UNORM,
mesures de coupe et de pire bloc 32 × 32 relues sans attente pour la paire
suivante. Un format ou une taille hors contrat est un refus nommé, avant toute
soumission.

Le backend TensorRT sait aussi charger RIFE « fusionné » (`BackendCaps::rife_fused`, `docs/rife-fusionne.md`) : un
manifeste `.rifefused`, dérivé par `prepare/rife_split.h` à côté des six petits ONNX qu'il nomme, tient la place de
l'ONNX de RIFE dans `build()` (six constructions trtexec, un `Artifact` dont la clé liste les six moteurs) et dans
`load()` (un `Engine` qui enchaîne les six contextes et les noyaux de colle `nets/rife/fused_kernels.cu` sur le flux du
backend, capturés dans un seul graphe CUDA). `enqueue()` le prend comme le moteur entier ; la reconnaissance du
modèle et chaque refus se jugent côté lecteur (`chain_setup.cpp`), qui garde le RIFE entier en repli.

Même chose pour DistilDRBA (`BackendCaps::drba_fused`, `docs/drba-fusionne.md`) : un manifeste `.drbafused`
(`prepare/drba_split.h`) nomme quatre ONNX (l'encodeur en lot de trois images et les trois blocs), `build()` en fait quatre
moteurs, `load()` un `DrbaFusedEngine` qui enchaîne les quatre contextes et les noyaux `drba_fused_kernels.cu` dans un seul
graphe CUDA, avec les deux entrées `pair01` et `pair12` du moteur entier ; le repli sur celui-ci se juge dans
`prepare_distil_drba` (`player_engines.cpp`).

Durées de vie : chaque `Engine` et `TensorBuffer` meurt avant le `Backend` qui l'a
créé, donc avant `kirari_backend_destroy` et le déchargement de la bibliothèque, où
vit leur code. Une opération qui lit une `DecodedFrame` en garde une copie de
`frame.data` jusqu'à la fin de sa lecture côté GPU, constatée sans attente hôte :
l'image ne revient au pool du décodeur qu'ensuite. `write_ring` relâche les imports
des générations précédentes du ring au premier appel d'une plus récente.

### Ring de sortie (`core/ring.h`)

`render` alloue les slots RGBA16 UNORM et les exporte (`RingSlotDesc` : image,
mémoire et sémaphore timeline exportés). `gpu` écrit un slot, signale une valeur
impaire et envoie `RingFrame` au thread main (slot, pts, paire de sources, instant
t, `REPEATED`, coupe, époque, valeur à attendre). Main signale la valeur suivante
après son rendu et renvoie `release_of(frame)`, un `SlotFree` (slot, valeur,
génération du ring). Un seul écrivain à la fois par slot : la suite des valeurs
croît sans attente hôte.

Chaque `RingFrame` reçu rend son slot, même une image jetée (époque passée,
retard) : main soumet l'attente et le signal sans rien dessiner. Un slot passe
d'un côté à l'autre en `VK_IMAGE_LAYOUT_GENERAL` (`kRingLayout`) ; vers CUDA, main
le cède à `VK_QUEUE_FAMILY_EXTERNAL`, et sur le même `VkDevice` l'image est en
partage concurrent, échantillonnable et inscriptible. Un ring recréé change de
génération : `gpu` cesse d'écrire l'ancienne et ignore ses `SlotFree` ; main ne
présente plus ses images mais attend leur valeur, et ne détruit l'ancien ring
qu'après le premier `RingFrame` de la nouvelle génération et la fin de ces
attentes côté GPU.

`RingFrame::submitted_us` est l'instant hôte où `gpu` a soumis l'image. Main mesure
le retard de chaque image, de cette soumission au tour où il la voit écrite, et en
garde la médiane des neuf dernières (`app/play/session/frame_latency.h`, mesures hors de
0 à 1 s ignorées). `gpu` la lit avant chaque paire : un instant dont le pts précède
`ready_media_us` (au plus tôt une période de sortie, au plus tard ce retard) serait
jeté par main une fois prêt, et n'est pas calculé. Sous surcharge, le GPU cesse
ainsi de prendre du retard sur des images que personne ne verra.

### Écran et cadence (`core/pacing.h`)

L'écran se lit dans `app/play/screen/host_facts.h` (relevés de l'écran) ; la sortie HDR ou SDR se décide dans `app/play/chain/plan/hdr_output.h` (`system_hdr`) et `display_edid.h` (OLED, pic).
Sur un écran fixe, `lock_factor()` donne le facteur qui cale k vsyncs par image et
`vsync_lock()` la vitesse de lecture qui rattrape l'écart, à facteur fixe ; l'Auto vise les instants de
présentation (`core/free_grid.h`).

### Retour de présentation (`--present`, docs/adr/0011-presentation-en-boucle-fermee.md)

L'écran (`PlaceboScreen`) choisit un niveau (`present_level.h`) : Open, la présentation d'aujourd'hui ;
Wayland (`wp_presentation`) ; Wait (`vkWaitForPresent2KHR` sondé) ; Timing et TimingAbsolute
(`VK_EXT_present_timing`, une date visée seulement à `--present=auto` ou `timing-absolute`). Au défaut `--present=wait`, le niveau qui date passe devant le sondage :
Wayland sous CachyOS, Timing sous Windows et X11 quand le pilote l'offre, Wait sinon. Chaque présentation porte un identifiant (`core/present_ledger.h`) ; les dates
relues sans attente, sur main, nourrissent `core::VblankClock`. `Screen::vblank_grid()` en rend la grille en
fréquence fixe : `Session::set_display` y prend la fréquence réelle, `LiveSettings::vsync_grid` la phase des
vblanks, et, à `--vsync-index`, `Session::pick` le numéro du vblank de chaque image (`core::VsyncPicker`).
L'état VRR qu'il lit (`vrr_state`) prime sur l'ioctl. Au niveau Wayland, chaque retour dit l'état
(`wayland_refresh_state`) : un rafraîchissement nul (VRR de KWin en plein écran) ou une image hors vblank retire
la grille.

## Threads

Un thread se lance par `start_thread()` (`core/thread.h`), jamais par un
`std::jthread` construit à la main. Un refus du système (`std::system_error`)
devient `ThreadUnavailable`, rendu par `std::expected`. Le corps reçoit un
rapporteur : une exception qui s'en échappe devient `ThreadFailed` et lui est
remise, et le thread s'arrête sans emporter le processus. Un module dont le
thread démarre dans `start()` plutôt que dans son constructeur peut ainsi
rendre le refus à son appelant.

Threads du lecteur : main (SDL, interface, rendu), source (lecture et décodage),
audio, sous-titres, prepare (la chaîne GPU), et, à `--ring-watcher`, `veilleur` (attend l'écriture des slots
de l'anneau et réveille main, `ring_watcher.h`). Threads des backends, lancés au
premier besoin : `envoi` (backend Vulkan : copie des images hôte vers les tampons
d'envoi, attendue seulement quand le lot part). Chacun n'attend que sa boîte `Inbox`.

## Journal

spdlog en `SPDLOG_USE_STD_FORMAT`, par la cible `kirari::core_log` :

- un module journalise par `log_channel("<module>")`, jamais par le journal par
  défaut ni par le registre de spdlog ; son `log.h` ne fait que nommer le canal ;
- `app` appelle `install_log_sinks()` depuis main, avant de lancer les threads ;
  tous les canaux partagent alors un répartiteur, si bien qu'un puits installé
  plus tard (fichier, OSD) reçoit aussi les messages des canaux déjà créés ;
- le niveau d'un canal est celui du journal par défaut à sa création ;
- un backend écrit par `BackendInit::log`, que `app` relie à un canal ; ses
  propres canaux y vont par `install_module_log_sinks()`, un répartiteur à lui,
  sans toucher au journal par défaut : sous Windows, `spdlog.dll` est partagé avec
  le lecteur, et y poser le rappel le ferait se rappeler lui-même.

## Moteurs

Seul notre moteur Vulkan est livré dans les paquets (Linux, Windows). TensorRT est un
paquet facultatif : l'écran « Moteur » du premier lancement le propose sur une
NVIDIA RTX (`core/engines.h`), et Vidéo > Général permet d'en changer. Ses noyaux CUDA
spécialisés restent intégrés au backend ; le CUDA natif n'est pas un choix indépendant. La
stabilisation temporelle (TemporalFix, `docs/temporalfix.md`) ne tourne que sous
TensorRT pour l'instant. Les autres moteurs restent en développement sur des branches dédiées.

## Moteur de réseaux Vulkan : copies

`vk_backend` abaisse chaque graphe ONNX en dispatchs GLSL (`--profile-dispatches` donne le temps
GPU par shader, puis par nœud). Les copies se réduisent en trois temps :
- tenseurs sans copie (`net_alias.h`) : entrées d'un Concat écrites en place par leur producteur,
  même quand une Conv ou un noyau élément par élément les lit aussi (au pas de pixel du Concat : le
  Concat final du SPAN n'a plus de copie, comme sous TensorRT), sorties de Split et de Slice lues dans
  leur source, Reshape renommés. Une Conv à matrices coopératives qui lit une telle tranche compte K
  sur ses propres canaux (`ckp`, `net_params.h`), pas sur le pas de pixel de son parent ;
- `net_hoist.h`, un Resize qui réduit remonté devant le Concat, le Reshape (lot et canaux) et le
  Split (lot > 1) qui le précèdent : Resize traite chaque canal à part, le résultat est identique
  bit à bit et les copies se font à la taille réduite ; seuls les Concat à lecteur unique dont une
  entrée devrait être copiée, et les Resize qui réduisent, sont réécrits ;
- RIFE v4.25 en [1,11,768,1280], RTX 4070 Ti : copies 37 dispatchs / 2,2 ms → 25 / 0,9 ms, total
  13,2 → 11,9 ms (`kirari_vk_backend_tests "[.rife_profil]"`, médiane de 20 exécutions).
Restent : le Concat des deux premières entrées de GridSample (lot 2), le dernier Concat de 28
canaux lu en pleine taille, et le Split Nhwc16 → Nchw de la sortie du flot.

## Construction sous Linux

Les préréglages `linux-prefix*` lient chaque exécutable et bibliothèque partagée
avec `--disable-new-dtags` (`KIRARI_TRANSITIVE_RPATH`) : un `DT_RPATH` vaut aussi pour
les dépendances indirectes, et les bibliothèques FFmpeg du préfixe, sans RUNPATH,
se trouvent sans `LD_LIBRARY_PATH`.

## Règles de code

- C++23 pour l'hôte, avec `expected`, `format`, `print`, `span`, `ranges`,
  `jthread` et initialiseurs désignés. Modules C++, `generator`, `stacktrace`,
  `flat_map`, `mdspan`, `move_only_function` interdits. `.cu` en C++20.
- Un fichier, une responsabilité ; aucune limite de longueur ([ADR 0017](adr/0017-runtime-et-arborescence.md)).
- Aucun `getenv` : toute option vient de `play.toml` ou de la ligne de commande (`src/app/play/player/options.cpp`).
- Erreurs : `std::expected<T, Refusal>` ; une exception ne traverse jamais un
  module ni la boucle d'un thread. Une valeur hors plage est refusée, jamais
  corrigée en silence.
- Aucun global mutable ; chaque thread possède ses données.
- Journal : la convention de la section Journal.
- Tests : Catch2, un exécutable par module dans `tests/unit/<module>/`. Tous les
  tests passent sous ASan et UBSan, et sous TSan, lecteur compris (Xvfb et
  lavapipe en CI). Sous Windows, la CI construit avec MSVC et `/WX` puis lance
  les tests de core, media, prepare, subs et app (préréglage `windows-ci`).
- Code repris d'un dépôt existant : dépôt et commit d'origine en tête de fichier,
  et un test de parité avant sa première modification.

## Décisions

Les décisions d'architecture vivent dans `docs/adr/`, une par fichier.
