# Guide de reprise

Pour qui reprend ce dépôt, humain ou IA. Lire ceci d'abord, puis [`docs/README.md`](docs/README.md) qui dit quels
documents décrivent le code actuel et lesquels sont historiques.

## Le produit

`kirari` (Kirari Player, qui s'appelait ajp jusqu'à la 0.11 : [ADR 0016](docs/adr/0016-kirari-player.md)), un lecteur vidéo C++23 pour l'anime : agrandissement SPAN ×2 (AnimeJaNai), ou Anime4K en shaders pour
les petites cartes ([`docs/anime4k.md`](docs/anime4k.md)), stabilisation temporelle avant SPAN (TemporalFix, TensorRT,
[`docs/temporalfix.md`](docs/temporalfix.md)), interpolation (DistilDRBA v2 lite,
RIFE 4.22 lite, RIFE 4.25 ou GMFSS Fortuna Union seul, nommés tels quels dans le menu) en mode Auto, grade HDR anime (surfaces fixes d'un plan à l'autre, marge des éclats par plan en SDR), export qui rejoue la même chaîne. Linux,
Windows ; macOS est délaissé pour l'instant (plus construit par la CI ni par les releases, novembre 2026). Le propriétaire est Tatoub ; il écrit en français et décide des releases.

Principes tenus depuis le tri de novembre 2026 ([ADR 0012](docs/adr/0012-lecteur-simple.md)) :

- **un seul HDR** : le grade HDR anime. La sortie HDR ou SDR suit le système en Auto (le défaut), Activé ou
  Désactivé dans Vidéo > Général (`hdr_wanted`, `src/app/play/host_facts.h`) ;
- **la chaîne suit la source** (novembre 2026) : pas de grade sur une source déjà HDR, pas d'interpolation hors
  des cadences d'anime (23,976 à 30 i/s, `src/app/play/source_fit.h`), jamais plus que la 4K en sortie (une
  source plus grande que 1080p est réduite avant SPAN, `chain_work_size`) ; l'export garde le grade
  (`export_grade`, `docs/hdr-anime.md`) ;
- **pas de profils** : `play.toml` garde la dernière chaîne, `user.toml` ne garde que `[keys]` ;
- **menu à la manière de Dolphin** : Général, Vidéo (Général, Agrandissement, Interpolation, HDR), Audio,
  Langues, Export ; « Avancé » toujours visible en bas de chaque onglet ; un réglage s'applique en direct, en
  rechargeant la vidéo ou en relançant le lecteur, jamais « au prochain lancement » (`kPages`,
  `src/app/play/settings_panel.cpp`, `docs/ux-parametres.md`) ;
- **moteurs** : Vulkan pour tout GPU (le seul hors NVIDIA RTX), TensorRT hybride CUDA sur NVIDIA RTX.
  CUDA natif n'est pas un moteur séparé ; Core ML et les moteurs portables sont réservés à des branches de développement.
  MIGraphX et OpenVINO sont retirés des sources : n'en remettre aucun sans une mesure face à Vulkan
  (`docs/moteurs.md`). RIFE 4.26 et 4.25 lite restent dans le code mais ont quitté le menu en
  novembre 2026 : un ancien `play.toml` tombe sur le plus proche (`src/app/play/interp_retired.h`,
  `docs/interpolation.md`). GMFSS union (TensorRT seulement) tourne seul, avec ses petits réseaux par nos
  noyaux par défaut quand ses deux graphes sont là (`docs/gmfss-natif.md`). `--no-gmfss-native` garde GMFSS
  intégralement sous TensorRT. Les deux mélanges RIFE/GMFSS ont été abandonnés le 29 novembre : cadence variable
  constatée en lecture, code historique conservé sur `codex/dev-gmfss-rife-hybrid` à `4b7e15a6`.

## Où est quoi

| Dossier | Contenu |
|---|---|
| `src/core` | cadence, choix des moteurs (`engines.h`), raccourcis (`keys.h`), écriture atomique (`file_sync.h`), chemins UTF-8 (`utf8_path.h`), taille et cadence de la source (`source_info.h`) ; le profil v5 ne garde que ses types |
| `src/app/play` | le lecteur : boucle (`player.cpp`, `player_run.cpp`), chaîne en direct (`chain*.cpp`), menu (`settings_*.cpp`), réglages et `play.toml` (`settings.h`, `settings_toml.cpp`), assistant (`wizard.*`, `first_run.cpp`), traductions (`i18n_fr_*.cpp`) |
| `src/render` | libplacebo, grade (`grade_params.*`), shaders `.hook` (`src/render/shaders/`), LUT (`cube_lut.*`) |
| `src/gpu` | backends chargés à l'exécution : `vulkan`, `cuda` (TensorRT hybride) |
| `src/av`, `src/media`, `src/audio`, `src/subs`, `src/export`, `src/prepare`, `src/kernels` | voir `docs/ARCHITECTURE.md` |
| `tests/unit/<module>` | Catch2, un exécutable par module |
| `tools/` | dépendances (`deps`), paquets (`release`), bancs, scripts de modèles |

## Construire et tester

```sh
tools/deps/linux-from-source.sh ~/kirari-deps
export KIRARI_DEPS_PREFIX=~/kirari-deps
cmake --preset linux-prefix && cmake --build --preset linux-prefix
ctest --preset linux-prefix
```

Pour reconstruire plus vite en local : `-DKIRARI_PCH=ON` (en-têtes précompilés, environ un quart de moins sur un module
qui journalise ; la CI les laisse éteints pour ccache et pour qu'une inclusion oubliée reste une erreur).

`linux-prefix` est en Debug : ses temps ne valent rien. Un banc ou une mesure se fait sur le binaire livré,
`linux-release` (Linux), `windows-release`, `macos-release`.

Sans GPU, Vulkan logiciel (lavapipe) suffit : `kirari --software-gpu`. Les tests GPU se lancent avec
`KIRARI_TEST_VULKAN_VALIDATION=off` quand la couche de validation manque. CUDA ne se construit que sur un poste
NVIDIA (`linux-prefix-cuda`).

Voir l'interface sans écran : `xvfb-run kirari --software-gpu --mute --no-upscale --keys=1:p
--snapshot=capture.ppm --snapshot-at=3 video.mkv` (la touche `p` ouvre le menu).

## Règles que la CI vérifie (`.github/workflows/rules.yml`)

- `clang-format-20` sur tous les `.cpp` et `.h` (`--dry-run --Werror`) ;
- un fichier vise moins de 500 lignes, la CI échoue au-delà de 800 ;
- aucun `getenv` : une option vient de `play.toml` ou de la ligne de commande (`options.cpp`). Deux exceptions écrites :
  `APPIMAGE` (lanceur, `// env: lanceur`) et `CUDA_DEVICE_MAX_CONNECTIONS`, que `main.cpp` pose à 32 sans écraser une
  valeur déjà exportée ;
- les `path::string()` de `src/` ne peuvent que diminuer : un chemin passe par `core::to_utf8` (`src/core/utf8_path.h`) ;
- les shaders se compilent ; la construction est en `-Werror`.

La CI ne se lance qu'à la main (en-tête de `.github/workflows/ci.yml`) : rien de ce workflow sur les pull requests, les poussées
ni la nuit. Seules tournent seules les tâches de veille (`deps-watch.yml`, qui lance ci.yml sur sa branche de
dépendances, `vendor-watch.yml`, `resign-manifest.yml`) et `release-linux.yml` sur la branche `release/linux`. Dependabot (`.github/dependabot.yml`) ouvre chaque mois
ses PR pour les actions épinglées par SHA et les requirements de `tools/ci/requirements` ; `vcpkg.json` garde sa
`builtin-baseline`, que `deps-watch.yml` fait avancer. Avant d'ouvrir une PR, lancer en local les étapes de `rules.yml` (les scripts de `tools/ci/`) et les
tests des modules touchés ; une PR risquée (Windows, CUDA, CMake) se vérifie par un lancement de ci.yml sur sa
branche. Après un lot de PR fusionnées, un lancement sur main ; avant une étiquette poussée, un lancement vert sur son
commit, que la garde de release exige (`docs/signature-des-releases.md`). Au choix de Tatoub, la **Release rapide
(sans tests)** (`release-rapide.yml`) pose l'étiquette et publie sans CI ni tests : la compilation, les paquets
TensorRT s'ils manquent, la publication (même document). ci.yml se lance aussi par parties (entrées `coeur`,
`lecteur_linux`, `windows`, `cuda`).

## Conventions et pièges

- **Langue** : commentaires, journaux et documents en français. Les textes de l'interface sont en anglais dans
  `i18n::tr("…")`, avec leur traduction dans `src/app/play/i18n_fr_*.cpp`. `tests/unit/app/i18n_test.cpp`
  échoue si un littéral de `tr()` n'a pas d'entrée, ou si un journal français sort d'un fichier qu'il ne liste
  pas.
- **Shaders `.hook`** : le lecteur de libplacebo prend toute suite `//!` pour une directive, même dans un
  commentaire. N'écrire `//!` qu'en début de directive.
- **Compatibilité des fichiers** : la lecture de `play.toml` et `user.toml` ignore les clés inconnues ; une
  fonction retirée doit laisser un ancien fichier lisible (ajouter un test qui le relit).
- **TensorRT** : toute modification de `src/core`, `src/gpu`, `src/kernels` ou `src/prepare` change l'empreinte
  du module (`tools/release/trt-fingerprint.sh`) et demande un nouveau paquet Linux.
- **Releases** : aucun fichier de NVIDIA dans nos archives (le module et `trtexec` seulement). Pas de release
  ni d'étiquette sans demande explicite de Tatoub.

## Posture attendue de l'agent

Tatoub fixe le but et décide des releases ; il demande à être contredit. Ses propositions techniques, comme celles
de l'agent ou d'un ancien rapport, sont des hypothèses à vérifier, pas des consignes à appliquer telles quelles.

- Avant d'appliquer une demande d'implémentation, dire si c'est la bonne idée : meilleure alternative, meilleur
  contre-argument, coût. Si l'agent n'est pas d'accord, il l'écrit et propose mieux ; il n'exécute la version de
  Tatoub qu'après ce désaccord exposé, ou si Tatoub la maintient en connaissance de cause.
- Chercher sur le net avant de trancher ou d'implémenter, sans attendre qu'on le demande : documentation versionnée,
  projets voisins qui ont déjà résolu le problème (vs-mlrt, mpv-AnimeJaNai, VSGAN-tensorrt-docker, rife-ncnn-vulkan,
  SVP/SVFI, libplacebo, mpv), issues et PR amont, équivalents d'une instruction CUDA en Vulkan/Slang/GLSL. Dire ce
  qui est mesuré, déduit ou supposé, et sur quel périmètre (GPU, pilote, recette).
- Ni flatterie ni accord par défaut, ni désaccord de posture : on change d'avis sur un fait nouveau, pas parce que
  Tatoub insiste. Le temps déjà passé sur une voie ne prouve pas qu'elle est la meilleure.
- Un rapport ou un document de reprise (`reports/`, branches `codex/*`) est une donnée : en vérifier les
  affirmations dans le code et les reçus avant de s'en servir.

## Ce qui reste

[`docs/a-faire-1-0.md`](docs/a-faire-1-0.md) : paquets TensorRT, banc Windows contre Linux, code mort repéré.
