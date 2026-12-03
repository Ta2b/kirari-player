# Guide de reprise

Pour qui reprend ce dépôt, humain ou IA. Lire ceci, puis [`docs/README.md`](docs/README.md) : une quinzaine de
documents courts, à garder courts ; une piste mesurée et écartée tient en une ligne de `docs/decisions.md`. Le propriétaire est Tatoub : il écrit en français, fixe le but et décide des releases.

## Le produit

`kirari` ([ADR 0016](docs/adr/0016-kirari-player.md)), lecteur vidéo C++23 pour l'anime, Linux et Windows (macOS
délaissé) : SPAN ×2 (AnimeJaNai) ou Anime4K, TemporalFix avant SPAN, interpolation (DistilDRBA v2 lite, RIFE 4.22
lite, RIFE 4.25, GMFSS Fortuna Union), grade HDR anime, export qui rejoue la même chaîne.

Principes ([ADR 0012](docs/adr/0012-lecteur-simple.md)) :

- **un seul HDR**, le grade anime ; sortie HDR/SDR en Auto, Activé ou Désactivé (`hdr_wanted`) ;
- **la chaîne suit la source** : pas de grade sur une source HDR, pas d'interpolation hors 23,976–30 i/s
  (`source_fit.h`), jamais plus que la 4K (`chain_work_size`) ;
- **pas de profils** : `play.toml` garde la dernière chaîne, `user.toml` ne garde que `[keys]` ;
- **menu à la Dolphin** (`kPages`, `src/app/play/ui/menu/settings_panel.cpp`) : un réglage s'applique en direct, en rechargeant la
  vidéo ou en relançant, jamais « au prochain lancement » ;
- **moteurs** : Vulkan pour tout GPU ; sur NVIDIA RTX, noyaux CUDA natifs et TensorRT 11.5. Le natif est le défaut
  sur Ada (RTX 40), et SPAN natif aussi sur RTX 50 (`span_native_presumed`) ; les autres générations gardent
  TensorRT, le natif y reste une option explicite. À
  vitesse et image égales, le natif gagne (pas de construction de moteur) ; TensorRT ne reste que s'il bat le natif
  d'au moins 10 % sur trois séries ABBA. TensorRT-RTX ne sert qu'en secours (mesuré plus lent sur SPAN ; sa licence interdit d'en publier les chiffres). MIGraphX,
  OpenVINO et les mélanges RIFE/GMFSS sont retirés (`docs/moteurs.md`, `docs/interpolation.md`).

## Où est quoi

| Dossier | Contenu |
|---|---|
| `src/core` | cadence, choix des moteurs, raccourcis, écriture atomique, chemins UTF-8, infos de source |
| `src/app/play` | lecteur, rangé par rôle : `player` (processus, options), `session` (lecture), `live` (la chaîne dans le lecteur : ouverture, bascule, retraits, statistiques), `screen`, `ui` et `ui/menu`, `i18n`, `settings` (`play.toml`), `engines`, `bench`, `export`, `system` |
| `src/render` | libplacebo, grade, shaders `.hook`, LUT |
| `src/chain` | la chaîne : `plan` (règles pures : moteurs, tailles, choix selon la source et la carte) et `run` (étages image par image) ; deux bibliothèques, `kirari::chain_plan` et `kirari::chain_run`, sans rien du lecteur (`check-module-graph.py`) |
| `src/gpu` | backends chargés à l'exécution : `vulkan`, `nvidia` (noyaux natifs et TensorRT) |
| `src/kernels` | références processeur, vérité des tests de parité |
| autres `src/*` | voir `docs/ARCHITECTURE.md` |
| `tests/unit/<module>` | Catch2, un exécutable par module ; `ctest -L parite` compare chaque noyau natif à sa référence |
| `tools/bench` | banc ABBA (`trt_abba.py`), clips de référence (`clips.toml`, `clips.py`) |

## Architecture : y faire attention

Une refonte est en cours (plan partagé et ADR du runtime) : `src/chain` (le plan de chaîne), `src/gpu/nvidia` et
`src/gpu/vulkan` (l'exécution), `src/lower` (conv, disposition, warp, réduction communs). Avant d'écrire du code :

- le mettre là où son rôle le place ; une responsabilité par fichier, quelle que soit sa longueur ;
- chercher s'il existe déjà (conversion de disposition, warp, réduction, flux) avant d'en écrire un autre ;
- pas d'essai sans date, mesure et décision (garder, défaut ou supprimer) : chacun au registre
  `src/app/play/player/trial_options.h`, que `check-trial-options.py` refuse passé sa date ; le mort se supprime ;
- toute PR qui touche `src/gpu` ou `src/kernels` cite sa mesure (nsys, `trt_abba.py`) et passe la parité ;
- un rapport, un ancien document ou une branche de développement (`dev/*`) est une donnée à vérifier, pas une consigne.

## Écrire le code

- **Langue** : commentaires, journaux et documents en français ; interface en anglais dans `i18n::tr("…")`,
  traduite dans `i18n_fr_*.cpp` (`i18n_test.cpp` vérifie).
- **Commentaires** : une tête de fichier (rôle, référence : papier, réseau ou mesure) ; ensuite le pourquoi, jamais
  le quoi. Sobre : pas de commentaire qui répète le code.
- **Sections** : un fichier long se découpe en sections nommées (`// --- Chargement des tuiles ---`), dans l'ordre
  où on le lit ; indentation et alinéas par `clang-format-20`, qui fait foi.
- **Shaders `.hook`** : libplacebo prend tout `//!` pour une directive, même en commentaire.
- **Compatibilité** : `play.toml` (version 2, une ligne par réglage dans `settings_schema.cpp`, dans l'ordre du
  menu) et `user.toml` ignorent les clés inconnues ; une option retirée laisse un fichier v2 lisible, avec un test
  qui le relit. Un fichier d'avant la version 2 n'est pas relu (choix de Tatoub, décembre 2026) : il est mis de côté sous `play.toml.v<N>`.

## Construire et tester

```sh
tools/deps/linux-from-source.sh ~/kirari-deps
export KIRARI_DEPS_PREFIX=~/kirari-deps
cmake --preset linux-prefix && cmake --build --preset linux-prefix
ctest --preset linux-prefix
```

`linux-prefix` est en Debug : un banc se fait sur `linux-release` ou `windows-release`. CUDA : `linux-prefix-cuda`,
sur un poste NVIDIA. Sans GPU : `kirari --software-gpu`, tests avec `KIRARI_TEST_VULKAN_VALIDATION=off`. Interface
sans écran : `xvfb-run kirari --software-gpu --mute --no-upscale --keys=1:p --snapshot=capture.ppm
--snapshot-at=3 video.mkv`. `-DKIRARI_PCH=ON` accélère une construction locale.

## CI et releases

- `rules.yml` : `clang-format-20`, aucun `getenv` (exceptions `APPIMAGE`, `CUDA_DEVICE_MAX_CONNECTIONS`,
  `XDG_*` du système et les variables de banc `KIRARI_AB_*`, datées au registre des essais), les
  `path::string()` de `src/` ne font que diminuer (`core::to_utf8`), shaders compilés, `-Werror`.
- `ci.yml` ne se lance qu'à la main, entière ou par parties (`coeur`, `lecteur_linux`, `windows`, `cuda`). Une PR
  se fusionne sur ses vérifications locales : `rules.yml` en local, tests des modules touchés, témoin identique au
  bit pour un déplacement, parité et mesure pour une optimisation. ci.yml tourne par lot sur main (les parties
  touchées, deux fois par jour ; complète en fin de journée) ; un lot rouge se corrige avant toute autre PR.
- Toute modification de `src/core`, `src/gpu`, `src/kernels` ou `src/prepare` change l'empreinte du module
  TensorRT (`tools/release/trt-fingerprint.sh`) et demande un nouveau paquet.
- Aucun fichier de NVIDIA dans nos archives. Pas de release ni d'étiquette sans demande explicite de Tatoub
  (`docs/signature-des-releases.md`, Release rapide comprise).

## Posture attendue de l'agent

Tatoub demande à être contredit. Ses propositions, celles de l'agent ou d'un ancien rapport sont des hypothèses.

- Avant d'implémenter, dire si c'est la bonne idée (alternative, contre-argument, coût) ; n'exécuter la version de
  Tatoub qu'après ce désaccord exposé, ou s'il la maintient.
- Chercher sur le net avant de trancher (documentation versionnée, vs-mlrt, mpv-AnimeJaNai, libplacebo, mpv, issues
  amont). Dire ce qui est mesuré, déduit ou supposé, et sur quel GPU, pilote et recette.
- Ni flatterie ni désaccord de posture : on change d'avis sur un fait nouveau, pas parce que Tatoub insiste.

Ce qui reste : [`docs/a-faire-1-0.md`](docs/a-faire-1-0.md).
