<p align="center">
  <img src="tools/release/linux/kirari.png" alt="Logo Kirari Player" width="128" height="128">
</p>

<h1 align="center">Kirari Player</h1>

<p align="center">
  <strong>Agrandissement IA, interpolation d'images et grade HDR anime en temps réel — dans un lecteur vidéo natif C++23.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-MPL%202.0-blue.svg" alt="Licence MPL 2.0"></a>
  <img src="https://img.shields.io/badge/version-0.13.0-informational.svg" alt="Version 0.13.0">
  <img src="https://img.shields.io/badge/plateformes-Linux%20%C2%B7%20Windows-lightgrey.svg" alt="Linux et Windows">
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>Français</strong>
</p>

---

**Kirari Player** (`kirari`, du japonais *きらり*, un éclat qui scintille) est un lecteur vidéo conçu **uniquement pour l'anime**. Double-clic sur un épisode et c'est parti : aucun script VapourSynth, aucune configuration mpv complexe, aucune compilation TensorRT au premier lancement et aucun moteur IA externe à installer.

## Points forts

- **Pensé pour l'anime.** Chaque étape est réglée pour l'animation 2D : modèles entraînés sur l'anime, traits nets et aplats propres, détection des coupes de scène et des dessins tenus, interpolation réservée aux cadences d'anime (23,976 à 30 i/s).
- **Agrandissement temps réel.** Agrandissement ×2 par **AnimeJaNai** (SPAN) ou **ArtCNN**, et shaders **Anime4K** pour les petites cartes et GPU intégrés. Stabilisation temporelle **TemporalFix** facultative avant l'agrandissement pour calmer le grain et le scintillement de compression.
- **Interpolation adaptée à l'animation.** **DistilDRBA v2 lite**, **RIFE** (4.22 lite / 4.25) ou **GMFSS Fortuna Union**, jusqu'à la fréquence de l'écran (compatible VRR). Le mode **Auto** adapte la chaîne à la carte, à l'écran et à la vidéo, et redescend tout seul si la carte ne suit plus.
- **Grade HDR anime.** Convertit l'anime SDR en HDR10 (PQ BT.2020) avec une courbe pensée pour l'animation, extension de gamut vers le P3, luminosité stable d'un plan à l'autre et noirs OLED purs. La sortie suit automatiquement le HDR du système (ou applique le même grade en SDR). *Note : le détecteur local d'éclats/lumières est en cours de réécriture complète après le retrait de l'ancien détecteur par blocs ; le grade actuel repose sur une courbe globale propre.*
- **Backends GPU natifs et autonomes.** Noyaux **CUDA** maison sur les NVIDIA RTX (aucune DLL NVIDIA redistribuée, démarrage instantané sans TensorRT) et moteur compute **Vulkan** livré avec le lecteur pour AMD, Intel et les anciennes NVIDIA.
- **Le confort d'un lecteur anime au quotidien.** Sous-titres `libass` multi-threads, sélection de langues préférées, passage des génériques, reprise de lecture, épisode suivant, Discord Rich Presence, synchronisation AniList et MyAnimeList, et export hors ligne expérimental (rejouant exactement la même chaîne vers MKV/MP4/MOV).

## Cartes graphiques et appel aux testeurs

| Carte | Moteur | État |
|---|---|---|
| **NVIDIA RTX** (Turing / Ampere / Ada / Blackwell) | **CUDA** (noyaux natifs, livré) | Principalement développé et mesuré sur RTX 4070 Ti (Linux). À l'ouverture, un verdict compare la sortie SPAN à la référence Vulkan et bascule automatiquement sur Vulkan au moindre écart. |
| **AMD, Intel, NVIDIA GTX** | **Vulkan** (shaders compute, livré) | Agrandissement, interpolation et TemporalFix inclus. **Testé sur une AMD Radeon RX 6500** (RDNA 2, Linux, Mesa RADV, sans unités matricielles) : DistilDRBA v2 lite ×2 tient le temps réel en 1080p (environ 14 ms par image) et RIFE 4.25 passe avec peu de marge (environ 29 ms) ; l'agrandissement AnimeJaNai (SPAN) est bien trop lourd pour la lecture sur une telle carte (environ 120 ms par image en 720p), mais sert à l'export. Pas encore mesuré sur Intel, AMD RDNA 3/4 ni sous Windows. Anime4K prend le relais sur les petites cartes et iGPU. |

> [!IMPORTANT]
> **Appel aux testeurs AMD, Intel, Windows et RTX 20/30/50 !**
> La majorité des mesures actuelles viennent de deux machines Linux : une RTX 4070 Ti et une AMD Radeon RX 6500. Si vous testez Kirari sur **AMD Radeon (RDNA 2/3/4)**, **Intel Arc / iGPU**, **Windows** ou **RTX 20/30/50**, partagez vos résultats via le [modèle d'issue Benchmark GPU / Autotune Vulkan](.github/ISSUE_TEMPLATE/benchmark.yml) !
> Lancer `kirari --vk-autotune --stats=stats.csv votre_episode.mkv` nous aide à bâtir des tables de préréglages Vulkan fiables pour chaque architecture.

## Installation

Téléchargez la dernière version sur la page des [releases](https://github.com/Ta2b/kirari-player/releases) :

| Système | Fichier |
|---|---|
| **Windows 10 / 11 (x64)** | `kirari-windows-x64-setup.exe` (installeur) ou `kirari-windows-x64.zip` (portable) |
| **Linux (x64)** | `kirari-linux-x86_64.AppImage` ou `kirari-linux-x64.tar.gz` |

- **Pilotes :** mettez à jour votre pilote graphique avant le premier lancement. Les noyaux CUDA natifs (NVIDIA RTX) demandent le pilote **NVIDIA 580.65+ sous Linux** ou **580.88+ sous Windows** (minimum CUDA 13) ; en dessous, le lecteur bascule sur Vulkan.
- **macOS :** délaissé et non publié pour l'instant.

Au premier lancement, un court assistant demande vos langues et vos préférences, puis peut calibrer le lecteur sur votre machine. En lecture, **`p`** ouvre les paramètres, **`Tab`** affiche les statistiques, et `kirari --help` liste les options CLI.

## Construire depuis les sources

Demande **CMake 3.28+**, **Ninja** et un compilateur **C++23** (GCC 13+, Clang 20+ ou MSVC 17.10+) :

```sh
tools/deps/linux-from-source.sh ~/kirari-deps
export KIRARI_DEPS_PREFIX=~/kirari-deps
cmake --preset linux-prefix && cmake --build --preset linux-prefix
ctest --preset linux-prefix
```

- **Backend CUDA (Linux, carte NVIDIA) :** préréglage `linux-prefix-cuda`.
- **Windows :** construction avec vcpkg (`cmake --preset debug` / `windows-release`).
- **Contribuer et architecture :** voir [`CONTRIBUTING.md`](CONTRIBUTING.md), [`GUIDE.md`](GUIDE.md) (guide de reprise) et [`docs/README.md`](docs/README.md).

## Remerciements

- [the-database](https://github.com/the-database) pour **AnimeJaNai** et [mpv-AnimeJaNai](https://github.com/the-database/mpv-AnimeJaNai), dont ce lecteur est parti
- [hzwer](https://github.com/hzwer/Practical-RIFE) pour **RIFE** · routineLife1 pour **DistilDRBA** · [pifroggi](https://github.com/pifroggi/vs_temporalfix) pour **TemporalFix** · [bloc97](https://github.com/bloc97/Anime4K) pour **Anime4K**
- [AmusementClub/vs-mlrt](https://github.com/AmusementClub/vs-mlrt)
- [libplacebo](https://code.videolan.org/videolan/libplacebo), [FFmpeg](https://ffmpeg.org), [libass](https://github.com/libass/libass), [SDL3](https://libsdl.org) et [Dear ImGui](https://github.com/ocornut/imgui)

## Licence

Le code est sous **[Mozilla Public License 2.0](LICENSE)**. Les modèles gardent leur licence : AnimeJaNai sous **CC BY-NC-SA 4.0** (usage non commercial), RIFE, DistilDRBA et Anime4K sous **MIT**, TemporalFix sous **Apache 2.0**. Le détail figure dans [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
