# Anime4K

Sur une carte qui ne tient pas SPAN (iGPU, petites cartes sans unités matricielles), Anime4K
([bloc97/Anime4K](https://github.com/bloc97/Anime4K), MIT) agrandit ×2 en shaders de mpv, que libplacebo lit
comme les hooks du grade : aucun moteur de réseau, aucune construction.

- Moteur Anime4K de Vidéo > Agrandissement, variante Fast (réseaux M) ou HQ (réseaux VL, environ 4 fois le coût)
  (`src/chain/plan/anime4k_choice.h`, `settings_upscale_engine.cpp`).
- Shaders copiés tels quels dans `third_party/anime4k/` (`PROVENANCE.md`, `tools/deps/anime4k-copy.sh --check`).
- Mêmes règles que SPAN (taille de travail, ×2), mais posés par l'écran à la présentation, une fois par image
  distincte ; l'export applique le même ×2.
- Pas encore dans l'Auto (`kAnime4kInAuto` éteint) tant que le banc des petites cartes n'a pas parlé.
