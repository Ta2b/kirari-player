# Enquête fluidité, mesures brutes du 4-5 décembre 2026 (PC de Tatoub, RTX 4070 Ti, 165 Hz, KDE Wayland)

- `MANIFEST.tsv` : une ligne par lecture (20 s, Komi-san 01 à 300 s sauf `m3`/`m4` sur rezero-mouvement), options, clés
  de play.toml changées par rapport à celui de Tatoub, i/s en mouvement, pertes affichage/GPU, p50/p95 des étages,
  p50/p99 de render_us et queue_wait_us (`.stats`).
- `brut/` : journaux (`<run>.log`), statistiques par image (`<run>.stats`, `.screen.tsv`, `.gpu.tsv`), horloges et
  puissance GPU toutes les 200 ms (`<run>.smi.csv`), play.toml de chaque variante, `systeme.txt`, `journal.txt`,
  scripts. Traces nsys `n4` (chaîne complète CUDA, 15 s) et `n1` (présentation seule, RIFE sans agrandissement) en
  `.nsys-rep` et en CSV (cuda_gpu_trace, cuda_api_trace, nvtx, osrt, sommes).
- `enquete-mesures.tar.zst` : le même `brut/` compressé.

Invalides : `f165` (première), `v4nm` et `r21` de la passe 1, qui ont tourné en même temps qu'autre chose ; `f165`
refait en passe 3. Pas tourné faute de temps : Vulkan profilé (`vprof`, `vprofnm` arrêtés pendant leur
construction), rc.21, fenêtré (`--windowed` n'existe pas : c'est `--window`), `--present=timing` (n'existe pas),
144 Hz (l'écran n'a que 60, 120 et 165 : 120 mesuré). GMFSS 360p : l'export local est d'avant le format 2, refusé,
RIFE a joué à sa place.
