# Bancs

Toute mesure se fait sur le binaire livré (`linux-release`, ou `linux-prefix-cuda-release` en RelWithDebInfo),
jamais sur `linux-prefix` (Debug). Horloges jamais forcées par un banc.

Mode éco (`sudo tools/bench/mode_eco.sh on|off`, `status` sans sudo) pour les nuits confiées à l'agent, réglé
pour le bruit et la chaleur : SM ≤ 900 MHz, puissance au minimum de la carte, processeur sans turbo, ≤ 2 GHz et
35 W, en `power-saver` (`--sobre` : 1200 MHz, 150 W, processeur seulement sans turbo, moins d'énergie par lot). Une construction, les tests, la
parité et un écart ABBA y restent valables (horloge stable) ; un temps absolu, un budget par image ou une
promesse de temps réel se remesure en mode normal. `banc.sh`, `banc_leger.sh` et `trt_abba.py` inscrivent
`mode PC` dans leur sortie : on ne compare pas deux mesures de modes différents. `off` avant de rendre le PC. Un seul banc GPU à la fois :
`flock ~/kirari-reports/gpu-bench.lock`. Toujours `--data-dir=<copie>` : le lecteur réécrit `play.toml` en
sortant, un banc sur les vrais réglages les écrase.

| Outil | Ce qu'il dit |
|---|---|
| `tools/bench/temoin/temoin.py` | Même lecteur, module NVIDIA d'avant et d'après : exports sans perte comparés. RIFE et DistilDRBA au bit (framemd5), GMFSS au PSNR contre son propre bruit (atomiques, ~66,4 dB) |
| `tools/bench/pr_bench.sh REF [BASE]` | Une branche contre sa base : images au bit, puis temps GPU des noyaux sous nsys en ABBA |
| `nsys profile --cuda-graph-trace=node` | Temps par noyau, graphes CUDA compris ; `nsys stats -r cuda_gpu_kern_sum` |
| `ncu --kernel-name … --set full` | Un noyau en détail : débit, occupation, conflits de banques |
| `--profile-dispatches` | Moteur Vulkan : temps par shader, puis par nœud de l'IR |
| `tools/bench/qualite/` | Qualité des réseaux contre leur référence FP32 et la vraie image, sur processeur |

Pièges connus :
- le verdict du RIFE natif se garde par empreinte du code : un changement de code refait l'essai minuté, qui
  peut choisir un autre mélange et changer l'image. Pour un témoin de déplacement, recopier l'ancien verdict
  (`~/.cache/kirari/engines/rife-natif-*.verdict`) sur la nouvelle empreinte ;
- le lecteur enchaîne l'épisode suivant du dossier : un dossier d'extraits joue tous les extraits ;
- bruit du temps GPU d'une passe à l'autre : ±2 % ; ABBA obligatoire pour un écart sous 5 %.
