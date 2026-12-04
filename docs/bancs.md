# Bancs

Toute mesure se fait sur le binaire livré (`linux-release`, ou `linux-prefix-cuda-release` en RelWithDebInfo),
jamais sur `linux-prefix` (Debug). Horloges jamais forcées par un banc.

Pas de mode éco, sobre compris : interdit sur le PC de banc (risque de gel). Toute mesure se fait en mode
normal, limite de puissance et horloges au défaut (`nvidia-smi -q -d CLOCK,POWER`). Un seul banc GPU à la fois :
`flock ~/kirari-reports/gpu-bench.lock`. Toujours `--data-dir=<copie>` : le lecteur réécrit `play.toml` en
sortant, un banc sur les vrais réglages les écrase.

| Outil | Ce qu'il dit |
|---|---|
| `tools/bench/temoin/temoin.py` | Même lecteur, module NVIDIA d'avant et d'après : exports sans perte comparés. RIFE et DistilDRBA au bit (framemd5), GMFSS au PSNR contre son propre bruit (atomiques, ~66,4 dB) |
| `tools/bench/pr_bench.sh REF [BASE]` | Une branche contre sa base : images au bit, puis temps GPU des noyaux sous nsys en ABBA |
| `nsys profile --cuda-graph-trace=node` | Temps par noyau, graphes CUDA compris ; `nsys stats -r cuda_gpu_kern_sum` |
| `ncu --kernel-name … --set full` | Un noyau en détail : débit, occupation, conflits de banques |
| `--profile-dispatches` | Moteur Vulkan : temps par shader, puis par nœud de l'IR |
| `tools/bench/interface/banc_interface.py` | L'interface pendant la lecture : démarrage, entrée → présentation (`input_us`), seek, redimensionnement, plein écran, trous, images perdues |
| `tools/bench/qualite/` | Qualité des réseaux contre leur référence FP32 et la vraie image, sur processeur |

Pièges connus :
- sous CUDA, chaque couche prend au chargement une forme de `conv_native` qui rend les mêmes bits que la
  référence (`moteurs.md`) : un changement de code ne change pas l'image par un autre choix au chargement ;
- le lecteur enchaîne l'épisode suivant du dossier : un dossier d'extraits joue tous les extraits ;
- bruit du temps GPU d'une passe à l'autre : ±2 % ; ABBA obligatoire pour un écart sous 5 %.

Durée (règle de Tatoub) : un lancement mesuré dure 20 s au plus, construction des moteurs exclue (un
lancement de chauffe la fait, sans compter). Trois séries ABBA de 20 s tranchent un écart de 3 % et plus ; un
gain de 1 à 2 % ne se garde que s'il se répète dans les trois séries, sinon il est écarté.
