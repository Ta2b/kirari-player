# GMFSS GridNet head1.1 — pipeline K16 exact (préflight)

RTX 4070 Ti, SM89, CUDA 13.5, stable `b4549681`. Recherche isolée, aucune modification du lecteur / aucun changement d'arithmétique. **Aucun nouveau chrono GPU, aucune compilation exécutée**. Préflight CPU seul.

## Verdict matériel, 30/11/2026, stable 6a7fe551 — ne pas promouvoir

Le préflight ci-dessous a été exécuté ensuite sur RTX 4070 Ti, nvcc/ptxas 13.5.37, SM89. Build et SASS en pièces (`compile.log`, `sass.log`, `sha256.txt`) ; le témoin K16=118 registres, candidat=104, K32 consommateur=114, aucun spill ni stack. Copie anticipée LDGSTS/LDGDEPBAR puis HMMA vérifiée dans le SASS. Parité indépendante avant chronos : crop impair 15 808 mots et plein 35 389 440 mots couche/bloc, tous bit-identiques au témoin, RMSE CPU relative plein 0,357 %/0,244 %. Sessions 99516 et 83579 exit0.

NCU 52910 exit0 (15 passes chacune) : témoins et candidat respectivement 700,45/680,99 µs, SM throughput 69,07/75,29 %, DRAM 63,47/62,41 %, occupation réelle 32,75/32,73 %, registres 118/104, shared 18,43/19,58 KB. Pas de démonstration d'un gain d'occupation ; latence modestement réduite.

ABBA non profilé 50195 exit0 ; percentiles par cycle sur les 48 échantillons de chaque voie, rang supérieur :

| Périmètre | Cycle | p50 A→B ms (gain) | p95 A→B ms (gain) | p99 A→B ms (gain) |
|---|---|---|---|---|
| Couche | ABBA | .7289→.7122 (2,29 %) | .7578→.7449 (1,70 %) | .7628→.7496 (1,74 %) |
| Couche | BAAB | .7137→.6892 (3,44 %) | .7425→.7168 (3,46 %) | .7506→.7307 (2,66 %) |
| Bloc | ABBA | 1.0911→1.0669 (2,22 %) | 1.1221→1.1018 (1,81 %) | 1.1307→1.1117 (1,68 %) |
| Bloc | BAAB | 1.0840→1.0615 (2,08 %) | 1.1234→1.1049 (1,65 %) | 1.1271→1.1930 (−5,84 %) |

**Échec du seuil prospectif** de 5 % p50 et p95 dans chaque cycle, p99 du bloc BAAB également rouge. Le gain de bloc ~0,02 ms ne justifie ni maintenance ni campagne de promotion. Arrêt selon le protocole, pas de sanitizer supplémentaire ni changement du lecteur. Rapports NCU bruts, ABBA et télémétrie conservés ici.

## Décision et preuves

Dans la trace 64af de la lecture HDR réelle 1080p, `gmfss.fusion.gridnet` compte 95 instances. La corrélation des appels CUDA dans cette plage NVTX donne **58 kernels par instance**. Ce découpage ne confond pas les convolutions partagées avec RIFE ni les autres plages du pipeline.

| Position du kernel | Opération | p50 (ms) | p95 (ms) | Moyenne (ms) |
|---|---|---:|---:|---:|
| 4 | `residual_model_head1.1`, C128→64, 3×3, 960×576, K16 CT64 R1 | .7213 | 1.2761 | .7807 |
| 5 | `residual_model_head1.3`, C64→64, K32 CT64 R1 | .3347 | .3645 | .3347 |
| 19,45,53 | C64→64 avec addition résiduelle, K64 CT64 R1 | .5395–.5477 | .5898–1.2733 | .5413–.6799 |
| 18,44,52 | C64→64 sans addition, K64 CT64 R1 | .3413–.3461 | .3768–1.114 | .3506–.4891 |

Le premier Conv est le plus coûteux individuellement (hors transpositions des caractéristiques). `gmfss_native.cpp:kBlocks` établit l'ordre, `gmfss_grid.h:kGmfssFeatureChannels=64` et l'ONNX confirment le vrai Cin128, pas C64. Le lancement stock (30×144×1, 128 threads, 118 registres, 18 432 o shared) parcourt **huit** tranches K16. Le cache final `formes-finales/gmfss-mix-8d55...formes` confirme la couche 0, sums 0, `16 64 1 1 0 0 0 0` ; la couche 1 reste K32 CT64 R1. Dans la trace `64af`, le tuner a mesuré 1 036 formes pour 45 convolutions, 0 écartées ; `rife_native_pick.cu:configs` propose K16/32/64, CT16/32/64 et Rows1/2 valides. La garde de ce banc synthétique est **tolérante**, pas bit-identique. Les temps individuels K32/64 de head1 ne sont pas archivés ; le choix K16 réapparaît dans le cache de qualification. **Ne pas relancer une simple recherche de tuiles.**

Pas de fichier NCU GMFSS brut retrouvé dans les arbres de rapports consultés. Les chiffres de la table sont Nsight Systems (trace `64af.../timeline.nsys-rep` SHA 743ad4f8197cfc0fd861cbdf12c165879bcc8d1de1c83aadc535acfbb3f290cf), pas un diagnostic de stalls. Export des 58 positions dans `timeline-gridnet.csv`. Pour vérifier, reconstituer un SQLite partiel dans `/tmp` (~20 Mio), puis exécuter `gridnet.sql` :

```bash
nsys export --type sqlite --tables=CUPTI_ACTIVITY_KIND_KERNEL \
  --tables=CUPTI_ACTIVITY_KIND_RUNTIME --tables=NVTX_EVENTS --tables=StringIds \
  --output=/tmp/kirari-gridnet-hotspot-timeline.sqlite \
  build/chantier-nvidia/64af-gmfss-hdr-timeline-20261129/timeline.nsys-rep
sqlite3 -header -column /tmp/kirari-gridnet-hotspot-timeline.sqlite \
  < reports/gmfss-gridnet-k16-pipeline-20261129/gridnet.sql
```

## Hypothèse testable

Stock `conv_sums` : chaque tranche a une copie `cp.async`, commit+attente, synchronisation, préactivation stock, synchronisation, MMA, puis synchronisation avant d'écraser la même mémoire partagée. Pour huit tranches, il attend huit fois avant le calcul et recharge séquentiellement. `stream_configs` n'examine que Cin64 ; il ne propose pas ce pipeline de canaux à Cin128.

`head1_pipeline` utilise deux tranches indépendantes en mémoire partagée (6×34×24×2 = 9 792 o chacune), total 19 584 o (+1 152 o vs stock). Pendant que q est activée et calculée, `cp.async` charge q+1. Les deux premières barrières de chaque q protègent respectivement la visibilité/fin des lecteurs et le PReLU. La synchronisation de début de q garantit également qu'aucun warp ne lit q−1 lorsqu'on réutilise son tampon pour q+1 ; la dernière itération ne lance rien de plus. Hors épilogue, cela réduit 23 rendez-vous CTA stock (2×8+7) à 16 dans le calendrier source ; le nombre d'instructions effectivement émises reste à confirmer. L'ordre q→tap→mma, PReLU stock, biais, arrondis et épilogue restent identiques. Ni nouvelle activation, ni réécriture d'ordre des additions, ni Winograd/FP8.

Plafond déduit : 2×576×960×128×64×9 = 81,54 GFLOP, soit ~0,510 ms à 160 TFLOP/s FP16. Entrée 141,56 Mo, sortie 70,78 Mo, minimum idéal 0,421 ms à 504 Go/s (sans redondance halos, poids ni trafic intermédiaire). Le stockage de 19,6 ko et 118 registres stock permettent en théorie 4 CTA/SM sur SM89 ; ptxas doit confirmer la variante ne dégrade pas ce point. Le p50 de trace laisse ~0,21 ms théoriquement améliorable sur cette couche (~1,1 % de GridNet 18,683 ms) ; aucune extrapolation au lecteur et aucun espoir réaliste de récupérer à lui seul les ~15,85 ms nécessaires par paire.

Meilleur contre-argument : le stock est déjà à ~71 % du débit de pointe théorique en médiane, peut-être essentiellement limité par MMA/DRAM, ou son ordonnanceur masque déjà la latence entre CTA. Deux buffers peuvent allonger les instructions d'adressage et le registre/thread, avec un gain nul. Le rejet préalable de la fusion PReLU C64/C128/C192 ne teste pas ce recouvrement à K16×8 : notre calcul d'activation ne change pas. **Arrêt** si aucun gain robuste à qualité exacte, pas d'autre itération de PReLU/codegen à la chaîne.

## Préflight CPU (déjà exécuté)

```bash
python=/home/ta2b/.animejanai-tools/venv-gpu/bin/python
dir=reports/gmfss-gridnet-k16-pipeline-20261129
oracle=/tmp/kirari-gmfss-reuse-abba.KKBK3Q/gridnet-oracle-v2
"$python" "$dir/oracle.py" "$oracle" --preflight
"$python" "$dir/oracle.py" "$oracle" --odd | wc -c
```

Résultat exit0 : head1.1 (64,128,3,3), head1.3 (64,64,3,3), pentes 0,4111328125 et 0,17822265625, caractéristiques réelles dans deux plans 67×576×960 dont chacun ignore ses trois canaux RGB ; flux crop 348176 octets. L'oracle ORT CPU FP32 recalcule les deux convs, avec arrondis d'entrée/sortie du natif et PReLU à l'identique. Il ne charge pas GMFSS entier. Le crop 13×19 recalcule les bords nuls. Cas réel complet fourni par les traces déjà archivées ; pas d'artefact volumineux dupliqué, flux en RAM.

## Compilation et banc GPU (créneau explicite requis)

Ne lancer qu'avec le verrou du chantier et pas pendant les autres bancs. Conserver les journaux bruts. Compilation unique SM89, aucune édition du produit :

```bash
set -euo pipefail
root=/home/ta2b/Documents/Ultimate-Anime-VideoPlayer
stable=/home/ta2b/.codex/worktrees/release-engine-cleanup/Ultimate-Anime-VideoPlayer
dir="$root/reports/gmfss-gridnet-k16-pipeline-20261129"
oracle=/tmp/kirari-gmfss-reuse-abba.KKBK3Q/gridnet-oracle-v2
python=/home/ta2b/.animejanai-tools/venv-gpu/bin/python
exe=/tmp/kirari-gridnet-k16-pipeline
git -C "$stable" rev-parse HEAD
/opt/cuda/bin/nvcc --version
/opt/cuda/bin/nvcc -std=c++20 -O3 -lineinfo -arch=sm_89 -Xptxas=-v \
  -I"$stable/src" "$dir/pipeline.cu" -o "$exe" 2>&1 | tee "$dir/compile.log"
/opt/cuda/bin/cuobjdump --dump-sass "$exe" > "$dir/sass.log"
rg -n 'Function|LDGSTS|HMMA|DEPBAR|BAR\.SYNC' "$dir/sass.log" > "$dir/sass-schedules.log"
sha256sum "$dir/pipeline.cu" "$dir/oracle.py" "$oracle/gridnet.onnx" \
  "$oracle/inputs/warped0_1.f16" "$oracle/inputs/warped1_1.f16" > "$dir/sha256.txt"
"$python" "$dir/oracle.py" "$oracle" --odd | "$exe" | tee "$dir/parity-odd.log"
"$python" "$dir/oracle.py" "$oracle" | "$exe" | tee "$dir/parity-full.log"
```

Garde **avant tout chrono** : aucune sortie non finie, 0 mot FP16 différent du témoin au crop/full sur couche et bloc, ORT CPU RMSE relative ≤3 % (garde locale identique aux précédents candidats, pas le seuil final vidéo). Ptxas des deux noyaux : pas de spill/stack ; registre candidat ≤128 pour conserver quatre CTA/SM théoriques (sous réserve du carveout shared). Examiner le SASS de chaque symbole séparément, présence de LDGSTS (cp.async), ordre commit/DEPBAR, alternance du tampon et passage par HMMA avant le wait du q suivant. Le SASS montre le calendrier possible, pas un recouvrement effectivement obtenu ; les stalls/chronos NCU en apportent le complément. Si échec, stopper et archiver.

Diagnostic NCU si accessible, via un seul lancement ciblé par noyau (CPU oracle fourni en flux), puis chronos non profilés :

```bash
for kernel in conv_kernel head1_pipeline; do
  "$python" "$dir/oracle.py" "$oracle" | ncu --section SpeedOfLight --section WarpStateStats \
    --section MemoryWorkloadAnalysis --section LaunchStats --section Occupancy \
    -k "regex:$kernel" -c 1 -o "$dir/$kernel" "$exe" 2>&1 | tee "$dir/$kernel.ncu.log"
done
nvidia-smi --query-gpu=name,driver_version,temperature.gpu,clocks.sm,power.draw,memory.used \
  --format=csv > "$dir/telemetry-before.csv"
"$python" "$dir/oracle.py" "$oracle" | "$exe" --bench | tee "$dir/abba.log"
nvidia-smi --query-gpu=name,driver_version,temperature.gpu,clocks.sm,power.draw,memory.used \
  --format=csv > "$dir/telemetry-after.csv"
```

Le banc fait ABBA puis BAAB pour la couche puis le bloc head1.1→head1.3 (24 mesures par fenêtre, 100 lancements alternés de chauffe pour chaque périmètre). Pour poursuivre, gain ≥5 % p50 **et** p95 sur la couche dans les deux séries ; pas de régression p99 >5 %. Gain bloc p50/p95 ≥5 % répétable dans les deux séries. Si oui, Compute Sanitizer memcheck/racecheck/synccheck (crop puis full), réintégrer seulement comme variante d'essai conditionnelle de forme et qualifier l'entièreté du GridNet puis la lecture GMFSS seule, SD/HDR, seeks et cadence, même précision et oracle. Changement GPU sans preuve matérielle **non qualifié**.
