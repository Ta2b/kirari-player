# TemporalFix Light S1, confiance HWC8 — tuner 11.5 ciblé

**Préparation CPU terminée, aucun GPU utilisé.** Le meilleur plan isolé
actuel est celui déjà qualifié (`reports/temporalfix-conf-hwc8-20261129.md`) :
HWC8 0,6881 / 0,6887 ms contre CHW 0,8586 / 0,8618 ms, deux ABBA ; mêmes
sorties FP16 logiques sur trois entrées. Plan actuel SHA
`d1e175a622a6f4483dfe43b7922216f519c9efa72cff15d63bf2012b900d85c2`.
ONNX/plan/trtexec/SDK/captures attestés par leurs manifests historiques ;
`cpu-preflight/preflight.json` conserve les empreintes et le contrat.

Inspector réel : uniquement 3 `CaskConvolution`, les deux premières avec
LeakyRelu fusionné, tactiques `sm80_xmma_fprop_implicit_gemm ...`
128×32×32 stage4 ; dernière 32→1, `indexed_wo_smem` 128×16×32 stage1.
Toutes les E/S externes sont FP16 kHWC8 statiques, pas de reformat nommé.
Les formats intermédiaires sont non renseignés : ne pas prétendre connaître
leur disposition réelle. Le prochain levier teste la sélection de tactiques
et leur coordination, non une deuxième expérience CHW/HWC8.

## Axes effectivement reconnus par le binaire 11.5 b63

`--helpBuildRoute` tuner 2.23.51, `--dryRun` avec CUDA cachée.

| Route fast | Motivation | Contre-hypothèse |
|---|---|---|
| Toutes valeurs défaut | Rebuild de contrôle à mêmes options | Variabilité du builder, pas promotion automatique |
| `-cask_fusion:cost=off` | Affaiblir le filtre de coût d'épiloque/fusion existante | Fusions Conv/LReLU déjà optimales, changement neutre ou pire |
| `-tactic:tiled_layout=off` | Débloquer une autre disposition interne/tactique | Temps de copies/reformats augmente |
| `-cask:allow_tactic_updates=on` | Laisser le tuner global reconsidérer les dispositions | Pas de choix supplémentaire profitable |
| `-tactic:global_tactics=off` | Comparer choix locaux à la coordination des trois conv | Dégrade les frontières, coût global réel ↑ |
| `-cask_fusion:num_tactics=40` | Doubler le nombre de tactiques fusion à explorer | Aucun nouveau meilleur candidat, prix builder ↑ |

Le dernier axe entier **n'est pas énumérable** dans la grammaire variable :
`num_tactics=[20|40]` retourne exactement « Knob has unbounded values
(int32_t) ». Un deuxième tuner à valeur fixe `num_tactics=40` est attesté
par `--dryRun` (1 route). Le premier `fast` est attesté à 5 routes, donc
6 au total, bornes 300 + 90 secondes côté tuner. Aucun balayage aveugle.
Builder 5, pavage 3, HWC8/HWC8, `--noTF32` fixé sur le nouveau tuner
(le contrôle historique est fortement typé Half, tactiques f16 ; le
nouveau garde-fou interdit TF32 si un chemin FP32 apparaissait). Aucun
changement des poids/acc FP16 demandé par les axes.

## Garde de qualification et ordre du futur banc GPU

1. Le script prend **les deux** verrous GPU lui-même, `essai_exclusif()`
   puis `build/chantier-nvidia/rtx.lock` exclusif. `pgrep -x kirari` doit
   retourner 1 avant toute opération GPU, sinon arrêt (lecture concurrente
   ou contrôle indisponible). L'ancien moteur est
   redésérialisé, son Inspector est audité et ses trois sorties logiques
   FP16 doivent retrouver exactement les SHA historiques. Les trois
   oracles ORT CPU FP32 (2 threads, même version) doivent également
   retrouver leurs SHA, sinon arrêt. Pas de filtre intégré utilisé comme
   preuve.
2. Les captures first002/first013 réelles et la mire uniforme seed 20261128
   restent **exactement celles du banc antérieur**. Les trois SHA NCHW
   logiques et HWC8 physiques ont déjà été reproduits sur CPU, entrée
   `[6,270,480,32]` avec 7 lanes de padding zéro ; sortie physique
   `[6,270,480,8]`, seul canal logique est qualifié, les lanes padding
   non spécifiées sont comptées séparément. Aucun nouveau seuil de qualité.
3. `--saveAllEngines` conserve chaque route ; pas de cache de tactiques
   précédent, pas de `--continue`, pas de `--loadRefOutputs` ni filtre
   de référence intégré. `--tuningCacheFile` est seulement le journal
   neuf des routes. Les temps intrinsèques de
   l'autotuner n'établissent pas une performance qualifiée. Chaque plan
   doit passer `--loadEngine --skipInference --exportLayerInfo`, profils
   statiques HWC8, et le contexte réel exige pitches 32/8. Puis **chaque
   appui** et sortie globale des trois cas passe `tfix_conf_layout.eligible`
   sans changement (≥45 dB, garde relative 0,5 dB et max/p99). Un worker
   distinct charge un seul moteur à la fois, exécute par pointer HWC8,
   et sort avant les chronos. Plans refusés archivés, jamais chronométrés.
4. Présélection time-only des candidats verts contre le plan HWC8 existant,
   même capture first013 physique, capture CUDA Graph attestée. Double
   ABBA 1000 itérations/passage uniquement pour le meilleur candidat vert qui
   gagne déjà ≥5 % aux p50 et p95, p99 non dégradé. Dans **chacun des deux
   ABBA**, p50 et p95 doivent gagner ≥5 %, p99 non dégradé. Télémétrie avant
   et après chaque passage, échantillons bruts conservés. 4 tests CPU du
   prédicat de gain sont verts. Aucune décision de production : qualifie
   seulement la tête, avant glue/blend, chaîne complète et stabilité.

## Commande prête, exclusivement sur créneau GPU coordonné

```sh
CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/ta2b/.animejanai-tools/venv-gpu/bin/python \
  /tmp/kirari-tfix-head-tuner.YKv4sv/tuner.py run \
  --out /tmp/kirari-tfix-head-tuner.YKv4sv/run
```

SDK `/home/ta2b/Documents/Ultimate-Anime-VideoPlayer/build/chantier-nvidia/trt-11.5-candidat/TensorRT-11.5.0.63/lib` ;
LD_LIBRARY_PATH assaini dans chaque process. Adaptateur ctypes CUDA/TRT
`/tmp/kirari-tfix-head-preflight.VCG3b3/trt115.so` compilé dans le précédent
préflight, lien `libnvinfer.so.11` correct vérifié. Son contrat runtime et
le worker ORT/GPU restent non exécutés — arrêt immédiat si incohérence.

Artefacts actuels 160 KiB. Une seule copie packed temporaire 49 766 400
octets (47,46 MiB), pas de raw GPU écrit, 6 plans ~150 KiB chacun, logs
et temps quelques MiB ; plafond de rétention 100 MiB, surveillé au cours
de l'essai et à la clôture. Ordre de grandeur attente tuner ≤390 s, puis quelques
minutes de qualification/ABBA si une route est admissible. Aucun
nouveau plan ou chrono produit à ce jour.

### Correction opérationnelle (contre-revue, 29/11)

Chaque sous-processus GPU (tuner, inspection, worker de parité, chronométrage)
est désormais lancé dans sa propre session/process group. Le moniteur impose
la même borne temporelle et mesure la **racine complète des résultats** toutes
les 0,5 s pendant le lancement, avant et après; elle comprend le packed
temporaire de 47,46 MiB, les campagnes précédentes, les logs et les temps.
Une écriture produite entre deux contrôles peut transitoirement dépasser la
limite; ce n'est pas un quota filesystem. Les éventuels petits fichiers internes
`/tmp/trtexec_tuning_<pid>_iter*.json` hors de cette racine ne sont pas comptés.
Une limite dépassée interrompt le banc entier et son groupe exact est drainé.

Sur délai, interruption ou autre erreur: `SIGTERM` au PGID précis, récolte du
leader et sondage du **groupe** par `killpg(pgid,0)`; si encore présent après
3 s, `SIGKILL`, puis 10 s maximum pour constater `ESRCH`. La mort du leader
seule ne vaut jamais preuve. Aucun autre sous-processus GPU ne démarre sans
cette preuve. Si elle manque (même si seul un zombie reste observable),
`ProcessGroupCleanupError` est fatal à toute la session et `decision.json`
signale `gpu_group_cleanup_proven: false`; ne pas programmer le GPU avant
vérification manuelle. Ne pas préprendre les deux verrous depuis le shell:
ce script les tient lui-même.

Test purement hôte (7 tests verts, aucun appel CUDA/TRT) :

```sh
cd /tmp/kirari-tfix-head-tuner.YKv4sv
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
  /home/ta2b/.animejanai-tools/venv-gpu/bin/python -m unittest -v test_operational
```

Tests : packed+campagnes comptabilisés ensemble, dépassement en cours, leader
sorti/enfant survivant et escalade au groupe, échec fatal du drainage, timeout
réel d'un processus Python isolé, succès normal. Routes, gardes et protocole
ABBA sont inchangés par cette correction.
