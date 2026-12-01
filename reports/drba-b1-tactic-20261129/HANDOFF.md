# DistilDRBA B1 1080p — expérience isolée Cask

À exécuter uniquement en plage GPU autorisée par le pilote de session :

```bash
env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 /home/ta2b/ajp-nvof-venv/bin/python /tmp/kirari-drba-b1-tactic.6oSCsd/bench.py preflight
env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 /home/ta2b/ajp-nvof-venv/bin/python /tmp/kirari-drba-b1-tactic.6oSCsd/bench.py run
```

`prepare` a déjà terminé avec succès (ORT CPU 1.31.0, 2 threads max) :
ne pas relancer. Les 7 cas (6 entrées distinctes) et oracles ont été vérifiés
par SHA, 61 751 318 octets en tout avant ce document. Deux cas synthétiques
historiques reproduisent exactement leurs SHA d'entrée. Deux trios RGB24 du
clip de référence aux PTS 220.011/220.053/220.095 et 245.036/245.078/245.120,
tau .5 et 1.25 ; le cas held est identique à real0 tau=.5. Le chrono utilise
real1 tau=.5. Pas de stockage de trios ni de duplication des modèles/plans
d'origine. Il s'agit de mires d'activation représentatives, pas d'une
certification de la colorimétrie du lecteur.

Contrats : X=(1,109,136,240), Y=(1,52,68,120), FP16 planar CHW statique.
Les 52 canaux du tenseur avant D2S CRD correspondent à 4 flow (0:16),
1 masque (16:20), 8 attributs (20:52). Les 8 résidus Cask actuels portent
le même tactic `sm80_xmma...tilesize64x128x32_stage5_warpsize2x2x1...`,
sur grille 32 CTA. Mesure Nsight existante : 87.040 µs sur 138.944 µs
pour l'ensemble B1 ; 2 reformats. Une couverture de tactiques accrue est
un test raisonnable, pas une prédiction de gain.

Contrôles : plan scellé exact identifié par SHA, sortie historique binaire
sur les 2 synthétiques, ORT FP32 indépendant, plan/fichiers bruts/Inspector
par route, physique `kLINEAR` strict, NaN/Inf refusés, PSNR par rôle ≥50 dB,
perte ≤0.5 dB vs scellé, max/p99 absolus ≤+10 % (plancher 1e-6), égalité
binaire signalée. Les sorties enregistrées sont les 52 canaux, pas seulement
flow/masque. Toute modification de qualité est un refus, pas une relaxation.

Une seule route à la fois, Cask fusion `num_tactics=20` puis `=40`,
TRT 11.3.0.99, builder 5/tiling 3, sans autre route ni timing cache.
Le `--helpBuildRoute` et les dry-run réels ont échoué avant parsing dans
l'environnement sans CUDA (`cudaError 100`). L'exécution GPU autorisée
vérifie à nouveau help, runtime, dryRun et expansion exacte d'une route ;
sinon elle s'arrête. Un plan est conservé explicitement par index de route.
Pas de changement de produit. Les deux verrous existants sont pris en ordre
GPU global puis RTX ; vérification `pgrep` avant chaque commande, interruption
par groupe de processus spécifique, délai 180 s par campagne, rapport brut,
arrêt si capture ≥100 MiB. Les temporaires sont dirigés dans les dossiers
du banc (si pris en charge par le runtime).

Arrêt avant chrono si signature des huit tactiques inchangée par rapport
au scellé OU contrôle 20. Chronométrage non profilé après qualité : 2 ABBA
scellé/40, puis ABBA 20/40 ; 1000 itérations au moins par passage ; GPU et
graph identiques, chronos bruts `endComputeMs-startComputeMs`, télémétrie
avant/après. Succès local seulement si les deux ABBA donnent chacune
≥5% de p50 face au scellé, sans régression médiane p95/p99, et contrôle
40 également ≥5% face à 20. Si favorable, encore mesurer le consommateur
native/plan et la chaîne complète, puis qualifier les cibles. Aucune
promotion automatique ni modification de paramètres utilisateur.
