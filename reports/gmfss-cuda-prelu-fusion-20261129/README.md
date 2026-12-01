# GMFSS GridNet CUDA — fusion chargement + PReLU

Recherche uniquement; dépôt inchangé, aucune exécution GPU avant autorisation.
Base: `4b7e15a6`, CUDA toolkit 13.5.37, cible `sm_89` (RTX 4070 Ti).

`gmfss_native.cpp:164–180` conserve le PReLU d'entrée pour le premier Conv du
résiduel. `rife_native_kernels.cuh:541–575` charge une tranche par cp.async,
attend, transforme les données partagées puis attend un deuxième rendez-vous.
Le candidat fusionne la transformation avec la lecture globale vectorielle et
écrit directement les valeurs transformées en shared. Les tranches K, poids
MMA, accumulations FP16, biais, PReLU de sortie et mise en page restent exacts.
Les variantes sont : mode 0 (noyau productif), 1 (témoin apparié ksplit=1,
cp.async et PReLU inchangés), 2 (fusion avec opérations float), 3 (fusion avec
HMUL2 et sélection par signe; pente positive exactement représentable en FP16).

Le mode 3 émet HMUL2 en SASS. Sur CPU, les 63 488 mots FP16 finis ont été
comparés pour chacune des trois pentes réelles et il n'y a aucune différence
entre multiplication FP32→FP16 conditionnelle et multiplication FP16 sélectionnée
par signe. La réponse du GPU, notamment subnormaux, reste à mesurer.

| Configuration Kc/Rows/ahead | Produit | Témoin 1 | Fusion float | Fusion HMUL2 | Shared dynamique |
|---|---:|---:|---:|---:|---:|
| 32/1/non | 114 | 110 | 96 | 88 | 18 432 octets |
| 64/1/non | 151 | 153 | 142 | 135 | 29 376 octets |
| 32/2/non | 156 | 150 | 140 | 132 | 36 864 octets |
| 64/2/non | 192 | 188 | 176 | 168 | 48 960 octets |
| 64/2/oui | 250 | 240 | 234 | 226 | 48 960 octets |

Registres/thread observés via ptxas, 20 noyaux, 0 octet stack/spill loads/stores
chacun, 480 octets cmem[0] chacun, 1 barrière matérielle déclarée par ptxas
(nombre de barrières allouées, pas nombre d'instructions). Pas de gain de
performance revendiqué. Les compromis comprennent le retrait de cp.async,
potentiellement coûteux, les instructions d'activation et le cache du chemin LDG.

## Préparation CPU (déjà exécutée exit0)

```bash
/home/ta2b/.animejanai-tools/venv-gpu/bin/python \
  /tmp/kirari-gmfss-fusion-proto-YVuTWm/prepare.py \
  --oracle /tmp/kirari-gmfss-reuse-abba.KKBK3Q/gridnet-oracle-v2 \
  --fp32-tools /home/ta2b/Documents/Ultimate-Anime-VideoPlayer/tools/bench/qualite \
  --out /tmp/kirari-gmfss-fusion-proto-YVuTWm/data
```

Entrées issues du GridNet ONNX CPU FP32 à partir des sept tenseurs réels archivés,
arrondies en FP16: `/fusionnet/Add_output_0`, `Add_2_output_0`, `Add_3_output_0`.
Poids réellement livrés pour `residual_model_01.1`, `.11.1`, `.21.1`, premier
Conv, pentes aux frontières du résiduel. Les activations (576×960×64, 288×480×128,
144×240×192) sont NHWC demi-précision. L'oracle est ONNX Runtime CPU sur une
convolution indépendante, avec les frontières d'arrondi et activation productives.
Les trois autres cas sont des crops 13×19, avec bords nuls recalculés. Les fichiers
complets tiennent dans ~233 MiB; aucun poids de modèle complet dupliqué.

## Compilation (déjà exécutée exit0)

```bash
/opt/cuda/bin/nvcc -std=c++20 -O3 -lineinfo -arch=sm_89 -Xptxas=-v \
  -I/home/ta2b/.codex/worktrees/release-engine-cleanup/Ultimate-Anime-VideoPlayer/src \
  /tmp/kirari-gmfss-fusion-proto-YVuTWm/prototype.cu \
  -o /tmp/kirari-gmfss-fusion-proto-YVuTWm/prototype
```

Rapport complet `compile-final.log`, CPU `prepare.log`.

## GPU — instructions pour l'opérateur du verrou partagé

Parité avant chronos. A/B : aucune valeur FP16 différente; oracle CPU : valeurs
finies et RMSE relative <=3 % (garde locale de cohérence, pas le seuil GMFSS final).
Les seuils sont imposés par le programme et toute différence interrompt la mesure.

```bash
cd /tmp/kirari-gmfss-fusion-proto-YVuTWm
for layer in residual_model_01 residual_model_11 residual_model_21; do
  ./prototype data/$layer || exit
done
```

Puis (sur la même réservation GPU, pas en parallèle) :

```bash
for layer in residual_model_01 residual_model_11 residual_model_21; do
  ./prototype data/$layer --bench || exit
done
```

ABBA puis BAAB, 4 fenêtres par bras, 20 timings GPU stream par fenêtre, 8
échauffements par fenêtre. p50/p95/p99 et gain; toutes les géométries ont le même
layout, poids et ordre de calcul. Comparer le meilleur mode à la meilleure forme
stock, pas seulement à sa forme jumelle; exiger un gain >=5% à p50/p95. Si le
candidat bat l'ensemble de la référence au même niveau de précision, qualifier
avec Compute Sanitizer (`compute-sanitizer --tool memcheck ./prototype data/residual_model_11`,
puis racecheck/synccheck) et refaire le banc de bloc réel consommateur. Un gain
isolé inférieur à la variabilité n'est pas une raison de toucher au produit.
