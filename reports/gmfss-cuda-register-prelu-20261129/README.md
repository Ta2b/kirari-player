# GridNet — PReLU après LDMATRIX

Prototype isolé, commit produit `4b7e15a6`, CUDA 13.5.37 `sm_89`. Aucune modification
du dépôt ni du premier prototype. Ses données réelles et oracle sont réutilisés
en lecture seule. Binaire 5,1 Mio, pas de poids ni de tenseurs recopiés.

Dans `rife_native_kernels.cuh:291–335`, LDMATRIX lit quatre u32 qui contiennent
huit valeurs FP16; ces bits entrent dans les MMA sans autre calcul. L'activation
scalaire commute avec cette permutation. On conserve `cp.async`, qui charge
les données sources en mémoire partagée, mais enlève la mutation partagée du
PReLU et une barrière (modes 4–5). Chaque mot du fragment A est activé avant les
MMA, en conservant les adresses, les poids, les tranches K et l'ordre exact.

Modes comparés :

- 0 : noyau produit tel quel, y compris le PReLU en shared.
- 1 : témoin ksplit=1 apparié, même PReLU float en shared.
- 4 : après LDMATRIX, HMUL2 et sélection des demi-mots par leurs signes.
- 5 : après LDMATRIX, HMUL2 + HMAX2. Puisque 0<pente<1, la transformation est
  `max(x, x*pente)`, identique au PReLU pour les nombres FP16 finis, pente FP16.
- 6 : contrôle HMUL2 + HMAX2 partagé, avec barrière intacte; dissocie le gain de
  calcul de la position du PReLU.

Contre-argument : l'activation de chaque pixel partagé se fait 1× dans le témoin,
contre environ 5,65× (Rows1; 9×128/204) ou 6,78× (Rows2; 9×256/340) après
LDMATRIX. Le gain de barrière pourrait donc être largement annulé par les
instructions supplémentaires. Le mode 6 ne présente pas ce coût.

## Preuves de compilation et parité CPU

| Kc/Rows/Ahead | Produit | Témoin 1 | Reg 4 | Reg 5 | Shared 6 |
|---|---:|---:|---:|---:|---:|
| 32/1/non | 114 | 110 | 118 | 112 | 112 |
| 64/1/non | 151 | 153 | 150 | 147 | 156 |
| 32/2/non | 156 | 150 | 161 | 152 | 154 |
| 64/2/non | 192 | 188 | 192 | 189 | 190 |
| 64/2/oui | 250 | 240 | 239 | 238 | 246 |

Registres/thread mesurés, aucun spill/stack, mêmes octets partagés dynamiques
que le témoin (18 432/29 376/36 864/48 960/48 960). SASS K32R1 mode5 observé :
`LDGSTS.E.BYPASS.128`, `LDSM.16.M88.4`, `HMUL2`, `HMNMX2`.

Sur CPU, 63 488 mots FP16 finis (y compris subnormaux, zéros signés) pour
chacune des pentes du modèle 0,204345703125 ; 0,051239013671875 ; 0,02197265625:
`max(x, x*pente)` arrondi en FP16 reproduit tous les bits du PReLU float
historique. Un noyau de validation GPU supplémentaire rejoue tous ces mots dans
les deux demi-registres, avec signes opposés, et interrompt l'essai pour la moindre
différence. Pas encore exécuté sur GPU.

## Compilation (déjà exécutée, exit0)

```bash
/opt/cuda/bin/nvcc -std=c++20 -O3 -lineinfo -arch=sm_89 -Xptxas=-v \
  -I/home/ta2b/.codex/worktrees/release-engine-cleanup/Ultimate-Anime-VideoPlayer/src \
  /tmp/kirari-gmfss-register-prelu-WLN1NR/register_prelu.cu \
  -o /tmp/kirari-gmfss-register-prelu-WLN1NR/register_prelu
```

Rapport `compile.log`. La source inclut en lecture seule le harnais précédent.

## Banc GPU (uniquement sur réservation)

```bash
./register_prelu /tmp/kirari-gmfss-fusion-proto-YVuTWm/data/residual_model_11 --bench K32R1
```

Sans `--bench`, ne mesure pas les chronos; sans `K32R1`, lance cinq géométries.
Pour chaque couche, contrôle exhaustif des mots FP16 GPU, puis parité exacte sur
l'entrée réelle 13×19 et pleine taille, et oracle CPU (RMSE relative ≤3%).
Le programme refuse le chronométrage si un seul de ces contrôles échoue.
ABBA/BAAB 80 timings par bras avec sorties brutes. Précondition de promotion :
gain robuste ≥5% p50/p95 contre la meilleure géométrie du témoin en même qualité;
qualifier ensuite GPU sanitizer et bloc complet. Aucun gain revendiqué.
