# Reprise Triton — RIFE 4.25, résidus D1 C32 (essai isolé)

**État au 29/11/2026 :** prototype et microbanc écrits, cinq tests CPU réussis, dont le vrai
noyau dans l'interpréteur Triton (GPU masqué). Les huit poids ONNX réels sont aussi extraits
correctement et l'oracle ORT d'un cas minuscule 2×3 reproduit la référence directe NumPy.
Aucun ptxas/JIT GPU, chronométrage, capture
Nsight ni ORT pleine taille lancés pendant GMFlow M3. Pas de code lecteur, pas de promotion,
pas de reprise Slang. Le candidat est une hypothèse et non un gain démontré.

## Pourquoi ce point et pas une nouvelle fusion globale

Les sources sont en cours de modification ; HEAD `198ac94c` lors de l'audit. Les mesures
de comparaison sont celles du worktree propre `17b30e459c6c21dae806b76c848284ba077ebbb7`
(`~/.codex/worktrees/kirari-165hz/Ultimate-Anime-VideoPlayer`). D1 et D2 représentent
1,49 ms sur le graphe CUDA RIFE 4.25 instrumenté, D1 seul 0,849 ms, dont ses huit résidus
C32 à 480×272 (1080p paddé à 1088) forment un sous-périmètre mesurable. Le vrai tampon
D1 a le SHA-256 `5c6154dac5741d1ff887df320f4d64c2e9c79f06fdfb826f077d019e9d8c5440` ;
la copie de `build/lecteur-zml/triton-rife/capture-c32` est identique à celle du banc
CUDA du worktree. Aucun nouveau poids, ni instants ni pixels supprimés.

Les CSV NcU réels `build/rife-d1-residu-double/ncu-{0,1,2,3}.csv` et
`ncu-ops-{0,1,2,3}.csv` (worktree) donnent pour huit résidus, cache chaud :

| Voie | GFLOP Tensor | M instructions warp | L2 Mo | DDR Mo |
|---|---:|---:|---:|---:|
| CUDA direct résident | 19,252 | 35,671 | 255,06 | 25,16 |
| Deux directs fusionnés | 27,783 | 42,814 | 230,24 | 27,66 |
| F2 2D séparé | 8,556 | 98,487 | 269,23 | 34,48 |
| F2 2D fusionné | 15,435 | 163,518 | 275,33 | 34,63 |

Chronos **hors profileur**, `gpu.log` : 282,137 → 382,615 µs, p95 317,184 → 433,203,
pour direct → fusion de deux directs. `gpu-f2.log` : 320,150 → 511,287 µs pour direct →
F2 2D séparé en 4.25 et 286,464 → 611,883 µs pour direct → F2 2D fusionné. Le chiffre
286 µs associé au F2 séparé dans les synthèses correspond au témoin du deuxième couple,
pas à la valeur du F2 séparé de ce journal. `gpu-phases.log` : 7 584 cycles de transformée
par CTA F2 2D séparé sur 26 864 cycles locaux (~28 %). Les gains promis par la seule
réduction de MMA ont été démentis par le coût des transformées et du trafic.

Les historiques portables sont également instructifs : `triton_rife/README.md` montre que
le dernier recalage par groupes 2×2 a réduit les demandes logiques, mais ralenti D1 de
0,659–0,730 à 0,795–0,808 ms ; la fusion de deux résidus augmente le travail de halo.
`triton_distil/README.md` montre un F2 2D B2 à 386,05 µs contre 266,24 µs pour le direct
partagé (18 barrières PTX, 113 registres, 32 Kio partagés). `triton_wino/README.md` montre
que le F2 vertical SPAN C64 a gagné sur un direct historique, mais le réseau Triton
complet n'a pas rejoint le natif CUDA plus récent. Ces résultats justifient un essai limité
sur D1, pas la relance des deux résidus fusionnés, de SPAN entier, ni une réécriture native
générale GMFlow/GMFSS.

## Hypothèse et porte définie avant les mesures

Remplacer les neuf prises 3×3 directes par **F(2,3) vertical seulement** : deux sorties en
y partagent quatre entrées et quatre produits, les trois prises en x restent directes.
Les deux premières prises x sont concaténées en K64, la troisième en K32, sans compléter
K96 à K128. Quatre accumulateurs FP32 vivent dans le CTA ; pas de tampon global Winograd,
ni transformée 2D, ni fusion entre résidus. La variante trois K32 distingue l'effet du
pavage de celui de la transformation. Poids transformés une fois hors lecture, U de
forme `[4,3,32,32]` FP16 ; halo zéro. Au terme de l'inverse FP32 : biais FP32, saturation
et arrondi FP16, skip FP32, LeakyReLU FP32 puis saturation/écriture FP16, comme le direct.
Pas de FMA épilogue (`enable_fp_fusion=False`), pas de quantification FP8.

À M32 et dimensions réelles sans padding de tuile : 12,835 GFLOP (−33,3 %) contre 19,252
GFLOP direct, ~148 µs à 86,75 TFLOP/s avant les coûts hors Tensor (≈222 µs direct).
M64 a 6,7 % de colonnes hors image (calcul masqué aux entrées/sorties, MMA non masquée).
Cette baisse ne garantit pas le gain : les lectures de halo par CTA ne sont pas celles du
résident CUDA, qui conserve son halo en mémoire partagée. Avec M32, les demandes logiques
d'une couche atteignent ~50,1 Mo de poids et ~50,1 Mo d'entrées (hors skip/sortie),
avant L1/L2 ; le candidat pourrait déplacer le goulot vers la bande passante. Le partage
explicite en `gather` a déjà coûté du temps sur SPAN. Le K64+K32, les quatre phases et
l'absence de matrice de transformée écrite sont le levier expérimental distinct.

Règle d'arrêt : pour les huit états successifs, aucune composante non finie, RMS ≤0,0005,
max ≤0,008 face au direct résident **et** à l'oracle indépendant (ORT CPU Conv FP32 sur
poids repliés FP16 et épilogue FP32/FP16 explicite), sur la vraie activation et son crop
47×19. Même porte historique C32, ne pas l'assouplir en cas d'échec. Le banc relève aussi
p99, PSNR au pic du même état et codes FP16 différents. Sans parité sur les deux formes,
pas de chronométrage de la variante. Après admission : deux ABBA, huit résidus par corps,
8 corps par graphe, 24 événements par passage, GPU seul. Le candidat doit réduire d'au
moins 15 % le p50 dans **les deux** ABBA, passer à ≤240 µs (témoin historique 282,137 µs),
sans dégrader p95 ou p99. Les lectures de profil ne remplacent pas ces chronos. Si la porte
microbanc ne passe pas, arrêter ici. L'essai compare le meilleur CUDA résident, pas seulement
le direct Triton, et distingue une optimisation d'algorithmie d'un nouveau réglage de pavage.

Le meilleur TensorRT D1 11.5 connu (bloc4 complet HWC8, 11 couches, zéro reformat,
0,919068 ms dans le témoin ABBA du lot3) n'est **pas** un concurrent de huit ResConv seuls :
ne pas comparer ses 0,919 ms aux 240 µs visés. Si le microbanc passe, même D1 complet avec
première convolution, résidus, tête transposée et consommateur flot/masque/rendu RGB,
contre le plan TRT réellement inspecté du lot3 et le natif dans la recette hybride. Deux
paires réelles (dont la deuxième est à extraire), temps chaud/froid, couverture des bords,
occlusions, coupes et seuils vidéo de `tools/bench/qualite/seuils.json` inchangés. ABBA sur
le graphe mouvement puis le lecteur, 60/120/165 Hz. Aucun remplacement produit avant cette
qualification, notamment pas sur les cartes/OS non mesurés.

## Commandes de reprise (ne pas lancer tant que GPU/compilation M3 en cours)

Depuis la racine de ce dépôt ; prendre le verrou commun même pour la compilation CUDA,
en coordination avec le chantier. Utiliser un seul passage GPU ou profiler à la fois.
Le venv GPU préexistant est `~/.animejanai-tools/venv-gpu` (Triton 3.8.0). Le modèle et
le tampon sont déjà présents, pas de téléchargements ni de copies de gros fichiers.

```sh
set -euo pipefail
py=/home/ta2b/.animejanai-tools/venv-gpu/bin/python
native_tree=/home/ta2b/.codex/worktrees/kirari-165hz/Ultimate-Anime-VideoPlayer
native_sha=$(git -C "$native_tree" rev-parse HEAD)
test "$native_sha" = 17b30e459c6c21dae806b76c848284ba077ebbb7
script=tools/bench/kernel_portable/triton_rife
out=build/chantier-nvidia/triton-rife-d1-vertical-20261129
model=build/lecteur-zml/src/app/models/rife/rife_v4.25.onnx
capture=build/lecteur-zml/triton-rife/capture-c32
mkdir -p "$out"

# Test CPU, aucune carte détectable, ~2 s. Effectivement exécuté.
CUDA_VISIBLE_DEVICES='' TRITON_INTERPRET=1 PYTHONDONTWRITEBYTECODE=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$py" "$script/test_residual_vertical.py"

# À reprendre seulement : compilation du même noyau résident qu'au banc historique.
"$py" tools/bench/zml/serie.py /opt/cuda/bin/nvcc -std=c++20 -O3 -arch=sm_89 \
  -shared -Xcompiler=-fPIC -Xptxas=-v -I "$native_tree/src" \
  "$script/native_residual.cu" "$native_tree/src/gpu/cuda/backend/rife_native_weights.cu" \
  -o "$out/native-residual.so" 2>&1 | tee "$out/native-ptxas.log"
/opt/cuda/bin/nvcc --version > "$out/nvcc.version"
/opt/cuda/bin/ptxas --version > "$out/ptxas.version"
/opt/cuda/bin/cuobjdump --dump-resource-usage "$out/native-residual.so" > "$out/native.resources"

export TRITON_DUMP_PTXAS_LOG=1
export OMP_NUM_THREADS=2
base=(--onnx "$model" --fixture "$capture" --native "$out/native-residual.so" \
      --native-commit "$native_sha" --temp /dev/shm)
# Le script prend lui-même le verrou (ne pas l'encapsuler dans serie.py).
"$py" "$script/bench_residual_vertical.py" "${base[@]}" --output "$out/abba" \
  2>&1 | tee "$out/jit-parite-abba.log"
```

Les rapports JSON gardent les échantillons et erreurs par couche, SHA des sources et
poids/modèle, CUDA/ORT/Triton et ptxas JIT, température, fréquence, puissance et mémoire
échantillonnées ; les PTX/TIR/cubin/SASS, ressources JIT et opérations HMMA sont dans
`code-19x47`, `code-272x480`. Le log `TRITON_DUMP_PTXAS_LOG` vient de la vraie compilation
SM89 (pas d'une recompilation arbitraire). Absence de spill/stack à vérifier, pas postulée.

## Résultat GPU 29/11, 02:34 — qualité verte, vitesse non admise

Recompilation nvcc du témoin résident au SHA exact `17b30e459c6c21dae806b76c848284ba077ebbb7` : SM89, 106 registres, stack/spill 0. Toutes les variantes passent les huit sorties successives face à CUDA et ORT FP32, sur 19×47 et 272×480. La M64 empaquetée a RMS pire 0,0002915 et max 0,00683594 contre ORT, dans la porte 0,0005/0,008. Compilation réelle JIT de la M64 pleine : 142 registres, 8192 octets de shared, 96 HMMA statiques, 0 spill/stack.

Moyenne des p50 des deux bras de chaque ABBA, huit résidus (µs ; les passages bruts restent la preuve) :

| Variante | CUDA 1 → candidat 1 | CUDA 2 → candidat 2 |
|---|---:|---:|
| Triton direct | 286,24 → 364,54 | 281,98 → 365,54 |
| Vertical M32 trois prises | 282,24 → 418,34 | 282,78 → 418,30 |
| Vertical M32 K64+K32 | 284,77 → 382,08 | 289,95 → 408,19 |
| Vertical M64 K64+K32 | 301,22 → 282,14 | 292,77 → 252,03 |

La dernière variante améliore p50 ~6,3 % et ~13,9 % ; p95 moyen 361,37→337,33 et 340,02→286,82 µs. Mais **aucune** route ne satisfait les deux ABBA ≥15 % et la cible ≤240 µs, ni n'est promue par le rapport (`microbanc_admis=[]`). Ne pas extrapoler aux blocs RIFE ni à d'autres GPU. Le nouveau levier algorithmique est intéressant, toutefois le plan de test imposait l'arrêt du microbanc sans porte verte ; conserver le résident CUDA et TensorRT hybride. Une nouvelle campagne ne serait justifiée que par un mécanisme différent démontré (ex. meilleur contrôle des lectures/résidence), pas un balayage infini de pavages.

Preuves `build/chantier-nvidia/triton-rife-d1-vertical-20261129/{native-ptxas.log,native.resources,nvcc.version,ptxas.version,jit-parite-abba.log,abba/rapport.json,abba/code-*}`. Aucune modification au lecteur, aucun backend promu, pas de NCU/Sanitizer de candidat non retenu.

Si une variante franchit la porte, choisir son label (ex. `vertical-m32w4-packed`, **pas**
un choix déjà mesuré) et profiler un corps de huit noyaux pour le témoin et le candidat.
Le profilleur démarre explicitement après parité et chauffe dans le script :

```sh
winner=vertical-m32w4-packed  # Remplacer par le vrai gagnant, s'il existe.
for mode in cuda "$winner"; do
  ncu --metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,smsp__inst_executed.sum,sm__ops_path_tensor_src_fp16_dst_fp32_sparsity_off.sum \
    --csv --page raw --graph-profiling graph --profile-from-start off --launch-count 1 \
    --cache-control none --clock-control none \
    "$py" "$script/bench_residual_vertical.py" "${base[@]}" --config "$winner" \
      --profile "$mode" --output "$out/ncu-$mode" > "$out/ncu-$mode.log" 2>&1
done
/opt/cuda/bin/compute-sanitizer --tool memcheck --error-exitcode 12 \
  "$py" "$script/bench_residual_vertical.py" "${base[@]}" --config "$winner" \
  --quality-only --output "$out/memcheck" > "$out/memcheck.log" 2>&1
```

Comparer transactions L2/DDR, instructions warp, GFLOP réels avec le CSV historique,
inspecter aussi l'occupation et les stalls si le candidat passe ; vérifier le vrai
consommateur ensuite (même buffer HWC32, pas de nouvelle copie). TensorRT Inspector
sera nécessaire pour la comparaison du D1 complet, pas pour ce noyau Triton isolé.

Coût estimé : <100 Mio sur disque pour les binaires/logs/rapports (sources <40 Kio),
le cache JIT est temporaire dans `/dev/shm`. Les états oracle sont en RAM, aucun état
plein écran n'est écrit sur disque. Au contrôle : 3,8 Gio libres dans le dépôt,
24 Gio libres dans `/dev/shm`. Pas de build complet du lecteur, de plan TensorRT neuf,
ni de nouvel artefact modèle nécessaire à cette première porte. Si l'espace baisse,
reporter cette expérience plutôt que purger des résultats existants.
