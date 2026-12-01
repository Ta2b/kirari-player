# RIFE D1 — relèvement CRD dans la recette FP16 (banc isolé)

Backend `45865593`, HEAD de compilation `b45496813` (backend inchangé). RTX 4070 Ti SM89/60 SM en cible, CUDA 13.5.37. Aucun fichier produit modifié. GPU **non exécuté**. La copie générée ne change que l'assertion `!CrdRelay || FixedD1` en `!CrdRelay || D==1`. A = vrai `pick_glue(kF16,K,1,16)`, B = même gabarit, même géométrie 32×4, paramètres et prises MMA, `FixedD1=false` dans les deux, seulement `CrdRelay=true` dans B. Le relèvement CRD s'effectue en partagé, sans nouveau format global ni arrondi. `dump_x` sert uniquement à la parité.

Contrat 1088×1920 : 7 plans source/t, encodages HWC4 ou CHW, Y HWC56 (52 utiles) avec échelles 8,8,4,2 (4.25) ou 8,4,2 (lite) ; entrée logique 28 +4 zéros ; Conv3×3 stride2 pad1 32→16 FP16 suivie de LeakyReLU α=.2, sortie HWC16 544×960, flot HWC4 pleine taille. Grille 30×136, 128 fils. Partagé dynamique A/B identique : 37 872 octets (4.25), 37 488 (lite).

| K, encodage | Registres A | Registres B | Stack/spill A et B |
|---|---:|---:|---|
| 4, HWC4 | 128 | 124 | 0/0 |
| 4, CHW | 144 | 144 | 0/0 |
| 3, HWC4 | 128 | 124 | 0/0 |
| 3, CHW | 128 | 134 | 0/0 |

Huit HMMA.16816.F16 statiques dans chaque fonction, boucles conservées. Les avertissements cuobjdump `--function not found` concernent les autres ELF du fatbin ; les huit fichiers contiennent chacun la fonction SM89 demandée. SHA du binaire `7d01a9a30f4d7c588f13f20d78838c57d4061390139ec894bfe74cf60a43513d`. Dossier 11 Mio, preuves ptxas/SASS incluses. Aucune accélération affirmée ; Lite CHW a même un contre-indice (6 registres de plus).

## Reprise (créneau GPU explicite uniquement)

Le banc prend lui-même le verrou GPU ; ne pas l'envelopper par `serie.py`. Les tenseurs réels 1080p sont déjà sur disque (clip-960.mkv, images 0 et 2, instants .25 et .75). Le manifest et chaque fichier sont contrôlés par SHA ; aucune recréation de gros tenseurs pour 4.25. Lite dérive ses propres Y de ces RGB via les trois morceaux CPU FP32 d'origine et les frontières demi explicites, en RAM, deux threads.

```sh
cd /home/ta2b/Documents/Ultimate-Anime-VideoPlayer
out=reports/rife-d1-crd-fp16-20261129
py=/home/ta2b/.animejanai-tools/venv-gpu/bin/python
release_tree=/home/ta2b/.codex/worktrees/release-engine-cleanup/Ultimate-Anime-VideoPlayer
fixture=build/chantier-nvidia/lot3-rife425-interblock-b3b4-explicit-20261128
models=build/lecteur-zml/src/app/models/rife
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1

# Compilation déjà verte, inutile de la relancer si l'empreinte reste valide.
"$py" "$out/prepare_source.py" --tree "$release_tree"
/opt/cuda/bin/nvcc -std=c++20 -O3 -arch=sm_89 -lineinfo -shared -Xcompiler=-fPIC -Xptxas=-v \
  -I "$release_tree/src" "$out/bridge.cu" "$release_tree/src/gpu/cuda/backend/rife_native_weights.cu" \
  -o "$out/bridge.so" > "$out/ptxas.log" 2>&1
"$py" "$out/audit_sass.py" > "$out/sass-summary.txt"

# Première cible : 4.25 HWC4. Parité préalable deux instants + bords partiels.
base=(--fixture "$fixture" --model "$models/rife_v4.25.onnx" --library "$out/bridge.so" --layout hwc4)
"$py" "$out/bench.py" "${base[@]}" --output "$out/check-425-hwc4.json" | tee "$out/check-425-hwc4.log"
"$py" "$out/bench.py" "${base[@]}" --crop --output "$out/check-425-hwc4-crop.json" | tee "$out/check-425-hwc4-crop.log"
"$py" "$out/bench.py" "${base[@]}" --bench --validated "$out/check-425-hwc4.json" \
  --validated "$out/check-425-hwc4-crop.json" --output "$out/abba-425-hwc4.json" | tee "$out/abba-425-hwc4.log"

# Pour la sûreté (avant promotion), un crop par outil.
for tool in memcheck racecheck synccheck; do
  /opt/cuda/bin/compute-sanitizer --tool "$tool" --error-exitcode 1 --target-processes all \
    "$py" "$out/bench.py" "${base[@]}" --crop --time .25 \
    --output "$out/sanitizer-425-$tool.json" > "$out/sanitizer-425-$tool.log" 2>&1
done

# Seulement si 4.25 HWC4 franchit la porte, même séquence pour Lite :
base=(--fixture "$fixture" --model "$models/rife_v4.22_lite.onnx" --library "$out/bridge.so" \
      --lite-pieces /home/ta2b/.cache/kirari/modeles --layout hwc4)
"$py" "$out/bench.py" "${base[@]}" --output "$out/check-422-hwc4.json"
"$py" "$out/bench.py" "${base[@]}" --crop --output "$out/check-422-hwc4-crop.json"
"$py" "$out/bench.py" "${base[@]}" --bench --validated "$out/check-422-hwc4.json" \
  --validated "$out/check-422-hwc4-crop.json" --output "$out/abba-422-hwc4.json"
```

Porte dure : bit-identité de X entier (RGB/t/masque/attributs/flot/pads) et des véritables flot compact et sortie couche ; aucune omission (NaN préremplis). Référence indépendante : `x_next.f16` CPU et ORT CPU Conv FP32 sur vrais poids, bias→demi, Leaky→demi. Garde colle deux ULP demi avec plancher 2^-10 (FMA GPU) ; garde exploratoire conv RMS≤.005/max≤.0625, sans remplacer la porte dure. Toute divergence : arrêter sans abaisser les seuils. Deux instants + crop verts exigés avant `--bench`.

Chrono : 2 ABBA × 24 événements × 8 rejeux CUDA Graph, sans diagnostic dans chemin mesuré. **≥5% ET ≥20 µs p50 sur les deux ABBA**, p95/p99 non dégradés. Si échec, arrêter. Si succès : D1 complet avec consommateur, route native actuelle et meilleur bloc TRT HWC8 inspecté (historique 11.5 11 couches/0 Reformat 0,919 ms, pas comparable à la seule colle) ; ABBA chaîne SPAN Balanced+TemporalFix Light+RIFE aux 60/120/165 Hz, HDR ON/OFF, PTS égaux et vraie présentation. Seuil chaîne **≥1% p50 ou p95, autre non dégradé**, aucune perte de présentation supplémentaire reproductible. Parité indépendante, coupes/seek/EOF/cache et replis inchangés. Ne promouvoir aucune variante avant qualification ; route 16×4 distincte non incluse.

## Mesures 21:22–21:25, HWC4 uniquement

Les deux modèles franchissent les contrôles de parité exacte sur deux instants 1088×1920 et deux crops 144×208. Oracle CPU indépendant également vert. Les huit ABBA franchissent le seuil, y compris les quatre secondes rondes à GPU chaud (la première peut subir un fort démarrage à froid, conservé dans les données brutes) :

| Modèle / t | p50 chaud A→B (µs) | p95 chaud A→B (µs) | p99 chaud A→B (µs) |
|---|---:|---:|---:|
| 4.25 / .25 | 435,48→403,83 | 505,70→473,30 | 523,23→495,17 |
| 4.25 / .75 | 432,83→405,70 | 521,55→475,20 | 536,12→504,34 |
| 4.22 lite / .25 | 430,14→397,96 | 482,30→470,57 | 491,33→485,66 |
| 4.22 lite / .75 | 424,24→388,90 | 491,69→452,79 | 511,98→475,35 |

Banc corrigé avant exécution pour prendre les deux verrous dans le même ordre et refuser une lecture active. Preuves `check-*.json`, `abba-*.json`. Compute Sanitizer a aussi terminé les six contrôles crop (memcheck/racecheck/synccheck, par modèle) : zéro erreur, zéro hazard, zéro avertissement racecheck. Cette victoire concerne uniquement le noyau 32×4 FP16 HWC4 ; aucune accélération du lecteur encore établie. La recette de production peut choisir l'autre géométrie, qui doit rester intacte. Qualification consommateur et chaîne combinée encore requises.
