# GMFSS FeatureNet par image — challenger 11.5 statique, PReLU explicite

**Préflight CPU vert ; aucun GPU lancé.** Cible stable `b4549681`, RTX 4070 Ti. Ne pas remplacer la paire/GMFlow ni GridNet. Le chemin exact est le même que le passage CUDA de FeatureNet par image : l'image RGB FP16 CHW déjà disponible à `frames + side * image_bytes`, trois sorties planaires existantes dans les banques lues par les splats. Reprendre A sans calcul/copie quand B précédente est aliasée. Les autres réseaux, les poids et les modes restent inchangés.

## Pourquoi cette pièce

- `reports/gmfss-chemin-critique-64af-20261129.md` : 120 ranges FeatureNet, p50 **2,449 ms**, total 357 ms. Témoin isolé antérieur 2,71–2,78 ms pour recalculer une image ; dans `gmfss-reuse-same-route-20261129.md` le gain apparié de réutilisation est 2,740 ms. Pas de nouveau témoin GPU ici.
- Six Conv régulières, dimensions réelles (sorties H×W) : 3→64 s2 576×960, 64→64 576×960, 64→128 s2 288×480, 128→128 288×480, 128→192 s2 144×240, 192→192 144×240. **142,053 GFLOP direct**, 477,757 Mo de lectures et écritures logiques si chaque convolution matérialise une fois ses deux tenseurs, sans poids/halo/PReLU. Maximum calcul à 160,4 TFLOP/s FP16/FP16 et octets à 504 Go/s par couche : somme ~1,15 ms. À 80,2 TFLOP/s FP16/FP32, borne arithmétique seule 1,77 ms ; préciser l'accumulation dans le vrai Inspector. 1,15 ms n'est pas un temps atteignable garanti.
- Les Inspectors **11.3.0.99** des plans entiers 1080p exacts `aji-v3-6910bf1398905ddb6404817d13bf94044d8e78d0e075d5ed44fb4f5c85c6ca08` et `aji-v3-47c0d8da41e2751e5496c142f5b775c8975404a3b3b24223ce16118b3eb2c675` dans `~/.cache/kirari/engines` ont six Conv Cask par image en `f16f16_f16f16_f16_nhwckrsc_nhwc`. Tous deux attestent au moins six Reformat associés à un côté : entrée, trois sorties, et reformat pour les consommateurs internes L1/L2. Les trois sorties planaires représentent 119,44 Mo et les deux reprises internes potentiellement 212,34 Mo de lecture+écriture supplémentaires (pas une mesure DDR : seulement une taille logique, les Inspectors dynamiques ne donnent pas tous les strides). Le natif, lui, décompacte ses trois niveaux depuis son arène interne avant les splats (`gmfss_pair_native_net.cu::features`).
- Deux anciennes coupes `...pair-fusion1-640x1024-...-features.onnx` et `...pair-fusion1-768x1280-...-features.onnx` existent dans le cache, pas à 1920×1152 ni preuve d'une mesure 11.5 isolée actuelle. Leur inspection ONNX confirme 36 nœuds arithmétiques (12 Relu, 6 Neg/Mul/Sub/Conv), sorties sans dimensions déclarées et entrée `/Slice_output_0`. Le candidat 12 nœuds PRelu aux frontières statiques est donc distinct. Le code stable n'a plus de plan séparé FeatureNet. Le challenger ne doit pas prétendre que les anciens benchmarks de paire entière prouvent sa vitesse.

**Hypothèse distincte** : le parseur peut reconnaître et fusionner six `PRelu` explicites avec les convolutions prologue/épilogue, et garder la sortie de la couche précédente dans sa disposition interne malgré les trois sorties planaires. Le graphe est statique B=1 et n'a plus les concaténations et slices du moteur entier. Les pentes scalaires sont exactement celles du poids (dont une négative), pas de changement de précision. Le PRelu arithmétique précédent est déjà reconnu/fusionné en partie en 11.3 : le meilleur contre-argument est que 11.5 normalise pareil les deux formes et que les conversions planaires restent inévitables. Pas de campagne de knobs aveugle. Un seul plan 11.5 candidat par image, froid, pas de timing cache repris du moteur entier. Si la garde ou la latence échoue, classer et arrêter.

## Préflight CPU constaté

Poids paire SHA `3a97c5c7739732c7aff4d5813a15cb9d2c75fe49079865d9df88134330cbf479`, IR8 opset17. `feature.py derive` produit `derived/feature-exact.onnx` (36 nœuds, source indépendante pour référence) et `derived/feature-prelu.onnx` (12 nœuds ; six Conv, six PRelu). 18 tenseurs de poids/pentes inchangés. Les trois sorties sur deux entrées numériques négatives/positives de 17×23 et 32×48 donnent **max=0** entre la coupe exacte promue FP32 et le candidat promu FP32, ONNX Runtime CPUExecutionProvider 1.32.0, optimisations désactivées. Ce contrôle de réécriture ne qualifie ni un plan GPU ni 1080p réel. `derived/derive.json` contient les SHA et les formes.

Le pied de ce document donne une procédure GPU sous verrou. Le disque du jour est serré (1,4 Gio racine, 537 Mio /tmp) ; garder seulement un jeu de sorties à la fois. Les trois sorties candidat et natif ~239 Mo, référence FP32 générée en RAM, aucun doublon de l'oracle sur disque. Ne pas lancer CPU ORT en parallèle du chrono GPU.

## Une seule construction et porte de présélection

```bash
set -euo pipefail
root=/home/ta2b/Documents/Ultimate-Anime-VideoPlayer
dir="$root/reports/gmfss-featurenet-trt115-20261129"
python=/home/ta2b/.local/share/kirari-nvidia-tools/venv/bin/python
sdk="$root/build/chantier-nvidia/trt-11.5-candidat/TensorRT-11.5.0.63"
trt="$root/build/chantier-nvidia/trt-11.5-candidat/oss-build/trtexec"
export LD_LIBRARY_PATH="$sdk/lib:${LD_LIBRARY_PATH:-}"
trial="$(mktemp -d "$root/build/chantier-nvidia/feature-115.XXXXXX")"
pair=/home/ta2b/.cache/kirari/modeles/gmfss_fortuna_union_s05_pair-1920x1152-t2-7b8e76826304da62.onnx

"$python" "$root/tools/bench/gmfss_same_route_inputs.py" \
  "$root/build/chantier-nvidia/lot2-combine-export-20261128/source-cut.mkv" "$trial/triplet" --first 13
"$python" "$dir/feature.py" case "$trial/B.f16" --real "$trial/triplet/B.f16"
"$python" "$dir/feature.py" case "$trial/mire.f16"
sha256sum "$pair" "$dir/derived/feature-prelu.onnx" "$dir/derived/feature-exact.onnx" "$trial"/*.f16 > "$trial/sha256.txt"

# GPU exclusif à partir d'ici ; noter GPU/pilote/TRT/versions.
nvidia-smi --query-gpu=name,driver_version,temperature.gpu,clocks.sm,power.draw,memory.used --format=csv > "$trial/telemetry-before.csv"
"$trt" --onnx="$dir/derived/feature-prelu.onnx" --saveEngine="$trial/feature.engine" \
  --skipInference --builderOptimizationLevel=5 --tilingOptimizationLevel=3 --noTF32 \
  --profilingVerbosity=detailed --exportLayerInfo="$trial/builder.layers.json" \
  --timingCacheFile="$trial/cold.cache" 2>&1 | tee "$trial/build.log"

mkdir "$trial/screen"
cd "$trial/screen"
"$trt" --loadEngine="$trial/feature.engine" --loadInputs=image:"$trial/B.f16" --warmUp=0 --duration=0 \
  --iterations=1 --dumpRawBindingsToFile --exportLayerInfo="$trial/runtime.layers.json" 2>&1 | tee "$trial/screen.log"
"$python" "$dir/feature.py" compare --model "$dir/derived/feature-exact.onnx" --input "$trial/B.f16" \
  --candidate "$trial/screen" --out "$trial/screen-quality.json"
"$trt" --loadEngine="$trial/feature.engine" --loadInputs=image:"$trial/B.f16" --useCudaGraph --noDataTransfers \
  --warmUp=1000 --duration=0 --iterations=256 --percentile=50,95,99 --exportTimes="$trial/screen-times.json" 2>&1 | tee "$trial/screen-times.log"
```

Vérifier Inspector contextualisé : quatre I/O, statiques FP16 linéaires CHW (1×3×1152×1920, puis 1×64×576×960 / 1×128×288×480 / 1×192×144×240), six Conv attendues, noms/tactiques/layouts/reformats et leur signature ; expliquer toute fusion supplémentaire. Le préflight `compare` vérifie SHA de l'entrée dumpée si présente, tailles/noms et chaque sortie contre la coupe **non** réécrite FP32. Porte prospective absolue : ≥65 dB par sortie et ≥50 dB par canal, aucune valeur non finie (plus stricte que la porte produit 45 dB, mais le précédent FeatureNet f16 historique atteignait ~72 dB par sortie). Une sortie rouge stoppe le lot. Ce seul test n'autorise rien. **Si p50 ≥2,20 ms ou p95 >2,45 ms dans la présélection**, arrêter (marge inférieure au bruit et coûts produit) et conserver logs/Inspector/cache. Sinon duel direct sur les mêmes pointeurs avec le natif et deux cas indépendants. Ne pas conserver `screen` en plus des sorties du duel si place insuffisante : c'est un doublon du candidat reproductible depuis entrée+plan SHA, archiver ses hashes/métriques d'abord.

## Duel strict si la présélection passe

`feature_abba.cpp` juxtapose les deux voies sur même stream CUDA, entrées/sorties planaires et adresses **communes** ; il vérifie les formats et strides avec API TRT 11, garde native f16, NaN poisoning avant lecture, terminaisons synchronisées, captures identiques et ABBA BAAB 32 mesures par bloc. Aucun noyau nouveau. Code préparé, non compilé dans ce préflight. Utiliser une archive Release du code stable ou prouver l'identité de tous les modules concernés avant de lier. Les archives du `rife-verdict-v3.9Xrwaa/build` existent et `gmfss_pair_native_net.{h,cu}`, `gmfss_conv_plan.{cu,cuh}`, `gmfss_pair_native.cpp` sont bit-identiques aux sources de `b4549681` ; contrôler les dépendances transitives si le stable n'est plus disponible. Ne pas mélanger la vieille ABI (signature create sans `known`). Exemple de liaison à adapter au cache Release vérifié :

```bash
stable=/home/ta2b/.codex/worktrees/release-engine-cleanup/Ultimate-Anime-VideoPlayer
b=/tmp/kirari-rife-verdict-v3.9Xrwaa/build
c++ -std=c++23 -O3 -DNDEBUG -I"$stable/src" -I"$sdk/include" -I/opt/cuda/include \
 "$dir/feature_abba.cpp" -Wl,--start-group \
 "$b/src/gpu/cuda/backend/libkirari_backend_tensorrt_kernels.a" "$b/src/prepare/libkirari_prepare.a" \
 "$b/src/gpu/span_fp8/libkirari_gpu_span_fp8.a" "$b/src/gpu/ir/libkirari_gpu_ir.a" \
 "$b/src/kernels/libkirari_kernels.a" "$b/src/core/libkirari_core.a" "$b/src/core/libkirari_core_log.a" \
 /home/ta2b/ajp-deps-main/lib/libspdlog.a -Wl,--end-group \
 -L"$sdk/lib" -Wl,-rpath,"$sdk/lib" -lnvinfer -L/opt/cuda/lib64 -lcudart -lz -ldl -pthread \
 -o "$trial/feature-abba"
```

Puis, sur chacun des fichiers `$trial/B.f16` et `$trial/mire.f16`, et sur la prochaine image réelle C si la place permet :

```bash
case=B
mkdir "$trial/$case-duel"
"$trial/feature-abba" "$pair" "$trial/feature.engine" "$trial/$case.f16" "$trial/$case-duel" | tee "$trial/$case-duel/dump.log"
"$python" "$dir/feature.py" compare --model "$dir/derived/feature-exact.onnx" --input "$trial/$case.f16" \
 --candidate "$trial/$case-duel/trt" --native "$trial/$case-duel/native" --out "$trial/$case-duel/quality.json"
# seulement après retour 0 de compare, pas de nouveau paramètre ni entrée
"$trial/feature-abba" "$pair" "$trial/feature.engine" "$trial/$case.f16" "$trial/$case-duel" --bench | tee "$trial/$case-duel/abba.csv"
```

Garde relative par sortie et pires canaux : candidat ne perd pas >0,5 dB sur natif, max/p99 ≤110 % du natif (planchers usuels 0,002 et 0,0002). Exiger **chaque cas** vert avant mesure comparative consolidée. Ne pas assouplir si le témoin fail. Le runner archive les formes natives de qualification et appelle la restauration/revalidation de cache du stable au second lancement ; il exige la même liste de formes et exactement les mêmes mots du dump, et vérifie aussi l'identité des sorties après ABBA. Succès : p50 **et** p95 au moins 15 % plus bas que le natif, aucune queue p99 pire, tous blocs non recouvrants en médiane sur deux images réelles, VRAM/contexte compatible avec les banques existantes. Gain hypothétique ~0,5–0,8 ms par image neuve. N'étend pas ce gain à chaque fusion ou chaque instant ; refaire ensuite le banc pair+splats+fusion et export/coupes/seek à recettes identiques, parity finale et deadline lecteur avant toute promotion.

Ne pas relancer un tuning global de la tête TemporalFix, B2 DRBA, ou GridNet entier. Aucun plan produit/push ni construction de bibliothèque du lecteur ne fait partie de cette note.

## Verdict 29/11 21:40 — rejet de la présélection

Exécution unique sous double verrou, TensorRT 11.5.0.63, RTX 4070 Ti, archive `build/chantier-nvidia/feature-115-20261129`. Build réussi, génération 7,52 s malgré plusieurs tactiques Myelin explicitement écartées. Inspector runtime : 17 couches, 6 reformats (entrée, sorties et reload L1/L2), les trois I/O de sortie restent CHW. Une image réelle paddée à 1152×1920 (SHA `570bc284...`), oracle CPU FP32 indépendant : PSNR 85,85 / 83,13 / 76,35 dB, portes absolues vertes. Le doublon brut d'entrée a été supprimé après `cmp` et SHA exact ; `B.f16` demeure la référence, les sorties brutes et le plan sont conservés.

Chrono CUDA Graph 256 exécutions, p50 **3,36487 ms**, p95 **4,18201 ms**, p99 **4,33667 ms**. Les limites présélection 2,20/2,45 ms sont largement dépassées. Le témoin historique natif était 2,449 ms médiane ; ce n'est pas un duel strict A/B, mais le seuil conservateur suffit au rejet. Aucun benchmark natif comparatif, aucune seconde construction, aucun code produit ni promotion. Preuves `screen-quality.json`, `screen-times.json`, `screen-times.log`, `runtime.layers.json`, `sha256.txt` et télémétrie.
