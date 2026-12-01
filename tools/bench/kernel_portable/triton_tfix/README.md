# Tête TemporalFix Light demi : prototype Triton isolé

Chantier expérimental, **aucun changement du lecteur ni promotion**. Profil du
29/11 : tête 912 µs (dont 203 µs de reformats nommés), préparation 429 µs,
bloc 2 524 µs. La tête de confiance est la première cible de calcul, mais les
conversions de disposition sont une autre expérience.

## Hypothèse falsifiable

Le vrai sous-modèle S1 FP16 `192380f2f94c515aa94b4f2e1c4b9e52ae464a3eb3cf7e39196a5c175bc70fc8`
prend `[6,25,270,480]`. Conv 3×3 25→32 puis Conv 3×3 32→32, LeakyRelu
alpha 0,2 après chaque convolution, enfin Conv 3×3 32→1 ; stride 1, zéro au bord
de **chaque** activation. Input HWC32, sortie HWC8, FP16. Le benchmark NCHW TRT
reste dans sa disposition native ; chronos excluent pack/unpack pour toutes les voies.

La fusion CUDA déjà existante `src/gpu/cuda/backend/tfix_head.cu` garde les halos
en shared et utilise les tensor cores, `TfixHead::create` autorise bien 25 canaux
(`shaped(cin_min=17)` signifie 17≤cin≤32 ; pas de correction à effectuer). Elle
sert de meilleur challenger natif, dans les trois modes f16/mixte/f32. Le test
de fenêtre native récent à 41,9–44,5 dB n'isole pas cette tête.

`head.py` teste une fusion par tuiles halo 8×4 ou 16×4 : les activations 1 et 2
restent locales à un CTA, les Gather de stencil relisent ces activations, 9 dots
pour la couche 2 puis réduction FP32 par canal pour la dernière. Variante `full`
un CTA/appui. Variante `share` calcule les 7 plans de centre seuls une fois par
tuile (0–2, 9–12, conformément à `tfix_blend_kernels.cu`), garde la somme FP32
locale et traite les six appuis successivement. Sur les deux captures complètes
les 7 plans sont égaux au bit ; first002 possède par hasard 6 autres plans égaux
non utilisés, first013 exactement ces 7. L'entrée est vérifiée et le test inverse
casse l'invariant. On ne suppose jamais l'égalité pour une entrée hors contrat.

Les 63 termes centre de la première convolution tiennent en K64 ; les 162 autres
en 3×K64 ; la version entière en 4×K64. Partage mathématique : 1,306 GMAC évités
dans la fenêtre (10,1 % des 12,989 GMAC de la tête, 7,5 % du flot+tête), hors
padding/halo. À lancement identique, l'économie est K256→(64+6×192)/6≈K203 par
appui dans la couche 1. Ce n'est **pas** une prévision de débit : le contraire
plausible est un Gather coûteux, un excès de registres, du spill et une occupation
trop faible en gardant la contribution sur six étapes. Pas de gros cache global
de contributions (~16,6 Mo écrit, ~99,5 Mo relu sinon). La seule fusion de
layouts TensorRT est un challenger crédible ; si elle reste meilleure, arrêter.

## Contrat de présélection fixé avant GPU

- Oracle ONNX Runtime CPU FP32 indépendant : même modèle, mêmes poids promus avec
  leur valeur FP16 exacte ; pas d'arrondi intermédiaire. Les entrées réelles
  first002 et first013 restent dans `/tmp`, leurs SHA et poids sont vérifiés
  contre les manifests. Bruit synthétique signé et crop réel 19×47 (bords impairs)
  avec les seuls 7 plans partageables égaux. TRT plan statique uniquement pleine
  forme. Native/Triton vérifient HWC8 padding zéro ; TRT la composante logique.
- Chaque appui, chaque cas : aucun non-fini, max≤pic/128 (garde native FP32),
  p99≤pic/256, RMS≤pic/512 (~54,2 dB, pic=max(1,max absolu oracle)). En plus
  sur sigmoid(logit), max≤0,003, p99≤0,001, RMS≤0,0005 ; le masque de vrai blend
  est absent de ce test de tête, donc ce n'est pas une garantie de qualité vidéo.
  Les statistiques du bord sont conservées ; les maxima incluent les bords.
- 0 spill, 0 stack/local pour Triton ; compilation SM89 réelle, ressources,
  PTX et CUBIN, HMMA comptés, log ptxas conservé. CUDA `-Xptxas=-v` et ressources
  du code exact ; moteur TensorRT inspecté. Aucune sélection sur une mesure CPU.
- Sélection du meilleur mode natif **qualifié** par un passage de présélection.
  Chaque Triton qualifié doit battre ce témoin et TensorRT d'au moins 5 % sur
  le p50 et sans dégrader p95/p99, dans deux ABBA distincts (24 événements × 6
  fenêtres par passage, forme réelle first013, graphes déjà chauds). Si aucun
  double témoin admis, arrêter sans conclusion vitesse. Répéter le test avec
  le candidat TensorRT HWC8 11.5 dès disponible, un runtime par processus.
- Rejet ou impossibilité de compilation : archiver et arrêter cette piste,
  aucune interprétation de vitesse. Un candidat restant exige memcheck,
  synccheck si pertinent, test du bloc et son blend, puis chaîne complète
  cadence/coupes/seeks/qualité et Win/Linux avant promotion distincte.

## Commandes à exécuter séquentiellement sous le verrou Kirari

Ne pas lancer pendant que le pilote principale effectue un banc GPU. Sans
carte visible pour les tests CPU, le test de stencil dyadique compare les deux
variantes au témoin CPU avec les frontières d'arrondi CUDA.

```sh
set -euo pipefail
py=/home/ta2b/.animejanai-tools/venv-gpu/bin/python
script=tools/bench/kernel_portable/triton_tfix
out=build/chantier-nvidia/triton-tfix-head-20261129
trt=/home/ta2b/ajp-sdk/tensorrt
profile=build/chantier-nvidia/lot2-drba-reprise-20261128/profil/.cache/kirari
model="$profile/modeles/temporalfix_s1_v1.1_op18_fp16-fusion1-window-half-540x960-90deed0d4b672c91-conf.onnx"
plan="$profile/engines/aji-v3-fca226eef13900eb79d197281067dc6e907ce371027ddbbcd37c96cc733ccd54.engine"
first002=/tmp/kirari-tfix-s1-b2-conf-first2-20261129/conf-first002.input.f16
first013=/tmp/kirari-tfix-s1-conf-first13-20261129/conf-first013.input.f16
mkdir -p "$out"
CUDA_VISIBLE_DEVICES='' TRITON_INTERPRET=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  "$py" "$script/test_head.py"

# Pas de compilation ou d'exécution GPU effectuée à la rédaction.
git rev-parse HEAD > "$out/commit.txt"
sha256sum src/gpu/cuda/backend/tfix_head.cu src/gpu/cuda/backend/tfix_head.h \
  src/gpu/cuda/backend/rife_native_kernels.cuh > "$out/native-sources.sha256"
/opt/cuda/bin/nvcc --version > "$out/nvcc.version"
/opt/cuda/bin/ptxas --version > "$out/ptxas.version"
"$py" tools/bench/zml/serie.py /opt/cuda/bin/nvcc -std=c++20 -O3 -arch=sm_89 \
  -shared -Xcompiler=-fPIC -Xptxas=-v -I src "$script/native_head.cu" \
  src/gpu/cuda/backend/tfix_head.cu -o "$out/native-head.so" 2>&1 | tee "$out/native-ptxas.log"
/opt/cuda/bin/cuobjdump --dump-resource-usage "$out/native-head.so" > "$out/native.resources"

# Adaptateur lié au runtime exact du plan ; jamais charger deux versions dans le même processus.
g++ -std=c++20 -O3 -shared -fPIC -I "$trt/include" -I /opt/cuda/include \
  "$script/trt_head.cpp" -L "$trt/lib" -Wl,-rpath,"$trt/lib" -lnvinfer -o "$out/trt113.so"

export TRITON_DUMP_PTXAS_LOG=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
base=(--onnx "$model" --first002 "$first002" --first013 "$first013" --native "$out/native-head.so")
LD_LIBRARY_PATH="$trt/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "$py" "$script/bench_head.py" "${base[@]}" --trt-lib "$out/trt113.so" \
  --plan "$plan" --output "$out/trt113" 2>&1 | tee "$out/trt113.log"

# Une fois le plan HWC8 exact identifié et validé par le chantier layouts :
trt="$PWD/build/chantier-nvidia/trt-11.5-candidat/TensorRT-11.5.0.63"
g++ -std=c++20 -O3 -shared -fPIC -I "$trt/include" -I /opt/cuda/include \
  "$script/trt_head.cpp" -L "$trt/lib" -Wl,-rpath,"$trt/lib" -lnvinfer -o "$out/trt115.so"
# plan115 doit être fourni par le chantier associé, ne pas deviner son chemin.
LD_LIBRARY_PATH="$trt/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "$py" "$script/bench_head.py" "${base[@]}" --trt-lib "$out/trt115.so" \
  --plan "$plan115" --output "$out/trt115" 2>&1 | tee "$out/trt115.log"
```

`--parity-only` omet graphes et ABBA pour Compute Sanitizer après présélection,
avec son rapport séparé. Le script prend le verrou lui-même ; ne pas l'envelopper
dans `serie.py`. Les seules grosses entrées sont déjà présentes, sorties complètes
et caches JIT temporaires non conservés, pas de nouveau plan construit. Les
preuves restent `rapport.json`, `engine-inspector.json`, `code-*`, `*.log`,
`native.resources`, `native-sources.sha256`.

## État de préparation

Quatre tests CPU/interpréteur Triton effectivement verts ; ORT FP32 des deux
crops réels 19×47 exécuté, sortie `[6,1,19,47]` finie (first002 ~[-1,109;2,277],
first013 ~[-2,023;4,947]). Aucun lancement GPU, compilation nvcc ou TRT, JIT
CUDA, chronométrage ou qualification finale exécutée ici. Le test de bords
dyadiques n'établit pas la qualité sur les vraies activations.
