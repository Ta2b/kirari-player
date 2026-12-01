# GMFSS fusion 1920×1152 t2 : témoin local à calcul FP32

Préparé le 30/11/2026, checkout `198ac94c`. Périmètre : expérience hors produit, RTX 4070 Ti / Linux / TensorRT 11.5.0.63 wheel Ada exacte et constructeur b63, après libération des deux verrous GPU. Aucun GPU, compilateur, plan, repli, certificat ou réglage produit touché. Voir [qualification](../qualification.md#gmfss-fusion-19201152-t2-oracle-ort-cpu-fp32) et [alternatives](../ALTERNATIVES-DISTRIBUTION.md).

## Vérifié sur CPU, sans réinférence lourde

`prepare_reference.py` authentifie exactement le modèle de `gmfss-wheel-seeded-strict`, son manifeste ORT CPU, les neuf tenseurs bruts et les trois sorties (oracle FP32, 11.3 historique, oracle arrondi). Il utilise le même promoteur que l'oracle. Pas de réexport PyTorch, pas de poids originaux FP32 : les **valeurs** déjà arrondies en FP16 sont converties exactement. L'enveloppe ajoute neuf Cast d'entrée FP16→FP32 et un Cast après le Clip final, FP32→FP16. Les noms/formes de bindings restent identiques, aucun changement de warp, de coordonnées, de valeurs d'entrée, ni de t=0,5.

- Exécution sans `--onnx-out` : code 0, ONNX 1.23.2, sérialisation en RAM **52 806 499 octets**, SHA-256 `e0ab539e340df33bec8a5f4f57483a53769425bf71ff37a9e1b1c3dfa87a01fb`. Aucun blob écrit. L'option de sortie ne crée ce dérivé qu'au moment d'un essai autorisé, sous `build/` uniquement selon le protocole ci-dessous.
- Corps identique à celui de l'oracle, après retrait des Cast externes et renommages : 1 115 nœuds dont 81 Conv, 8 ConvTranspose, 8 GridSample. 265 tenseurs promus (13 150 346 valeurs contrôlées au bit FP32), 331 autres inchangés. Inférence stricte du type : 650 intermédiaires FLOAT, 472 INT64, 2 BOOL, aucun FLOAT16 interne dans ONNX.
- L'arrondi FP16 du résultat ORT CPU archivé est bit-identique au fichier arrondi historique (85,565 / 85,987 / 86,304 dB contre le résultat avant conversion). C'est le témoin idéal de la **conversion de sortie**, pas un score GPU ni une preuve que TensorRT reproduira ORT. Les neuf entrées sont authentifiées en lecture, sans copie.
- NVIDIA distingue le type des tenseurs de la précision GPU : les Cast explicites contrôlent la précision d'accumulation, et TF32 est un flag distinct utilisable avec des tenseurs FP32. Le protocole impose `--noTF32` ; Inspector et parité restent nécessaires. [Precision Control 11.5](https://docs.nvidia.com/deeplearning/tensorrt/11.5.0/inference-library/precision-control.html).

## Choix d'expérience, pas de promotion

Le froid stock B exact donne 70,352 / 70,944 / 72,102 dB ; L4, 70,349 / 70,953 / 72,110 dB. Le vert seedé donne 73,327 / 73,946 / 75,471 dB. Stock B contre vert : 44 changements de tactique/type sur 151 noms Inspector communs (21 noms sous `fusionnet`, 20 sous `ifnet`, trois reformats hors préfixe). Cela ne localise pas l'écart causal ; les noms sont ceux du moteur et regroupent parfois plusieurs opérateurs. **Ne pas sélectionner un îlot** par simple nombre de différences, ni à partir d'un seul score RGB. Si le témoin FP32 passe la parité mais est lent, comparer les erreurs à l'entrée de GridNet (sortie de l'IFNet consommée par la fusion), puis au pied de la reconstruction de sortie, avec le même échantillon et trois variantes FP16/FP32 par bloc à frontières fixées. Ne proposer le plus petit îlot (ou Cast uniquement autour d'une accumulation) qu'après localisation isolée puis confirmation en fusion complète ; les sondes peuvent elles-mêmes changer les tactiques, donc les plans sondés ne sont pas des candidats.

**Challenger à moindre coût de déploiement :** `avgTiming=32` sur le graphe FP16 stock, à même route de builder et tiling que le stock. Il ne change ni calcul demandé ni coût structurel d'exécution ; le builder peut toutefois produire d'autres tactiques et donc d'autres coûts. Il atténue le bruit de chronométrage, n'optimise pas le PSNR et pourrait stabiliser précisément une route rouge. L'option `avg32` de [fresh-knob](../run-gmfss-115-fresh-knob.sh) force aussi le niveau 3 ; pour une comparaison à une seule variable, utiliser la même valeur explicite des deux côtés ou la laisser implicite des deux côtés, pas un seul bras. Les `avgTiming=8` et `--noTF32` de ce témoin sont vérifiés dans l'aide b63 archivée ; `--noTF32` est la variable dédiée au témoin FP32, pas un réglage à ajouter pendant le comparatif FP16 stock. [Optimizing TensorRT Performance 11.5](https://docs.nvidia.com/deeplearning/tensorrt/11.5.0/performance/optimization.html#increasing-average-timing-iterations).

**Ordre :** un froid FP32 pour répondre à « le même modèle, sans calcul FP16 interne, franchit-il la porte ? ». Tester un froid FP16 avg32 en parallèle *logique uniquement*, séquentiellement sur la carte, si le coût permet de garder la meilleure voie produit. Un échec de la première tentative est un résultat de triage, pas une impossibilité générale ; un succès unique autorise deux nouveaux froids indépendants sur cette variante, pas son adoption. Stopper à la première porte rouge, sans boucle ni seuil relaxé. Au total, au plus trois essais froids par variante, chacun borné à 15 min de préchauffage et 2 min de sérialisation. Pour comparer six froids, alterner l'ordre par paires (A B, B A, A B) et journaliser température/puissance/fréquence, sans changer les horloges.

**Risque, non mesuré :** 252 149 762 o d'entrées FP16 brutes (240,47 Mio) restent aux bindings. Si toutes les conversions d'entrée matérialisent simultanément une copie FP32, ces seules copies occupent 480,94 Mio et coûtent des lectures/écritures séparées ; ni leur simultanéité ni leur matérialisation ne sont établies. Le contexte du témoin seedé est déjà à 901,76 Mio, les poids comptés par TRT à 26 351 012 o. FP32 peut augmenter la mémoire de vie et la taille du plan, réduire fortement le débit des Conv sans TF32 ou empêcher certaines fusions : aucun facteur de ralentissement ou de VRAM n'est mesuré. Pour passer au test lecteur uniquement, seuils de triage conservateurs, pas nouvelles règles produit : plan ≤64 Mio, p95 bloc (ABBA) au plus +10 % vs seedé et contexte au plus +256 Mio. Même dessous, aucun temps réel n'est acquis ; vérifier le budget de VRAM restant, les échéances et les présentations dans la vraie chaîne 1080p→4K, particulièrement en export et avec grade/HDR.

## Commandes prospectives — ne pas lancer tant qu'un essai GPU tourne

Depuis la racine du checkout. Remplacer uniquement le suffixe de `out` pour chaque vrai froid. Les sources exactes sont lues en place. Les chemins temporaires sont ceux du banc d'origine ; s'ils disparaissent, restaurer les mêmes artefacts authentifiés, ne pas substituer un nouveau clip ou oracle. Aucune copie de timing cache, même 11.5 vers 11.5. N'exécuter le bloc GPU qu'après autorisation ; lancer le CPU sans `--onnx-out` est suffisant pour reproduire la preuve ci-dessus.

```bash
set -euo pipefail
root=$(pwd -P)
report="$root/reports/nvidia-stack-upgrade-20261130/gmfss-reference-local"
base="$root/build/chantier-nvidia/upgrade-11.5-20261130"
py=/home/ta2b/.local/share/kirari-nvidia-tools/venv/bin/python
prior=/tmp/kirari-gmfss-reuse-abba.KKBK3Q
seeded="$base/gmfss-wheel-seeded-strict"
runtime="$base/runtime-exact"
cli="$runtime/trtexec"
runner="$prior/trt_fusion_run-115"
compare="$root/build/chantier-nvidia/gmfss-fusion-oracle-20261129/fusion_compare.py"
out="$base/gmfss-fp32-reference-cold-a"
model="$out/fusion.fp32-fp16io.onnx"
export PYTHONDONTWRITEBYTECODE=1

exec 9</run/user/1000/kirari-banc-zml-1000.lock; flock -n -x 9
exec 8<"$root/build/chantier-nvidia/rtx.lock"; flock -n -x 8
for program in kirari trtexec nvcc trt_fusion_run-; do
  code=0; pgrep -x "$program" >/dev/null || code=$?
  [[ $code == 1 ]] || exit 75
done
mkdir -- "$out"                 # échoue si l'identité froide a déjà servi
sha256sum --strict -c "$seeded/runtime.sha256" > "$out/runtime-check.log"
printf '%s  %s\n' \
  4f7b4e955dabf29986abbfa9c13dd5640f5d6562658fa41c9a10c413f8dd6852 "$runner" \
  71528d3d1b5bc9d4e925611625b9cd8785fbc1938997f38f96b6a6fb4934fdff "$compare" \
  be114eaabb3f3251cf30b6e334be5e8c3cf1b12c0a11c17295a810dd83cc141a /opt/cuda/lib64/libcudart.so.13 \
  | sha256sum --strict -c - >> "$out/runtime-check.log"
"$py" "$report/prepare_reference.py" --onnx-out "$model" > "$out/onnx.json"
jq -e '.derived_sha256 == "e0ab539e340df33bec8a5f4f57483a53769425bf71ff37a9e1b1c3dfa87a01fb" and .saved' "$out/onnx.json"
nvidia-smi -q > "$out/gpu-before.log"
export LD_LIBRARY_PATH="$runtime"
"$cli" --help > "$out/trtexec-help.log" 2>&1
rg -q -- '--noTF32' "$out/trtexec-help.log"
[[ ! -e "$out/timing.cache" ]]
flags=("--onnx=$model" --device=0 --stronglyTyped --noTF32 --avgTiming=8
       --skipInference --tilingOptimizationLevel=0 --profilingVerbosity=detailed
       "--timingCacheFile=$out/timing.cache")
# Premier passage sans plan sur disque, cache absent. Des logs de loader
# permettent de refuser une bibliothèque hors roue exacte.
LD_DEBUG=libs LD_DEBUG_OUTPUT="$out/loader-build" \
  timeout -k 15s 15m "$cli" "${flags[@]}" "--exportLayerInfo=$out/prewarm.layers.json" \
  > "$out/prewarm.log" 2>&1
[[ -s "$out/timing.cache" ]]
sha256sum "$out/timing.cache" > "$out/cache-before-final.sha256"
(ulimit -f 65536; timeout -k 15s 2m "$cli" "${flags[@]}" --errorOnTimingCacheMiss \
  "--saveEngine=$out/final.engine" "--exportLayerInfo=$out/final.layers.json") > "$out/final.log" 2>&1
[[ -s "$out/final.engine" && $(stat -c %s "$out/final.engine") -le 67108864 ]]

# Audit bindings et tactiques entre préchauffage et sérialisation, sans prétendre
# que le SHA Inspector du plan FP16 d'origine doive être conservé.
for phase in prewarm final; do
  jq -e -S '{io: ."I/O Tensors", layers: .Layers}' "$out/$phase.layers.json" > "$out/$phase.signature.json"
done
cmp "$out/prewarm.signature.json" "$out/final.signature.json"
jq -e -S '."I/O Tensors"|sort_by(.Name)' "$seeded/final.layers.json" > "$out/seeded.io.json"
jq -e -S '."I/O Tensors"|sort_by(.Name)' "$out/final.layers.json" > "$out/final.io.json"
cmp "$out/seeded.io.json" "$out/final.io.json"
jq -r '.Layers[]|[.LayerType,.Name,.TacticValue,.TacticName,
  ([.Inputs[]?,.Outputs[]?]|map(.Datatype // "?")|join(","))]|@tsv' \
  "$out/final.layers.json" > "$out/precision-tactics.tsv"

# Runner existant : contrôle des vrais bindings kHALF/kLINEAR/device et
# sortie seule. Pas de --dumpRawBindingsToFile, qui recopierait ≥240 Mio.
LD_LIBRARY_PATH="$runtime:/opt/cuda/lib64" LD_DEBUG=libs LD_DEBUG_OUTPUT="$out/loader-run" \
  timeout -k 10s 2m "$runner" "$out/final.engine" "$prior/fusion-inputs" "$out/out.f16" 0 stream \
  > "$out/infer.log" 2>&1
sha256sum "$model" "$out/final.engine" "$out/final.layers.json" "$out/out.f16" > "$out/output.sha256"
nvidia-smi -q > "$out/gpu-after.log"
"$py" "$compare" --oracle "$prior/oracle/out.f32" --baseline "$prior/oracle/out-trt113.f16" \
  --candidate "$out/out.f16" --out "$out/compare.json" > "$out/compare.log" 2>&1
jq -e '.valid == true' "$out/compare.json"
```

Avant tout chronométrage : examiner les logs de chargement et JIT, `precision-tactics.tsv` et l'Inspector complet. Un nom de noyau seul ne prouve pas l'accumulation. Examiner la précision effective des Conv/ConvTranspose, les éventuels FP16 internes (expliquer une fusion de Cast, sinon refuser), les kernels/reformats des frontières, et les allocations activations, scratch et persistantes dans `final.log`. La comparaison de parité ne change aucun seuil : par canal ≥ max(73 dB, PSNR 11.3−0,25 dB), max et p99 ≤1,10× 11.3, données finies, sortie dans [0,1]. Ce test est un instant et une taille, pas une qualification vidéo complète.

Après ces portes seulement, avec les mêmes verrous, mesurer par ABBA **isolé** sur les deux plans (runner `"$runner" "$plan" "$prior/fusion-inputs" - 96 graph`, puis le même protocole en `stream` pour distinguer capture/dispatch), P50/P95/P99 et VRAM de contexte plus les entrées réellement résidentes. Pour contexte et exécution inspectée via le constructeur exact : `"$cli" "--loadEngine=$plan" --skipInference --dumpLayerInfo "--exportLayerInfo=$loaded_json"`, ou l'Inspector du même runtime avec contexte si cette route ne l'exporte pas. Archiver les échecs et journaux dans le répertoire d'essai ; ne pas importer les plans, reçus ou caches dans le lecteur. Même un résultat vert et assez rapide exige l'identité/certificat distincts, les tests vidéo/chaîne/replis et l'accord du propriétaire avant intégration.
