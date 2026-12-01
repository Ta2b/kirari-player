# Témoin TensorRT 11.5 exact — blocs FP16 NCHW

30/11/2026, sonde isolée, sans changement de Kirari. Le but est le témoin d'inférence de graphe NVIDIA comparable aux candidats portables, pas un nouveau moteur de production.

## Contrat et préflight CPU

Les trois ONNX FP16 **originaux** sont authentifiés via `../fixtures.json` et `../fixture_oracle.py` ; leur ABI attendue vient de `../reference-cpu.jsonl`. Aucune promotion FP32 du graphe importé dans TensorRT, aucun changement de poids. RIFE a une sortie dont le rang manque dans la source ; le témoin conserve les octets exacts et vérifie la forme réellement inférée par TensorRT contre la forme ORT connue. Si le parseur refuse, conserver l'échec et ne pas substituer silencieusement une forme réécrite.

| Fixture | Entrée FP16 NCHW | Sortie FP16 attendue | SHA source (préfixe) |
|---|---|---|---|
| temporalfix-b2 | 1×26×270×480 | 1×11×68×120 | 99aae939… |
| span-c64-b4 | 1×64×540×960 | 1×64×540×960 | f6e79e4f… |
| rife425-b4 | 1×28×384×640 | 1×52×192×320 | 6118b4fa… |

`preflight.json` atteste 11 fichiers runtime/SDK/CUDA exacts (SHA-256 et taille), l'aide réelle de `trtexec` 11.5.0 build 63, les noms I/O, les formes, SHA des entrées FP16 et des oracles FP32, ainsi que la recette builder. `libnvinfer.so.11` exact SHA-256 `cb9bfff609c289d349c4782dedd16d38f4bb5417c444c62acba45ba80fb99268`. Le précédent préflight sans plafond explicite de workspace est conservé mais **n'a jamais lancé de GPU**.

Pas de réutilisation de plan non attesté : le candidat SPAN existant en `block/baseline/model.plan` a été construit HWC8, optimization5/tiling3, donc ne convient pas. Aucun reçu liant précisément SHA source, shape, CHW et route 3/0 n'a été trouvé pour TemporalFix/RIFE. Les trois plans de ce témoin sont demandés à neuf.

## Builder 11.5 cold et budget

L'aide locale 11.5 b63 confirme :

- strong typing par défaut ; `--stronglyTyped` est même un no-op déprécié, et les anciennes options de précision weak typing sont exclues ;
- `--inputIOFormats=chw --outputIOFormats=chw` sans préfixe dtype (grammaire TRT11) ;
- `--builderOptimizationLevel=3 --tilingOptimizationLevel=0 --noCompilationCache --skipInference --profilingVerbosity=detailed` ;
- budget explicite `--memPoolSize=workspace:2048M`. Ce plafond est une partie de l'identité du témoin, pas une prétention de tactiques optimales.

Pas de `--timingCacheFile`, pas de cache utilisateur partagé : `CUDA_CACHE_DISABLE=1` et TMPDIR privé. Les deux verrous GPU Kirari sont pris par chaque action Python GPU, dans l'ordre ZML puis RTX. Pas de reroll automatique sur échec.

Bornes de construction : chaque build 300 s, scratch total 512 Mio échantillonné toutes les 0,5 s, RSS du processus builder 6 Gio échantillonné, journal 16 Mio, plan 256 Mio max et workspace GPU 2048 Mio. Ce contrôle échantillonné n'est pas un quota kernel dur ; en cas de dépassement détecté, terminer le groupe de processus et conserver le journal et le reçu d'échec. Qualification : 180 s, forme bornée à 64 M éléments et pas de dump disque d'entrée/sortie.

## Reproduction

Depuis racine dépôt ; première partie CPU uniquement :

```bash
p=reports/portabilite-kirari-20261130/trt-witness
py=/home/ta2b/.local/share/kirari-modelopt/venv/bin/python
rt="$PWD/build/chantier-nvidia/upgrade-11.5-20261130/runtime-exact"
inc="$PWD/build/chantier-nvidia/trt-11.5-candidat/TensorRT-11.5.0.63/include"
runner=/tmp/kirari-portable-trt.FsaJf5/trt_f16_runner-v1
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 "$py" -B "$p/test_trt_probe.py"
/usr/bin/c++ -std=c++23 -O2 -Wall -Wextra -Werror -isystem "$inc" -isystem /opt/cuda/include \
  "$p/trt_f16_runner.cpp" -L"$rt" -Wl,-rpath,"$rt" -l:libnvinfer.so.11 \
  -L/opt/cuda/targets/x86_64-linux/lib -Wl,-rpath,/opt/cuda/targets/x86_64-linux/lib -lcudart -o "$runner"
```

Compilé/lié : runner initial SHA-256 `1976ad558f1a1561d77d99d6b57b9160fec5cf8f79371a2c33581d62d88fdae4`, runner corrigé v1 SHA-256 `e8309c0374195b3ca1f4acdabefe0b9c494d368bfdb6b96eaf7f80571af608f1`. `ldd` résout le runtime exact et CUDA13.5. CLI sans `--require-gpu` échoue avec code 2 avant initialisation GPU (test effectué). Trois tests de préflight/contrat/métriques passent.

Puis, seulement sous créneau GPU réservé (ne pas prendre une seconde paire de verrous autour du script, il les gère lui-même) :

```bash
scratch=$(mktemp -d /dev/shm/kirari-portable-trt.XXXXXX)
for id in temporalfix-b2 rife425-b4 span-c64-b4; do
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 "$py" -B "$p/trt_probe.py" \
    build --authorized-gpu "$id" --scratch "$scratch" --timeout 300 || continue
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 "$py" -B "$p/trt_probe.py" \
    qualify --authorized-gpu "$id" --scratch "$scratch" --runner "$runner" --timeout 180
done
```

Chaque moteur est lié à un reçu exact source/plan/argv/runtime/SHA et static builder inspector. Le runner refuse un plan si l'I/O n'est pas unique, statique exact FP16, `TensorFormat::kLINEAR`, non vectorisé (getters de composant = -1 conformément à NvInferRuntime.h 11.5), `TensorLocation::kDEVICE`, strides NCHW contigus et profil unique. La taille scalaire 2 octets vient du DataType kHALF. Il contrôle l'identité RTX 4070 Ti SM89 et la version runtime.

Le code C++ utilise uniquement l'API moderne par nom (`setTensorAddress` / `enqueueV3`) et exporte un **IEngineInspector contextualisé par IExecutionContext** avec bindings effectivement résolus. Les octets FP16 de stdin sont copiés directement dans une allocation CUDA, une seule H2D ; une seule D2H finale et stdout brut FP16. Pas de conversion host ni fichier volumineux d'entrée/sortie. Le runner vérifie bien les dimensions/strides réels du contexte et conserve la mémoire/context/stream jusqu'à la fin.

## Qualité FP16 distincte des temps

L'oracle est ORT CPU FP32 de la même source relevée, même suite d'octets FP16 entrée authentifiée et SHA sortie oracle commune. La comparaison retourne le SHA de la sortie FP16 brute, max abs, RMSE, p99 nearest-rank exact, NaN/Inf, et métriques du simple arrondi de l'oracle FP32 en FP16 (plancher diagnostic). **Aucune garde FP16 universelle ni verdict qualité vidéo.** Le code retour 0 d'une qualification sans politique signifie seulement forme/route/finis attestés.

Les événements CUDA résident optionnels sont un mode distinct : `--events-reps N`, mêmes allocations et un stream, événement autour de chaque enqueue+complétion, pas de copies externes incluses. Le premier passage sans chrono est distinct. Le script exige que l'utilisateur fournisse une politique par bloc (fixture, SHA source, SHA plan, `approved_model_specific=true` et limites explicites `max_metrics` pour max_abs, rmse, p99_abs) et le JSON de qualification préalable compatible ; aucune valeur générique inventée. Le temps de désérialisation host est rapporté séparément. Aucun événement pendant le créneau qualité seul actuel.

Voir [protocole comparatif résident](comparison-resident.md) pour séparer les frontières de données, les candidats FP32/FP16 et les mesures ne pouvant être rapprochées.

## Qualification réelle (aucun chrono)

Les trois plans ont été construits cold sous locks dans `/dev/shm/kirari-portable-trt.Bhl6YL`, sans reroll. Peak RSS échantillonné builder max 1 622 712 320 octets, scratch final 1,3 Mio, aucune borne dépassée. Le premier runner a refusé la lecture de l'ABI à cause de ses deux getters de composant non vectorisé mal interprétés (-1 documenté au lieu de 1/2). Les trois logs v0 négatifs sont conservés ; seul le runner a été corrigé, les trois plans originaux SHA inchangés ont été rejoués.

| Bloc | Plan SHA (préfixe) | Max abs FP16 vs ORT FP32 | RMSE | p99 abs | Mémoire contexte (octets) |
|---|---|---:|---:|---:|---:|
| TFix B2 | ff89955d… | .01970950 | .001399763 | .004359961 | 10 633 216 |
| SPAN B4 | 4fdc6b45… | .01101637 | .000436703 | .001482502 | 199 065 600 |
| RIFE B4 | 3357fa54… | .06742191 | .002770926 | .014375210 | 18 677 760 |

Les trois sorties sont finies, raw FP16 avec formes/strides NCHW exacts, I/O kLINEAR et aux_streams=0, inspector contextual conservé. L'oracle commun est authentifié : mêmes SHA d'entrée et sortie ORT que les candidats portables. Code retour 0 signifie qualification fonctionnelle, aucune garde FP16 universelle. Les métriques du simple arrondi oracle en FP16 figurent aussi dans les JSON.

Inspector contextual : chaque plan comporte exactement deux reformats **device** CHW Linear→NHWC8 puis NHWC8→Linear, à inclure dans la frontière résidente CHW. TFix 11 CaskConvolution + 2 Reformat ; SPAN 3 CaskConvolution + 1 CaskJitConv + 2 Reformat ; RIFE 10 CaskConvolution + 1 CaskDeconvolutionV2 + 2 Reformat. Les tactiques complètes et I/O sont dans `logs/kirari-portable-trt.Bhl6YL.*.qualification.context.layers.json`; la mémoire contexte n'est pas une mesure du pic VRAM. Aucun événement CUDA ni classement. GPU rendu libre après le groupe.
