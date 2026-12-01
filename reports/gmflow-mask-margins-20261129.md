# GMFlow M3 — où se jouent les 2 masques rouges du contrôle FP32

29/11. Périmètre : modèle M3 `d69a40b5…`, contrôle TRT 11.5 **full-control** `f7ee7aa3…`,
`--noTF32`, oracle indépendant ORT CPU FP32 déjà produit. Aucun GPU ni réseau GMFlow lourd réexécuté dans
ce lot. La garde reste strictement 36 sorties, les seuils et les entrées inchangés. Le contrôle complet
reste rouge 34/36 ; le témoin MHA half n'est pas qualifié, aucun tuner autorisé.

## 1. Équation réellement exportée

Les 14 plans MetricNet concatènent 6 RGB, 2 erreurs photométriques, 4 flots normalisés, puis deux masques
binaires (12/13). L'ONNX atteste l'ordre `Concat_29(Unsqueeze_22(Cast_36(Greater)),
Unsqueeze_23(Cast_37(Greater_1)))`, dernier port de `Concat_30`.

Pour les vrais flots demi-taille A=`/Div_1_output_0`, B=`/Div_2_output_0`, les inputs exacts des Greater sont :

```text
grid_A = 2*(pixel + A) / (W-1,H-1) - 1  # fp32, xy, align_corners=true
warp_B = GridSample_2(B, grid_A)           # bilinear, padding zeros
lhs_0 = ReduceL2(A + warp_B, axis=C)       # /metricnet/ReduceL2_2_output_0
lhs_1 = ReduceL2(B + GridSample_3(A,grid_B), axis=C)
rhs   = 0.01000213623046875*(ReduceL2(A)+ReduceL2(B)) + 0.5
mask12 = lhs_0 > rhs
mask13 = lhs_1 > rhs
```

L'alpha n'est **pas** exactement 0,01 : le Constant_136 half est élargi exactement dans l'oracle et le
contrôle, sans correction de sa valeur. Le beta vaut 0,5. Les warps 2/3 sont ceux du `flow_warp` (grille
`coords_grid` en pixels + flot, puis normalisation), distincts du `backwarp` image pour l'erreur RGB
(warps 0/1). Le contrôle complet conserve le vrai flot FP32 jusqu'au masque : les nœuds internes d'A/B ont
été renommés `__m3_precision__2093` et `__m3_precision__2097`, tandis que leurs **bindings** de sortie sont
explicitement FP16. Relire ces bindings puis les élargir n'est donc pas connaître le flot interne.

## 2. Preuves CPU mesurées à partir des flots oracle sauvegardés

`gmflow_mask_probe.py replay` vérifie le SHA du graphe, les connexions, conventions de sampling, seuil et
empreintes de tous les oracles M3, puis relit seulement les deux flots FP32 et les masques sauvegardés.
NumPy indépendant (pas ORT) recalcule les marges `lhs-rhs`, avec et sans aller-retour normalisé, en FP32
et FP64, et un témoin qui quantifie seulement les flots oracle en half avant de les réélargir.

Une **coupe ONNX exacte** de l'oracle promu (`metric-mask-fp32.onnx`, 195 nœuds MetricNet/formes, zéro
CNN/transformeur), 2 entrées float32 `1×2×576×960`, a ensuite été exécutée avec ORT 1.31.0 fournisseur
`CPUExecutionProvider` seul, un thread, 0,85 s observées pour les 4 cas. Tous les masques et `lhs>rhs`
correspondent bit par bit. Ce n'est pas une nouvelle référence : c'est une preuve que les marges de cette
coupe reproduisent les masques de la référence sauvegardée sans recharger GMFlow.

| Cas | TRT full-control flips ch12/13 | Coupe CPU exacte flips | Nb marges ≤1e-4 ch12/13 | Nb marges ≤1e-3 | NumPy flow binding half, flips |
|---|---:|---:|---:|---:|---:|
| Réel AB | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| Réel BC | 3/2 | 0/0 | 3/3 | 18/13 | 5/2 |
| Translation | 184/187 | 0/0 | 49/56 | 466/498 | 241/310 |
| Occlusion | 98/125 | 0/0 | 24/20 | 165/204 | 452/429 |

NumPy graph32 (avec normalisation) et pixel32 (sans normalisation) donnent tous 0/0 flips sur la référence.
NumPy graph64 donne 1 flip ch13 translation (marge ≈1,39e-7), les autres exacts. Aucune égalité exacte dans
les marges de la coupe ORT ; AB n'a même aucun candidat à ≤1e-2. Ces résultats **n'établissent pas** que le
kernel TRT GridSample ait les mêmes arrondis, mais réfutent une erreur grossière de formule/convention
dans la réimplémentation indépendante lorsqu'on donne exactement les bons flots.

Les PSNR élevés du flot complet n'établissent pas une erreur locale sous 1e-4 : la mire translation a des
pics de flot jusqu'à 159 px et une erreur max des bindings `Div_1/2` de 0,1429/0,1344 px ; occlusion
0,3473/0,7056 px. En soustrayant le maximum mesuré d'arrondi FP16 du flot oracle (inégalité triangulaire),
la différence binding→oracle arrondi exact est au moins **0,0804/0,0719 px** en translation et
**0,2848/0,6744 px** en occlusion. L'arrondi final seul ne suffit donc pas à expliquer tout l'écart de
binding ; cela ne localise pas encore les pixels dont le masque change. Les μ-petites marges, les gradients
au warp et une petite erreur amont peuvent amplifier les flips. Il faut mesurer les vrais pixels de
divergence avant d'attribuer une cause et, a fortiori, modifier un graphe.

Artefacts (petits) : `/tmp/kirari-gmflow-mask-margins-20261129.json`,
`/tmp/kirari-gmflow-mask-cut-20261129/{metric-mask-fp32.onnx,manifest.json,cut-replay.json}` ; SHA de la
coupe `a53ce5f1ad6eaa0eaba057944e7a0fed909f4d02c2ba4bef354d41dea9bbaf92`. Les 21 tests `test_gmflow*`
sont verts, dont 5 de ce diagnostic ; tout est local, pas de poids modifiés.

## 3. Prochaine preuve GPU légère (coupe seule, deux mires)

À exécuter seulement sous verrou GPU, **pas de chrono/tuner**. La sortie doit rester dans un nouveau
dossier ; `/dev/shm` permet de ne pas consommer le disque racine. Le pilote de comparaison vérifie les
octets d'entrée et isole l'écart `GPU vs CPU mêmes flots` par marge, grid, warp, somme, norme et seuil.
Vérifier aussi l'Inspector `layers.json` : deux inputs et 13 outputs de coupe, float32 sauf deux bool,
formes de grille NHW2, de vecteur NCHW2, de norme NHW, format linéaire ; pas de conversion half cachée.

```bash
wd="$PWD"
py=/home/ta2b/ajp-nvof-venv/bin/python
trt="$wd/build/chantier-nvidia/trt-11.5-candidat/oss-build/trtexec"
export LD_LIBRARY_PATH="$wd/build/chantier-nvidia/trt-11.5-candidat/TensorRT-11.5.0.63/lib:/opt/cuda/lib64"
model=/tmp/kirari-gmfss-lot4-20261128-sdr-v2/profil/.cache/kirari/modeles/gmfss_fortuna_union_s05_pair-1920x1152-t2-7b8e76826304da62-natif1-576x960-3a97c5c7739732c7-flow.onnx
cpu="$wd/build/chantier-nvidia/lot3-gmflow-m3.AEiSBV/cpu"
cut=/tmp/kirari-gmflow-mask-cut-20261129
out=$(mktemp -d /dev/shm/kirari-mask-gpu.XXXXXX)
"$trt" --onnx="$cut/metric-mask-fp32.onnx" --builderOptimizationLevel=5 --tilingOptimizationLevel=3 \
  --inputIOFormats=chw --outputIOFormats=chw --profilingVerbosity=detailed --noTF32 \
  --saveEngine="$out/cut.plan" --exportLayerInfo="$out/layers.json" --skipInference >"$out/build.log" 2>&1
for c in mire-translation mire-occlusion; do
  mkdir "$out/$c"
  (cd "$out/$c" && "$trt" --loadEngine="$out/cut.plan" \
    --loadInputs="/Div_1_output_0:$cpu/$c/oracle-01.f32,/Div_2_output_0:$cpu/$c/oracle-04.f32" \
    --warmUp=0 --duration=0 --iterations=1 --dumpRawBindingsToFile >infer.log 2>&1) || break
done
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$py" tools/bench/span_native/gmflow_mask_probe.py compare \
  --model "$model" --prepared "$cpu" --cut-dir "$cut" --mode cut --raw-dir "$out" --out "$out/compare.json"
```

Si la coupe GPU produit des flips avec **identiques flots FP32**, localiser le premier intermédiaire
erroné : grille, puis kernel `GridSample`, puis `ReduceL2`, puis RHS/Greater. Un essai bilinéaire explicite
FP32 (gather/poids, mêmes zeros/align_corners) ou `Sqrt(ReduceSum(Mul))` est un challenger seulement si
le défaut correspondant est démontré ; ne pas contourner le seuil. Si la coupe GPU est exacte, le calcul
aval isolé est vert, pas nécessairement le calcul aval du moteur complet (fusions différentes).

### Résultat matériel communiqué par le détenteur du GPU (02:41)

`build/chantier-nvidia/lot3-gmflow-full-control-20261129/mask-cut` : construction et deux inférences
exit0. L'Inspector a les 15 bindings attendus (2 inputs, 11 sorties float32 et 2 sorties BOOL), formes
et kLINEAR attestés, aucune entrée modifiée. Le comparateur de ports ajouté a été rejoué sur cet Inspector
et accepte les 15. Translation **0/0 flips**, occlusion **0/1** (unique ch13, attribué aval aux mêmes
flots, marge oracle absolue `4,9352646e-5`). `Greater` correspond partout exactement à ses deux entrées
mesurées, aucune preuve de défaut de comparaison/cast BOOL. Écarts max de grille dans les deux mires
`1,1920929e-7`, warp translation 0,01761/0,00493 px, occlusion 0,00640/0,00645 px ; seuil RHS max
7,153e-7 et 4,768e-7. Le warp peut amplifier une coordonnée très légèrement différente, mais avec ces
**flots oracle exacts** il ne renverse ici qu'un seul seuil (contre 184/187 et 98/125 dans le contrôle
complet). C'est une preuve forte contre une cause exclusivement aval dans la coupe isolée, pas une preuve
d'identité des tactiques aval du moteur complet. Prochain test : les flots internes et les marges du
full-control instrumenté, en contrôlant les neuf SHA avant attribution.

## 4. Si besoin, un seul rebuild du contrôle complet instrumenté, deux mires

Les noms exacts des taps internes du **full-control** sont dans `manifest.json.trt_debug_taps`. L'aide locale
11.5 et `debugTensorWriter.cpp` attestent `--markDebug`, `--saveDebugTensors=name:file` brut ; le callback
synchronise son stream, donc hors chronométrage. Le marquage peut empêcher des fusions et modifier les
tactiques. **Avant d'attribuer au contrôle non instrumenté**, comparer les 9 sorties d'origine à leurs SHA
déjà archivés ; sinon les résultats ne caractérisent que le moteur instrumenté. Prévoir ~200 Mio de dumps
des deux mires, utiliser `/dev/shm`; ne garder dans le dépôt que rapports/identité nécessaires.

```bash
full="$wd/build/chantier-nvidia/lot3-gmflow-full-control-20261129"
dbg=$(mktemp -d /dev/shm/kirari-full-mask-debug.XXXXXX)
mark=$("$py" -c 'import json,sys;print(",".join(json.load(open(sys.argv[1]))["trt_debug_taps"].values()))' "$cut/manifest.json")
save=$("$py" -c 'import json,sys;print(",".join(f"{name}:{role}.raw" for role,name in json.load(open(sys.argv[1]))["trt_debug_taps"].items()))' "$cut/manifest.json")
cp "$full/qualified/timing.cache" "$dbg/timing.cache"
"$trt" --onnx="$full/variant/model.onnx" --builderOptimizationLevel=5 --tilingOptimizationLevel=3 \
  --inputIOFormats=chw --outputIOFormats=chw --profilingVerbosity=detailed --noTF32 \
  --timingCacheFile="$dbg/timing.cache" --markDebug="$mark" --saveEngine="$dbg/full-debug.plan" \
  --exportLayerInfo="$dbg/layers.json" --skipInference >"$dbg/build.log" 2>&1
for c in mire-translation mire-occlusion; do
  mkdir "$dbg/$c"
  (cd "$dbg/$c" && "$trt" --loadEngine="$dbg/full-debug.plan" \
    --loadInputs="frames:$cpu/$c/input.f16" --warmUp=0 --duration=0 --iterations=1 \
    --dumpRawBindingsToFile --saveDebugTensors="$save" >infer.log 2>&1) || break
done
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$py" tools/bench/span_native/gmflow_mask_probe.py compare \
  --model "$model" --prepared "$cpu" --cut-dir "$cut" --mode debug --raw-dir "$dbg" \
  --full-qualified "$full/qualified" --out "$dbg/compare.json"
```

Le comparateur relit les flots **internes** FP32 instrumentés et les rejoue sur la même coupe ORT CPU :
pour chaque pixel, sépare `CPU(vrai flot TRT) != oracle` (amont), `GPU != CPU(même flot)` (aval),
leur intersection (flips qui s'annulent), et la marge oracle des flips réellement observés. Il compare
les taps `Greater` à `lhs>rhs` et à leurs ports 12/13 d'origine. Un écart d'amont ne se corrige pas par
une altération de l'alpha/beta ni par une triche de masque.

### Résultat sur RTX 4070 Ti, 29/11 02:57

Rebuild instrumenté 5/3, `--noTF32`, copie indépendante du timing cache et 15 taps, deux mires : exit0. Les **mêmes nombres** de flips que le contrôle non instrumenté (184/187 et 98/125) réapparaissent. La coupe ORT sur les flots FP32 internes du candidat donne 184/186 et 98/125 ; le seul flip supplémentaire du calcul GPU aval est le canal 13 de translation (0/1 et 0/0). `Greater` correspond partout aux taps et aux ports de masque. Pour les pixels divergents les marges oracle médianes ~0,00047–0,00105, mais max jusqu'à 0,396 sur la mire d'occlusion, donc pas uniquement des égalités au seuil.

**Limite déterminante :** 7/9 SHA des frontières d'origine changent lorsqu'on instrumente le modèle (seuls half0/half1 sont bit-identiques). L'attribution pixel par pixel est valide pour ce plan instrumenté, pas une identité prouvée du moteur initial ; les comptes identiques et la coupe sur flots oracle quasi exacte constituent néanmoins deux indices convergents en faveur de l'amont. Aucun seuil modifié, aucun chrono. Preuves compactes `build/chantier-nvidia/lot3-gmflow-full-control-20261129/mask-full-debug/{compare.json,layers.json,full-debug.plan,timing.cache,build.log}` et deux journaux d'inférence, raw `/dev/shm/kirari-full-mask-debug.53mTJm` de la session GPU. Ne pas présenter le contrôle comme admissible.

## 5. Challenger qui conserve le motif MHA, préparé mais non qualifié

Le modèle comporte 24 Softmax attention du transformeur (6 couches × self/cross × deux échelles) et 5
Softmax autres. Le nouveau `mha-core-half` garde **seulement** les 108 nœuds score `MatMul→Div_6→[Add_12
masque]→Softmax→MatMul_1` et leurs 216 arêtes toutes FP16 exactement identiques ; tout le reste est
promu FP32, y compris flots internes jusqu'à MetricNet. Les initializers et nœuds non sélectionnés sont
vérifiés octet pour octet, 12 103 nœuds sélectionnés, 1 792 edges promues, 149 upcasts / 117 downcasts.
`--noTF32` exclut un confondant sur la partie FP32.

Artefact statique `/tmp/kirari-gmflow-mha-core-half-20261129/model.onnx`, SHA `fc3886e6809a5086b3007bbdfb0cc5944fb06052c8d2597fd096d1e31d923fa1`.
Le motif est préservé en ONNX ; la fusion MHA (notamment prologue, layout) **n'est pas garantie** par ces
casts frontières, et la précision half attention peut être insuffisante si les activations apprises
sont la cause principale du flot. Challenger crédible seulement après discrimination de la garde rouge
du full-control, avec les quatre oracles M3, 36 gardes et Inspector (`_gemm_mha_v2` réellement reconnu,
pas un nom ONNX). Si MHA tombe ou fidélité échoue, ne pas tuner ; le meilleur contre-argument est que
le coût des casts et la perte de précision peuvent rendre ce compromis moins bon que le FP32 complet.
Un challenger plus large garderait projections/reshapes liées à l'attention half pour tenter de préserver
le prologue, mais seulement si la première ablation passe qualité et révèle le coût/fusion comme problème.

### Qualification 29/11, 03:06 : 33/36, refus

Vrai plan TensorRT 11.5, 5/3 `--noTF32`, même modèle source et quatre oracles. Toutes les 24 sorties flot et 8 RGB passent, mais MetricNet est rouge sur réel BC (min canal 44,87 dB) et les deux mires (27,91 / 29,22 dB). Flips ch12/13 AB 0/0, BC18/11, translation894/869, occlusion625/661, contre full-control 0/0,3/2,184/187,98/125. Le compromis half attention restaure des fusions Inspector (`mha_count` **42 correspondances de couches**, pas 42 motifs ONNX distincts ; 763 couches, 31 Reformat, 176 gemm) mais dégrade les décisions. Pas de chrono ni tuner. Conserver le meilleur témoin de précision full-control pour diagnostic sans le promouvoir. Une nouvelle piste amont exige une attribution plus précise et un mécanisme numériquement justifié (ex. expectation des coordonnées recentrées), pas une simple multiplication des réglages. Preuves `build/chantier-nvidia/lot3-gmflow-mha-core-half-20261129/{variant,qualified}`.

