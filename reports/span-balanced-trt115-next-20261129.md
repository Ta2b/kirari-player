# SPAN Balanced 1080p — deux prochaines voies TensorRT après M1

Lecture statique pendant M1, aucun lancement GPU/ORT, aucune nouvelle construction ni modification produit. Témoin : `/tmp/kirari-span-m1-1080-fast-20261129/baseline.layers.json`, `baseline-build.command.json`, `baseline-build.log`, graphe `build/chantier-nvidia/lot0-span-tactics/static.onnx` (inspecté par ONNX, pas inféré). TensorRT 11.5, 5/3, I/O FP16 linéaires, entrée 1×3×1080×1920, sortie 1×3×2160×3840.

## Ce que l'on sait

47 couches Inspector : 27 CaskConvolution, 8 CaskJitConv, 5 NoOp, 4 Reformat, 2 Shuffle, 1 kgen. Les copies de concat font l'objet de M1 ; **ne pas recommencer M1** dans un autre déguisement. Les 24 vraies 3×3 C64 du corps travaillent toutes à 540×960. Sur 23/24, la chaîne de tactique indique `sm75_xmma_fprop_implicit_gemm…nhwckrsc_nhwc_tilesize256x64x32_stage1_warpsize4x1x1…tensor16x8x8` (C3 avec suffixe `t1r3s3`) ; seule C2 bloc 8 est en tuile `128x64x32`. Les huit portes sont déjà des `CaskJitConv` utilisant `sm80…stage3…tensor16x8x16` et l'épilogue tanh/add/mul. **C3 et la porte sont encore deux couches.** Le format intermédiaire des couches Cask est déclaré « Format not available due to dynamic shapes » : on ne peut donc pas déduire les strides physiques, un trafic DDR chiffré ni un défaut d'occupation de ce rapport. Le préfixe `sm75` ne prouve pas à lui seul que le code machine ne profite pas d'Ada.

Une 3×3 C64 représente 38,22 GFLOP directs utiles ; les 24 en représentent 917,29 GFLOP, soit 5,72 ms au pic nominal dense FP16/FP16 de 160,4 TFLOP/s, ou 11,44 ms au repère FP16/FP32 de 80,2 TFLOP/s. L'accumulation est à vérifier en SASS/compteurs, pas déduite du dtype. Le réseau direct complet a une borne arithmétique documentée de 6,29 ms au pic FP16/FP16 (`reports/Plafonds réels des convolutions Kirari.md`). Historiquement, TensorRT 11.3 complet vaut environ 13,9 ms, CUDA natif au même banc Release environ 10,06–10,10 ms, tous deux admissibles à l'oracle (70,05 et 68,25 dB). **Ce sont des périmètres entiers**, pas des durées des C64. Le profil ancien Triton C64 ReLU de 16 convolutions (5,581 ms, 15,459 Go L2) donne 0,349 ms/conv ; le direct natif avec Winograd vertical a été mesuré autour de 0,332–0,342 ms sur une conv isolée, puis le réseau Winograd entier autour de 8 ms dans un autre banc. Ce ne sont ni des temps de TensorRT 11.5 ni une preuve de 70 % pour toutes les couches. Les deux expériences ci-dessous sont donc conditionnées au profil du nouveau témoin, pas à un plafond spéculatif.

## 1. Choix de tactiques sur les longues chaînes C64 (priorité)

**Fait :** le nouveau plan reprend presque partout une unique famille de tuiles C64, avec stage1 et pas de chaîne de convolutions fusionnée. **Hypothèse :** le choix global de tactiques/layout a enfermé les C1/C2/C3 dans une même famille, et des tactiques différentes pourraient changer les chargements L2, le pipeline ou le coût de la prochaine conv. La taille spatiale très grande et K=576 ne motivent pas de prime abord le split-K (réduction supplémentaire), ni une expérience de force NHWC si les tactiques nommées sont déjà NHWC. Ne pas balayer CASK6 (CGA/Stream-K) ou CUDA Tile sans motif d'activation : aucune preuve qu'ils couvraient les Cask de ce plan. Les axes `sparse`, `cuBLAS`, `cuDNN`, `allow_tactic_updates` seuls ont déjà été essayés sur SPAN 11.3 (5 routes, aucun gain robuste) ; ne pas les relancer en vrac. `global_tactics` et `tiled_layout` restent deux axes non essayés pour cette forme et cette chaîne.

Premier geste, hors M1 sous verrou : profil par couche du **plan 11.5 déjà construit**, 200 passages de diagnostic, en export JSON. Vérifier sur une courte trace Nsight les temps et, si le profil accuse C64, NCU sur **une** C1 B4 et C3 B4 (Tensor active, L2/DRAM, occupancy, stall, précision) ; garder les chronos de décision sans profileur. Dans un profil, la somme ne remplace pas la durée du CUDA Graph.

```bash
ref=/tmp/kirari-span-m1-1080-fast-20261129
trt="$PWD/build/chantier-nvidia/trt-11.5-candidat/oss-build/trtexec"
model="$PWD/build/chantier-nvidia/lot0-span-tactics/static.onnx"
trial="$(mktemp -d /tmp/kirari-span-c64-tactics.XXXXXX)"
"$trt" --loadEngine="$ref/baseline.plan" --loadInputs=input:"$ref/pair-1/input.f16" \
  --warmUp=1000 --duration=0 --iterations=200 --dumpProfile \
  --exportProfile="$trial/base.profile.json" > "$trial/base.profile.log" 2>&1
```

Si les 24 C64 représentent au moins ~8 ms du profil (repère prospectif, pas un seuil qualité) ou si une des familles domine clairement l'excès de latence, deux builds **one-shot**, pas 8–12 routes au hasard. Les autres options sont celles du log baseline M1, cache propre par candidat.

```bash
for axis in global_tactics tiled_layout; do
  d="$trial/$axis"; mkdir "$d"
  "$trt" --onnx="$model" --builderOptimizationLevel=5 --tilingOptimizationLevel=3 \
    --inputIOFormats=chw --outputIOFormats=chw --profilingVerbosity=detailed \
    --setBuildRoute="-tactic:$axis=off" --saveEngine="$d/model.plan" \
    --exportLayerInfo="$d/layers.json" --timingCacheFile="$d/timing.cache" \
    --skipInference > "$d/build.log" 2>&1
done
```

Faire les deux inférences déjà figées par M1 (`pair-0` mire et `pair-1` réelle), comparer chaque canal avec **le même** `span_concat_m1.metrics` (crête 1, ≥55 dB) et `qualify_trt_linear.candidate_eligible` contre les métriques baseline M1, aucune baisse de seuil. I/O identiques, rapport Inspector et correspondance de toutes les couches C64 ; si les deux plans ne changent ni tactique/stride ni temps, stop. Sinon présélection puis 3×ABBA 300 mesures (même source, `--loadInputs`, p50/95/99, mêmes dépendances de graph), ou réutiliser la variante de qualification M1 sans son filtre de concat. **Succès local** : au moins 5 % de gain p50 reproduit aux trois ABBA, sans dégradation des queues et qualité RGB identique aux gardes M1 ; seulement alors tester le croisement des deux axes, puis `allow_tactic_updates=on` avec `global_tactics=on` si le nouveau rapport montre une amélioration de frontière. Sous-global `off`, l'axe updates peut être sans effet. Aucun autre axe ajouté avant preuve. La construction baseline M1 a pris 198,85 s ; deux candidats représentent donc ~6–7 minutes de builder comme ordre de grandeur, pas une mesure future. Plans ~2–3 Mio chacun, réutilisation des oracles existants, coûts d'inférence/ABBA supplémentaires modestes.

Contre-argument : les C64 peuvent déjà être assez proches de leur coût optimal et l'écart global venir surtout de la porte, des copies ou du consommateur. Si la trace le confirme, ne pas construire les deux candidats, passer à l'expérience 2. À la différence de l'optimum CUDA Winograd, un plan direct n'a pas le même nombre d'opérations utiles ; ne pas promettre le temps natif par une simple option de builder.

## 2. Vrai bloc SPAN, C3→porte, et éventuel hybride sans reformat

**Fait :** dans ONNX, l'entrée du bloc 4 est `/block_3/Mul_output_0` (C64), puis C1→ReLU→C2→ReLU→C3. La porte calcule exactement `g=(x+v)*tanh(W1*v+b1)`, avec `v=C3(ReLU(C2(ReLU(C1(x)))))`. L'Inspector expose pour ce bloc : C1/C2/C3, puis `att_conv/Conv + PWN(Tanh, Add, Mul)` à **deux entrées**, `/block_4/c3_r/eval_conv/Conv_output_0` et `/block_3/Mul_output_0`. La sortie `/block_4/Mul_output_0` devient l'entrée du C1 suivant. Bloc 4 n'a pas les sorties supplémentaires du bloc 8 : vraie frontière producteur/consommateur simple.

Éliminer l'écriture plus une relecture logiques de C3→gate sur huit blocs éviterait 8×2×63,28125 Mio = 1 012,5 Mio par image **si** elles sont réellement évitées. Équivalent de ~0,39 ms à 2,748 To/s L2 ou ~2,1 ms à 504 Go/s DRAM ; aucune de ces deux hypothèses de trafic n'est mesurée dans le nouveau plan. Le natif sait déjà fusionner C3 et porte dans son épilogue, et la concat virtuelle et la queue sont spécialisées. On ne veut pas recréer une paire de convolutions arbitraire, ni faire le produit W1·W3 qui déplacerait les arrondis FP16.

Extraire le bloc 4 **exact** avec `onnx.utils.extract_model` (entrée/sortie C64 statiques, vérifier shapes et `onnx.checker`, pas de changement de poids), puis prélever ses vrais `x` sur les deux vues de M1 avec le graphe FP32 CPU instrumenté et arrondir une fois aux FP16 d'entrée. Garder une mire activations indépendantes, puis comparer tous les chemins sur les mêmes octets. Les entrées/sorties externes de ce bloc peuvent être HWC8 sans padding C64 (strides à vérifier dans le rapport et le code CUDA) ; une sortie arbitraire RGB HWC8 4K serait au contraire gonflée 3→8, et la production TFix/warp/rendu est NCHW : on ne change pas globalement les bindings RGB.

```bash
python - <<'PY'
# Exemple de découpe, à lancer seulement si le profil confirme la piste, dans un dossier neuf.
import onnx
from onnx.utils import extract_model
extract_model('build/chantier-nvidia/lot0-span-tactics/static.onnx',
              '/tmp/kirari-span-bloc4.onnx', ['/block_3/Mul_output_0'], ['/block_4/Mul_output_0'])
PY
# Examiner/figer dimensions 1x64x540x960 aux deux extrémités avant compilation.
```

Sur ce bloc, un vrai témoin TensorRT 11.5 FP16 HWC8 (5/3), puis **deux** challengers de fusion uniquement si le coût C3/porte le justifie : `-cask_fusion:cost=off` (considération coût), `-cask_fusion:num_tactics=40` (nombre de tactiques, défaut 20). `prologue_fusion=on` est déjà le défaut et la porte est déjà un épilogue, donc l'éteindre serait un contrôle seulement, non une promesse. Exemple d'appel de recherche locale après construction du témoin :

```bash
python tools/bench/span_native/qualify_trt_linear.py --trtexec "$trt" \
  --model "$bloc4_onnx" --baseline "$bloc4_plan" --inspector "$bloc4_layers" \
  --input-nchw "$bloc4_x_real" --per-channel --min-psnr 55 \
  --layout-aware-filter "$PWD/build/chantier-nvidia/trt-11.5-candidat/reference-qualified/results.json" \
  --builder-level 5 --tiling-level 3 --search fast \
  --route='-cask_fusion:cost=[on|off] -cask_fusion:num_tactics=[20|40]' \
  --tuning-timeout 420 --iterations 300 --out "$bloc4_trial"
```

Une matrice fast de trois routes seulement (dont référence) sur quatre convolutions, pas le modèle entier. Il n'est **pas** prouvé qu'un Cask fusion sache fusionner deux convolutions successives ; la porte existante peut être une limite du codegen. `num_tactics=40` peut simplement modifier l'épilogue déjà fusionné et gagner sans supprimer C3. Évaluer l'Inspector et les mesures, stop si la recherche ne change rien. Si un plan gagne ≥5 % local et garde 55 dB par canal du bloc, insérer la variante dans le graphe entier et appliquer la garde RGB crête 1 ≥55 dB, ABBA et consommateur suivant. Les temps de construction du sous-graphe restent inconnus ; ~1–4 min au total est une estimation, pas une preuve, et la capture de deux activations et des oracles CPU ajoute du temps hors campagne GPU.

Si **TensorRT C1/C2 se rapproche du meilleur natif** mais C3→porte reste séparé, le meilleur challenger hybride peut être un moteur C1+C2+ReLU HWC8 suivi du **même C3/porte CUDA existant** (x conservé jusqu'à la porte, même stream, ordre et arrondis, adresses distinctes), contre bloc TRT entier et bloc CUDA Winograd/porte entier, mêmes activations et sortie. Aucun aller-retour NCHW, pas de conversion masquée dans le champ des temps. Faire d'abord l'appel CUDA direct plutôt qu'un plugin : l'expérience RIFE colle IPluginV3 a montré un coût neutre, aucun gain de fusion automatique ; encapsuler ici n'apporte pas une valeur intrinsèque. Si C1/C2 TRT est déjà nettement plus lent, ne pas implémenter cette intégration et garder la voie natif actuelle.

Dans les deux cas, clôture stricte : un résultat 1080p local n'est ni un gain 720p ni un gain lecture. Retenir seulement le meilleur challenger contre **le meilleur natif** (même précision et garde FP32, même entrée/sortie et consommateur suivant, puis programme complet avec slot/warp/SPAN, délai réel, mémoire et retour Wayland). Si M1 est neutre, cela ne justifie pas de déclarer le plafond atteint ; cela justifie de déplacer le temps de recherche vers les convolutions et leur vrai consommateur.
