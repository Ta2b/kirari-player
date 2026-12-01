# GMFlow : une unique frontière amont — propagation locale finale

**CPU seulement, 30/11.** Le précédent teacher-forced réel a réfuté le CNN de logits/upsampler comme correction isolée du stock 11.5. Ne pas relancer `global-acc` (8/36), full-control (34/36 au coût élevé et MHA élargies), MHA-core-half (33/36), centered local (21/36), ni ajuster les seuils. Il reste une frontière à faible coût et causalement discriminante : l'entrée de la toute dernière `feature_flow_attn_1`, juste avant le préflot que l'expérience précédente a déjà authentifié.

## Graphe réellement observé

Source stock SHA `d69a40b565a3bf7041523f045ddc6b53cac724228a68b51211b4a4e2104cef6a`, full-control `f7ee7aa3910a94f841935f73959f5c436bc70ad5ff3e778d2f04bf91981dbcf2` (uniquement pour extraire la coupe arithmétique FP32). L'oracle M3 reste la **promotion du stock** ORT 1.31.0, pas le moteur CUDA full-control.

| Rôle | Tenseur stock réel | Forme / stockage | Nom coupe full-control |
|---|---|---|---|
| F, flot fin avant propagation | `/flownet/Add_28_output_0` | 2×2×72×120 FP16 | `__m3_precision__2030` |
| P, probabilités de propagation 9 voisins | `/flownet/feature_flow_attn_1/Softmax_output_0` | 17280×1×9 FP16 | `__m3_precision__2059` |
| O, préflot après propagation | `/flownet/feature_flow_attn_1/Transpose_6_output_0` | 2×2×72×120 FP16 | `__m3_precision__2062` |

F est `/Add_28 = /Mul_16 + /Cast_60` (flow coarse agrandi ×2 + résidu fine). P dépend de `q_proj_1/k_proj_1`, reshape/gather du voisinage local, `MatMul` des scores 128 composantes, `/Div` et Softmax last axis. O prend **uniquement** ces deux flux et les dimensions : `Pad_1` zéro, `[0,0,1,1,0,0,1,1]`, Gather y/x, `Transpose_4 [0,1,2,4,3,5]`, `Transpose_5 [0,3,4,2,1]`, MatMul P·V et `Transpose_6 [0,3,1,2]`. C'est une somme de neuf voisins du flot (row-major dy/dx), et non une nouvelle correspondance globale. Le nouveau tap F/P représente ~380 160 octets/callback FP16, très inférieur à la capture logits déjà réalisée.

Coût arithmétique par paire : P·V ≈0,311 M MAC, QK local 9×128 ≈19,91 M MAC ; les projections Q/K 128→128 représenteraient chacune ≈283,1 M MAC si on les touchait (ce n'est pas prévu). Cela ne donne aucune latence ni garantie de fusion TensorRT. **Si** P domine, un îlot de précision portant uniquement le score/div/Softmax/propagation finale, à Q/K stock identiques et sortie O FP16, peut conserver tout le backbone/transformeur MHA, la tête CNN et les autres fusions. Si P oracle corrige parce que Q/K amont diffèrent, l'îlot local ne suffira pas ; il faut tester les Q/K stock avant tout build produit. Si F domine, ne pas appliquer un îlot P inutile ni refaire centered.

## Deux faits CPU nouveaux, réalisés

1. `prepare.py` extrait **87 nœuds originaux** entre F/P et O : 1 MatMul, un Pad et la machinerie shape/reshape/gather, aucune Conv/Gemm/GridSample/Softmax ni poids appris. La troisième entrée factice est uniquement la *forme* `[2,128,72,120]` du vrai feature transformer ; trois `Shape` et aucune lecture de ses valeurs. ORT1.30.0 petite coupe (sans whole), 9/9 poids one-hot : bit-identité exhaustive avec NumPy indépendant, y compris padding bords et ordre des voisins. Pondération aléatoire normalisée : max 1,19209e−7, RMS 1,33982e−8. Changer toutes valeurs factices de 0 à 42 ne change aucun bit. `cpu-cut-receipt.json`, `propagation-cut-f32.onnx` SHA `68b122a811e8b53cde41330dfb795370f64e62d3285c45d30af033ef73658725`.
2. `check_boundary.py` utilise uniquement les vrais taps **déjà** authentifiés de real-ab (préflot oracle et logits stock), et la petite coupe aval existante. En arrondissant le préflot oracle **FP16 puis FP32**, erreurs préflot max 1,90269e−6 et la garde M3 subset reste verte : PSNR des deux flots 93,5677/92,3654 dB, **0/0 flips**, contre 93,5797/92,3777 et 0/0 sans stockage half. `boundary-receipt-real-ab.json`. Le format FP16 à O n'est donc **pas** l'obstacle causal, au moins sur ce cas réel. Pas besoin de modifier l'ABI/cache/format de la tête aval pour cette future expérience.

## Unique expérience suivante (préflight seulement, jamais exécutée ici)

`capture_stock.py` réutilise la recette brute du vrai builder 11.5 et ses garde-fous. Préflight CPU `stock-preflight-v1.json` PASS (plan stock `2a9fe9d6…`, source/runtime/cache M3, ancien résultat causal). Un **seul** nouveau plan `markDebug` est nécessaire pour exposer F/P et re-capturer O/logits. Il peut désactiver une fusion ou modifier une tactique : ce n'est qu'une instrumentation, et l'expérience **s'arrête** si une des neuf sorties ou l'entrée diffère, si O/logits ont un SHA différent des anciens taps, si les 3 callbacks indexés/groupe ne sont pas tous exacts ou si l'Inspector I/O diffère. Aucun troisième essai de builder ni retune. Build ≤180s, replay real-ab ≤60s, scratch 256Mio et allocation réelle précontrôlée, deux verrous du split et RTX/pilote stricts ; sortie neuve sous `/dev/shm/kirari-gmflow-propagation-marked-v1`. La deuxième mire est volontairement laissée hors de ce protocole : seulement si le premier cas discrimine, et sur décision séparée, **réutiliser le même plan**, pas un rebuild.

`capture_reference.py` préflight CPU ORT1.31.0 PASS, aucune whole inference lancée. L'unique future capture CPU demande F/P/O au graphe stock promu ; elle compare les neuf sorties d'origine bit à bit à l'oracle M3 archivé et O au tap antérieur réel. Si la présence des nouveaux outputs change le graphe CPU, stop avant attribution. ORT4 threads, mêmes options productrices, 1 cas réel ; pas de nouvelle recherche. Respecter la limite RAM/temps du coordinateur avant lancement de cette inference whole (les coupes seules sont légères).

```sh
cd /home/ta2b/Documents/Ultimate-Anime-VideoPlayer
d=reports/nvidia-stack-upgrade-20261130/gmfss-split-product/gmflow-propagation-localization
py=/home/ta2b/ajp-nvof-venv/bin/python
"$py" -B "$d/capture_stock.py"       # préflight CPU, déjà vert
"$py" -B "$d/capture_reference.py"   # préflight CPU, déjà vert
# Uniquement après allocation CPU explicite pour une whole inference :
"$py" -B "$d/capture_reference.py" --execute --case real-ab \
  --out /dev/shm/kirari-gmflow-propagation-oracle-real-ab-v1
# Uniquement après réservation RTX explicite : une construction / un replay indexé :
"$py" -B "$d/capture_stock.py" --execute --owner-authorized --out "$d/stock-capture-v1.json"
# CPU petite coupe après deux captures exactes :
"$py" -B "$d/analyze.py" --case real-ab \
  --stock /dev/shm/kirari-gmflow-propagation-marked-v1/real-ab \
  --reference /dev/shm/kirari-gmflow-propagation-oracle-real-ab-v1 \
  --marked-plan /dev/shm/kirari-gmflow-propagation-marked-v1/marked.engine \
  --indexed-receipt "$d/stock-capture-v1.json" --out "$d/attribution-local-real-ab-v1.json"
```

## Arbre de décision préenregistré

`analyze.py` exige avant toute conclusion : provenance et neuf bindings stock exacts, 4 taps ×3 callbacks indexés; oracles neuf outputs exacts; P finie/non négative et somme ≈1 selon précision. Première parité de coupe **oracle F/P→O exacte FP32**, puis **stock F/P→O exact après stockage FP16**. Si la seconde échoue, le poids/tactique du MatMul P·V et/ou les valeurs effectivement consommées ne sont pas attribuables à une seule entrée ; conserver max/codes et arrêter. Pas de conclusion sur la faute P/F d'un replay non fidèle. La correction de précision P·V seule serait alors une hypothèse, pas un résultat validé.

Les quatre combinaisons F/P oracle ou stock sont évaluées par la même coupe propagateur, **arrondi O FP16** (format stock conservé), même coupe aval et **logits stock**. Garde inchangée de l'upsampler previous : PSNR flots ≥45 dB, par canal et relative baseline, p99/max selon `gmflow_m3.eligible`, maximum 17 flips masque sur chaque plan (45 dB). Les autres rôles MetricNet ne sont pas évalués ici. Oracle-oracle doit être vert et stock-stock rouge, sinon aucune attribution discriminante.

- F oracle / P stock vert seul : la cause est déjà dans F fine ; ne pas promouvoir la propagation locale ni deviner une précision. Le prochain éventuel diagnostic serait `/Mul_16` vs `/Cast_60` et résidu local, pas un reroll du global/centered.
- F stock / P oracle vert seul : la branche des probabilités est un levier causal, mais l'oracle P peut intégrer des différences Q/K en amont. Tester une seule fois le score + scale + Softmax + P·V FP32 sur les **mêmes Q/K/F stock** avec frontière O half, et si ça suffit vérifier l'Inspector que MHA du transformeur restent effectivement fusionnées. Aucun gain supposé ; avant moteur candidat, les quatre cas ×9 rôles M3 et l'image finale doivent passer sans abaisser la garde.
- Si les deux isolés restent rouges (ou les deux verts) : pas de mécanisme unique établi ; arrêter l'îlot local, pas de shopping de tactiques. Ni la correction centered déjà rejetée ni une promotion globale ne découlent de ce résultat.

## Oracle CPU réel unique, 18:38

Autorisation CPU du coordinateur après la fin AOT TensorRT-RTX. Une seule inference whole a effectivement démarré (`nice 10`, délai 180 s) : **exit0, 3,132 s, RSS max 1 323 672 Kio**, ORT1.31.0. Le premier lanceur avait échoué exit127 avant tout démarrage (`/usr/bin/time` absent), son log est conservé séparément. Les neuf outputs d'origine sont bit-exacts à M3 ; O reste SHA identique à l'ancienne capture. `reference.json` `/dev/shm/kirari-gmflow-propagation-oracle-real-ab-v1/`, SHA `63130c69c2ebf6ffc7e91115b244f479fb1530a0f3665a0c5098d810744df511` ; les trois taps F/P/O SHA ont été revérifiés. Reçus `oracle-real-ab-cpu-v1-run.{log,json}`. En utilisant ces seuls petits taps, la coupe locale ORT1.31 reproduit O **exactement** (0 code différent, max 0), P finie min 1,69e−10, max 0,89128, erreur somme maximale 2,38e−7. Reçu `oracle-local-replay-v1.json`.

## Capture GPU unique + arrêt de la garde FP32 initiale, 18:40

Réservation RTX explicite. Une construction et un replay, exit0 ; plan marqué SHA `68fca6d08c874ae63e9093cb0ea25219ae219e002a10747dd606362cca96f1b8` (plan stock inchangé), source/recette/runtime/Inspector exacts, **9/9 outputs et entrée byte-identiques**, ancien O et logits SHA identiques, **4×3 callbacks indexés** exacts. Nouveau F SHA `e1823e5fc4647cc1c3c37621c4e46fbffc2697e2003e8e418b66e71ad8e20802`, P `bcee7c1fd305fd3915c10f2d2f4eb94604721924044bf4646ef36b2d48cdfbb9`. Reçu `stock-capture-v1.json` et scratch `/dev/shm/kirari-gmflow-propagation-marked-v1/`. RTX libérée avant toute analyse CPU.

`analyze.py` a **arrêté** sur sa garde initiale préfixée : coupe ORT FP32 stock F/P→O après stockage Half diffère 3 codes sur 34 560 (max FP32→stock 1,52215e−5), pas de combo causal. `attribution-local-real-ab-v1.json` status stopped. L'Inspector identifie la multiplication `/feature_flow_attn_1/MatMul_1` comme `sm50_xmma_cublas_gemvx_f16f16_f32_f32_nn_n_int32_unit_n_launch_param32x4x4_strided_unit_stride`, inputs Half `[17280,1,9]` et `[17280,9,2]`, outputs Half, accum F32. Les trois codes sont près d'un midpoint (le détail et les coordonnées sont archivés dans `rounding-diagnostic-v1.json`). Une unique hypothèse d'ordre calculée uniformément sur tous les éléments, quatre voies stridées K avec réduction `(l0+l2)+(l1+l3)`, reproduit **stock 34 560/34 560 codes**. La somme séquentielle stock diffère 6 codes, FP64 large 2. Ce même modèle ne reproduit **pas** l'oracle FP32 (14 256 codes différents, max 9,313e−10, un code différent après Half) : ne pas assouplir la première garde et ne pas prétendre avoir reproduit l'arithmétique ORT.

## Expérience CPU distincte autorisée : arithmétique stock uniforme et toutes frontières Half

Le coordinateur a explicitement autorisé cette seule expérience nouvelle, qui ne remplace pas l'arrêt ci-dessus. Fixer le même GEMV stock exact dans **les quatre** cellules, quantifier F et P oracle/stock en FP16 avant calcul, produits FP16×FP16 exactement représentables FP32, quatre voies et O FP16, puis *mêmes* logits stock et même coupe aval. `analyze_stock_arithmetic.py` revalide les neuf bindings, tous SHA de taps et callbacks, stock-stock bit-exact 34 560/34 560. Première porte causal nouvelle : oracle-half/half doit passer les seuils M3 originaux alors que stock-stock reste rouge. Elle est verte, permettant les deux substitutions isolées une seule fois. Reçu neuf `attribution-stock-arithmetic-real-ab-v1.json`.

| Intervention F / P | PSNR flot A / B | Flips masque A / B | Garde M3 subset | Max écart préflot vs oracle Half |
|---|---:|---:|---|---:|
| stock / stock | 24,1309 / 24,0443 dB | 4163 / 4171 | REFUS | 0,0557079 |
| oracle Half / oracle Half | 93,5709 / 92,3613 dB | 0 / 0 | PASS | 0,000003815 |
| **oracle Half / stock** | **91,3473 / 90,5153 dB** | **0 / 0** | **PASS** | 0,00004578 |
| stock / oracle Half | 24,1389 / 24,0465 dB | 4134 / 4147 | REFUS | 0,0556164 |

Conclusion causale pour ce cas et cette arithmétique : **F fine (`Add_28`) est déjà erroné avant la dernière propagation locale.** Les probabilités de propagation stock sont suffisantes lorsqu'elles reçoivent le F oracle Half ; les probabilités oracle ne réparent pas le F stock. Ne pas créer un îlot QK/Softmax/P·V local, ni toucher le head logits. Ceci ne prouve pas que toutes les probabilités sont fidèles ou que les neuf rôles M3 seraient verts sur un moteur modifié. Une éventuelle attribution plus amont séparerait les deux termes de F (`Mul_16` coarse agrandi ×2 et `Cast_60` résidu fine) si le propriétaire le demande ; aucune seconde capture/rebuild n'est lancée par ce résultat. Le plan stock est inchangé, aucun nouveau candidat produit ni mesure de performance.
