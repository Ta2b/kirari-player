# GMFlow Add_28 — unique nouvelle frontière fine/coarse, CPU préparé

La causalité précédente sous GEMV stock exact et interfaces Half est réelle sur real-ab : F oracle Half + P stock donne 91,35/90,52 dB et 0 flip ; F stock + P oracle Half reste ~24 dB et >4100 flips. Cela réfute la propagation locale finale et le head logits comme corrections isolées. Le premier replay ORT FP32 reste strictement refusé et archivé : aucun changement de ce seuil. Ce nouveau protocole n'introduit pas de variante de précision et n'a exécuté ni constructeur, ni GPU, ni inference whole.

## Graphe exact

Source stock SHA `d69a40b565a3bf7041523f045ddc6b53cac724228a68b51211b4a4e2104cef6a`. `Add_28` additionne deux tenseurs FP16 pour le F avant la dernière propagation locale :

| Contribution | Tenseur stock | Producteur / précision |
|---|---|---|
| C coarse agrandi | `/flownet/Mul_16_output_0` | `/Resize` **linear align_corners**, scales `[1,1,2,2]`, issu `/feature_flow_attn/Transpose_3`, puis ×2 Half |
| R résidu local | `/flownet/Cast_60_output_0` | `/Sub_7` F32 puis Half ; `/MatMul_2` de l'espérance absolue est déjà F32 ; `/Softmax_1` reste Half |
| F fine | `/flownet/Add_28_output_0` | C+R Half, même forme 2×2×72×120 que le F authentifié |

Attention, **les deux termes ne sont pas indépendants dans le modèle** : C alimente les coordonnées `/GridSample` de warp des features, puis le second transformer, les scores locaux 81 offsets (`Mul`/`ReduceSum`, `/Div_31`, `/Where`, `/Softmax_1`), le MatMul FP32 et le résidu R. Le chemin data réel sans Shape/Size compte 51 nœuds, intégralement dans `cpu-contract.json`. Les deux substitutions à Add28 isolent une contribution **à cette addition** sur une valeur de l'autre terme tenue fixe. Elles ne prouvent pas quelle erreur en amont a créé R, ni le résultat d'un nouveau moteur complet qui recalculerait le warp et le résidu.

`prepare_add.py` confirme attributs/expansions et types dans le vrai graphe, puis addition Half+Half avec `q(float32(q(C))+float32(q(R)))`, RNE Half. Comparaison à addition FP64→Half indépendante sur **1 698 368** paires (1M aléatoires, tous codes finis avec valeurs limites/ties/subnormaux/signed zero) : identité intégrale des codes. La preuve synthétique n'est pas un substitut à la future reproduction exacte de **tout F stock**.

## Capture et contrôles préenregistrés (préflights CPU PASS)

- Deux seuls taps nouveaux C/R `(2,2,72,120)` Half ; réattester aussi **les quatre anciens F/P/O/logits**, chacun 3 callbacks indexés, leur forme et leurs SHA. Les six taps supplémentaires sont une instrumentation, jamais une variante produit. Un seul nouveau plan marqué sous recette stock 11.5 brute et copie timing cache, 180 s build + 60 s replay real-ab. Toute divergence de 9 bindings/entrée, ancien tap, compteur indexé ou Inspector I/O impose stop sans second build. `capture_add_stock.py` réutilise le harnais d'identité du précédent, `stock-preflight-v1.json` PASS. Scratch **workspace** `build/chantier-nvidia/gmflow-add28-marked-20261130-v1` (cap 256 Mio, test fallocate réel 256 Mio avant GPU, libre ≥512 Mio, fichier ≤128 Mio, `TMPDIR` privé), pas de nouvelle allocation lourde `/tmp` ni `/dev/shm`. Deux verrous du split, RTX UUID/pilote. Toute sortie rouge conservée, pas de cleanup ailleurs.
- `capture_add_reference.py` préflight ORT1.31 vert. Une seule future inference whole real-ab de la **promotion exacte du stock** (pas full-control CUDA), ORT4 threads mêmes options, sortie workspace `build/chantier-nvidia/gmflow-add28-oracle-real-ab-20261130-v1`, TMPDIR privé. Comparer 9/9 outputs originaux bit-à-bit et réattester les **trois** anciens SHA F/P/O oracle ; exiger `(C_oracle_fp32 + R_oracle_fp32)` exactement égal à F oracle. Aucun recalcul lourd tant que coordinateur ne l'alloue pas.
- `analyze_add.py` est CPU petite coupe seulement, import testé. Avant toute substitution, réauthentifier captures, puis `Add_half(Cstock,Rstock)` doit reproduire **34560/34560 codes Half de F stock** et le même GEMV 4 voies précédemment validé doit reproduire **34560/34560 de O stock** à P stock. Si échec : aucun combo ni tolérance. Toutes les alternatives utilisent C/R quantifiés Half avant la même addition, F/O Half, **P et logits stock**. Score via même coupe aval et même garde M3 : PSNR ≥45 dB par flot/canal, relative baseline `eligible()` p99/max inchangée, maximum 17 flips par plan masque. Exiger stock-stock rouge et oracle-both-half vert avant d'exécuter les deux swaps isolés. Si oracle-both-half échoue, aucune conclusion sur C/R et pas d'élévation de précision, car le contrôle n'est plus discriminant.

```sh
cd /home/ta2b/Documents/Ultimate-Anime-VideoPlayer
d=reports/nvidia-stack-upgrade-20261130/gmfss-split-product/gmflow-add28-localization
py=/home/ta2b/ajp-nvof-venv/bin/python
"$py" -B "$d/capture_add_reference.py" # CPU read-only, déjà PASS
"$py" -B "$d/capture_add_stock.py"     # CPU read-only, déjà PASS
# Après allocation CPU ORT explicite, unique case :
timeout --kill-after=10s 180s nice -n 10 "$py" -B "$d/capture_add_reference.py" --execute
# Après réservation RTX exclusive, unique construction et replay :
"$py" -B "$d/capture_add_stock.py" --execute --owner-authorized --out "$d/stock-capture-v1.json"
# CPU, uniquement sur captures exactes :
"$py" -B "$d/analyze_add.py"
```

## Arbre de décision, pas de nouveau build de variante maintenant

- C oracle Half + R stock vert seul : **la contribution coarse suffit à expliquer la sortie**. Localiser ensuite la frontière entre la propagation coarse `/feature_flow_attn/Transpose_3` et son `Resize align_corners` ×2. Une correction locale de coordonnées/accumulation de Resize serait un mécanisme peu coûteux et qui conserverait MHA/global matching **seulement si** mêmes entrées coarse prouvent le premier défaut. Si l'erreur est déjà à la propagation coarse, ne pas prétendre que l'ancien `global-acc` réfuté la résout. Aucun îlot aveugle.
- C stock + R oracle Half vert seul : **contribution résiduelle fine suffisante**, mais R dépend aussi du warp coarse. Candidat mécanisme ciblé à éprouver uniquement après attribution : promote les scores locaux 81 offsets (`Mul`/`ReduceSum`, scale `/Div_31`, mask `/Where`, `Softmax_1`) en FP32 avec **mêmes features stock** et même masque, garder l'espérance absolue `MatMul_2/Sub_7` (déjà FP32) et la frontière R Half. Ce n'est ni global-acc ni centred, et ne change pas le transformer MHA. Vérifier l'Inspector des fusions et coût local si un jour un vrai moteur est qualifié. L'oracle résidu seul ne prouverait pas que la précision du score suffit : ses features amont pourraient être différentes.
- Si les deux interventions isolées rouges, si les deux vertes ou si identité/control rouge : stop, aucun levier unique démontré. Aucun abaissement des portes M3, aucune promotion de candidat partiel, aucun reroll. Même un résultat causal vert est limité à real-ab et au subset des flots/masques ; les quatre cas ×9 rôles M3 et l'image complète restent prérequis avant toute recette produit.

## Oracle CPU unique autorisé, 18:52

`capture_add_reference.py` réel exit0, **2,881 s**, RSS max **1 347 228 Kio**, nice10/délai180s. `oracle-cpu-v1.{log}` et `oracle-cpu-v1-run.json`. Les neuf sorties originales et les trois anciens taps F/P/O sont byte-exacts; `C+R` oracle FP32 reconstruit F bit-exact. Workspace `build/chantier-nvidia/gmflow-add28-oracle-real-ab-20261130-v1/reference.json` SHA `8ec7293ada945c4f8c05b4add89932e527ffbe3874c98160f31131ee966bc929` ; C `8bd6416d26d158105266d39b6404a60cfe5b174c7ed1f16a8a8cf8f1eb5f1b81`, R `1c27628f82347f7d9df9da05fd2811e912594ce802c4dc01dc460a66af8831dc`. Tous SHA relus.

Le seul contrôle oracle-half-both est déjà évalué en CPU avec **P/logits stock précédents authentifiés** (sans les deux swaps, aucun whole supplémentaire) : 91,3369/90,5171 dB, 0/0 flips, garde M3 subset PASS (`oracle-half-control-preflight-v1.json`). Si la future capture échoue à réattester les anciens taps, ce contrôle ne permet pas de réinterpréter un nouveau plan. Préparation CPU complète, **attendre réservation RTX**, aucune capture Add28 GPU exécutée à ce point.

## Capture GPU unique 18:55 — refus d'identité, aucune causalité C/R

Réservation RTX explicite, une seule construction et un seul replay real-ab. `trtexec` builder/infer exit0 ; plan marqué `3d054d89851c549967e0d6d39a3088430b7ca9a8e84f2819f828adc752382c1f`. Le harnais sort **3** (`stock-capture-v1.json`, `reason=binding réel changé`). Sur dix identités (entrée + neuf outputs), seuls entrée et `half0/half1` sont byte-exacts. Les **sept** outputs flow/MetricNet `/metricnet/Concat_30`, `/Div_1`, `/Mul_2/3`, `/Div_2`, `/Mul_4/5` ont changé. L'ancienne preuve F/P/O/logits n'est pas réutilisable pour ce marquage : les quatre hashes assignés diffèrent tous (`fine-flow` 7c2c88d8…, P 35f3f16f…, O 3af3ea7b…, logits 172e8a8f…). Les 18 fichiers/entrées de callbacks sont présents mais n'ont pas été admis, et aucune attribution C/R n'a été exécutée. La RTX a été immédiatement libérée ; **aucun second build**.

Comparaison Inspector descriptive avec le précédent plan marqué vert : 517→552 entries, kgen 277→284, signal/wait 13→19 chacun (debug), GEMM53, fusion42 et CaskConvolution20 inchangés. Les tactiques `/MatMul_2` et `/feature_flow_attn_1/MatMul_1` sont identiques. Les nouvelles entrées kgen matérialisent `/Mul_16` et `/Add_28` (pas de metadata distincte précédemment). Ceci prouve que demander ces sorties change le graphe calculé, mais ne permet pas d'attribuer la divergence à une seule transformation ou de conclure sur l'erreur de la branche C/R du **stock exact**. Garder le résultat rouge et ses fichiers workspace `build/chantier-nvidia/gmflow-add28-marked-20261130-v1`. Pas d'analyse des nouvelles contributions non admissibles, pas de reroll d'instrumentation, pas de variante fine/coarse ni de changement de seuil. La dernière conclusion causale recevable reste F avant propagation locale, démontrée dans `../gmflow-propagation-localization/`.
