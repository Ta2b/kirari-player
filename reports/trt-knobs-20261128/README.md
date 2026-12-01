# TensorRT 11.5 : audit des 241 knobs GPT sur Ada

**Périmètre :** analyse CPU, 28 novembre 2026, HEAD `198ac94cc23f990f4ae01fbea207ec763e7d5450`, arbre de travail déjà modifié. RTX 4070 Ti (SM89), TensorRT 11.5.0.63 / GPT 2.23.51 / CUDA 13.5.37, installés à part du runtime 11.3.0.99. Rien n'a été construit, chronométré ni installé pour cet audit. Aucune promotion, reprise de Triton/Slang, ni sortie de données locales.

## Inventaire exhaustif / preuves

- [knobs.csv](knobs.csv) : les 241 entrées individuelles, valeurs autorisées, défaut des deux versions, aide exacte du CLI local, pertinence convolution Ada FP16 et GMFlow FP16, motif d'application, valeurs demandées, lignes effectivement observées, variations avec temps du tuner. Les valeurs non mentionnées dans une route ne sont pas des expérimentations du défaut.
- [routes.csv](routes.csv) : une ligne par résultat du tuner (56 lignes dans 8 lots, dont lot0 SPAN en complément des 7 expériences lot3). Conserve les routes complètes, écarts au premier essai du même lot, échecs, filtre et temps tels que consignés. Un temps de présélection **ne constitue pas** un gain validé ; un knob présent peut être ignoré par la tactique réelle.
- [manifestes_routes.csv](manifestes_routes.csv) : expressions, versions, nombre de résultats, SHA-256 des journaux et commandes, égalité vérifiée des expressions archivées lorsque `tuner.command.json` existe.
- [inventaire.py](inventaire.py) : reconstruire les trois CSV et vérifier qu'aucune des 241 entrées n'est manquante, doublement classée ou inconnue. Tout est local, sans dépendance tierce.

```sh
python reports/trt-knobs-20261128/inventaire.py
```

Sources primaires : `build/chantier-nvidia/trt-11.5-candidat/{oss-tuner-help.log,trtexec-help.log,manifeste.md}`, `build/chantier-nvidia/lot0-span-720p-20261128/tuner-help-enabled.log`, journaux `tuning.json` et commandes des lots listés. Le manifeste documente le correctif CLI HWC8 ; le runtime fermé n'est pas modifié. Interprétation des mesures indépendantes : [`Qualification NVIDIA - suivi.md`](../Qualification%20NVIDIA%20-%20suivi.md), lots 0 et 3. Motifs GMFlow documentés dans [`docs/gmflow-natif.md`](../../docs/gmflow-natif.md), section Architecture ; à confirmer dans l'Inspector de la version retenue.

Vérification des deux bases d'aide : 241 contre 215, **26 nouveaux et zéro retiré**, un seul défaut changé (`kgen:convert_move_to_transpose` 1 → -1, signalé auto LPDDR dans l'aide 11.5). 21 knobs ont au moins une variation consignée avec temps tuner (13 sous 11.5, 6 des nouveaux seulement). Sur 56 lignes, 50 ont un temps et pas de crash ; les 6 lignes 11.3 D1 non chronométrées au tuner ont fait l'objet d'une récupération et d'une présélection indépendante, voir suivi. En 11.5, 33 lignes achevées sur 34 demandées ; D1 `cask6:cga_mode_conv=1` manque par arrêt au délai. Les autres knobs n'ont **pas** de preuve d'efficacité dans ce périmètre, et les résultats ne couvrent pas tous les essais `--setBuildRoute` hors GPT, ni toute l'histoire du dépôt.

Les classes du CSV sont des **hypothèses de pertinence**, pas des résultats d'activation. Les 57/137 classés A ne sont pas à varier tous ensemble.

| Classe | Sens | Conv Ada FP16 | GMFlow FP16 |
|---|---|---:|---:|
| A | Candidat si le motif et la tactique correspondants existent | 57 | 137 |
| B | Conditionnel / ablation secondaire / forme ou architecture à confirmer | 78 | 46 |
| C | Hors du périmètre actuel ou chemin non applicable | 87 | 34 |
| Q | Risque de qualité/contrat ; expérience séparée, pas dans la matrice de vitesse | 19 | 24 |

GMFlow a des motifs distincts : CNN à 18 conv dont 1×1 et InstanceNorm, transformeur une tête avec fenêtres/décalage et masque non causal, GEMM/Softmax/LayerNorm/GELU-erf et appariement global quadratique, local et propagation, grille d'échantillonnage. Les routes MHA sont pertinentes uniquement si la fusion reconnaît réellement un motif. FP8, GQA, causal, HGMMA/WS spécifiques à d'autres SM, TopK et DQ ne sont pas des candidats automatiques. Le flot FP8 n'est pas qualifié sur GMFlow et l'aide `allow_imprecise_*` ne permet pas d'assouplir le masque de Swin. La compatibilité Ada de CASK6 n'est pas démontrée par un knob exposé.

## Ce que disent déjà les essais

Les comparaisons ci-dessous proviennent du suivi, pas de `gpu_time_tuner_ms` qui n'a ni ABBA ni garantie que le périmètre des références soit identique. Tous les temps sont des médianes de p50 GPU du banc indépendant, en ms sauf SPAN, et les queues ne démontrent aucun gain solide dans les présélections négatives.

| Bloc / logique | Recherche réellement exécutée | Sélection/contre-épreuve indépendante | Verdict local |
|---|---|---|---|
| SPAN lot0, 11.3 | 5/5 : sparse, cuBLAS, cuDNN, mises à jour tactiques | cuBLAS gagne sa série, pas la référence robuste | Pas de promotion |
| DRBA B2, 11.3 | 6/6 : CUDA Tile, force NHWC, TensorCore, fusion conv, tiled layout | `tiled_layout=off`, 0,24170 → 0,23907 ; bit-identique, 11 couches/0 reformat | Pas de gain solide |
| TFix B2, 11.3 | 6/6 mêmes axes | route 00 la plus rapide du filtre rejetée par oracle ; route 04 NHWC, ~0,48535 des deux côtés, 14 couches/2 reformats | Pas de gain ; garde indépendante nécessaire |
| RIFE D1, 11.3 | 6/6 lignes crash au filtre HWC8 ; 6 plans récupérés et admissibles indépendamment | route 00, 0,92310 → 0,92468 ; 11 couches/0 reformat | Pas de gain ; défaut CLI, pas défaut des plans |
| RIFE D2, 11.5 | 9/9 : CGA conv, split-P, stream-K, sous-régions, sync closure, concat post-padding | route 07 CGA=0, 0,412659 → 0,411621 ; bit-identique, 11/0 | Pas de gain solide |
| RIFE D1, 11.5 corrigé | 8/9, mêmes axes (CGA=1 manquant) | route 07 CGA=0, 0,919068 → 0,929810 ; bit-identique, 11/0 | Plus lent, pas de gain |
| Encodeur RIFE, 11.5 | 8/8 : FP16/FP32 accumulation, W2C, mises à jour tactiques | route 06 FP32, 0,537110 → 0,536072 ; bit-identique, 9/2 | Pas de gain solide |
| RIFE B1 batch2, 11.5 corrigé | 8/8 : full coût fusion × prologue × mise à jour tactiques | route 02 prologue=off (0,187071 vs 0,194379 du tuner, filtre L∞ 0,0625 pour les 8 lignes) ; ABBA x2 0,177124 ms des deux côtés, bit-identique, 11/0 | Pas de gain ; batch2 original conservé |

En dehors des routes GPT, le changement de forme statique **batch2** est le seul levier particulièrement prometteur du suivi : deux instants RIFE B1 en CUDA Graph, 0,207872 → 0,176128 ms (−15,27 %, bit-identique). Il ne qualifie ni le délai du premier instant ni le groupe de deux dans la chaîne, ou les autres formes. Réécriture subpixel de l'encodeur : garde de qualité non franchie ; HWC non paddé : deux reformats persistent sans gain producteur. Ne pas répéter les mêmes balayages d'une variable sur B3/B4, ni substituer la vitesse du tuner à l'effet réel d'un enchaînement CUDA.

## Trois matrices proposées (hors matrice fusion B1 batch2 déjà réalisée)

Hypothèse prioritaire : le manque d'efficacité des plans denses provient de frontières matérialisées ou de mauvaise utilisation dans une séquence, pas nécessairement d'une tactique conv intrinsèquement faible. Le contre-argument : le CASK de ces blocs utilise déjà 11 convolutions/déconvolutions sans reformat ; un nouvel ensemble de tactiques pourrait réduire leur durée même sans frontière. On teste séparément ces mécanismes. Garder la version 11.5, le niveau 5/pavage 3, les mêmes entrées, batching, graphes, E/S et usage du cache dans chaque matrice ; un témoin moteur identique par groupe. Si les plans d'origine de TFix sont 11.3, reconstruire d'abord un témoin 11.5 5/3 et qualifier, sans attribuer les effets de version aux knobs.

**M1, concat / formats (5 routes `fast`, extension conditionnelle à 12 `full`, soit 7 inédites).** Graphes où des concat internes à préfixe commun et/ou conversion attribuable sont attestés. TFix B2 et l'encodeur ont deux reformats, mais leur Inspector ne montre aucun concat matérialisé ; une entrée nommée `/Concat_output` d'un bloc **n'est pas** une concat interne. Si le graphe et ses strides ne montrent pas ce motif, ne lancer aucune route M1 sur ce bloc : préférer une frontière/consommateur qui matérialise effectivement ces concat, ou attendre GMFlow autorisé. M1 teste trois mécanismes non balayés sur D1/D2 ; concat post-padding et widened aligned subrange seuls ont déjà été balayés.

```text
-concat_elim:shared_prefix=[-1|1|2] -formats:concat_cop=[off|on] -peep:keep_concat=[on|off]
```

M1 : vérifier nombre et type de Reformat/Copy/Concat, tailles de tenseurs, placement et layouts des consommateurs ; sans changement de plan/traffic, abandonner. Ne pas activer `formats:assume_0_padded_for_first_conv` ni `slice_elim_copy:ignore_io_check` : le contrat externe n'est pas démontré par des mires zéro-paddées.

**M2, tactiques / ordonnancement (8 routes `full`).** RIFE B1 batch2 si le GPU est disponible sous verrou, ou plus tard un bloc réellement consommé. Garder `cask_fusion:cost`, `prologue_fusion`, `allow_tactic_updates` fixés aux défauts (la matrice de fusion n'a pas apporté de gain ABBA). Cette nouvelle factorisation teste le choix inter-op, split-K et propagation des layouts, sans doubler CGA/split-P/streamK/closure déjà essayés sur D1/D2. Si un seul stream et aucune nouvelle tactique ne sont observés, la partie scheduling n'est pas une promesse.

```text
-tactic:global_tactics=[on|off] -tactic:splitk=[on|off] -tactic:tiled_layout_propagation=[on|off]
```

M2 : 8 routes bornées, dont 1 témoin ; examiner tactiques, allocations et Kernel names aux frontières, puis p50/p95/p99 sans profileur. `global_tactics=off` peut modifier la portée d'`allow_tactic_updates` : ne pas lire le résultat comme une cause unique si le contexte n'est pas fixé. Tester `cask_fusion:num_tactics=[20|40]` ou `cask6:cga_mode_deconv=[0|1|2]` séparément si la preuve Inspector pointe vers la déconvolution, pas dans la première matrice.

Commande M2 pour le même B1 batch2 déjà qualifié (29/11, exécutée après M1 et la qualification matérielle du lot A) :

```sh
trt115_dir="$PWD/build/chantier-nvidia/trt-11.5-candidat"
export LD_LIBRARY_PATH="$trt115_dir/TensorRT-11.5.0.63/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
flock -x build/chantier-nvidia/rtx.lock \
  /home/ta2b/ajp-nvof-venv/bin/python tools/bench/span_native/qualify_trt_linear.py \
  --trtexec "$trt115_dir/oss-build/trtexec" \
  --model build/chantier-nvidia/lot3-rife425-batch2-inputs-20261128/block1-batch2.onnx \
  --baseline build/chantier-nvidia/lot3-rife425-bloc1-batch2-20261128/batch2.plan \
  --inspector build/chantier-nvidia/lot3-rife425-bloc1-batch2-20261128/layers.json \
  --input-nchw build/chantier-nvidia/lot3-rife425-batch2-inputs-20261128/bloc1-batch2.input.f16 \
  --layout-aware-filter "$trt115_dir/reference-qualified/results.json" \
  --rife-roles --min-psnr 45 --builder-level 5 --tiling-level 3 --search full \
  --route='-tactic:global_tactics=[on|off] -tactic:splitk=[on|off] -tactic:tiled_layout_propagation=[on|off]' \
  --tuning-timeout 420 --iterations 1000 --out /tmp/kirari-rife425-b1-batch2-m2-20261129
```

Les trois knobs remplacent seulement la matrice de fusion précédente, dont les huit routes étaient neutres en ABBA. Mêmes modèle/plan/Inspector/entrée et preuve CLI corrigée dans le manifeste `lot3-rife425-bloc1-batch2-fusion-tuner-20261128`. Le nouveau test doit encore garder la parité par rôle, ne pas intégrer la meilleure route interne si les queues ou ABBA ne gagnent pas, et distinguer batch2 seul de la chaîne consommateur. Les contextes capturés utilisés pour un seul plan répété aux mêmes adresses ne suffisent pas à qualifier une chaîne multi-clés ; voir l'audit contextes.

**Résultat M2 (29/11, 01:50) :** huit routes sur huit ont franchi le filtre du tuner 11.5 ; sélection interne route 07 (`global_tactics=off`, `splitk=off`, `tiled_layout_propagation=off`), 0,185157 ms. Ce seul candidat a été validé indépendamment sur les deux mires (60,703/64,967 dB min par rôle) et les deux sorties sont **byte-identiques** au témoin (cmp des buffers HWC8). Inspector 11 couches, zéro Reformat des deux côtés. Deux ABBA de 1001 mesures/passage : témoin p50 0,177124–0,177185 ms, candidat 0,177124 ms dans les quatre passages ; p95/p99 très variables, pas de gain de médiane. **Ne pas promouvoir**, conserver le batch2 déjà qualifié localement. Archive complète 54 Mio `build/chantier-nvidia/lot3-rife425-b1-batch2-m2-20261129/` (exit0, plans, filtres, oracles, bruts, chronos). Aucune conséquence démontrée sur la chaîne consommateur.

**M3, fusion GMFlow (4 routes `fast`, extension conditionnelle à 8 `full`, 4 inédites).** Uniquement après autorisation du lot GMFSS/GMFlow, et si Inspector atteste FMHA ou un motif MHA réellement reconnu. Ne pas relancer le chantier natif en pause. Garder la précision et les masques, aucun changement de calcul demandé par cette matrice. Une tête, longueurs de séquence non uniformes entre échelles : inspecter chacune, ne pas choisir la fusion par son seul nom.

```text
-mha_fusion:v2:flash_tiled=[on|off] -mha_fusion:v2_prologue_fusion=[on|off] -mha_fusion:hide_load_latency=[off|on]
```

M3 : inspecter attention, matérialisation des scores, GEMM et softmax, VRAM/latence sur flot demi et entier. Si MHA non reconnu ou inapplicable sur Ada, zéro route et étude du motif/format au lieu d'une recherche aveugle. En cas de gain de vitesse, vérifier erreur de flot/occlusions et rendu GMFSS, avec seuils gelés et référence FP32 déjà définie pour ce lot.

**Nouveau motif réel, lot4 (29/11) :** Inspector du plan GMFlow demi-flot actuellement consommé (`aji-v3-1206ef13cc5cc919969421f474a893b0a32d9b8ebd43a54b71bc79391ccdfe89.engine.layers.json`, profil GMFSS SDR) : 582 couches dont 388 kgen, 53 gemm, 42 fusion, 37 Reformat, 20 CaskConvolution, et **24 kgen `_gemm_mha_v2`** effectivement nommés avec métadonnées ONNX MatMul/Softmax/Div/MatMul. Par exemple la fusion `myl76_11` a Q/K/V de forme [8,540,128] / [8,128,540] / [8,540,128] FP16 et des strides non canoniques. Ce n'est pas une simple hypothèse de fusion. Entrée extérieure FP16 LINÉAIRE `frames` [1,6,1152,1920], sorties multiples métriques/mouvements, garder chacune par rôle. Refaire le motif sous 11.5 avant les routes, et mesurer chacune : le nouveau pilote M3 multi-sorties doit valider toutes les sorties contre l'oracle CPU FP32, sans supposer que le filtre tuner interne sait comparer simultanément plusieurs sorties. Ce moteur appartient à la découpe hybride GMFSS, où le flot TensorRT reste préféré après échec de parité du flot natif ; ne pas réactiver le chantier noyaux natifs en pause. Le coût actuel de la paire (environ 19–20 ms avec FeatureNet repris) justifie cette priorité, mais il inclut d'autres blocs : un gain MHA local devra être mesuré avec le consommateur.

**Budget :** 13 routes d'abord pour M1+M2, 4 pour M3 si autorisée ; au plus 12+8+8=28 routes cumulées, pas 28 supplémentaires. Ne pas lancer de matrice sans motif observé. Les expressions s'emploient avec `--tuneBuildRoutes=<expr>`, `--tuningSearch=fast|full`, `--dryRun` pour compter sans build, `--saveAllEngines` et un cache dédié. Syntaxe et modes vérifiés dans l'aide locale, pas de dry-run ni compilation lancés ici. Les modes `mixed` et `mixed-fast` retiennent des variations positives au premier écran (mixed-fast au plus 120 essais supplémentaires) : ils peuvent manquer une interaction bénéfique dont les effets principaux sont neutres ; préférer les 8 routes complètes sur 3 axes présélectionnés.

Règle d'arrêt proposée avant lancement : oracle indépendant, mêmes entrées réelles et synthétiques, par rôle/instant avant tout chrono de validation ; rejet si garde existante échoue, aucune exception. Comparer deux ABBA au plan d'origine (GPU exclusif, températures, VRAM, fréquences archivées) ; candidat à poursuivre si p50 s'améliore d'au moins 5 % sur le bloc, reproductible dans les deux ABBA et p95/p99 non dégradés, ou si les copies sont réellement évitées **et** la chaîne apporte ≥5 % de service/délais perdus en moins à qualité égale. Seuil de recherche, pas un nouveau seuil qualité. Si pas d'effet sur Inspector ou mesures après matrice bornée, arrêter et travailler frontières/consommateur. Puis vérifier délai premier résultat, groupe disponible, mémoire, cadence et repli dans le lecteur avant promotion. Contre-épreuve : un bénéfice isolé disparaissant dans la chaîne renverse la recommandation d'intégration.

### Les options ordinaires restent distinctes des 241 knobs

`trtexec --help` expose `--builderOptimizationLevel` (0–5, défaut 3), `--tilingOptimizationLevel` (0–3, défaut 0), `--maxTactics`, `--tacticSources`, pools workspace/tacticSharedMem, timing cache et `--independentWeightLayouts` (11.5, hors mode safe par défaut off). Ils ne sont pas des knobs GPT et ne sont pas comptés dans les 241. Niveaux 3/0 vs 5/3 déjà examinés sur B0/B1/B2 ; le premier est une accélération de construction, pas une accélération d'inférence établie. Les profils statiques uniques ne justifient pas `independentWeightLayouts` par défaut. Le runtime 11.5 est fortement typé : `--stronglyTyped` est indiqué no-op/déprécié ; ne pas réintroduire du typage faible.
