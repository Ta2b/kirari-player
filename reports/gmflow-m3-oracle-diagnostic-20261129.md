# GMFlow M3 — garde rouge, îlots de précision avant toute recherche MHA

## Verdict et faits

Les deux plans existants **11.5 neuf** et **11.3 production** échouent à la même référence FP32 indépendante. 8/36 rôles sont verts (les seuls `half0/half1`). L'écart n'est pas un défaut démontré de la nouvelle route MHA : aucun tuner n'a été lancé. Ne pas accélérer ni élargir la garde de ce moteur avant de comprendre son défaut de précision.

Sources : `build/chantier-nvidia/lot3-gmflow-m3.AEiSBV/{fast/baseline,production-113,cpu}`, dérivé `-flow.onnx` SHA `d69a40b565a3bf7041523f045ddc6b53cac724228a68b51211b4a4e2104cef6a`. Sur `real-ab`, flot aller oracle FP32 x∈[−0,03855 ; 0,03364] px et y∈[−0,04987 ; 0,02167] px, contre x∈[−0,35156 ; 0,30786] et y∈[−0,20068 ; 0,22681] en 11.5. RMS d'erreur x/y 0,06475/0,03584 px, PSNR par canal minimal 23,78 dB. Les faibles mouvements réels sont particulièrement sensibles ; le PSNR crête `max(1,max abs ref)` n'est pas artificiellement gonflé. Sur les mires les erreurs continues peuvent atteindre plusieurs pixels (ex. max 8,02 et 16,21 px dans les sorties de flot aller niveau 1). Ce n'est pas seulement une erreur d'arrondi du tampon final FP16.

Le concat MetricNet de 14 plans ne représente pas 14 images analogues : 0–5 RGB des deux moitiés, 6–7 erreurs photométriques, 8–11 flots normalisés, **12–13 masques binaires de cohérence aller/retour**. Les bruts prouvent que ces deux derniers sont strictement 0/1 dans oracle et moteurs (aucune valeur intermédiaire). Nombre de flips exacts par masque sur 552 960 pixels :

| Cas | TRT 11.5 ch12 / ch13 | TRT 11.3 ch12 / ch13 |
|---|---:|---:|
| réel AB | 1 785 / 1 789 | 2 233 / 2 225 |
| réel BC | 2 165 / 2 163 | 1 975 / 1 955 |
| mire translation | 23 698 / 23 481 | 32 108 / 31 797 |
| mire occlusion | 17 652 / 18 010 | 15 490 / 16 188 |

Le PSNR d'un masque binaire de crête 1 mesure exactement son taux d'inversion : ≥45 dB limite à 17 flips par canal à cette résolution. Les 12–15 dB sur les mires correspondent à plusieurs pour cent de classifications différentes, pas à une amplitude flottante de 0,001. Le seuil est conservé ; présenter à côté le nombre de pixels et la nature discrète de la décision. Corriger un masque seul en forçant le résultat de référence serait une triche : les marges de cohérence dépendent de la précision du flot en amont.

## Oracle : sémantique et arrondis

`fp32.promote` élargit les poids FP16 livrés exactement, change les Cast FLOAT16 en FLOAT et les constantes FP16 en FP32, sans changer les opérations mathématiques, mais supprime intentionnellement les arrondis intermédiaires FP16. Il mesure donc le coût de ces arrondis avec les **mêmes poids livrés** ; ce n'est ni le graphe PyTorch original non arrondi, ni une preuve que la recette FP16 était censée être bit-exacte au FP32. L'audit statique réel 12 211 nœuds (types ONNX inférés exhaustivement, aucun edge inconnu) atteste identité de la topologie, de tous les types/casts int et bool, des poids exacts et des attributs sauf **55 Cast half élargis et 81 attributs tenseurs FP16 exactement élargis**. Aucune modification de seuil Greater, ordre de coordonnées, mode de GridSample, rayon, padding, Softmax axis ni forme. Le dérivé de production omet les métadonnées de forme de sortie : le rewriter ne renseigne que celles déjà attestées par ORT et Inspector M3, nécessaires à ONNX checker.

Les cinq `GridSample` (warp du second niveau et quatre warps MetricNet) sont déjà **FP32** aux deux entrées et à la sortie. La promotion n'a pas recréé de conventions de grille : les wrappers d'export `tools/gmfss/gmfss_graph.py::flow_warp/backwarp` calculent explicitement la grille en float32, les masques locaux sont des comparaisons bool de coordonnées, les masques Swin -100/0 conservent leurs constantes exactes. Le masque local a `-1e4` dans cet export half ; même valeur dans l'oracle, à ne pas remplacer par -1e9 simplement parce que l'export PyTorch FP32 utilise l'autre branche. Les différences de décision binaire sont des effets de précision du graphe, pas un changement explicite de règle. Un test all-FP32 interne sur TRT, I/O FP16 identiques, reste le contrôle expérimental fort : s'il reste rouge, il faudra examiner les sémantiques runtime/tactiques/référence et non accuser seulement le FP16.

## Îlot minimal soutenu par le graphe

Le flot global au huitième (GMFlow demi-flot : 36×60) utilise une **espérance de coordonnées absolues en FP16**, suivie d'une soustraction en FP16 :

```text
scores FP16 → /flownet/Softmax (FP16)
                         × /flownet/Tile_2 (grille absolue FP16)
           → /flownet/MatMul_1 (FP16)
           → Reshape_19 (FP16) → Transpose_8 (FP16)
           → /flownet/Sub_2 (FP16) − /flownet/Tile_1 (grille FP16)
           → propagation coarse → warp local → matcher local → upsample
```

À l'abscisse 32–59, un ULP half de position vaut 0,03125 px au niveau coarse. Une erreur d'arrondi de 0,015625 px, amplifiée ×16 jusqu'au flot de sortie, représente 0,25 px, compatible avec l'ordre de grandeur des bruts quasi immobiles. Ce n'est pas une attribution causale mesurée : la quantification des logits/probabilités et les caractéristiques apprises peuvent dominer. C'est néanmoins le premier essai **réfutable** et le plus petit îlot plausible : passer `MatMul_1, Reshape_19, Transpose_8, Sub_2` en FP32, trois upcasts (probabilité et les deux vues de grille) et un downcast sur le résidu final, sans modifier poids ni algorithme. Les coordonnées entières à cette échelle sont exactement représentables en FP16 ; les élargir ne reconstruit pas de nouvel échantillonnage. Le local a déjà `Cast_59` vers FP32 puis MatMul_2/Sub_7 en FP32 avant `Cast_60` vers half : inutile de promouvoir cette même sous-chaîne une deuxième fois. Une seconde extension minimale est le Softmax global (entrée logits half élargie, prob float), puis seulement si nécessaire le Softmax local+Unsqueeze_211+Cast_59.

Les masques résultent de `/metricnet/Greater` et `Greater_1` bool, sur les normes FP16 de `F + warp(B)` et seuil `alpha*(norme F+norme B)+beta`, puis Cast_36/37 vers half. Ils dépendent du vrai flot ; promouvoir l'intégralité de la géométrie MetricNet seule (`metric-only`, 44 edges float32) est un contrôle distinct qui doit laisser les six sorties de flot intactes structurellement, même si la sélection des tactiques du nouveau moteur peut varier. Si les flips persistent, remonter le flot plutôt que modifier la comparaison binaire.

Contre-argument important : `tools/gmfss/export_gmfss.py::fp32_flownet` documente que les seuls appariements/propagations FP32 n'avaient pas amélioré **l'image finale** dans l'ancien essai, alors que le backbone+transformeur GMFlow FP32 avait fortement réduit l'erreur, au coût mesuré +9,8 ms union en 720p demi-flot (ancienne version). Ce résultat ne réfute pas le test de cancellation actuel sur un autre périmètre (six sorties, masque et faibles mouvements), mais interdit de promettre le passage de 45 dB avec quatre nœuds. Si le premier îlot ne rapproche pas substantiellement les mouvements réels et les masques de la garde, abandonner cette micro-piste : utiliser le contrôle FP32 complet puis rechercher la plus petite frontière qui reproduit son succès.

## Pilote statique et séquence de qualification

`tools/bench/span_native/gmflow_precision_islands.py` garde les initializers d'origine octet pour octet ; les consommateurs sélectionnés reçoivent des Cast exacts FP32 de ces poids. Pas de réexport, réentraînement, réécriture d'équation ni changement de produit. Aux frontières, les ports et consommateurs non sélectionnés récupèrent le type d'origine ; les arêtes internes sont attestées par inférence de type, tous les nœuds hors îlot et types discrets sont inchangés. Les variantes sont toutes vérifiées statiquement sur le graphe réel, pas de plan GPU :

| Variante | nœuds sélectionnés (inclut formes/int) | arêtes FP32 nouvelles | montées / descentes |
|---|---:|---:|---:|
| `global-acc` | 4 | 4 | 3 / 1 |
| `global-softmax` | 5 | 5 | 3 / 1 |
| `global-local-softmax` | 8 | 7 | 4 / 1 |
| `metric-only` | 456 | 44 | 4 / 1 |
| `transformer-flow` (CNN conservé half) | 11 642 | 1 753 | 106 / 6 |
| `flow-only` (CNN+transformeur+match) | 11 743 | 1 852 | 126 / 6 |
| `flow-metric` (continuité FP32 jusqu'aux masks, half0/1 restent half) | 12 197 | 1 896 | 126 / 7 |
| `full-control` (calcul tout FP32, I/O FP16) | 12 211 | 1 900 | 125 / 9 |

Séquence **pas** un balayage automatique : 1) `global-acc` ; 2) selon résultat réel, Softmax global ou `full-control` pour établir un témoin vert maximum ; 3) si control vert mais local insuffisant, `transformer-flow` (les deux vraies sorties trident CNN half), puis `flow-only` avec CNN aussi FP32 ; 4) si le flot devient vert mais masques rouges, `flow-metric`, qui maintient les arêtes flow FP32 jusqu'à la construction des 14 plans, et seulement si besoin `full-control` (half0/1 internes aussi FP32). `metric-only` est un contrôle causal de la décision de cohérence, pas un remplacement des tests amont. Retenir la variante **la moins large** donnant toutes les gardes, ou documenter aucune. Le coût d'un îlot MatMul FP32 peut inclure un reformat/copies de dizaines de Mio de probabilités ; le contrôle entier peut choisir d'autres fusions et être beaucoup plus lent. Aucun gain promis.

Le contrôle `full-control` utilise explicitement `--noTF32` (option vérifiée dans l'aide du trtexec 11.5 local), sinon un échec pourrait être dû à TF32 et non à l'oracle. Les îlots locaux gardent le réglage du témoin (TF32 autorisé), pour isoler l'effet de l'îlot plutôt que modifier globalement les autres calculs FLOAT ; leur type est FP32, pas une affirmation de mantisse réellement exécutée en FP32. Les flags effectifs sont archivés dans `identity.json` et la commande. Test de régression d'outillage ajouté, six tests CPU verts.

```bash
py=/home/ta2b/ajp-nvof-venv/bin/python
model=/tmp/kirari-gmfss-lot4-20261128-sdr-v2/profil/.cache/kirari/modeles/gmfss_fortuna_union_s05_pair-1920x1152-t2-7b8e76826304da62-natif1-576x960-3a97c5c7739732c7-flow.onnx
old="$PWD/build/chantier-nvidia/lot3-gmflow-m3.AEiSBV"
trt="$PWD/build/chantier-nvidia/trt-11.5-candidat/oss-build/trtexec"
trial="$(mktemp -d /tmp/kirari-gmflow-precision.XXXXXX)"

# CPU statique : pas d'inférence ORT.
"$py" tools/bench/span_native/gmflow_precision_islands.py audit --model "$model" --out "$trial/audit.json"
"$py" tools/bench/span_native/gmflow_precision_islands.py make --model "$model" --variant global-acc --out "$trial/global-acc"

# GPU, uniquement sous verrou, après les autres lots. Qualifier AVANT tout chrono ou tuner.
"$py" tools/bench/span_native/gmflow_precision_islands.py qualify --model "$model" \
  --variant-dir "$trial/global-acc" --prepared "$old/cpu" --baseline "$old/fast/baseline" \
  --trtexec "$trt" --out "$trial/global-acc-qualified"
```

Les quatre oracles M3, 36 rôles et leurs canaux, ≥45 dB mouvement/MetricNet et ≥55 dB half RGB, règle relative max/p99/PSNR inchangée et I/O exacts sont obligatoires. `masks.json` ajoute les comptes de flips, pas un seuil de remplacement. Les résultats verts ne sont qu'une autorisation d'évaluer plus tard le coût et les fusions MHA avec le produit, pas une qualification de lecture ni de rendu. Pas de chrono/tuner dans ce pilote. Les bruts des candidats sont relus puis ôtés après empreintes/mesures ; les preuves M3 et plans restent. Estimer <50 Mio par graphe dérivé et plan, ~100 Mio de dumps transitoires. Le build large FP32 peut demander davantage de RAM/VRAM et de temps, non mesuré.

Le premier `global-acc` exact a été généré statiquement et vérifié, prêt à qualifier dans `/tmp/kirari-gmflow-islands-static.HYAswM/global-acc`. Audit `/tmp/kirari-gmflow-islands-static.HYAswM/audit.json` ; ce premier audit précédait l'ajout facultatif `transformer-flow`, contrôlé ensuite séparément. Cinq tests synthétiques légers verts. Aucune exécution ORT lourde ni GPU, aucun changement au lecteur. M3 fast reste rouge et ses 24 motifs MHA ne sont pas autorisés à être tunés.

## Qualification GPU de `global-acc` — 29/11, 02:04

Vrai plan TensorRT 11.5 24 Mio, construction exit0, quatre cas × neuf sorties contre les oracles M3 exacts. `decision.json` est rouge, **8/36 rôles verts** comme les deux témoins précédents (seuls `half0/half1`, mêmes PSNR). Exemples min PSNR canal en dB, témoin 11.5 → îlot : flot aller N1 réel AB 23,78→24,19 ; réel BC 24,35→24,27 ; mire translation 42,49→38,93 ; mire occlusion 40,36→38,73. Masques 12/13 : AB 1 785/1 789→1 727/1 738 flips, BC 2 165/2 163→2 670/2 662, translation 23 698/23 481→34 717/34 770, occlusion 17 652/18 010→16 660/17 317. Aucun progrès robuste suffisant, pas de vitesse ni promotion. Archive `build/chantier-nvidia/lot3-gmflow-global-acc-20261129/qualified`, tableaux par cas, plan, Inspector, télémétrie et identité. **Prochaine preuve réfutable : `full-control` sans TF32**, avant de multiplier les îlots. Si le contrôle entier reste rouge, réexaminer la sémantique du moteur et les limites de la référence plutôt que multiplier les variantes ; s'il passe, seulement alors chercher une réduction ciblée de l'îlot.

## Qualification GPU de `full-control` — 29/11, 02:28

Moteur 11.5 construit en 279 s environ, flags 5/3 et `--noTF32`, mêmes frontières FP16, poids, quatre oracles et garde. Le premier départ sans chemin de bibliothèques a été refusé par le chargeur, puis rejoué avec `LD_LIBRARY_PATH=.../TensorRT-11.5.0.63/lib:/opt/cuda/lib64`; preuve du premier échec conservée à part. Build et quatre inférences exit0, **34/36 rôles verts**, toutes les 24 sorties flot conformes (PSNR min par canal ~70–101 dB), les huit RGB conformes, MetricNet conforme sur les deux couples réels (min par canal 84,97 / 52,66 dB), mais ses deux mires restent rouges. Les canaux discrets 12/13 concentrent l'échec :

| Cas | Flips / 552 960 pixels, canal 12/13 | Min PSNR MetricNet (dB) |
|---|---:|---:|
| Réel AB | 0 / 0 | 84,97 |
| Réel BC | 3 / 2 | 52,66 |
| Translation | 184 / 187 | 34,71 |
| Occlusion | 98 / 125 | 36,46 |

Pour les mires, les canaux continus ont tous ≥55,4 dB, mais de rares décisions binaires divergentes suffisent à refuser la garde inchangée. Inspector : 735 couches, 211 gemm, 29 Reformat, **zéro MHA** (contre 24 pour le plan half). Témoin démonstratif de fidélité, pas une solution de vitesse. La prochaine expérience utile doit expliquer les écarts de classification aux frontières (flow/warp, marge par pixel au seuil, convention de calcul/arrondi), puis localiser une précision suffisante préservant les fusions autant que possible. Pas de seuil abaissé, pas de chrono ni promotion du contrôle. Preuves `build/chantier-nvidia/lot3-gmflow-full-control-20261129/qualified` (plan 19 Mio, Inspector, mesures par cas, identité et logs), `qualified-loader-refus` pour le premier départ.
