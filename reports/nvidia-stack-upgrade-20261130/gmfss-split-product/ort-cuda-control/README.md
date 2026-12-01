# GMFlow — témoin CUDA EP et sensibilité exacte de l'oracle (30/11)

## Contrat et verdict

Une seule recette de calcul : graphe `full-control` original FP32/noTF32 SHA `f7ee7aa3910a94f841935f73959f5c436bc70ad5ff3e778d2f04bf91981dbcf2`, dérivé source M3 `d69a40b5…`. Entrée/sorties Half identiques au contrat TensorRT. Quatre oracles FP32 historiques et témoins TRT11.3/11.5 raw authentifiés avec la vraie garde `m3.eligible` (45 dB flot/MetricNet, 55 RGB et règles relatives, ≤17 flips par masque), aucun seuil modifié. Pas de TensorRT EP, aucun builder/tuner ou nouveau calcul GMFlow marqué. ORT CUDA EP est un témoin diagnostique **pas une nouvelle dépendance produit**.

- `preflight-v1.json` : tous les SHA, quatre cas/9 sorties, modèles, ORT1.31.0, ldd CUDA13 exact. Options réellement vérifiées `use_tf32=0`, `session.disable_cpu_ep_fallback=1`, Python `enable_fallback=0`, CUDA EP seul explicite.
- `gpu-v1` exit1 : vrai contexte/session créé, premier Conv échoue `dlopen libcudnn.so` nom sans version inexistant ; aucune sortie ni verdict numérique. Pas de reroll de qualité.
- Cause mécanique résolue **sans téléchargement ni installation** : le wheel local officiel `nvidia-cudnn-cu13==9.24.0.43` existait avec dix `.so.9`. `prepare_cudnn.py` vérifie les dix SHA256 du RECORD, en-tête 9.24.0, ldd sans manque et API version CUDA13 avec GPU invisible, ajoute uniquement un alias `libcudnn.so` dans un répertoire privé. `cudnn-preflight.json`, `preflight-v2-cudnn.json`. Le retry conserve modèle, options, oracles, garde et source.
- `gpu-v2-cudnn` exit3 au premier cas rouge, aucun chrono. Sept composants cuDNN effectivement mappés sont SHA exacts (`runtime-loaded.json`). `placement.json` : **4287/4287 noeuds** exécutés par CUDA EP, aucun CPU EP/TensorRT EP ; avertissements `Conv ... Fallback mode` concernent un algorithme interne CUDA/cuDNN, non un repli CPU.

| Cas | Rôles verts | Masques 12/13 flips | Min PSNR canal MetricNet | Min PSNR flots finaux |
|---|---:|---:|---:|---:|
| AB réel | 9/9 | 0/0 | 84,97dB (MetricNet min canal continu) | 92,88dB |
| BC réel | 9/9 | 0/0 | 84,97dB (MetricNet min canal continu) | 93,95dB |
| Mire translation | 8/9 | 56/74 | 38,73dB | 78,81dB |

Le témoin TensorRT full-control donnait 184/187 flips sur translation, soit 34,71 dB, donc un autre backend GPU FP32 améliore ce symptôme mais reste rouge. 26/27 vus ; **stop avant occlusion**, quatrième cas non exécuté. Aucune conclusion temps réel, aucune adoption ORT. La preuve causale précédente Add_28 stock reste limitée à l'amont F : dernière instrumentation C/R non admissible, pas de nouveau build ni reroll. Aucun nouveau levier permettant d'atteindre la garde n'est démontré.

## Sensibilité de la référence à son propre ordonnanceur (CPU)

`oracle_schedule_cpu.py` rejoue **strictement les mêmes octets ONNX promus FP32**, source, poids, ORT1.31 CPU, entrée mire translation et 4 threads. Seule différence : `ORT_ENABLE_ALL` (oracle historique) puis `ORT_DISABLE_ALL`. Le premier reproduit les neuf sorties oracle bit à bit (9/9, flips 0/0), le second conserve 8/9, mais ses masques ont **24/32 flips (42,375dB)**, donc la porte 45 dB est rouge même sans aucun arrondi FP16 en sortie. Les deux flots finaux ont pourtant 101,22/99,81dB min canal et max erreur 0,00849/0,01356 px. `oracle-schedule-v1/decision.json` + sorties brutes référence alternative, CPU seul. Ce résultat n'invalide pas une expérience visuelle ni ne permet de changer le seuil ; il démontre que cette porte binaire exige de reproduire l'ordre arithmétique particulier d'ORT optimisé, pas seulement le même graphe mathématique FP32.

Export statique du graphe optimisé de cet ORT CPU (sans inférence supplémentaire) : 12 211→1 462 nœuds, parmi eux **19 Conv NCHWc**, 18 ReorderOutput/14 ReorderInput NCHWc spécifiques CPU, 50 FusedMatMul Microsoft et 1 FusedConv. L'avertissement ORT précise que cette optimisation est spécifique au matériel. Le graphe archive `oracle-schedule-v1/optimized-cpu.onnx` ne constitue donc pas une recette ONNX portable à importer telle quelle dans TensorRT. Aucun élément n'identifie une seule opération à transposer pour résoudre les masques ; un autre îlot de précision aveugle ou une distribution du plan rouge ne sont pas justifiés. Un oracle GPU distinct, visuel ou un critère de masque non strictement bit-spécifique demanderait une décision scientifique séparée et ne qualifie aucun candidat existant. **Clôture du chantier diagnostique GMFlow dans l'état : non admissible.**
