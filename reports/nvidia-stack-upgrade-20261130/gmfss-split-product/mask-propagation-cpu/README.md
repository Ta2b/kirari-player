# GMFSS : influence réelle des deux masques GMFlow sur l'image RGB (CPU)

## Ils sont réellement consommés, pas des sorties de debug

Trace exacte RC11 (sources authentifiées dans `preflight.json`) :

1. `gmfss_pair_engine.cpp:237–250` : la sortie GMFlow `/metricnet/Concat_30_output_0`, 14 plans 576×960, est écrite dans `metric_in_`, les six flots dans les deux premiers plans de chaque motion.
2. `gmfss_pair_engine.cpp:222–263` : `GmfssPairNativeNet::kMetricNet` exécute ensuite `native_->metric`. `gmfss_pair_native_net.cu:37–49` transpose les **14** plans dans 16 canaux (14/15 padding zéro seulement), et `:187–205` lance le réseau puis écrit le troisième plan de chacun des six mouvements.
3. Le graphe original de paire SHA `3a97c5c7…` confirme `/metricnet/metric_in/Conv` avec entrée `/metricnet/Concat_30_output_0`, poids `gmfss.metricnet.metric_in.weight` [64,14,3,3] FP16. Chacun des canaux **12 et 13 a 576/576 poids non nuls**, max poids absolu 0,18677 et 0,24841, somme L1 22,21864 et 23,65575. Ce ne sont pas des channels redondants dont les poids sont zéro. Après les résiduels et `tanh ×10`, `/metricnet/Slice_8`/`Slice_9` et quatre Resize alimentent les six `motion{0,1}_{1,2,3}` via Concat.
4. `upscale_gmfss.cpp:133–149,345–366` réutilise ces motion dans les splats → warped → fusion. `gmfss_kernels.cu:129,151` lit réellement le troisième plan, poids exponentiel borné du splat ; les features/RGB sont pondérés. Cette dépendance peut changer l'image finale même si les deux premiers plans (flot) restent identiques.

Il est donc invalide de supprimer simplement les canaux 12/13 ou leur validation en les considérant non consommés.

## Expérience causale bornée, sans modifier la garde M3

`probe.py` : source modèle paire et fusion ONNX historique SHA exacts, ORT1.31 CPU et promotion FP32 originale (mêmes poids FP16 élargis), **deux entrées archivées M3**, mire translation et réel AB. Une coupe backward de la seule queue MetricNet se termine exactement à `/metricnet/Concat_30_output_0`, avec six sorties métriques 1 canal / niveaux, ordres des nœuds et initializers conservés. Le prévol atteste les captures et leur XOR binaire. Les `full-control` TensorRT historiques ne possèdent plus leurs fichiers bruts (184/187 flips connus, SHA/comptes ne permettent pas de reconstruire les positions) : ne pas leur inventer une propagation. Les masques disponibles sont ORT CUDA FP32/noTF32 réellement capturés, TRT11.5 stock historique (fast baseline), et CPU même graphe ORT_DISABLE_ALL sur translation.

Pour chaque entrée, calcul de référence FP32 entière de la paire, puis contrôle de 14 frontières : 2 half RGB, 6 flots, 6 métriques. **14/14 identiques bit par bit pour les deux entrées** entre paire whole et archived flows + suffixe extrait. Donc le splice de référence reconstruit exactement la paire de l'oracle, pas un modèle différent. La fusion FP32 indépendante réutilise `ref::soft_splat` C++ exact (librairie mémoire `splat_memory.cpp`, aucun noyau GPU), six splats à **t=0,5**, mêmes features/RGB et tous flots du témoin. Seules les deux cartes binaires du concat sont remplacées dans chaque intervention ; les 12 autres plans et mouvements restent bit-exacts. Le contrôle Whole et les interventions exécutent exactement le même suffixe, splat et fusion. Ne pas confondre cela avec la qualité d'un backend complet : ses autres sorties peuvent elles aussi différer.

CPU seul, nice19, 4 threads, durée bornée 180 s ; terminal exit0 63,8 s calcul des deux cas (descriptif). Intermédiaires en RAM, seulement les six images finales FP32/synth et reçus sur disque. `result-v1/summary.json`, contrôles et images brutes attestés SHA. Aucun nouveau builder GPU, aucune baisse de seuil ni promotion.

## Résultats finaux RGB (crop 1920×1080, RGB FP32)

| Source de masques seulement | Flips ch12/13 | RGB PSNR global | p99 abs | max abs | Pixels >1/255 | Pixels >0,01 |
|---|---:|---:|---:|---:|---:|---:|
| Translation, ORT CPU DISABLE_ALL | 24/32 | 80,885 dB | 0,0001863 | 0,021336 | 296 | 22 |
| Translation, ORT CUDA FP32 | 56/74 | 77,313 dB | 0,0003856 | 0,021336 | 817 | 65 |
| Translation, TRT11.5 stock | 23 698/23 481 | 49,413 dB | 0,014506 | 0,235127 | 268 933 | 88 630 |
| AB réel, ORT CUDA FP32 | 0/0 | exact par identité des inputs | 0 | 0 | 0 | 0 |
| AB réel, TRT11.5 stock | 1785/1789 | 115,778 dB | 0,000000730 | 0,000431 | 0 | 0 |

Les deux cartes binaires ne sont donc pas sans influence. Sur translation, la faible différence de **24/32 flips** du CPU même graphe entraîne déjà une erreur de métrique locale max 1,587, et un petit défaut RGB max ~5,4 codes sur 8 bits. 56/74 flips CUDA produisent 0,0394 % pixels >1/255 ; 47k flips stock en touchent 12,97 %. En revanche, réel AB stock 3574 flips ne produit aucun pixel >1/255 (masques seuls). Le nombre de flips **n'est pas à lui seul un prédicteur proportionnel** de défaut RGB : importance de la position, du contenu, du flot et de la pondération de splat.

Analyse `spatial.py`, reçue `result-v1/spatial.json` (aucune inférence supplémentaire) : CPU DISABLE_ALL et ORT CUDA ont 14/21 flips communs par masque et le *même* pire pixel rouge `(y887,x829)`, exactement 0,1355556→0,11421977 ; 197 pixels >1/255 sont communs (union916). Ce sont des changements localisés réels, mais le hors-seuil des masques n'est pas une preuve d'une mauvaise image globale. La mire stock est au contraire clairement dégradée par ce seul symptôme. Pour réel AB, ne pas déduire que le moteur stock entier soit fidèle : ses flots sont aussi très divergents, et les précédentes comparaisons image complète ont déjà constaté une dégradation liée à la paire.

## Décision

Conserver strictement le garde historique M3 (notamment floor45 et ≤17 flips) et la conclusion **GMFlow/GMFSS non admissible**, pas de promotion des candidats rouges. Une future politique de validation produit pourrait compléter le diagnostic binaire par une **porte causale RGB/temporal indépendante** sur mouvements, occlusions, contours, sorties complètes, avec seuils justifiés et fixés avant candidat et comparaison visuelle alignée PTS. Elle devrait exiger absence de défaut local et répétabilité temporelle (le PSNR global seul ne suffit pas), et conserver la validation des six flots/12 plans continus. Ce serait une nouvelle décision scientifique explicite, non une autorisation de relâcher progressivement les seuils pour faire passer nos variantes actuelles. La présente preuve mask-only ne valide ni le coût ni une recette complète, et ne justifie aucun nouveau tuning GPU aveugle.
