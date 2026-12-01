# Lot 2 — première capture composite à frontière réelle

**Préparé statiquement, non compilé ni exécuté depuis la pause PC demandée par Tatoub.**

L'ablation `--no-fused-graphs` compare les captures locales persistantes à l'exécution directe dans le lecteur. Elle ne répond pas à la question supplémentaire : est-ce qu'une **capture plus large**, avec exactement les mêmes opérations, améliore le chemin critique ?

Un premier témoin de cette question est ajouté au comparateur `tools/bench/span_native/trt_interblock_bench.cu`, en réutilisant les vrais plans B1 et B2 de RIFE 4.25, la vraie colle CUDA et les entrées HWC8/CHW/HWC4 déjà qualifiées. Les anciens modes `timing` et `verify-dir` restent inchangés. Les trois voies sont :

| Voie | Séquence |
|---|---|
| Directe | B1 `enqueueV3`, colle CUDA, B2 `enqueueV3` |
| Locale | Graphe B1, graphe colle, graphe B2 lancés dans l'ordre |
| Composite | Un seul graphe couvrant B1, colle et B2 |

Les mêmes moteurs, stream principal non bloquant, pointeurs et arène sont utilisés, avec des contextes distincts pour la voie directe et chaque graphe (direct B1/B2, local B1/B2, composite B1/B2). Cette précaution suit la documentation [TensorRT 11.5 — capture CUDA](https://docs.nvidia.com/deeplearning/tensorrt/11.5.0/performance/optimization.html), qui recommande d'isoler les contextes associés aux graphes, tout en autorisant une arène externe partagée. Chaque contexte est initialisé hors capture et a ses propres éventuels streams auxiliaires non bloquants ; aucun contexte de graphe n'est modifié après capture. Les exécutions utilisent la même arène séquentiellement sur le stream principal. Y1, X2 et Y2 restent matérialisés et vérifiés dans les trois voies. Aucun futur calcul de source, ni changement de cadence, ni interop n'est intégré dans cette première expérience. Le moteur expérimental supplémentaire demandé par l'interface historique du comparateur est chargé mais **jamais exécuté** dans ces deux nouveaux modes ; sa mémoire réservée est commune aux trois voies, ce n'est donc pas un banc de VRAM totale.

## Protocole après feu vert

Recompiler uniquement le comparateur, pas modifier le module produit. Même SDK TensorRT 11.5 et CUDA 13.5, objet CUDA de colle réellement compilé dans le Release SM89 ; consigner `nvcc -Xptxas=-v` (le seul noyau du comparateur, reformat de repli, n'est pas utilisé dans l'expérience à frontières exactes). Réutiliser les commandes du lot3 interblock, en gardant un nouveau binaire pour ne pas écraser les empreintes historiques.

Les arguments restent `B1.plan B2.plan fusion.plan dossier-entrees 0.25|0.75 MODE 1000`. Choisir B1/B2 `original/model.plan` niveau 5/pavage 3 dans `lot3-rife425-bloc{1,2}-trt115-builds-20261128`, et le dossier `lot3-rife425-interblock-b1b2-explicit-20261128` (plan direct déjà construit et entrées aux deux instants). Sous `rtx.lock` et le même `LD_LIBRARY_PATH` que le lot 3 :

1. Pour chacun des deux instants, lancer `capture-verify=DIR` avec un dossier neuf. Les trois voies empoisonnent chacune Y1/X2/Y2 avec un motif différent, pour refuser l'accord artificiel de tampons non remplis. Les sorties planaires `direct-{y1,x2,y2}.f16`, `local-*` et `composite-*` doivent être bit-identiques (`cmp`, SHA et vérificateur par rôle si besoin). Toute divergence interdit le chrono. Les sorties du plan déjà qualifié restent le témoin indépendant des valeurs ; ne pas relâcher la garde des modèles.
2. Lancer `capture-timing 1000` à chaque instant. Deux ABBA direct↔local, puis deux ABBA local↔composite, 200 chauffes avant chaque passage. La série CSV contient `host_ns` autour de l'enfilage de la séquence et `gpu_ms` entre événements GPU ; la mesure hôte n'est pas une mesure de service de toute la chaîne et la durée événementielle peut inclure des intervalles de soumission si le GPU rejoint l'hôte.
3. Examiner p50/p95/p99, variabilité entre passages, thermique et fréquence ; relever le coût réel d'instanciation séparément si utile. Profil Nsight court distinct seulement après parité et chrono non profilé.

## Règle d'arrêt et portée

Une capture composite ne mérite pas d'élargir le changement si le service hôte est déjà équivalent aux captures locales, si le gain est inférieur à 1 µs par séquence ou ne se répète pas, ou si les queues GPU se dégradent. Si le gain est démontré, tester ensuite la composition d'une séquence stable plus représentative de la chaîne **à ses fréquences réelles**, sans mélanger une fenêtre TFix, une source SPAN et six instants comme s'ils avaient le même coût.

Le prototype de production devra distinguer clé de contexte, adresses et générations, état de réutilisation, forme et époque. Les graphes ne peuvent vivre au-delà du dernier consommateur de leurs buffers ; les invalidations seek/coupe/changement de recette et le repli direct doivent être exercés. Ni cette micro-expérience, ni une capture CUDA seule, ne prouve une fusion de calcul ou une réduction de VRAM. La décision finale vient d'un ABBA en lecture combinée réellement présenté, avec un cas de rotation des slots et les témoins de qualité indépendants.

## Mesures réelles Ada/Linux, 28/11 après reprise

Le comparateur CUDA C++20 a compilé avec `nvcc -arch=sm_89 -Xptxas=-v` ; le seul noyau de banc (reformat, inutilisé sur cette frontière HWC8) a 10 registres, 0 spill, 0 stack. Les trois voies sont bit-identiques sur Y1, X2 et Y2, à t=0,25 et 0,75, et chacune égale bit à bit l'archive du témoin GPU lot3 déjà confronté à l'oracle CPU. Archives `build/chantier-nvidia/lot2-trt-composite-20261128/` : compilation, sorties, logs, 32 000 mesures, `summary.json` et télémétrie.

Médianes des quantiles par passage, enfilements hôte en µs, événements GPU en ms :

| Instant | Comparaison | Hôte p50 | GPU p50 | GPU p95/p99 |
|---|---|---:|---:|---:|
| 0,25 | Direct → local | 474,21 → 109,16 | 0,4946 → 0,4710 | 0,931/1,147 → 0,838/0,994 |
| 0,25 | Local → composite | 109,33 → 1,24 | 0,4705 → 0,4690 | 0,791/1,001 → 0,847/1,085 |
| 0,75 | Direct → local | 471,61 → 109,34 | 0,4910 → 0,4710 | 0,857/1,034 → 0,871/1,043 |
| 0,75 | Local → composite | 109,36 → 1,25 | 0,4716 → 0,4675 | 0,874/1,054 → 0,842/1,030 |

Le résultat hôte composite est cohérent sur les quatre passages des deux instants. Mais la série enfile 1 000 séquences en rafale : **la contre-pression de file est incluse** dans le service hôte, particulièrement pour les appels directs et trois graphes. Ne pas interpréter 109→1 µs comme une économie de 108 µs du seul CPU en lecture. Le p95/p99 GPU à t=0,25 se dégrade légèrement malgré le p50 quasi identique, à t=0,75 s'améliore ; température ~71 °C en fin, fréquences ~2 805 MHz, GPU partagé avec le compositeur. L'expérience démontre la faisabilité et un fort effet sur l'ordonnancement saturé, pas une fusion de calcul ni un gain de cadence garanti. Prochaine expérience : enfilement cadencé, file vidée avant chaque mesure hôte et synchronisation hors chrono, puis retenir le comportement pertinent en lecture combinée. RIFE possède déjà des captures plus larges en production ; ne pas compter deux fois le bénéfice de l'ablation sans graphes.

### Nouveau témoin à file vide (`capture-paced`)

Recompilé dans `lot2-trt-composite-paced-20261128` ; Y1/X2/Y2 des trois voies aux deux instants à nouveau bit-identiques aux archives. Même ABBA/Nombre de mesures, mais synchronisation du stream **avant** chaque intervalle hôte, hors chrono, afin d'exclure la contre-pression du travail précédent. Télémétrie et `summary.json` archivés. Résultats (médianes des quantiles) :

| Instant | Comparaison | Hôte p50 (µs) | GPU p50 (ms) | GPU p95/p99 (ms) |
|---|---|---:|---:|---:|
| 0,25 | Direct → local | 71,110 → 3,187 | 0,4904 → 0,4657 | 0,5150/0,5346 → 0,4874/0,5120 |
| 0,25 | Local → composite | 3,154 → 1,175 | 0,4663 → 0,4650 | 0,4878/0,4972 → 0,4879/0,4964 |
| 0,75 | Direct → local | 70,534 → 3,163 | 0,4912 → 0,4668 | 0,5125/0,5202 → 0,4879/0,4972 |
| 0,75 | Local → composite | 3,148 → 1,141 | 0,4659 → 0,4641 | 0,4874/0,4976 → 0,4862/0,4951 |

La capture composite économise **~2 µs de service hôte réel à file vide** face aux trois graphes, au-dessus du seuil préalable 1 µs, à chaque passage, sans dégradation significative des queues GPU. Le direct coûte ~70–71 µs contre ~3,2 µs local et ~1,1–1,2 µs composite. Le gain GPU direct→local ~25 µs inclut les temps de soumission entre événements (ce n'est pas une accélération arithmétique). Résultat de frontière conforme : intéressant pour une séquence qui aurait aujourd'hui plusieurs graphes, mais la chaîne RIFE produit possède déjà capture globale ; l'ablation réelle SDR/HDR ne montre pas d'effet de cadence robuste. La prochaine architecture éventuelle doit également respecter le contrat des contextes immuables (audit séparé).
