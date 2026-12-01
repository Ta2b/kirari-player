# Audit des contextes TensorRT dans les graphes CUDA

État du code : `198ac94c` et modifications locales du chantier NVIDIA. **Audit statique**, pas de nouveau défaut de rendu ni de gain mesuré. Le backend Release de référence est construit avec TensorRT **11.3.0.99** (`/home/ta2b/ajp-sdk/tensorrt/include/NvInferVersion.h`); les nouveaux plans d'essai du lot3 emploient 11.5.0.63.

## Contrat et écart

La [documentation TensorRT 11.5, Inference with CUDA Graphs](https://docs.nvidia.com/deeplearning/tensorrt/11.5.0/performance/optimization.html#using-cuda-graphs-with-tensorrt-execution-context) fixe la forme et l'état du contexte lors de la capture, y compris E/S et adresse d'activation externe. Changer l'état du contexte capturé rend le rejeu non défini. NVIDIA recommande un contexte distinct par graphe ; les contextes peuvent partager la mémoire d'activation externe s'ils exécutent en série. La règle existait déjà dans le [guide TensorRT 10.7, §14.4.4.2](https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1070/pdf/TensorRT-Developer-Guide.pdf), ce n'est donc pas une nouveauté de 11.5. Les en-têtes effectifs 11.3 confirment l'alignement des E/S (256 octets), la durée de vie de la mémoire externe et la portée au prochain `enqueueV3` de `setAuxStreams`.

| Chemin de Kirari | État réellement capturé / modifié | Verdict statique |
|---|---|---|
| `TrtEngine::enqueue` (`trt_engine.cpp:282`) | Un `context_` par moteur désérialisé, huit entrées `GraphBook`. `place` rebind toutes les E/S et repose les éventuels streams auxiliaires avant de consulter la clé. Ainsi capture A, rebinding/capture B, retour vers A et rejeu de son ancien graphe sont possibles. | **Cas contraire au contrat** dès qu'une binding réelle change alors qu'un graphe reste vivant, même si l'ancienne adresse est reposée avant son rejeu. Un jeu unique, avec assignations identiques, n'est pas preuve du cas multi-clés. |
| RIFE fusionné (`rife_fused_engine.cpp:292–318, 477–489`) | `FusedGraphs` (64 clés) capture `run`, qui appelle `enqueue_plain` sur les mêmes objets TensorRT. Les blocs B0–B4 ont des bindings internes stables pour une région donnée ; l'encodeur TensorRT (ou hybride `encode_body_`) change d'adresse et de slot. En variante `Encode::Both`, **le même contexte enfile deux inférences aux bindings distinctes à l'intérieur d'un même graphe**. | Par prudence, un contexte par seule clé externe ne suffit pas pour l'encodeur : cette mutation intra-capture n'est pas explicitement qualifiée par la documentation. Les contextes des blocs pourraient suivre des capsules de sous-graphes immuables ; ils ne sont pas aujourd'hui explicitement isolés entre graphes externes. |
| DistilDRBA fusionné (`drba_fused_engine.cpp:240–284, 384–392`) | 16 clés externes, mais l'encodeur et les trois blocs lisent/écrivent des offsets internes fixes ; les modes temps seul et reconstruction ne partagent pas toujours le même ensemble d'appels. | Risque de mutation moins direct en zone fixe, toutefois mêmes contextes/streams réutilisés et setters répétés : règle documentaire non garantie. |
| TemporalFix fenêtre (`tfix_fused_engine.cpp:318–339`) | Les E/S de fenêtre utilisent déjà une table d'adresses sur GPU, mise à jour hors capture ; clé région/génération/route. Sous-moteurs TRT sur offsets stables. L'encodeur TFix distinct fait `enqueue_plain` hors graphe. | Le meilleur cas pour une capture avec contextes stables, et bon exemple d'indirection **des noyaux CUDA**, pas des adresses d'E/S TensorRT. |
| GMFSS | Chemin entier paire/fusion, repli GMFlow ou IFNet passent par `TrtEngine::enqueue` ; le code natif sans TRT n'a pas ce problème de contexte. | Ne pas confondre `--no-fused-graphs` (RIFE/DRBA/TFix fenêtre seulement) avec un arrêt des graphes TensorRT ordinaires. |

Le registre des adresses évite de lancer intentionnellement le mauvais pointeur ; il **ne modifie pas les nodes d'un CUDA Graph et ne fige pas son `IExecutionContext`**. Les passes historiques positives (PSNR/exécution/absence de refus) attestent le comportement observé sur un plan/GPU, non la conformité. Bis : les bancs lot3 batch2 qui capturent deux enqueues successifs en réassociant le même contexte présentent aussi cette limitation de qualification ; leur résultat numérique ne doit pas servir de preuve de sûreté de la capture. Le comparateur composite `trt_interblock_bench.cu` récent, au contraire, a déjà des contextes distincts et non mutés pour direct, local et composite.

**Exposition concrète, sans extrapolation :** `UpscaleStage` alterne les buffers RGB et SPAN (`upscale_ahead.cpp`, `upscale_span.cpp::pick_span_buffer`), GMFSS alterne ses deux ensembles de paire et parfois les banques FeatureNet. Le journal HDR RIFE ×2 du 28/11 indiquait encodeur natif FP32, B0/B1/B2 TensorRT et B3/B4 natifs : sur cette route particulière, le problème conditionnel de l'encodeur TRT A+B n'est pas exercé ; les sous-contextes des blocs le sont. La qualification des voies natives pures n'est pas annulée par cette règle TensorRT.

## Durées de vie, zones et voies

- `order_engine` traite le moteur et l'arène comme ressources d'écriture (`tensorrt_backend.cpp:535`), donc les dépendances `LaneHazards` empêchent le recouvrement GPU accidentel sur une arène commune. Ce n'est pas une barrière hôte qui autorise à muter l'état du contexte précédemment capturé.
- `TrtEngine::place` repasse `setDeviceMemoryV2` lors d'une nouvelle génération ou d'une nouvelle arène, puis détruit ses propres graphes. Les chaînes fusionnées effacent leurs graphes quand l'arène ou l'offset scratch évolue. Ces invalidations sont nécessaires ; leur ordre doit, dans une correction, retirer les captures et attendre la dernière utilisation de leurs contextes avant toute modification/libération des ressources correspondantes.
- `match_aux_priority` refait les aux streams et détruit les graphes du sous-moteur seulement. L'identité/époque des aux n'est pas dans la clé des graphes externes. La capture TFix/DRBA/RIFE ne voit pas automatiquement cette invalidation. Une même arène est possible sur les voies Measure et Interpolate ; `order_engine` sérialise le GPU mais un changement de file/priorité effective doit invalider le contexte de capture ou sélectionner une capsule propre.
- Le commentaire de `trt_engine.cpp:249` ne constitue pas une garantie de fin hôte : l'API [`cudaStreamDestroy`](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-runtime-api/cuda_runtime_api/group__CUDART__STREAM.html) retourne immédiatement si des travaux restent en vol et CUDA ne libère les ressources de la file qu'après leur achèvement (également confirmé par l'en-tête installé). Cela ne démontre pas à lui seul une utilisation après libération, mais impose de distinguer destruction différée de la file et retrait sûr d'un contexte/capsule que des graphes externes pourraient encore employer.
- `GraphBook` peut garder des graphes jusqu'à leur réutilisation, recapture ou éviction ; un overflow, un warm ou un échec de capture revient en direct. Tous ces chemins doivent utiliser un **contexte direct distinct**, non l'un de ceux dont on garde une capture. Lorsqu'une entrée est remplacée, retirer son exécutable et ses contextes ensemble dès que plus aucun lancement GPU ne les utilise.
- `ChainEngines` appelle désormais `Backend::drain` avant destruction normale (`chain_setup.h:110`). C'est un bon filet de fin ; il ne garantit pas les transitions d'arène/aux ou les évictions dans une chaîne active.

## Alternatives à qualifier, sans duplication du plan

1. **Capsule de capture** : conserver un `ICudaEngine` désérialisé par plan et créer paresseusement les contextes immuables pour les bindings de chaque graphe (ou de chaque occurrence TRT si un graphe enchaîne le même plan en A puis B). Clé interne : forme/profil, E/S physiques, arène/adresse/génération, aux/stream, variante de la chaîne. Un contexte direct séparé sert aux overflows et refus. Ne pas avancer la limite 8/16/64 sans mesurer le coût persistant par contexte et de l'instanciation ; limiter la réserve, éviter la duplication des poids. `kUSER_MANAGED` peut mutualiser une unique activation **par voie série** et la partager avec le contexte direct, à condition d'ordonner complète la dernière inférence, aux inclus. Si recouvrement de deux contextes, arènes physiques distinctes ou dépendance : pas de réutilisation simultanée du même workspace. Le contexte direct et les contextes de capture doivent tous inclure le warm-up hors capture avant leur usage.
2. **Bindings stables et graphes locaux** : TFix montre déjà l'intérêt de fixer les adresses de calcul internes, puis de faire varier la table d'E/S dans les noyaux CUDA. Une capture locale TRT unique, relancée sans rebind ni nouveau `enqueueV3`, réduit les contextes nécessaires ; une composition par child graph CUDA est une hypothèse supplémentaire à qualifier, pas une permission de recapturer arbitrairement le même contexte. Pour un moteur entier, une paire de buffers fixes peut nécessiter copies d'entrée/sortie : en 1080p FP16 RGB une image vaut ≈11,9 Mio et une sortie RGB 4K ≈47,5 Mio ; ne pas échanger des microsecondes de CPU contre ces copies systématiques sans mesure. Pour RIFE, un encodeur batch A/B fixe est une autre hypothèse distincte (modèle ou staging, oracle et chronos propres). Ne pas supposer que l'on peut simplement retargeter un graphe TensorRT par `cudaGraphExecKernelNodeSetParams` : la bibliothèque peut posséder des nodes et pointeurs cachés.
3. **Direct** : repli immédiat documenté pour un graphe non capturable ou une capsule refusée. En attendant une politique conforme, option `--no-fused-graphs` donne un témoin utile des trois chaînes fusionnées, mais ne désactive pas leurs moteurs entiers ni GMFSS/SPAN TRT. Désactiver les captures natives indépendantes n'est pas nécessaire pour corriger ce contrat TensorRT. Coût du direct à comparer en vraie lecture, sans compromettre les délais.

## Expérience discriminante (à exécuter sous verrou RTX)

Plan actuel et candidat déjà qualifiés : B1 RIFE 4.25 HWC8 FP16, `build/chantier-nvidia/lot3-rife425-bloc1-trt115-builds-20261128/original/model.plan`, deux entrées physiques t=.25/.75 `build/chantier-nvidia/lot3-rife425-bloc1-batch2-fusion-tuner-20261128/pair-1/input.f16`. Pour le runtime Release, employer aussi le **vrai B1** 11.3 du cache (journal `aji-v3-9fb3a961231f920e53677f716f24d3750be9ac521829fd268e450b72e203cc7f.engine`) avec les formes/strides confirmés. Ne jamais mélanger 11.3 et 11.5 dans le même processus.

Comparer les sorties logiques exactes à direct : (A) un contexte par slot, graphes A et B capturés après leur propre warm-up, immuables ; (B) une reproduction du régime courant, contexte commun, capture A puis B, rebind avant A/B/A, avec passage direct C entre deux rejeux ; (C) un seul graphe avec deux enqueues A/B et contexte commun rebindé au milieu, contre deux contextes distincts dans la même capture. Empoisonner **chaque** destination et vérifier aussi que les slots non ciblés ne changent pas ; contrôler NaN/Inf/padding séparément, répéter A/B/A/B/C et modifier les données sans changer les adresses pour exclure le résultat gardé. Vérifier d'abord en séquence synchronisée, puis sans synchronisation hôte par inférence mais avec dépendances stream/événements réelles (stress). Isoler la reproduction non conforme dans un processus jetable ; toute erreur CUDA ou parité perdue arrête le chrono, sans relance automatique.

Si B/C échouent et A est exact, on a un défaut local reproductible. Si toutes les sorties coïncident, **la violation documentaire subsiste**. Mesurer ensuite uniquement les variantes conformes sur le même plan : création contexte/graphes, mémoire persistante par contexte et par arène, warm-up, p50/p95/p99 hôte et GPU en ABBA, puis intégration RIFE réelle avec A/B de contextes et dynamique de slots/coupes/seek/refus. Aucun gain de registre, de VRAM, de qualité ni de débit n'est présumé.

### Probe indépendant et résultat du 28 novembre

`tools/bench/span_native/trt_graph_context_probe.cpp` ne modifie aucun moteur produit. Il utilise deux entrées physiques distinctes, trois slots alignés, un même plan et une arène user-managed partagée, mais des contextes séparés ou mutés selon le mode. Il calcule d'abord deux oracles directs finis ; chaque étape compare les sorties logiques au bit, vérifie le poison de tous les autres slots, alterne les données sans changer les adresses et intercale un lancement direct C. Les deux premiers tours sont synchronisés par étape ; les suivants enfilent la séquence sans attente hôte, enregistrent ses sorties après chaque étape en D2D et ne relisent qu'à la fin du tour. Aucun chrono UB : chaque voie dangereuse est nommée `unsafe`, à lancer en processus séparé seulement après les témoins conformes.

```sh
ROOT=$PWD
OUT=$(mktemp -d /tmp/kirari-trt-context-probe.XXXXXX)
TRT="$ROOT/build/chantier-nvidia/trt-11.5-candidat/TensorRT-11.5.0.63"
PLAN="$ROOT/build/chantier-nvidia/lot3-rife425-bloc1-trt115-builds-20261128/original/model.plan"
INPUT="$ROOT/build/chantier-nvidia/lot3-rife425-bloc1-batch2-fusion-tuner-20261128/pair-1/input.f16"
c++ -std=c++20 -O3 -Wall -Wextra -Werror -isystem "$TRT/include" -isystem /opt/cuda/include \
  "$ROOT/tools/bench/span_native/trt_graph_context_probe.cpp" -L"$TRT/lib" -L/opt/cuda/lib64 \
  -lnvinfer -lcudart -o "$OUT/probe" > "$OUT/compile.log" 2>&1
sha256sum "$PLAN" "$INPUT" "$OUT/probe" > "$OUT/sha256.txt"
```

Après validation de la compilation et **seulement sous le verrou GPU du chantier**, lancer successivement :

```sh
for MODE in dedicated dedicated-pair shared-unsafe shared-pair-unsafe; do
  env LD_LIBRARY_PATH="$TRT/lib:/opt/cuda/lib64" "$OUT/probe" "$PLAN" "$INPUT" "$MODE" 10 \
    > "$OUT/$MODE.log" 2>&1
  RC=$?
  printf '%s\t%s\n' "$MODE" "$RC" >> "$OUT/returns.tsv"
  # Ne pas poursuivre en cas d'échec ; conserver le témoin et investiguer.
  test "$RC" -eq 0 || break
done
```

Pour 11.3 réelle : dossier neuf, recompiler avec `TRT=/home/ta2b/ajp-sdk/tensorrt`, `PLAN=/home/ta2b/.cache/kirari/engines/aji-v3-9fb3a961231f920e53677f716f24d3750be9ac521829fd268e450b72e203cc7f.engine`. Le probe accepte NCHW linéaire ou HWC8 contigus, mais l'entrée archivée est HWC8 : vérifier ce format et la taille physique sur le plan Release avant de lui passer l'entrée ; un autre format demande un pack correspondant, pas une comparaison entre formats déguisés. Ne pas interpréter une capture refusée comme une divergence numérique : conserver code d'erreur, mode et étape.

**Mesuré après l'audit, par le détenteur du verrou RTX :** compilations C++ Release réussies et huit exécutions à retour 0, sur les deux plans B1 ci-dessus avec le même fichier d'entrées (SHA-256 `c23c35b2…d1024`). Journaux et empreintes complets : `build/chantier-nvidia/lot2-trt-context-probe-113-20261128/` et `build/chantier-nvidia/lot2-trt-context-probe-115-20261128/`.

| Runtime | `dedicated` | `dedicated-pair` | `shared-unsafe` | `shared-pair-unsafe` |
|---|---:|---:|---:|---:|
| 11.3.0.99 | 210/210 | 120/120 | 210/210 | 120/120 |
| 11.5.0.63 | 210/210 | 120/120 | 210/210 | 120/120 |

Dans chaque case : contrôles de données/poison exacts sur dix tours, arène externe de 1 566 720 octets, **zéro stream auxiliaire**. Aucun défaut observé avec ces plans, ces bindings et ce déroulement ; ni les transitions aux/arène, ni les autres modèles, ni les graphes du lecteur n'ont été testés. Les deux reproductions non couvertes ne gagnent pas de garantie contractuelle grâce à ce résultat.

## Courbe du coût des capsules immuables, conforme uniquement

Le mode `cost` du même probe source conserve **un seul** `ICudaEngine`, une seule arène externe (un seul stream principal sérialise les réseaux, auxiliaires inclus), un contexte direct distinct et chaud, puis crée N = 1, 2, 4, 8 ou 16 couples `{contexte immuable, graphe}`. Chaque couple possède des E/S physiques distinctes et sa propre identité d'auxiliaires si le plan en dispose. Aucun setter et aucun `enqueueV3` n'est appelé sur ce contexte après sa capture. Les N couples restent en vie jusqu'à la fin des mesures ; pas de duplication de plan ou de workspace par contexte.

**Périmètre VRAM :** les E/S de tous les slots (N+1) sont réservées et touchées avant la référence `base_direct_chaud`. Les deux oracles directs finis et différents sont établis au même slot de contrôle. Ainsi `delta_base_octets` soustrait moteur, arène, E/S réservées et contexte direct, mais inclut les éventuelles allocations persistantes/lazy du nouveau contexte et de son graphe. `allocated_io`, `meta io=…` et les états setup gardent séparément la taille des buffers. Ce n'est pas le delta total d'une variante qui ajouterait elle-même les buffers à Kirari. `cudaMemGetInfo` voit toute la carte, pas seulement le processus, avec granularité et caching du runtime ; ce n'est pas un pic instantané ni la mémoire hôte. Faire les mesures dans des processus neufs, sans autre client GPU significatif. La différence avec `retired` peut révéler une réserve conservée par le runtime.

**Périmètre temporel :** une ligne `mem` par étape/capsule : création et arène/aux (hors moteur déjà chargé), binding, warm avec attente, capture + instanciation, première relance avec attente. Les lectures meminfo sont en dehors des intervalles chronométrés ; les dernières valeurs des phases `all_verified` et `all_replayed` sont les coûts persistants en régime. Avant les chronos chauds, chaque graphe seul doit écrire exactement son slot et laisser tout autre slot empoisonné, puis tous les graphes jouent A/B et B/A. Après les chronos, une dernière parité est exigée. Chronos `time` p50/p95/p99/max pour `submit_host` (l'appel de lancement, N × tours) et `batch_host_wait` (N lancements série + synchronisation, tours échantillons). Ce second chiffre n'est pas une latence GPU isolée. Les chronos froids figurant avant validation sont à rejeter si le statut final n'est pas OK.

**Stop :** N est volontairement borné à 16, tours entre 2 et 1 000. Réserve libre par défaut 1 Gio, budget additionnel après référence 1 Gio, ajustables explicitement en Mio. Préflight des allocations explicites, garde entre opérations et contrôle après les phases susceptibles d'allouer. Ces garde-fous sont des bornes **observées**, non un quota dur sur toutes les allocations internes du runtime ; une allocation interne peut échouer ou dépasser temporairement la limite avant le prochain échantillon. Code 3 et `status=limit` en cas de budget/réserve ; code 1 en cas de CUDA/TRT/parité/refus. Le drain RAII assure la fin des travaux avant destruction des graphes puis des contextes et tampons sur ces chemins ; aucun retry, ni chrono d'un mode `unsafe`. Ne pas modifier le budget pour masquer un dépassement. Le bilan est valable uniquement avec `status=ok` et exit 0.

Recompiler le probe depuis sa source actuelle dans un **nouveau** dossier d'archive par runtime avec la commande précédente, sans écraser les huit traces de correction. Exemple une fois le verrou GPU acquis :

```sh
for N in 1 2 4 8 16; do
  env LD_LIBRARY_PATH="$TRT/lib:/opt/cuda/lib64" "$OUT/probe" "$PLAN" "$INPUT" cost "$N" 100 1024 1024 \
    > "$OUT/cost-$N.log" 2>&1
  RC=$?
  printf '%s\t%s\n' "$N" "$RC" >> "$OUT/cost-returns.tsv"
  test "$RC" -eq 0 || break
done
```

Relever SHA plan/entrée/probe et versions, disponibilité initiale du GPU, température, les cinq `all_replayed` (delta base), coût marginal et coût par contexte ; répéter si bruit significatif (ordre inverse dans un nouvel espace d'archives, seulement si tous les N passent). Le budget de 1 Gio est un garde-fou de cette expérience, pas un seuil de promotion produit. Pour décider : comparer la somme bornée de contextes réellement nécessaires par moteur et leurs coûts de construction au minimum de marge libre mesuré en lecture de la chaîne visée. Une courbe faible sur B1 ne prouve pas celle de SPAN, GMFSS ou B0…B4 ni de 64 clés fusionnées ; si le coût ou le nombre de clés rend le budget total non viable, tester un pool limité + direct sur miss ou les bindings stables. Nul besoin de choisir le dimensionnement avant d'avoir les plateaux par modèle. **Ce mode de coût est préparé statiquement ; compilation et mesure à faire sous le verrou du propriétaire.**
### Coût conforme mesuré sur la RTX (même plan B1)

`lot2-trt-context-cost-{113,115}-20261128` : compilations C++20 `-Werror` réussies, 10 processus isolés (1/2/4/8/16 contextes, deux runtimes), tous exit0 et parité exacte. Mesure `cudaMemGetInfo` après synchronisation, depuis un témoin du **même processus** avec moteur, I/O N+1 préalloués/touchés, arène externe 1 566 720 octets et contexte direct chauffé. La mémoire I/O de 16+1 slots (51 048 960 octets) est **exclue** du delta additionnel ; les contextes et graphes n'en dupliquent pas la zone d'activation. L'allocateur et les autres clients peuvent arrondir/perturber le delta, un zéro mesuré ne signifie pas zéro allocation.

| Contextes | TRT 11.3 delta final | TRT 11.5 delta final |
|---:|---:|---:|
| 1 / 2 / 4 | 0 Mio mesuré | 0 Mio mesuré |
| 8 | 2,00 Mio | 2,00 Mio |
| 16 | 3,19 Mio (pic 4) | 4,00 Mio |

Pour 16, médianes de création/binding/warm/capture+instanciation/premier rejeu attendu : 82,4/0,9/181,6/74,1/114,3 µs en 11.3, 75,5/0,8/174,2/80,7/114,4 µs en 11.5. Submit hôte chaud p50 1,146 et 1,176 µs. Le premier processus 11.5 N=1 est manifestement perturbé par un délai de plusieurs ms, donc pas de comparaison de runtime à partir de ces séries ; le coût mémoire est une mesure locale et les chronos de création un repère à confirmer en chaîne. **La capsule immuable est raisonnable pour ce B1**, et le coût VRAM n'est pas un obstacle observé à 16 contextes. Ce n'est pas une borne par contexte pour un autre plan, aux non nuls, une recette TFix/DRBA ni une preuve que 64 clés × plusieurs moteurs tiendront. Prochain prototype doit créer hors capture, garder chaque contexte lié à sa graph/occurrence et retenir les ressources jusqu'au dernier rejeu terminé ; mesurer l'ensemble de la chaîne avant promotion.
