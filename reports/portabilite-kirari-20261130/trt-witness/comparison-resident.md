# Comparer les runtimes de graphe au périmètre résident

## Contrat commun et groupes distincts

Les trois blocs FP16 statiques NCHW sont ceux de `../fixtures.json` ; comparer uniquement sur SHA du modèle, des octets FP16 d'entrée et de l'oracle CPU FP32. La forme et la précision aux frontières sont des propriétés observables, pas des synonymes de la précision d'accumulation ou du layout interne.

| Runtime / route | Entrée/sortie device | Garde observée | Boundary résident actuelle / à préparer |
|---|---|---|---|
| TensorRT 11.5 b63 cold3/0 CHW | raw FP16 CHW linéaire vérifié | 3/3 finies, garde FP16 non définie | CUDA buffer persistent, enqueueV3/stream, un H2D/D2H hors séries ; 2 reformats internes CHW↔NHWC8 par modèle ; events CUDA optionnels |
| NCNN 20261020 FP32 | VkMat FP32, pack interne possible | 3/3 vert garde ORT FP32 | VkMat resident, upload et download séparés ; temps host record+submit+wait disponibles dans runner après garde |
| NCNN stockage FP16 / arith FP16 | VkMat 16 bits attestés, pack1/4 selon bloc | 6/6 finies, garde FP16 non définie | même dispositif et buffers, audit hors chrono ; arith options demandées ≠ preuve accumulateur de chaque shader |
| MNN 3.6.2 Vulkan Buffer FP32 | VkBuffer 32 bits CAFFE/NCHW réellement exposés | 3/3 garde FP32, dispatch instrumenté (31/10/47 commandes) | session batched, lib upstream non instrumentée, route vérifiée par la qualification jumelle ; ne prouve pas directement les dispatches du binaire chronométré |
| IREE 3.14 Ada Vulkan | HAL device-local raw FP16, async fence | 3/3 finies, garde FP16 non définie ; TFix/SPAN no-MMA variant séparée | async VM call + fence, un upload/download ; boucle résidente avec `resident_service.py` |
| Burn 0.22 WGPU/SPIR-V | Tensor f16 GPU, appareil exact RTX, sortie f16 | 3/3 finies, garde FP16 non définie | tensor upload une fois, forward puis device.sync, readback une fois ; pour mesure répéter depuis tensor device résident, cache tuning privé et chaud distinct |

Le FP32 NCNN/MNN qualifié ne peut pas être classé contre le FP16 TensorRT/Burn/IREE/NCNN comme qualité égale. La comparaison FP16 du stockage NCNN est distincte de l'arithmétique FP16 ; IREE no-MMA n'est pas le meilleur algorithme théorique, et Burn utilise son propre autotuning. Il ne faut pas confondre ces variantes.

## Caractérisation numérique existante, pas verdict

Max abs / RMSE contre **le même oracle FP32**. Le futur TensorRT raw FP16 ajoute le même p99 et l'arrondi de référence ; NCNN/MNN p99 doivent être calculés lors d'un rejeu si nécessaires. Les entrées sont synthétiques (pas des extraits anime réels).

| Candidat FP16 | TFix B2 | SPAN B4 | RIFE B4 |
|---|---:|---:|---:|
| NCNN storage | .007675 / .0005982 | .011204 / .0005585 | .078283 / .003407 |
| NCNN arithmetic | .021146 / .001617 | .016795 / .001023 | .116372 / .005770 |
| IREE Ada (no-MMA TFix/SPAN) | .008698 / .0005913 | .002843 / .00009664 | .022485 / .0009205 |
| Burn WGPU | .011576 / .0007959 | .003476 / .0001184 | .078548 / .002126 |
| TensorRT 11.5 CHW cold3/0 | .0197095 / .0013998 | .0110164 / .0004367 | .0674219 / .0027709 |

FP32 uniquement : NCNN max abs TFix/SPAN/RIFE 6,646e-6 / 3,219e-6 / 2,527e-5, MNN 4,470e-6 / 2,742e-6 / 2,193e-5 ; garde FP32 commune 0 hors seuil dans les six blocs. Ces valeurs ne servent pas de garde qualité FP16.

Sources locales : `../ncnn-mnn/logs/*.ncnn.vulkan.json`, `../ncnn-mnn/logs/*.mnn-vulkan.audit.json`, `../iree-burn/artifacts/*vulkan*quality*.json`. Pour IREE/Burn, vérifier aussi la cible exacte et le statut du candidat : RIFE cible générique est non finie et exclue du témoin résident.

## Protocole de performance à ouvrir après gardes

1. Fixer des seuils explicites par modèle et variantes de précision, avec référence indépendante et validation temporelle/visuelle ; avant tout temps, sorties finies, forme/strides et route GPU attestés. Pas de seuil modifié pour faire entrer un runtime. Les proches erreurs sur un bloc ne prouvent pas la qualité de la chaîne.
2. Périmètre A, **service GPU résident** : construire charger modèles et pipelines, warm-up, garder les poids et l'entrée device dans leur layout natif, allouer/réutiliser les ressources, puis une invocation réellement exécutée par répétition. Pas de téléchargement ni conversion hôte entre répétitions. Exclure création/compilation/autotuning/chargement poids et H2D/D2H explicites ; inclure réformes internes, allocs/gestion réellement nécessaires à chaque appel et dépendances GPU, sans cacher une mise en cache de sortie.
3. Rapporter deux séries séparées : (a) latence de service host monotone autour de l'appel résident jusqu'à la fence/stream/device.sync effectifs, disponible pour tous ; (b) GPU timestamps des dispatch si réellement instrumentés, p.ex. CUDA events TensorRT. **Ne pas mélanger** des événements CUDA bruts avec des mesures host IREE/NCNN/MNN/Burn. Pour Vulkan vérifier timestamp valid bits et période du périphérique ; mesurer sous labels d'instrumentation équivalente, sans profiler lors du verdict.
4. Périmètre B, **frontière compatible Kirari** : partir du même tampon NCHW FP16 du producteur et livrer la sortie dans le layout/precision explicitement exigé du consommateur. Compter les reformats pack1/4, HWC/CHW, casts FP16↔FP32, copies interop et sémaphores ; les performances resident natif n'établissent pas une chaîne sans copies. Pour FP32 MNN/NCNN, le coût de changement de précision est une variante séparée, non inclus accidentellement dans A.
5. Mesurer seul sur le GPU, au repos du bureau, deux verrous, états froid/chaud séparés, ABBA et p50/p95/p99 sur plusieurs séries, puissance/fréquences/température/VRAM et transferts attestés. Le builder cold3/0 TRT est un point de référence ; une comparaison d'optimum doit utiliser la meilleure variante raisonnablement optimisée de chaque runtime à qualité égale, avec règle d'arrêt et trace des tactiques. Pour les variantes FP16 aujourd'hui sans garde, seules caractérisations fonctionnelles, pas de classement.
6. Rejouer bloc + consommateur puis chaîne vidéo cadence réelle, présentation et PTS. Le but de Kirari est la fluidité artistique, pas le débit d'un microbanc isolé.

## Série courte descriptive préparée (30/11)

Autorisation distincte pour l'exploration sans seuil FP16 produit : elle permet une **mesure descriptive**, pas un classement ni une conclusion de fidélité. Les sorties sont toujours comparées à l'oracle commun, la garde FP32 demeure inchangée, et les reçus précédents de chaque variante fournissent une condition d'identité fonctionnelle. Chaque série contient trois warmups non mesurés, dix mesures de service host submit à complétion GPU, puis le transfert de retour. Les H2D/D2H sont hors série. Le poids, le graphe et les caches d'initialisation restent résidents ; les reformats propres au runtime font partie de l'appel. Estimation p95/p99 sur dix points = indicateur local, **pas quantile de production**.

| Mesure de service | Inclus | Timestamps GPU séparés |
|---|---|---|
| TensorRT | enqueueV3 + cudaStreamSynchronize, contexte persistent | 10 événements CUDA dans une seconde série, facultatifs |
| NCNN | création extracteur + enregistrement/extraction VkMat + submit_and_wait (audit en dehors) | non instrumenté |
| MNN Buffer | runSession + vkDeviceWaitIdle | non instrumenté |
| IREE | appel VM async + fence | non instrumenté |
| Burn WGPU | forward + device.sync, host build dev | non instrumenté |

Le service NCNN inclut effectivement un nouvel extracteur pour forcer un nouveau calcul ; il ne conserve pas un résultat caché d'extracteur. Le build MNN upstream non instrumenté est le même source/config Buffer officiel (SHA lib d4d10820664264354162b54745382e204cfaf2356e7804c9afade47bc394a223). Son jumeau d'audit (SHA 49c4a7d56ecdabf69c61c9a5156d8a5e752580dab15e917e23a3d4eba07f659a) montre l'absence de CPU/bridge et les VkBuffer FP32 sur ces trois graphes. Vérification avant la série du reçu exact (SHA modèle, entrée, oracle, import, dispositif) et après des formats/tailles/backend/driver du timed build, sans prétendre avoir audité chaque exécution de ce dernier. La lib upstream et le runner ont GNU_STACK RW, la roue MNN upstream RWE précédemment refusée n'est pas utilisée. MNN FP16 n'est pas encore une ligne disponible. Burn est compilé en profil dev côté host, donc ses temps sont diagnostics, pas représentatifs d'une version Release.

Rejeu **uniquement pendant une réservation GPU** (chaque commande prend les deux verrous, pas de seconde enveloppe flock) :

```bash
p=reports/portabilite-kirari-20261130
py=/home/ta2b/.local/share/kirari-modelopt/venv/bin/python
nrunner=/tmp/kirari-ncnn-mnn.2OnqRB/ncnn_vulkan-service
mroot=/dev/shm/kirari-mnn-source.1KvvnM
trunner=/tmp/kirari-portable-trt.FsaJf5/trt_f16_runner-service
scratch=/dev/shm/kirari-portable-trt.Bhl6YL
for stem in tfix span rife; do
  for prec in fp32 fp16-storage fp16-arithmetic; do
    bash "$p/ncnn-mnn/resident-service.sh" --authorized-gpu ncnn "$stem" "$prec" "$nrunner"
  done
  bash "$p/ncnn-mnn/resident-service.sh" --authorized-gpu mnn "$stem" fp32 \
    "$mroot/mnn_vulkan_timing" "$mroot/attested-buffer/libMNN.so"
done
for id in temporalfix-b2 span-c64-b4 rife425-b4; do
  "$py" -B "$p/trt-witness/trt_probe.py" qualify --authorized-gpu "$id" --scratch "$scratch" \
    --runner "$trunner" --diagnostic-timing --service-reps 10 --warmups 3 --events-reps 10 \
    --previous "$p/trt-witness/logs/${scratch##*/}.$id.qualification.json"
done
for id in temporalfix span rife; do
  "$py" -B "$p/iree-burn/resident_service.py" --case "$id" --backend iree \
    --out "$p/iree-burn/artifacts/$id.iree.service.json" --local-authorized
  "$py" -B "$p/iree-burn/resident_service.py" --case "$id" --backend burn \
    --binary /dev/shm/kirari-burn-SgNWiz/target/debug/resident_service \
    --out "$p/iree-burn/artifacts/$id.burn.service.json" --local-authorized
done
```

Les commandes ont été préparées, les trois runners NCNN/MNN/TRT compilés avec `-O2 -Werror`, les tests de receipts CPU sont verts. Aucun temps inter-runtime comparable n'est revendiqué à cette étape, et la série courte ne remplace pas le futur protocole ABBA à qualité égale.

Pilote unique : `service_matrix.py --plan --include-ncnn-arithmetic` liste, **sans GPU**, l'ordre de 21 couples uniques. Sans ce dernier flag, 18 couples (NCNN arithmétique laissé hors première série). Les trois modèles alternent, les familles tournent indépendamment ; ce n'est pas un ABBA répété. Pour la série autorisée : `service_matrix.py --authorized-gpu --start-index 0 --max-cells 6 --out /chemin/absolu/trt-witness/logs/resident-series-a-0-5.jsonl` ; tranches suivantes 6 puis 12, aucun retour aux cellules déjà tentées. Il refuse toute collision de reçus, vérifie les cinq binaires/libs épinglés, enregistre la télémétrie nvidia-smi avant et après chaque cellule, conserve les erreurs sans reroll, normalise les unités en ms et continue les couples distincts. Une garde refusée ôte le temps de cette cellule de la matrice. Une panne de télémétrie arrête toute campagne, faute de témoin d'identité ; une série interrompue reste partielle.

### Première tranche 0–5 exécutée (RTX 4070 Ti, pilote 620.70.06)

Reçu brut `logs/resident-series-a-0-5.jsonl`. Bureau actif (3–32 % utilisation aux instantanés hors cellules), 38–46 °C ; **diagnostic uniquement**, pas de classement. p50/p95/p99 en ms, pour les seules sorties dont le contrat est passé.

| Fixture | Variante | p50 / p95 / p99 ou rejet |
|---|---|---|
| TFix | NCNN FP32 | GPU exécuté, reçu rejeté ensuite par contrôle du schéma v0 (champs bits absents dans reçu historique), pas un défaut qualité ; reprise schema-v2 distincte plus bas |
| SPAN | MNN FP32 | rejet : sortie brute du nouveau binaire différente entre contrôle unitaire et série répétée (sans preuve d'écart numérique à ce stade) ; aucun temps retenu |
| RIFE | NCNN stockage FP16 | 0,679 / 0,952 / 1,019 |
| RIFE | Burn FP16 | refus en préflight avant calcul : fichier descriptif absent dans manifest de génération |
| SPAN | IREE FP16 no-MMA | 69,243 / 74,243 / 75,733 |
| TFix | TensorRT FP16 | 0,309 / 0,518 / 0,645 ; deuxième série événements CUDA 0,304 / 0,316 / 0,319 |

Les trois refus sont des résultats de la campagne, non des verdicts de performance ou de portabilité. NCNN FP32 v0 atteste bien les octets logiques ; le runner actuel contrôle aussi les bits scalaires. En MNN, la répétition sans copie ne peut pas être considérée valide tant que la cause du changement de sortie n'est pas comprise ; ajouter aux prochains rejets les métriques des deux sorties contre l'oracle, sans assouplir la règle d'identité. Les trois essais suivants des autres familles restent distincts.

### Deuxième tranche 6–11 exécutée

Reçu `logs/resident-series-a-6-11.jsonl`. Contrôle Burn RIFE du pilote principal après réparation du préflight de manifest, reçu distinct `../iree-burn/artifacts/rife.burn.service-v2.json` : p50 11,259 / p95 12,267 ms ; la première tentative de préflight reste archivée.

| Fixture | Variante | p50 / p95 / p99 ou rejet |
|---|---|---|
| TFix | MNN FP32 | rejet : max abs 4,47e-6 → 1778,329 ; RMSE 4,85e-7 → 212,108, 89 760 / 89 760 hors garde après répétitions |
| SPAN | NCNN stockage FP16 | 8,361 / 9,234 / 9,242 |
| RIFE | NCNN FP32 | 1,264 / 1,396 / 1,421 |
| RIFE | TensorRT FP16 | 1,765 / 2,187 / 2,190 ; GPU events séparés 0,544 / 0,578 / 0,578 |
| SPAN | Burn FP16 | 10,818 / 12,378 / 12,853 |
| TFix | IREE FP16 no-MMA | 2,385 / 2,765 / 2,798 |

MNN : anomalie matérielle de **répétition d'une entrée interne supposée immuable**, pas une petite différence d'accumulation ni une raison d'abaisser la garde. Le code amont offre une explication plausible : `Pipeline.cpp::_needRelease` permet de relâcher un INPUT lorsque son compteur tombe à zéro et que `Session_Input_Inside` est actif ; `_releaseTensor` met son objet mémoire à null. `VulkanBackend.cpp::VulkanMemRelease::~VulkanMemRelease` appelle l'allocateur, et `EagerBufferAllocator::free` réadmet la tranche dans la freelist même si son allocation initiale avait demandé DYNAMIC_SEPERATE. La région peut donc être recyclée par une activation ultérieure du graphe. La qualification unitaire avec nouvelle entrée reste valide ; un VkBuffer exposé ne garantit pas sa persistance à travers des exécutions.

Une sonde séparée `../ncnn-mnn/diagnose-mnn-residence.sh` est compilée CPU-only : deux calls sans chrono, readback avant puis après chaque run, FNV-1a des données et nombre de valeurs modifiées, comparaison plage d'offset/alias endpoints. Pas encore exécutée ; une éventuelle variante `Session_Input_User` / buffer Vulkan externe, ou réinitialisation D2D comptée au coût réel, nécessiterait une nouvelle route et qualification. **Ne pas** présumer que `Tensor::setDevicePtr(rawVkBuffer,...)` fournit cet import : l'implémentation MNN écrit seulement `mBuffer.device`, que le backend Buffer convertit ensuite en pointeur vers son type interne `VulkanBuffer`. L'API `getDeviceInfo` est bien un export observé, mais pas la réciproque d'import. Aucun changement de la source amont proposé à ce stade.

### Troisième tranche 12–17 exécutée par le pilote principal

Reçu `logs/resident-series-a-12-17.jsonl`, cinq séries retenues, une vraie erreur MNN.

| Fixture | Variante | p50 / p95 / p99 ou rejet |
|---|---|---|
| TFix | NCNN stockage FP16 | 0,430 / 0,595 / 0,643 |
| SPAN | NCNN FP32 | 17,619 / 19,914 / 20,667 |
| RIFE | MNN FP32 | rejet : max abs 2,19e-5 → 749 580, RMSE 9,36e-7 → 63 661,62 ; 3 194 879/3 194 880 hors garde |
| RIFE | IREE FP16 Ada | 5,095 / 5,282 / 5,284 |
| SPAN | TensorRT FP16 | 7,919 / 10,679 / 10,879 ; GPU events séparés 6,860 / 9,049 / 9,075 |
| TFix | Burn FP16 | 7,380 / 7,682 / 7,758 |

**Matrice primaire complète 18 cellules tentées** ; 13 résultats du premier passage retenus, plus Burn RIFE v2 (correction de manifest avant GPU) et NCNN TFix FP32 schema-v2 (reprise distincte d'une erreur de schéma de contrôle, garde d'origine préservée), soit 15/18. Reçu NCNN `../ncnn-mnn/logs/tfix.ncnn.fp32.service-diagnostic-schema-v2.json`, p50/p95/p99 0,501/0,504/0,505 ms, max abs 6,646e-6 et RMSE 4,184e-7. MNN a échoué aux trois répétitions sans reset. La qualité unitaire MNN reste valide ; ce sont les répétitions sur entrée interne supposée immuable qui sont invalides.

| Route (frontière native, service host p50 ms) | TFix | SPAN | RIFE |
|---|---:|---:|---:|
| NCNN FP32 (TFix schema-v2) | 0,501 | 17,619 | 1,264 |
| NCNN FP16 stockage | 0,430 | 8,361 | 0,679 |
| NCNN FP16 arithmétique (série distincte) | 0,463 | 8,390 | 0,667 |
| MNN FP32 | rejet | rejet | rejet |
| MNN FP32 + reset D2D (série distincte) | 7,969 | 1107,830 | 22,951 |
| TensorRT FP16 | 0,309 | 7,919 | 1,765 |
| IREE FP16 | 2,385 | 69,243 | 5,095 |
| Burn FP16 (host dev) | 7,380 | 10,818 | 11,259 |
| Vulkan Kirari FP16 générique (témoin indépendant) | 0,321 | 9,104 | 0,382 |

Ces nombres sont descriptifs : pas de garde FP16 vidéo commune, ni ABBA ni bureau inactif ni frontière interop Kirari. NCNN stockage et arithmétique, IREE Ada/no-MMA, TRT CHW et Burn WGPU sont des variantes distinctes. Une comparaison véritable doit inclure les coûts de layout, copies et sémaphores, qualifiés sur les vrais consommateurs.

Témoin Vulkan Kirari générique réel, même trois fixtures FP16, sans autotune, rapport `../slang-cubecl/graph-vulkan/gpu-fixed-service-20261130/` (le TemporalFix entier n'est pas actuellement une route produit). p50/p95/p99 : TFix .321/.382/.419, SPAN 9.104/10.816/11.599, RIFE .382/.586/.702 ms. Max/RMS/p99 abs : TFix .006269/.0005177/.001539, SPAN .002144/.00008155/.0002792, RIFE .019178/.0009070/.004634. Ce témoin est compétitif dans le service local ; l'intérêt d'un moteur externe doit aussi se démontrer par capacité d'import et maintenance, sans payer une refonte d'interop ou dégrader la qualité. Aucune généralisation à d'autres cartes ni verdict de production.

**Cause MNN confirmée par une sonde indépendante** du pilote principal, `../ncnn-mnn/logs/tfix.mnn.residence-input-diagnostic.stderr`, exit 0 : le backing VkBuffer d'entrée et de sortie est le même et les ranges se chevauchent. Après upload, 0 valeur d'entrée changée ; après chaque run 1 et 2, 1 952 624 éléments changés, mêmes adresse/plage, hash FNV `c01cb99450fa8ebe → 74b4c0e6dc774ae6 → 773446a55c352bf1`. C'est précisément une réutilisation de la zone d'entrée interne, non une preuve que le moteur ne sait pas traiter des entrées renouvelées. Une variante D2D de remise à neuf de l'entrée (copie comptée, pas de CPU roundtrip) ou une entrée session utilisateur réellement persistante doit être qualifiée séparément.

**Correction MNN D2D qualifiée** : 3/3 audits répétés et 3/3 séries, mêmes garde FP32 et métrique que contrôle unitaire ; sortie brute identique avant/après chronos. Une H2D, snapshot device-local, restauration D2D avant chaque passage et D2H final, 3 warmups + 10 mesures. Le p50/p95/p99 inclut reset et calcul : TFix 7,969/14,156/15,212 ms ; SPAN 1107,830/1190,975/1197,235 ; RIFE 22,951/32,082/34,167. Audit 62/20/94 commandes (2×31/10/47), CPU/bridge 0. La copie D2D n'est pas gratuite ; la voie Buffer FP32 actuelle ne répond pas au temps réel SPAN, mais ne condamne pas les autres modes MNN. [Détails, coût et limites FP16](../ncnn-mnn/mnn-d2d-reset.md).

L'arithmétique FP16 NCNN a été exécutée comme **campagne distincte** 3/3, reçu `logs/resident-series-arithmetic.jsonl`. p50/p95/p99 : TFix 0,463/0,522/0,529 ; SPAN 8,390/8,835/8,944 ; RIFE 0,667/0,774/0,786 ms. Face au stockage seul, aucun gain clair à ce protocole court, tandis que les max abs à l'oracle augmentent (TFix .021146, SPAN .016795, RIFE .116372). Une préférence **à confirmer** pour le stockage FP16 est raisonnable pour les prochains tests ; absence de verdict vidéo ou de gain significatif démontré par 10 points sous bureau actif.

Contrats d'intégration distincts : [NCNN](../ncnn-mnn/interop-kirari.md) et [IREE/Burn](../iree-burn/interop-kirari.md), preuve CPU/source seulement, aucun résultat zéro-copy ou débit vidéo promis. Synthèse de décision conditionnelle : [portes avant lecture](decision-before-playback.md).
