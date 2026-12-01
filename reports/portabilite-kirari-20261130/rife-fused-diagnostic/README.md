# RIFE Vulkan fusionné RC11 — état causal, 30/11/2026

**Ne pas réactiver le moteur** : ce diagnostic a été effectué sur CPU à partir des octets du banc réel du 29/11 et du code de `rc115-stack-only-candidate`. Un binaire test a été construit, non exécuté. L'emplacement précis de la corruption côté GPU reste à discriminer.

## Fait nouveau : corruption régulière du premier canal

Les deux sorties RIFE4.25 historiques, calibration et anime, contiennent exactement **92 160 valeurs FP16 consécutives** du plan R égales au pas de grille vertical `0.005222320556640625` (`0x1d59`). Il s'agit des 144 premières lignes × 640, soit **184 320 octets** ; la valeur est identique aux 245 760 éléments du plan 10 des entrées correspondantes. Au premier élément suivant, le plan R recommence à décrire l'image. Aucune comparaison moyenne ne révèle aussi précisément cette anomalie.

| Paire réelle 384×640 | PSNR archive Vulkan fused vs ORT FP32 | RMS R / G / B |
|---|---:|---|
| 4.25 calibration | 9,9186 dB | .552770 / .007646 / .007863 |
| 4.25 anime | 19,1106 dB | .189660 / .017764 / .023005 |

Les deux autres canaux ne présentent pas cette corruption large. Le motif stress 4.25, dont l'ordre de traitement et les allocations diffèrent, n'a pas ce préfixe constant. Le signal large ressemble à des octets provenant du mauvais tampon, ou à des octets non écrits/visibles lors d'une copie. Il n'implique pas à lui seul un alias entre les deux allocations GPU.

## Contrôle indépendant des frontières sur CPU

`stage_oracle.py` expose les tenseurs internes du graphe whole FP32 promu, sans toucher aux fichiers originaux. Les pièces F16 véritables du manifeste fusion3 (`encode`, B0…B4) sont promues exactement en FP32 en mémoire ; ORT CPU uniquement, optimisations de graphe désactivées, 2 threads. Le banc reprend les entrées archivées (FP16 exactement représentées en FP32). Les empreintes SHA-256 des entrées/whole/manifestes pièces et sorties historiques sont dans les JSON.

Chaque bloc est comparé isolément sur **son entrée whole** : l'encodeur A/B et tous les blocs B0…B4 sont bit-exacts en FP32 pour les deux scènes testées. Pas de conjecture sur l'agencement des sorties : la DepthToSpace originale est reconstruite CRD, index `4*c+2*(y&1)+(x&1)`. B0 utilise les 15 plans, les suivants 28. Le flot en pixels est accumulé après Resize ×d et multiplication d ; réduction centrée quatre taps, warp align_corners avec padding bord. Le masque final est la sigmoïde du canal 4. La chaîne CPU est évaluée sous trois variantes :

- `float32-onnx-grid` : exacte grille normalisée donnée par les plans 7–10 de l'entrée v1 ; valide le découpage et le contrat mathématique glue. La grille historique elle-même a été quantifiée FP16.
- `float32` : pixel_tap de la colle GLSL, sans passer par la grille quantifiée ; modification intentionnelle de la coordonnée de warp.
- `half-boundary` : calcul convolution ONNX toujours FP32, mais stockage FP16 aux interfaces et arrondis au niveau des opérations de colle ; diagnostic de la quantification de frontières **pas** simulation du lowering/cooperative matrix FP16 du backend.

| Modèle/scène | Whole-grid CPU | Pixel-tap CPU | Pixel-tap + frontières FP16 | Vulkan historique |
|---|---:|---:|---:|---:|
| RIFE4.25 calibration | 144,76 dB | 53,84 dB | 53,80 dB | 9,92 dB |
| RIFE4.25 anime | 148,55 dB | 72,07 dB | 71,72 dB | 19,11 dB |
| RIFE4.22 lite calibration | non relancé v3 | 53,17 dB | 53,14 dB | 53,16 dB |

Pour 4.25, la variante whole-grid donne RMS image 5,78e−8 et 3,74e−8, RMS teacher-forced de toutes les colles B1…B4 ≤1,11e−7. Les erreurs de `float32` apparaissent dès B1 parce que la colle fait volontairement la projection `pixel+flow` plutôt que le retour de grille quantifiée. Le B4 amplifie parfois l'écart de masque, sans reproduire la corruption rectangulaire. Ces résultats valident la cohérence mathématique du découpage, pas l'implémentation matérielle Vulkan.

Les reçus v3 `rife425-{calibration,anime}-v3.json` incluent cette variante et la signature de corruption. Les v1/v2 restent historiques ; `rife422-calibration.json` couvre le contrôle 4.22.

## Frontière suspecte : copie/lecture et tampon, avant de changer le moteur

Dans le candidat exact :

- `tests/unit/vk_backend/backend_rig.cpp:52–60,99–105` : `read_tensor` crée un tampon `Readback` non initialisé, attend la timeline backend, puis appelle `run_once(vkCmdCopyBuffer)` **sans** barrière explicite transfer-write → host-read. L'helper d'upload des tests n'a pas non plus les barrières explicites.
- `src/gpu/vulkan/compute/buffer.cpp:121–141` : le helper `download` normal ajoute ALL_COMMANDS-write → TRANSFER-read et TRANSFER-write → HOST-read. `memory.cpp` exige HOST_VISIBLE|HOST_COHERENT pour Readback et Upload : pas d'invalidation/flush de mémoire non cohérente. `Recorder::finish` (recording.cpp:304–312) publie normalement les écritures des noyaux et transferts avant les consommations GPU/hôte, mais la copie raw du helper test n'est pas un Recorder.
- `VkContext::run_once` vide les soumissions et attend une timeline propre ; le `read_tensor` ne confond pas volontairement les offsets. Une attente ne constitue pas la même garantie explicite de disponibilité hôte que la barrière du helper `download`. **La cause readback est plausible, pas prouvée.** À défaut, un problème de durée de vie/alias ou une écriture partielle doit être localisé dans le moteur avec les vrais octets des étages.
- La voie lecteur n'est pas le `read_tensor` des tests : `UpscaleStage::interpolate_image` (`src/app/play/upscale_motion.cpp:63–68`) enfile le moteur puis `rife_crop` GPU→GPU. Le `VulkanKernelOps::rife_crop` (`kernel_ops.cpp:196…`) et `write_ring` (`kernel_ring.cpp:90…`) sont enregistrés et soumis à la queue ; les barrières Recorder et la timeline du ring sont présentes. Un readback erroné dans le test ne prouve donc pas une corruption de lecture réelle. Inversement, si le tampon GPU lui-même est corrompu, le lecteur peut transmettre le défaut. `VulkanBackend::capabilities` (321) garde RIFE fused seulement `rife_fused_for_tests`.

Autre écart **réel mais indépendant** : `net_build.cpp:29–35` protège par FP32 avant fusion de poids uniquement un graphe entier `rife_*` à 7/11 plans. Les morceaux générés dans `vulkan_rife_fused.cpp:49–63`, entrées 3/15/28, échappent tous à cette promotion. Le banc historique de fold Conv×beta montre environ 54 dB quand poids et biais reçoivent un arrondi F16 supplémentaire. Cela justifie une variante explicite de précision (et un nouveau cache) si la sonde moteur l'incrimine, mais ne justifie pas le préfixe constant de 184 320 octets ni un patch de production anticipé.

Audit B0/B4 des interfaces : `ir/pass_layout.cpp:17–24` ne permet Nhwc16 qu'aux activations internes, jamais sorties graph ; `ir/import.cpp:91` marque explicitement les entrées `TensorKind::Input`. L'entrée externe reste NCHW malgré les conversions internes. `NetEngine::recording` contrôle les octets stockage ; `same_view` identifie tampon + offset + taille. Le scratch 4.25 a 30 912 000 octets, ses plages sont adjacentes et disjointes (offsets en octets, tous multiples 256) :

| Vue | NCHW (N=1) | Début | Fin exclue |
|---|---|---:|---:|
| Encode | 8×384×640 | 0 | 3 932 160 |
| X0 | 15×48×80 | 3 932 160 | 4 047 360 |
| Y0 | 52×24×40 | 4 047 360 | 4 147 200 |
| X1 | 28×48×80 | 4 147 200 | 4 362 240 |
| Y1 | 52×24×40 | 4 362 240 | 4 462 080 |
| X2 | 28×96×160 | 4 462 080 | 5 322 240 |
| Y2 | 52×48×80 | 5 322 240 | 5 721 600 |
| X3 | 28×192×320 | 5 721 600 | 9 162 240 |
| Y3 | 52×96×160 | 9 162 240 | 10 759 680 |
| X4 | 28×384×640 | 10 759 680 | 24 522 240 |
| Y4 | 52×192×320 | 24 522 240 | 30 912 000 |

Le préfixe de 184 320 octets de l'image corrompue ne correspond à aucune de ces tailles. Le même scratch ne suffit pas à prouver la sûreté d'une allocation effective ; ces limites calculées écartent seulement une simple confusion de layout HWC8/NHWC16 ou de taille de plage dans le plan.

## Sonde test unique, prête sur CPU, lancement réservé

`stage_probe.inc` est une extension test uniquement. `syntax_probe.py` crée dans `/dev/shm` un wrapper de la TU exacte `rife_fused_chain_test.cpp` et un header temporaire avec un accesseur non-virtuel test aux vues scratch ; aucun fichier candidat/production modifié. Syntax-only C++23 : réussi. L'option `--binary` compile seulement cette TU et relie les objets statiques existants dont les sources critiques (rife_fused_engine.cpp, net_build.cpp, queue.cpp, memory.cpp, backend_rig.cpp, test chain) correspondent octet à octet au candidat. Ajout non-virtuel sans changement de taille/vtable ; cette liaison ciblée de test n'est pas un build produit et ne certifie pas une ABI destinée à la distribution.

```sh
python -B reports/portabilite-kirari-20261130/rife-fused-diagnostic/syntax_probe.py
python -B reports/portabilite-kirari-20261130/rife-fused-diagnostic/syntax_probe.py \
  --binary /dev/shm/kirari-rife-stage-probe
```

Binaire déjà lié, non exécuté, SHA-256 `1d1538ad03a0a7a8ea973b802dbfc0a90d90121f2f4b8190bbc138cf626850fd`. Vérifier avant usage. Le test crée un backend limité à l'expérience et reconstruit les pièces exactes sur scratch RAM. Découpe dérivée à partir du modèle `KIRARI_RIFE_MODEL_DIR`, dimensions h384/w640. Il vérifie l'entrée pré-remplie comme le lecteur, la lecture legacy, la double lecture avec allocations distinctes remplies A5 et 5A, barrières explicites HOST/TRANSFER, et l'attente hôte. Le résultat des deux lectures robustes doit être identique octet à octet ; en cas de divergence, test rouge et aucune inférence. La vraie sortie du moteur est sentinellée avant **un** enqueue froid. La lecture legacy est faite en premier après l'enqueue, puis la lecture double. L'entrée robuste après exécution et les 11 vues NCHW scratch distinctes (encode, X0/Y0…X4/Y4) sont enregistrées en FP16 brut. Aucun chronométrage. Le cap brut des dumps est <50 Mio, caches des pièces à surveiller ; espace RAM >100 Mio recommandé, aucun gros dump sur disque actuel.

**État d'autorisation** : la demande d'exécution matérielle, après une réservation parent, a été rejetée explicitement par l'auto-review car la consigne du chantier était « diagnostic sans GPU ». Aucun processus GPU de cette sonde n'a été démarré et aucune nouvelle capture n'existe. Le créneau a été rendu sans tentative de contournement. Il faut une autorisation explicite du propriétaire pour la sonde GPU elle-même avant un nouveau lancement.

Le placement mémoire est légèrement différent du banc historique (uploads contrôlés, mémoire sentinelle). Une non-reproduction seule ne suffit pas à exclure un défaut d'alias sensible à ce placement. Il faut comparer les deux lectures du **même** tampon et les frontières dès qu'une corruption se reproduit. Si la double lecture est rouge, corriger/qualifier d'abord la métrologie ; si les deux sont identiques mais le GPU dévie, `stage_oracle.py --gpu-dump` compare chaque entrée et sortie aux étapes teacher-forced sur les véritables buffers GPU précédents. Le script refuse d'attribuer les écarts lorsque l'entrée robuste n'est pas identique à l'archive.

Après autorisation et acquisition des deux verrous habituels uniquement :

```sh
# dossier /dev/shm neuf, pas de réutilisation de sortie ou cache
mkdir /dev/shm/kirari-rife-stage
sha256sum /dev/shm/kirari-rife-stage-probe
timeout 180 /dev/shm/kirari-rife-stage-probe '[.rife_stage_diag]'
```

Analyse CPU ensuite, indépendamment des verrous GPU :

```sh
/home/ta2b/.local/share/kirari-modelopt/venv/bin/python -B \
  reports/portabilite-kirari-20261130/rife-fused-diagnostic/stage_oracle.py \
  --scene calibration --gpu-dump /dev/shm/kirari-rife-stage \
  --out reports/portabilite-kirari-20261130/rife-fused-diagnostic/rife425-calibration-stage-gpu.json
```

Règle d'interprétation : distinguer successivement corruption à l'entrée, staging readback, encodeur, première colle X_k, première pièce Y_k, finition. Comparer séparément flow/masque et l'image ; ne pas imposer une garde d'image unique sur le flot de petite amplitude. En cas de sortie corrigée, reproduire à nouveau la paire anime et stress dans une autre expérience planifiée, puis seulement la chaîne réelle crop/ring et lecture. RIFE fused Vulkan reste désactivé tant que cette qualification n'est pas complète.

### Critères d'interprétation pré-capture (pas une promotion)

1. Intégrité des deux lectures robustes et immutabilité de l'entrée : **zéro octet différent**. Une lecture legacy différente mais lecture robuste compatible avec l'oracle prouve un défaut de métrologie dans ce passage, pas automatiquement le défaut historique entier.
2. Toute valeur non finie est signal d'arrêt de la qualification numérique. L'analyse conserve les métriques des frontières finies et n'évalue pas une colle dépendant de données non finies.
3. `glue_teacher` réutilise les véritables encodages et Y_j GPU précédents, avec les mêmes arrondis frontières/warp et grille pixel. On attend de l'ordre de l'arrondi FP16 (B0 particulièrement simple) et l'écart par ULP est affiché : `exact`, `max_ulp`, `gt2ulp`. Une vaste zone dépassant 2 ULP ou un préfixe constant suspect localise la colle à étudier. Ce seuil sert de **détecteur diagnostique**, pas d'acceptation universelle sur les pixels proches de zéro.
4. `piece_teacher` réutilise le vrai X_k GPU mais calcule le réseau FP32 ORT puis stockage FP16. Pour la paire calibration, le coût théorique des seules frontières aux pièces, sur whole X_k, était RMS B0=1,83e−5, B1=4,65e−5, B2=3,29e−5, B3=4,01e−5, B4=3,58e−4. Ce sont des références descriptives ; les poids folded et activations FP16 du backend réel peuvent changer ces valeurs. Un gros écart en Y_k avec X_k correct incrimine la pièce plutôt que la colle ; ne pas baisser une garde pour le faire passer.
5. `finish_teacher` reconstitue l'image, le flot et le masque depuis X4/Y4 réellement lus. Le test en sortie image ne dispose pas de flot/masque GPU indépendants ; leurs plages calculées sont seulement diagnostiques. Si les données avant finish sont cohérentes et image robuste diverge de la teacher, examiner finish, écritures de sortie et lecteur de sortie. Si le défaut 29/11 ne se reproduit pas, une seule paire réussie ne clôt pas l'incident.

## 30/11, 17:19 — arrêt de la première construction, pas de capture

Le propriétaire a explicitement autorisé cette expérience matérielle. La sonde identique a été lancée sous les deux verrous, RTX 4070 Ti `734b8f77…`, pilote 620.70.06. Elle termine exit **124** au délai pré-déclaré 180 s ; le compte Catch montre cinq assertions réussies, SIGTERM pendant `backend.build`, avant load/enqueue. Journal conservé `stage-gpu-v1.log`. Les seize sorties FP16 du contrat sont **toutes absentes**. Aucune analyse `stage_oracle.py --gpu-dump` n'a été lancée, aucun résultat de qualité ni cause attribuée à ce stade.

Inspection CPU uniquement `stage-gpu-v1-cache-cpu.json` : 6/6 dérivés et manifeste sont identiques octet à octet aux historiques, cinq caches Vulkan finaux présents (encodeur, B0, B1, B2, B3), format 10, lowering 12, FP16, même device key `10de:2782:NVIDIA:620.70.06:9b118180`. Les cinq en-têtes modèle/SHA, checksum FNV de corps terminal et SHA-256 complets sont attestés. Aucun fichier temporaire partiel. `autotune.tsv` comprend 31 décisions, toutes de ces cinq rôles, aucune B4. Les dates cumulées depuis la création du device sont 10,61 / 43,14 / 80,92 / 112,52 / 149,36 s ; B4 n'a disposé que d'environ 30,6 s avant SIGTERM. Ces chiffres sont des dates d'écriture diagnostiques, pas des chronos de noyaux.

Le code RC11 `vulkan_rife_fused.cpp:44–66` construit les morceaux séquentiellement et `vulkan_backend.cpp:358–364` réutilise un fichier final validé par son parseur et `check_artifact` avant tout autotune. La publication est atomique à `:380`, après build et garde réseau. Une **unique continuation mécanique**, sur ce même scratch (33 Mio), même binaire et matériel, est donc justifiée si le propriétaire/coordinateur la réserve : il reste B4, puis load et première capture. Pré-déclarer `timeout 240` pour terminer ce reste, vérifier les cinq SHA avant et après, ne supprimer/corriger aucune pièce, arrêter définitivement sur deuxième timeout ou erreur. Ce n'est pas un reroll qualité puisque aucun enqueue précédent n'a eu lieu ; ne pas présenter cette expérience comme une comparaison cold-cache. Aucun nouveau GPU n'a été exécuté par l'agent inspecteur CPU.

## Première capture réelle et comparaison CPU — 17:26

La continuation autorisée s'est terminée exit0, `stage-gpu-resume-v2.log` : 160 assertions, un seul cas, une seule exécution de la paire. Les cinq anciens `.ajpvk` ont leurs SHA exacts, six artefacts au total ; toutes les 16 tailles de dumps FP16 sont correctes. Le test et le contrôle CPU confirment les trois lectures input/legacy/après bit-identiques et l'entrée identique à l'archive ; la sortie legacy et les deux lectures robustes sur le même tampon sont bit-identiques. Toutes les valeurs des étapes sont finies. Pas de couche de validation Vulkan disponible ; l'identité des octets n'est pas une validation API exhaustive.

Sortie RIFE réel 4.25 calibration : **53,8299 dB** vs whole ORT FP32, max `.039930`, RMS `.00203473`. **Rouge** au seuil historique ≥55 dB contre référence indépendante (`tests/unit/vk_backend/rife_fused_chain_test.cpp:136–138`), inchangé. Aucun des 92 160 éléments du préfixe rouge historique ne porte la valeur constante de pas vertical cette fois. On a un nouveau passage fonctionnel sans reproduction de cette corruption, pas la preuve de la cause ou sa correction : l'ancien test n'utilisait pas l'autotuner, ici les pièces ont toutes passé le build/gate normal, et la disposition mémoire diffère. Ne pas réactiver le moteur.

Teacher-forced réel `rife425-calibration-stage-gpu.json` :

| Frontière | RMS vs CPU FP32 + stockage half, entrée GPU réelle | Max |
|---|---:|---:|
| Encode | .0002111 | .003906 |
| X0 / Y0 | 0 / .0001338 | 0 / .002075 |
| X1 / Y1 | .0000540 / .0002438 | .000488 / .004883 |
| X2 / Y2 | .0000535 / .0001367 | .000488 / .001953 |
| X3 / Y3 | .0000537 / .0001576 | .000977 / .002563 |
| X4 / Y4 | .00000758 / .0024206 | .000977 / .111328 |
| Finish image | .0001793 (74,93 dB) | .000977 (≤2 ULP partout) |

Les X sont fidèles au contrat pixel-tap et stockage de la colle GPU ; X0 est bit-exact sous son encodeur réel. Première petite divergence numérique : encodeur, puis B0. Première divergence géométrique systématique vis-à-vis du graphe whole original : X1, qui utilise une projection pixel plutôt que les bases/pas FP16 du graphe v1 (RMS global `.002070`), puis B4 amplifie l'écart. L'image réelle 53,83 dB est très proche du témoin CPU pixel avec frontières FP16 53,805 dB. La conclusion correcte est une différence de contrat géométrique **délibérée** (cf. `docs/rife-fusionne.md`, A03-20), pas un bug de copie éprouvé. Restaurer la grille normalisée est une variante de fidélité au modèle ONNX v1, pas une affirmation de meilleures coordonnées physiques ; celle-ci a historiquement amélioré la parité de plans statiques avec source réelle quand utilisée en FP32. La voie produit ne change pas.

## Variante privée de grille ONNX v1, preuve CPU avant compilation

`grid_teacher.py` réutilise tous les vrais dumps GPU et octets historiques authentifiés, puis compare la même sortie ORT FP32 whole. `grid-teacher-v1.json`, exit0 CPU :

- Modifier **seulement la finition** à grille normalisée, avec vrais X4 et Y4 GPU inchangés, donne 66,266 dB contre whole, au lieu de 53,805 dB (pixel teacher). C'est une expérience sur les vrais états et suffit à établir la plausibilité pour la garde55.
- Modifier X4 et finish, conserver vrai encodeur et Y0…Y3 GPU, calculer uniquement B4 sous ORT+stockage FP16 : 74,833 dB ; rétro-injecter le résidu B4 mesuré sur l'ancien X donne 74,826 dB. Cette dernière variante est une approximation, les résidus ne sont pas garantis identiques sur X changé.
- Cascade normalisée complète avec encodeur GPU mesuré et pièces CPU promues puis stockées FP16 : 74,834 dB, max .001022. Proxy avec résidus mesurés des vraies pièces : 74,841 dB, max .000994. Contrôle pixel du même proxy 53,806 dB. Ce ne sont pas des résultats GPU des nouvelles entrées, et ne prétendent pas corriger l'ancien défaut de préfixe.

Une seule variante privée est donc préparée, sans changer une pièce ou une précision : `grid_variant_build.py` compile deux GLSL, X1–4 et finish, avec les 4 plans de grille v1 lus exactement FP16 puis promus FP32 et les opérations non contractées `g = base + flow * step; p=(g+1)*(n−1)/2`. Le reste de la colle et arrondis aux interfaces restent identiques. Les deux modules SPIR-V passent `spirv-val --target-env vulkan1.2`, respectivement 112 et 42 décorations NoContraction. Deux TU recompilées isolément et relink privé réussi, aucune production ni ABI modifiée ; fonctionne exclusivement 384×640/5 blocs/image bilinéaire dans ce binaire. `grid-variant-build-v1.json` atteste commandes, shaders, binaire SHA `2586729eeeb8c7bc40923ae98abfcdfad8a5da5cb838a2a892acf9853b4ff309` et les **six caches de pièces originaux copiés bit à bit** dans un nouveau scratch (aucun ancien dump copié). Noms de pipelines privés distincts, `PipelineDesc.spirv` explicite. Le prévol `grid_compare.py --before` a terminé CPU exit0, aucune exécution GPU ni nouveau poids.

Uniquement après réservation GPU distincte et sous les deux verrous communs, une seule exécution :

```sh
timeout 90 /dev/shm/kirari-rife-stage-probe-grid-v1 '[.rife_stage_grid_v1]'
```

Journal nouveau `grid-stage-gpu-v1.log`. Les six artefacts, déjà valides, doivent être réutilisés sans nouvelle mesure. Après terminal, l'analyse CPU `grid_compare.py --after --capture-log …/grid-stage-gpu-v1.log` (Python ORT1.30.0 existant) refuse toute attribution si input/encode/X0/Y0 ne sont pas bit-identiques au vrai témoin GPU précédent, si le cache ou les deux lectures divergent ou si l'un des 16 dumps manque. Puis `stage_oracle.py --gpu-grid normalized` applique uniquement la variante de teacher, conserve le même whole et exige ≥55 dB. Ce sera une preuve d'une seule paire, pas une promotion ; aucun reroll ou nouveau réglage en cas d'échec.

### Résultat GPU de la variante, calibration — passage unique

`grid-stage-gpu-v1.log`, exit0, 160 assertions/1 cas. L'analyse CPU `grid-compare-v1.json` exit0 : six caches et autotune inchangés, 16 dumps exacts, deux lectures de sortie et trois lectures d'entrée bit-identiques ; **input, encode, X0 et Y0 restent strictement bit-identiques** au passage pixel précédent. Le whole indépendant ORT FP32 et les octets de l'archive sont également inchangés. Seules les colles X1–4 et finish sont changées sur GPU.

| Mesure contre whole FP32 | Pixel (ancien) | Grille normalisée (nouveau) |
|---|---:|---:|
| PSNR image, unité 1 | 53,829884 dB | **82,475516 dB** |
| Max absolu image | .0399301 | .000528872 |
| RMS image | .002034725 | .0000752011 |
| RMS X1 | .002070 | .000128793 |
| RMS X4 | .004707 | .000157016 |
| RMS Y4 | .03182 | .002150256 |

Garde historique **≥55 dB verte sur cette paire**, sans abaisser de seuil. La référence teacher-forced de la finition normalisée, avec vraies entrées GPU, donne 74,5828 dB (max .000976563). RMS des colles teacher-forced X0…X4 : 0/.00005760/.00005836/.00005780/.000006652 ; RMS des pièces encode/Y0…Y4 : .000211118/.000133802/.000215334/.000144869/.000158446/.002219587. Le stockage half des interfaces reste le même ; la plus grande divergence teacher de Y4 a max .087890625. La comparaison image de la finition reste plus fidèle au whole que le teacher approchant certaines frontières half ; ce n'est pas une preuve d'identité bit à bit au whole. Aucun préfixe rouge historique reproduit. Ce résultat démontre causalement la contribution de la grille au rouge **de cette calibration**, pas la cause de la corruption différente observée dans l'ancienne campagne. Aucun chemin produit réactivé.

### Deux nouvelles scènes et vrai consommateur GPU hors écran (CPU prêt)

`grid_variant_build.py --compile-stage-cpu --next-scenes` a terminé CPU exit0, reçu `grid-next-build-v1.json`, binaire privé `/dev/shm/kirari-rife-stage-probe-grid-next-v1`, SHA256 `45dc22a6f9b061fdc14b3e3ed93812b03258d8dbf7a41559c01c20708c12d2d3`. Les SPIR-V de glue/finish sont strictement ceux de la calibration verte (SHA `010ec6ea…` et `c4c217de…`). Une conversion int positive fixe → uint32 a émis un avertissement dans la TU du test privé ; compilation et relink terminés, pas de changement moteur. Les caches sont copiés dans deux destinations distinctes sans précédent dump ; leurs six artefacts, autotune et archives ont été vérifiés en CPU `--before` pour les deux scènes, exit0. Pas de reroll de calibration.

- Anime : vraie paire source 640×360 d'archive, A/B et 11 plans historiques authentifiés; t=.5, remplissage du modèle en 384×640, crop de sortie centré top=12. Le second cas stress réutilise l'unique scène synthétique historique en 384×640 (les six plans RGB de son entrée archivée reconstructible et le même t=.5). Les deux reconstructions doivent être bit-identiques aux 11 plans FP16 archivés avant le calcul.
- Chaîne test : `backend->enqueue` RIFE réel → `kernels()->rife_crop` → `kernels()->write_ring` RGBA16 sur slot et timeline sem réelle, **aucune lecture ou attente hôte entre l'enqueue et ces deux consommateurs**, puis attente du signal de ring. C'est le même type de consommation GPU que `UpscaleStage::interpolate_image`/rendu, pas une capture de présentation SDL/Wayland ou de la totalité du lecteur. Crops et pixels RGBA16 sont contrôlés bit à bit en C++ contre références, puis indépendamment en CPU Python.
- Après réservation explicite, deux invocations distinctes bornées à 90s chacune (anime d'abord, stress seulement si pertinent après son verdict), sous les deux verrous communs. Journaux séparés `grid-next-anime-gpu-v1.log`, `grid-next-stress-gpu-v1.log` :

```sh
timeout 90 /dev/shm/kirari-rife-stage-probe-grid-next-v1 '[.rife_stage_grid_next_anime]'
timeout 90 /dev/shm/kirari-rife-stage-probe-grid-next-v1 '[.rife_stage_grid_next_stress]'
```

`grid_next_compare.py --after --scene <anime|stress> --capture-log <journal>` sous le Python CPU modèle, vérifie les SHAs, 17 dumps f16 + le RGBA16, exactitude entrée/readbacks/crop/ring et compare les sorties padded et crop au whole ORT FP32 indépendamment ; garde55 dB inchangée pour l'image entière et le crop. Les diagnostics d'étages sont archivés, sortie rouge conservée, aucun reroll. Mesures de cadence absentes. Une future qualification du véritable lecteur requiert encore une route **privée** explicite limitée à ce modèle, forme et bilinéaire, reproduisant la même source avec SPAN/TFix/grade désactivés, un essai de durée de vie/seek et présentation confirmée. Aucun de ces résultats ne justifie d'activer le moteur Vulkan fusionné public ni d'affirmer la parité de formes/variantes non testées.

**Anime, passage unique :** `grid-next-anime-gpu-v1.log`, GPU exit0 178 assertions/1 cas, CPU `grid-next-anime-compare-v1.json` exit0. SHA des six pièces, autotune, deux shaders, binaire et sources constants ; 18 dumps conformes, entrée/3 lectures et output/2 lectures byte-identiques, crop 640×360 et RGBA16 ring exacts (double référence C++/Python). Whole 86,922583 dB en padded et 86,648031 dB après crop, max .00177443, RMS .0000450683 et .0000465156 ; garde55 verte sur les deux. Le témoin historique anime était 19,110884 dB, aucune trace du rectangle rouge ni préfixe constant dans cette nouvelle capture ; sans démontrer la cause de cette corruption antérieure. Les RMS teacher-forced X0…X4 : 0/.000057493/.000094681/.000175177/.000444129 ; Y0…Y4 : .000362868/.000436497/.000473577/.000367390/.002559167. Encode .000127409. Finish teacher 81,85260 dB. Voir `rife425-anime-stage-grid-next-v1.json` pour les métriques de frontières complètes. Le cas stress reste une paire distincte et autorisable, pas un reroll.

**Stress, passage unique :** `grid-next-stress-gpu-v1.log`, GPU exit0 178 assertions/1 cas, CPU `grid-next-stress-compare-v1.json` **exit3 garde55 rouge**. Le même contrat d'identité (caches, shaders, modèle, entrée, readbacks) est conforme ; crop et RGBA16 ring exacts, aucun préfixe rouge historique. PSNR image **42,782253 dB** en padded et crop (aucun padding à cette taille), max .493536055, RMSE .007259176. Ancien témoin 23,450638 dB, gain réel insuffisant. La sortie est par ailleurs finie. La grille normalisée CPU FP32 (pieces promues) sur les mêmes octets est à 106,726803 dB. Les RMS teacher-forced X0…X4 : 0/.000093561/.000117541/.000128750/.000206484 ; Y0…Y4 : .000312528/.000424865/.000570062/.000685693/.002877103. Encode .000360442. RMS X4 vs whole .007338833, Y4 vs whole .093900626, tandis que le teacher finish sur vrais X4/Y4 est 75,240331 dB (max .000976563). La dernière colle n'explique pas l'écart principal ; la cascade amplifie des écarts en amont. Aucune promotion, **suspension de l'overlay lecteur** tant que le stress ne satisfait pas la garde. Pas de reroll GPU ni modification de seuil/poids.

`stress_precision.py` vérifie les SHA des ONNX, entrée et captures puis exécute uniquement des pièces ORT CPU FP32 promues et la grille normalisée. Reçu `stress-precision-v1.json`, exit0. Les interventions suivantes sont effectuées à poids/octets d'entrée identiques, sans simuler une nouvelle exécution GPU :

| Variante diagnostique sur stress | PSNR vs whole | RMS masque | RMS flot |
|---|---:|---:|---:|
| CPU entièrement FP32 | 106,7268 | .00001254 | .00000858 |
| CPU, stockage FP16 des seules interfaces (colle FP32) | **45,7350** | .007878 | .011301 |
| CPU, interfaces et arrondis intermédiaires de colle FP16 | **43,7205** | .009006 | .014306 |
| Vrai encode GPU + toute la suite CPU FP32 | **38,9345** | .016386 | .025104 |
| Vrai préfixe GPU jusqu'à B0 + suite CPU FP32 | 42,0237 | .021498 | .016762 |
| Vrai préfixe GPU jusqu'à B3 + suite CPU FP32 | 42,7840 | .022561 | .015466 |
| Vrais X4/Y4 + finish CPU FP32 | 42,7824 | .022773 | .015470 |

**Attribution :** le rouge apparaît avec les seules frontières half, même si chaque CNN et la colle sont calculés CPU FP32. Le vrai encodeur est déjà une première source mesurée de résidu, suffisante à elle seule pour placer la cascade exacte restante sous le seuil. Le vrai B0 puis la suite entièrement FP32 ne rétablit pas le résultat ; le passage aux blocs tardifs/finish n'est donc pas un correctif suffisant. Les amplitudes et valeurs de tous les X/Y/encode capturés restent finies, max .abs 50.84375 (Y4), aucune saturation à 65504. Le flot final teacher-forced est dans [-4.828125,3.683594] pixels, le masque dans [0,1] ; par rapport au whole, max erreur du masque .87143, max flot .73166. Ce sont des écarts amplifiés de précision et non une preuve d'overflow, de corruption de lecture, ou d'erreur géométrique résiduelle dominante. Une révision ciblée de la précision **en amont** est à étudier seulement si l'ablation CPU l'établit suffisante ; un ajout de précision GPU et de buffers incomplets n'est pas justifié par le seul résultat de l'image anime réelle.

### Préfixe mixte : un seul candidat GPU non encore exécuté

`stress_precision.py --early-only`, reçu `stress-precision-early-v1.json`, CPU exit0. Avec la grille normalisée conservée, l'encodeur CPU FP32, puis 0/1/2 premiers blocs CPU FP32 (les autres pièces et frontières half, finish half) donnent respectivement **44,4226 / 58,3523 / 61,9432 dB**. Le témoin jusqu'à B3 FP32 donne 72,9287 dB. Le seul encodeur CPU stocké half puis suffixe entièrement FP32 donne 60,9772 dB : ce n'est pas la même expérience que réutiliser le vrai encodeur GPU à 38,9345 dB. Le candidat retenu ne convertit donc pas une sortie d'encodeur approximative en FP32 : encode, B0 et B1 sont exécutés réellement en FP32. La marge de 6,94 dB au seuil55 sur CPU motive un unique test, sans promettre qu'elle survivra aux résidus GPU des blocs suivants (alternative crédible : arrêter, le modèle est très sensible sur la scène synthétique). Aucun autre préfixe GPU préparé.

Le moteur stock impose types et scratch half dans `rife_fused_engine.cpp:125,158–178,250–283,292–329`; changer cela dans le lecteur exigerait également revoir la durée de vie des offsets et des réutilisations de Y. Le prototype privé utilise à la place les primitives existantes de VulkanBackend/net et Recording/BackendQueue sans modifier ces classes ni leur ABI. `mixed_probe.inc` : entrée 11 plans F16, promotion GPU exacte des six RGB vers F32, deux passes encodeur F32, X0/Y0 et X1/Y1 F32, puis X2/Y2–X4/Y4 et finish F16. Descripteurs hétérogènes explicites ; les colles précoces omettent les arrondis des intermédiaires half, les tardives les conservent mais lisent encode/Y0/Y1 en véritable F32. Les positions de grille normalisée restent calculées depuis les mêmes quatre plans F16 originaux. Toutes les opérations GPU sont enchaînées sur la même queue ; aucune relecture ni attente hôte après le démarrage du cast et avant la fin. Seule la qualification finale utilise readback. Chaque pièce doit charger `VulkanEngine` ; les trois IR précoces ne peuvent contenir de tenseur F16 ni dispatch dont le nom est f16/tf32/fp8. Aucune nouvelle route cachée CPU. Pas de métrique de performance ni test de continuité d'un lecteur à ce stade.

`mixed_build.py`, CPU exit0, reçu `mixed-build-v1.json` : les trois ONNX lift FP32 ont les mêmes poids FP16 exactement promus (6 116, 2 996 212, 1 378 292 éléments d'initialiseurs respectivement), validation ONNX, formes de sorties explicites. Les trois ONNX tardifs sont byte-identiques au témoin et leurs artefacts stock FP16 ont déjà les trois SHA du banc précédent. Binaire privé `/dev/shm/kirari-rife-mixed-prefix-v1/rife-mixed-probe`, SHA `90c0600f3e3db4082d473a2f4eaa91dc9e0e900baf90853e360d35ab35bb28e0`. SPIR-V des cinq dispatchs validés Vulkan1.2, finish byte-identique au modèle normalisé précédent (`c4c217de…`). Les quatre autres modules ont types de stockage explicites ; no-contraction conservé sur les sommes et grille. Build relink d'une seule TU de test, aucune TU stock ni header public modifié, pas de code produit modifié. Scratch initial 34 571 667 octets, modèles et caches privés dans RAM. Le prévol `mixed_compare.py --before --scene stress` a fini CPU exit0.

Uniquement sous les deux verrous et après réservation explicite, **une** invocation sur le stress précédemment rouge, au plus 600s car trois autres artefacts véritables à construire (les B2–4 ne doivent pas être reconstruits) :

```sh
timeout 600 /dev/shm/kirari-rife-mixed-prefix-v1/rife-mixed-probe '[.rife_mixed_stress]'
```

Journal distinct `mixed-stress-gpu-v1.log`. `mixed_compare.py --after --scene stress --capture-log <journal>` vérifie les 14 captures mixtes (types + tailles + SHA), le cast RGB f16→f32 exact, toutes valeurs finies, 3 artefacts tardifs exacts et 3 nouveaux FP32 explicites, et compare au whole ORT FP32 indépendant. Garde55 inchangée. Tous les blocs sont évalués teacher-forced afin de distinguer divergence numérique véritable et variante de colle. Pas de reroll. Anime/calibration distincts (tests déjà compilés) restent bloqués tant que stress n'est pas vert et cache des six pièces inchangé. Le lecteur privé reste hors périmètre jusqu'à la résolution du stress et des preuves supplémentaires.

**Stress mixte, exécution unique :** session6483 exit0, 533 assertions/1 cas ; `mixed-stress-v1.json` CPU exit0. Garde entière **verte 56,606405 dB**, RMS .001478018, max .100408792, toutes valeurs finies. +13,82415 dB vs normalized stock-half rouge sur les mêmes octets, mais moins que le proxy CPU 61,9432 dB : marge réelle 1,6064 dB uniquement. Pas une preuve visuelle ou demi-précision générale. Cast GPU bit-identique à FP16→FP32 attendu, trois artefacts FP32 nouveaux aux clés distinctes et trois artefacts tardifs byte-exacts. Aucun préfixe rouge historique. L'encodeur F32 a un RMS teacher .000000198847 (max .00000309944), X0/X1 bit-exacts, Y0/Y1 RMS .000000128586/.000000248866. Les teacher X2–4 RMS .000119411/.000128582/.000206572 ; Y2–4 .000667636/.000689074/.002905348. Finish teacher 75,24956 dB. Le préfixe fait bien disparaître les principales erreurs numériques d'amont sans changer les poids ; des erreurs FP16 tardives restent amplifiées par cette scène, ce qui explique la marge étroite.

Les deux prévols distincts `mixed_compare.py --before --scene anime` et `--scene calibration` ont fini CPU exit0, preuve mêmes six SHA et autotune post-stress `897762df…`, aucun dump/reçu préexistant. Ils peuvent être exécutés séparément sous réservation explicite, 90s max chacun, sorties distinctes et aucun nouveau builder attendu. `warm` signifie ici **cache d'artefacts chaud**, pas reuse temporelle intra-session du lecteur. Arrêt si rouge.

```sh
timeout 90 /dev/shm/kirari-rife-mixed-prefix-v1/rife-mixed-probe '[.rife_mixed_anime]'
timeout 90 /dev/shm/kirari-rife-mixed-prefix-v1/rife-mixed-probe '[.rife_mixed_calibration]'
```

**Anime mixte chaud (cache moteur) :** GPU terminal exit0, `mixed-anime-v1.json` CPU exit0, garde whole **87,571169 dB**, max .001123548, RMS .00004182554, +.64859 dB vs normalized all-half de cette paire. Six caches et autotune inchangés, 14 dumps conformes, cast RGB exact, aucune non-finitude ou préfixe rouge. Encode FP32 teacher RMS .0000000766682; X0/X1 bit-exacts, Y0/Y1 RMS .000000181447/.000000306737. X2–4 teacher RMS .0000965326/.000175133/.000443763, Y2–4 .000519566/.000373154/.002657304. Finish teacher 81,89190 dB. Cette sonde directe voit la qualité whole padded, **pas** un nouveau crop/ring/présentation ; les résultats rapportés précédemment pour ces consommateurs appartiennent au prototype all-half normalisé.

**Calibration mixte chaude :** GPU terminal exit0, `mixed-calibration-v1.json` CPU exit0, garde whole **82,501100 dB**, RMS .00007497992, max .0003893971, mêmes six caches et autotune, cast RGB exact. Les trois cas de cette sonde directe sont donc verts à 55dB, avec marge étroite sur stress (56.606). Le périmètre reste 384×640 bilinéaire, RIFE4.25 seulement ; ne pas extrapoler aux résolutions 1080p ni à RIFE-Lite, flot/masque, warp cubique ou GPU d'autres vendeurs.

## Vrai moteur Vulkan mixte privé, lecteur stock — CPU prêt

Sur demande, `mixed_engine_sources.py` produit un overlay borné dans `mixed-engine-private/overlay/src/gpu/vulkan/backend`; `mixed_engine_build.py` recompile les trois dépendants avérés de `rife_fused_engine.h` (moteur/loader/backend) et entry privée, `-Werror`, puis relink le module. Aucun changement d'en-tête `gpu/backend.h`, aucune TU app ni entrée publique modifiée. Les cinq SPIR-V ont exactement les SHA de la sonde directe mixte 3/3. `RifeFusedEngine` externe conserve entrée/sortie F16 et les hints existants ; en interne le scratch typed aligne chaque vue à 256 octets, avec assert de disjonction des plages. Cast RGB6 réel sur la queue avant les encodes ; B→A est copié en F32 lors d'une paire suivante. La colle garde ses enregistrements LRU et leur retraite ; un cast est enregistré et conservé dans le même jeu, jamais recopié CPU en cours. X/Y précoces F32, tardifs F16, sortie image bilinéaire normalisée. Les trois pièces précoces sont vérifiées type IR et noms de dispatch (pas f16/tf32/fp8). Les deux TUs consommatrices de la nouvelle disposition privée ont elles aussi été recompilées.

Le contrat du loader est volontairement limité : plan [8,8,4,2,1], shape 384×640, image sans cubic, noms exacts des six ONNX source et leur SHA complets ; préfixes `.fp32.onnx` préparés par l'oracle CPU et SHA exacts, chargés en véritable F32. Clé composite distincte `rife-fused-vk-mixed-v1:` ; clés d'artefacts FP32 distinctes et vérification des chemins attendus au chargement. Aucun plan stock renégocié ni nouveau champ d'ABI. Le code du module privé n'annonce `rife_fused` que si l'environnement isolé a l'opt-in exact `KIRARI_AB_RIFE_VK_GRID_PRIVATE=1`; autrement le comportement reste stock. Toute taille/poids/warp hors contrat est refusé. Si profil de périphérique adopté différent, le build normal peut choisir un cache différent : le harnais rend alors la phase rouge au lieu de déclarer un cache chaud valide. Aucun repli silencieux n'est admis par le harnais, sans modifier la politique de repli normale du lecteur.

Le scratch de colle calculé à partir des formes et alignements passe exactement de 30 912 000 à 41 272 320 octets (+10 360 320 o, +9.88 Mio) à 384×640, dont 5 898 240 o pour la promotion RGB6 et 3 932 160 o pour l'encodeur F32. C'est un calcul de vues internes, **pas** une mesure de VRAM totale (les arènes et poids des trois pièces F32 ont aussi des coûts).

`mixed-engine-private/build-v1.json` atteste compile/relink, archive et bit-identité de tous les autres membres, SHA module `b1bda63d8f1e8e4c58c2ff73a9edd3db0388d88afc268a3a351ef01fc29bb80f`; lecteur stock byte-identique SHA `d4945a8f8da6c82cfa146fd9d7fac7a56208e58910d48d2c41f86dc308659443` (Kirari 0.13.0). Le premier contrôle CPU final avait échoué sur l'hypothèse erronée de quatre exports dynamiques au total : GCC expose en réalité les quatre API Kirari et 45 symboles faibles libstdc++ dans les deux modules. Reprise **uniquement mécanique** `--finalize-existing`, aucun rebuild/relink : ABI66, empreinte 13240038752337331166, ensemble des 49 symboles byte-noms identiques, aucun ajout/retrait ; tous les membres archive non ciblés vérifiés byte-identiques. Scratch module initial 32,469,194 octets, produit et Git inchangés.

`mixed_reader_prepare.py` a généré CPU une vraie courte vidéo distincte tirée de la source locale S01E01 (extraits 220s et 480s, 96 images chacun, concatenate hard cut). H264 yuv420p 640×360, 192 frames, 8.008s, SHA `a76f16b44fa60435436850f1362b38b39d59b76f63376e237c9a1e868a45bf56`, écart moyen luma réduit à la coupe .195299 contre médiane interne .013051 ; ffmpeg CPU et source complète SHA archivés dans `mixed-engine-private/reader-preflight-v1.json`. Copie privée RAM des six artefacts du test mixte et exact autotune, neuf ONNX source/préfixes lift, configuration RIFE×2 image équilibré/bilin, TFix/grade/SPAN OFF initialement, aucun fichier de profil réel écrit. Le prévol `mixed_reader_qualify.py --phase initial` CPU est vert.

Prochaine qualification **uniquement après réservation RTX explicite**, exécution séquentielle sous les deux verrous pris par le harnais (ne pas doubler avec flock) ; chaque phase sortie unique, aucun reroll. Première phase sans SPAN, 90s max, lecture du clip jusqu'à **EOF réel** sans `--seconds`, présence d'une coupe détectée, route mixed `RIFE_VK_MIXED_PRIVATE_V1`, paires interpolées réelles, PTS final proche de la durée du clip et images fraîches confirmées Wayland, absence de repli/grade ou nouveau cache. Contrôle des processus graphiques par `/proc/PID/exe` et argv exact `--type=gpu-process` pour Brave/Code/Codex, refuse compute/encode/decode concurrents. Si verte, `--phase warm` cache inchangé + seek explicite et EOF ; si verte aussi, `--phase span` optionnel séparé et borné 240s, ajoute le SPAN stock Balanced exact sans changer les six artefacts RIFE. Les trois phases ne mesurent aucun gain de vitesse. Une qualification de 640×360 est nécessaire avant toute extrapolation, et d'autres cas de qualité restent à établir. Le chemin public fusionné Vulkan reste désactivé.

```sh
/home/ta2b/.local/share/kirari-modelopt/venv/bin/python -B reports/portabilite-kirari-20261130/rife-fused-diagnostic/mixed_reader_qualify.py --phase initial --local-authorized
```

Premier prévol lecteur réel réservé : exit1 **avant tout lancement lecteur**, aucune mesure de qualité/présentation, uniquement `mixed-engine-private/reader-initial-v1/pmon-before.txt`. Cause : EACCES en lisant `/proc/1404/exe` du compositeur `kwin_wayland`, alors que son nom NVML/pmon complet figurait déjà dans la whitelist stricte du banc TFix voisin. Libération des deux verrous immédiate ; pas de contournement d'accès. Le contrôle a été aligné sur le banc TFix qualifié : G/C+G, encode/décode zéro, noms pmon exacts autorisés ; pour les titres ambigus seuls `/opt/brave-bin/brave` et `/usr/lib/electron42/electron` avec argument exact `--type=gpu-process` sont admis via `/proc` (les PID 1447020 et 1434967 ont été confirmés sur CPU, sans GPU). Toute autre identité ou accès non vérifiable est refusé. L'option `--preflight-retry` exige l'ancienne sortie limitée à `pmon-before.txt`, refuse toute reprise après lancement lecteur, utilise `reader-initial-v2`. Prévol CPU exit0, aucun re-run GPU sans nouvelle réservation.

### Première vraie lecture : fonctionnelle, mais contrat cache distinct — qualifié uniquement après travail supplémentaire

`reader-initial-v2` réel a terminé sortie joueur 0 et validateur exit3 (`cache warm a modifié des artefacts`), sans fallback ni perte du contexte. Vraie route privée marker `RIFE_VK_MIXED_PRIVATE_V1`, 640×360 image bilinéaire, 192 images décodées en Vulkan, 188 paires dont 170 réellement interpolées, 2 coupes, 16 dessins tenus, 361 images fraîches dont 360 confirmées Wayland (439 soumissions, 438 retours), dernier PTS frais 7.966s pour 8.008s (EOF naturel), 162 passes encode B seule. Les six anciens artefacts restent strictement intacts ; six nouvelles clés ont été construites (0.2/0.8/0.7/1.3/1.3/2.2s signalées, chaque builder 0 couche mesurée), autotune bit-identique. Le reçu rouge original est conservé, preuves fonctionnelles isolées dans `reader-initial-v2-functional-audit.json`. Ce passage n'est donc **pas** un warm qualifié, et les chronos du journal ne servent pas de classement. Pas de reroll de la lecture.

Cause prouvée par `mixed_artifact_compare.cpp` utilisant le vrai parseur `net::deserialize` RC11 et `mixed_reader_cache_audit.py` (`reader-adopted-cache-audit-v1.json`, CPU exit0) : le `fast_precision=false` du réglage lecteur implique `gpu::kStrictPrecision` (`src/app/play/player_engines.cpp:610`), à la différence du `make_backend` de la sonde directe (strict=false). Les douze noms de clé sont reconstruits exactement par FNV1a de la formule `net_build.cpp:294–300`; sur six paires anciennes/nouvelles le seul drapeau qui change est strict=false→true, m8 reste false. Ce n'est pas un changement de GPU/pilote ou du contexte adopté en soi : les deux fichiers de chaque pièce ont les mêmes `device_key`, forme, SHA modèle, lowering et IR optimisée. E/B0/B1 FP32 sont byte-identiques. En revanche B2–B4 diffèrent réellement : B2/B3 `direct_f16p`→`direct` et plusieurs `coopmat_acc16`→`coopmat`; B4 `direct_f16p`→`direct`. Les choix, dispatchs et SHA shaders diffèrent réellement. Ne pas désactiver strict ni appeler ces douze artefacts un cache initial identique.

Le test discriminant qualifie **le vrai moteur privé** et les six artefacts strict exacts du lecteur, non le précédent harnais direct : `mixed_engine_strict_build.py` relink CPU deux TU tests avec la même archive privée exacte que le module lecteur (les deux dépendants de la classe privée recompilés), sans modifier les sources ou le module, SHA binaire `3d532cf20c9c0424236df3f9776af410e729c8ba48aff4a5e6604c95f880d965` (voir `mixed-engine-private/strict-stage-build-v1.json`). Scratch distinct `/dev/shm/kirari-rife-engine-strict-v1`, copie des six clés `strict=true` créées par le vrai lecteur et exact autotune ; chemins des neuf ONNX exacts. Le nouveau test appelle `VulkanBackend::build/load` en strict, puis le vrai `RifeFusedEngine::enqueue`, vérifie deux encodes froids, crop et ring RGBA16 sans attente hôte intermédiaire. Sept dumps et double readbacks, oracle whole et crop indépendants ≥55 dB, preuve inode/mtime et SHA des six artefacts et autotune exige aucune réécriture, même bit-identique. Le prévol stress CPU est vert, 90s max, pas de builder. À exécuter sur les deux verrous seulement après réservation explicite :

```sh
timeout 90 /dev/shm/kirari-rife-engine-strict-v1/strict-stage-probe '[.rife_engine_strict_stress]'
```

Journal `mixed-engine-private/strict-stage-stress-gpu-v1.log`. `mixed_engine_strict_compare.py --after --scene stress --capture-log ...` analyse CPU. Ensuite seulement (si vert), anime et calibration avec leurs prévols CPU `--before --scene ...` et tags distincts `[.rife_engine_strict_anime]`, `[.rife_engine_strict_calibration]`. Aucun seuil modifié. Warm lecteur `mixed_reader_qualify.py --phase warm` désormais exige les trois reçus stricts verts, vérifie les douze artefacts (six nonstrict inactifs conservés + nouveaux six strict) en SHA et inode/mtime, pas de builder/repli et seek réel jusqu'à EOF. L'option SPAN reste hors du prochain banc.

### Vrai moteur strict : trois oracles, puis vrai warm seek — résultats

Trois captures réservées, aucune relance GPU. Les 6 artefacts stricts et autotune restent byte-identiques, mêmes inode/mtime dans les trois captures ; aucune construction, trois entrées et deux sorties double readback exactes, crop et RGBA16 ring bit-exacts à la référence, encodage froid deux passages.

| Fixture | PSNR whole | PSNR crop | Max image | RMS image |
|---|---:|---:|---:|---:|
| Stress | **67,619481** | 67,619481 | .035371721 | .0004159355 |
| Anime | **87,891002** | 87,612610 | .000428617 | .0000403134 |
| Calibration | **82,508625** | 82,229810 | .000332832 | .0000749150 |

Les deux premiers Catch GPU exit0 (74/80 assertions). Le troisième Catch exit42, **79/80 assertions**, unique `CHECK(exact_input == expected)` erroné : le générateur `grid_variant_build.make_next_probe` choisissait l'archive anime pour tous les cas nonstress, tandis que notre nouveau tag reconstruisait bien les images calibration. `mixed_engine_strict_compare.py --after --scene calibration --calibration-mechanical-check` a comparé la source du wrapper régénérée SHA exacte au reçu de compilation, prouvé l'erreur de nom et l'entrée capturée intégralement bit-identique à l'archive calibration et à l'ancien passage calibration corrigé ; les sept dumps/ring et cache sont intacts. CPU exit0 au véritable oracle whole/crop. Le reçu `strict-stage-calibration-v1.json` conserve explicitement exit42/79 sur80 et cause mécanique, aucune relance. Le futur générateur corrige le nom d'archive selon scène et arrête avec bool scalaire si les octets divergent. L'immense log Catch (46 528 659 octets) est intégralement conservé sous `strict-stage-calibration-gpu-v1.log.gz` (2 054 270 octets) ; SHA compressé et SHA décompressé==original `ca2bf0b0…` attestés dans `strict-stage-calibration-log-compression-v1.json`. Seul le fichier texte non compressé, intégralement récupérable, a été remplacé.

**Vrai warm seek du lecteur strict privé 640×360**, sortie `reader-warm-v1` : joueur exit0, validateur initial exit3 `seek warm absent` parce qu'il recherchait le marqueur *interactif* `action : seek` au lieu du vrai marqueur scripté `--keys : Right`. Réception 131 nouvelles images toutes 131 confirmées Wayland, 74 paires/60 interpolées, 1 coupe, 55 encodes B seule, 3 images jetées au seek ; saut exact démontré PTS fraîches 0.980→5.964s (+4.984s pour +5s demandé), dernier PTS 7.966s pour EOF8.008s. Zéro builder/repli ; 12 fichiers `.ajpvk` (6 nonstrict d'origine, 6 stricts actifs) et autotune SHA/inode/mtime entièrement inchangés. `reader-warm-v1-functional-audit.json` CPU exit0 vérifie ces faits sur le passage existant ; reçu rouge mécanique original préservé, aucun reroll. Futur validator exige le marker réel de commande **et** saut de PTS affiché près de 5s ±2 frames, plus fortes preuves que le marqueur seul. Le périmètre qualifié fonctionnel avec réserves wrappers est strictement RIFE4.25, 384×640 pour 640×360, sortie image bilinéaire sans grade/TFix/SPAN. Aucune mesure comparative, aucune production activée. Hypothèse conditionnelle pour un prochain challenger : strict all-half normalisé pourrait être suffisant sur cette scène puisque l'accumulation pleine des B2–4 améliore 56.61→67.62dB à préfixe identique ; **non mesuré**, ne pas relancer le half nonstrict rouge et priorité aux formes réelles plus larges.
