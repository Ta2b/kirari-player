# Vulkan Slang/ncnn — Attentes hôte et affichage réel

Le collecteur relit les fichiers déjà écrits par le lecteur. Il utilise le calcul de cadence Wayland du banc existant et rattache chaque retour à son `present_id` pour estimer les délais de présentation. Aucun second lecteur ou protocole de collecte n'est nécessaire.

## Passages d'archive exploitables en lecture

Toutes les durées sont en ms, au format p50/p95. Les plages hôte et GPU peuvent se recouvrir. Ces deux passages diagnostics ne forment pas un ABBA à configuration identique.

| Mesure | `shared-real` · SPAN Slang et RIFE ncnn | `load-refusal-reader-v2` · SPAN Vulkan de repli et RIFE ncnn |
|---|---:|---:|
| Images neuves confirmées, sur soumises | 17/19 | 265/269 |
| Images visibles par seconde, entre les confirmations | 1,62 | 26,51 |
| Échéances manquées / images sautées | 130 / 18 | 600 / 80 |
| Attente paire déjà chronométrée | 535,11 / 1 147,19 (15) | 34,93 / 74,60 (206) |
| Acquisition swapchain, images neuves | 0,012 / 0,447 | 0,012 / 0,444 |
| Composition et soumission hôte, images neuves | 533,85 / 692,04 | 2,16 / 69,60 |
| Composition et soumission hôte, redessins | 0,636 / 5,635 (7) | 0,255 / 2,242 (18) |
| Retour de `swap_buffers`, images neuves | 0,000 / 0,014 | 0,000 / 0,001 |
| Entre deux appels écran, jusqu'à la prochaine image neuve | 0,184 / 579,113 | 0,394 / 65,328 |
| Retour de soumission → date Wayland confirmée | 534,28 / 808,13 | 18,35 / 72,95 |
| Affichage GPU lu avec retard, images neuves | 0,649 / 3,767 | 0,585 / 0,946 |

La durée hôte stockée comme `render_us` couvre l'appel à libplacebo jusqu'au retour de soumission. Elle inclut les traitements de l'écran et un blocage éventuel dans la soumission. Le `render_median_us` global de 7,499 ms dans `shared-real` mélange les images neuves et les redessins. Le relevé par image neuve met en évidence des attentes d'un autre ordre de grandeur. Les deux acquisitions de la swapchain restent courtes. Le p50 GPU de l'agrandissement passe de 538,75 à 32,83 ms quand le repli SPAN est sélectionné. Les journaux établissent une concordance entre modèle, attente des mesures de paire et latence. L'attente exacte dans la composition et après soumission exige la trace des files GPU.

Les passages froids `attribution-rife` et `attribution-shared` s'arrêtent avec une seule image neuve. La première mesure de l'étage RIFE est respectivement 23,64 et 23,66 s. Ces échantillons montrent l'ampleur du premier blocage, y compris sans SPAN scalaire, et laissent sa répartition à la trace. Le collecteur imprime un échantillon unique sans centiles. `attribution-native` a 242/244 images neuves confirmées, 30,25 i/s sur son intervalle et 0,011 / 1,865 ms d'acquisition swapchain.

La trace froide `attribution-trace` contient un appel `vkCreateComputePipelines` de **22 994,98 ms** sur le thread `gpu`, à 5,112 s après le début de la trace. Le retour de création Vulkan attribue **22 978,58 ms** à l'étape shader. L'appel explique l'essentiel de l'unique scope RIFE à 23,26 s. Deux attentes `vkWaitSemaphores` séparées sur le même thread durent 519,82 ms juste avant et 652,35 ms après.

Le passage froid indépendant `attribution-cold-stack` relie **24 208,734 ms** à **`glue-1-storage.spv`**. La pile revient à `MotionDevice::record + 0x26b7` (`0x6b227` dans le module de ce banc). L'instruction `0x6b222` appelle `ncnn::Pipeline::create` avec les octets à `this + 0x120/0x128`. Le constructeur à `0x6c4bb` place le shader `glue_` à `this + 0x110`. Son chemin `.rodata` à `0x32d25c` vaut `shaders/glue-1-storage.spv`. `Shader::Shader` initialise à `0x67045` son vecteur de mots à l'offset `0x10`. Le blocage froid est la compilation de cette colle Slang via ncnn, sur l'appel normal d'enregistrement RIFE.

Le chargement expérimental prépare désormais ce shader avant la lecture. `attribution-cold-fixed` retrouve 31,923 s de compilation avant la disponibilité du moteur. Il produit ensuite 214 images neuves et 76 passes RIFE mesurées à 30,09 / 34,86 ms. Les mêmes octets du shader sont chargés. Ce correctif supprime le gel en cours de lecture et laisse le coût de compilation initial à réduire.

La trace froide compte 130 appels du fil `source` à `vkQueueSubmit2`, à 0,0095 / 0,0182 ms de p50/p95 hôte. Ses 130 `vkWaitSemaphores` prennent 1,826 / 2,183 ms. Les 23 `vkQueueSubmit` du fil `gpu` prennent 0,0084 / 0,0186 ms côté hôte. Ses attentes ont une médiane inférieure à 1 µs et deux pics à 520 et 652 ms. Les lots décodés et ces attentes englobent des dépendances de file. Le traceur ne donne pas une durée pure du décodage matériel FFmpeg.

Les fermetures `attribution-cold-fixed` et `attribution-warm-stack` restent longues. `vkDestroyDevice` prend 17,223 s sur 17,298 s puis 16,732 s sur 16,813 s de fermeture, après la restitution des ressources de la chaîne. Le délai se trouve dans l'appel au pilote lors de la destruction de l'appareil. La cause interne à cet appel reste ouverte.

Une comparaison à chaud dans le build qui reconnaît les deux paquets reprend le même profil, le même passage de six secondes et le SPAN de référence. En ordre origine/compact/compact/origine, la fermeture prend **18,192 / 0,166 / 0,152 / 17,975 s**. `vkDestroyDevice` en explique respectivement 18,164 / 0,141 / 0,128 / 17,914 s. Aucun des quatre passages ne déclenche la trace d'une compilation de pipeline de 500 ms ou plus. Les nombres d'images neuves sont 168 / 172 / 164 / 172. Le délai suit donc la variante du shader dans cette séquence sur RTX 4070 Ti et pilote 620.73.04. La trace établit la frontière côté pilote. Les opérations internes au pilote restent inconnues. [Reçu du comparatif](../../../../build/kirari-bake/vulkan-shared-models-qualification-v1/rife-close-abba.json)

La colle compacte de la sonde passe 6 sorties de la queue RIFE et 10 sorties de mouvement bit à bit contre le shader d'origine. Le module lecteur privé vérifie l'empreinte propre du SPIR-V de 122 988 octets avant de l'utiliser. Deux profils clonés depuis le témoin Vulkan ont mesuré **2,620 s et 2,602 s** de création du pipeline, avant lecture, avec **194 et 214 images neuves**. Les intervalles RIFE donnent **29,85 / 35,43 ms** et **28,31 / 33,06 ms** de médiane/p95. Les deux fermetures sont de 153 et 170 ms. Ces passages attestent le gain de compilation et fournissent un premier témoin de lecture. Ils ne suffisent pas à attribuer au shader les différences de cadence et de fermeture. Les poignées, les poids et la géométrie restent identiques. [Shader et preuve de parité](../../kirari-bake/rife-glue/README.md)

À chaud, le traceur pose les requêtes Vulkan **dans le command buffer ncnn**, après les dépendances de sa soumission. Les 77 échantillons exploitables donnent **29,53 / 32,79 ms** (p50/p95), contre **30,00 / 34,75 ms** sur les 78 scopes lecteur du même passage. Une soumission en fin de vie a laissé sa requête au traceur et l'échantillon est absent. Les deux distributions restent séparées. Cette mesure situe la majeure partie de l'intervalle chaud dans les commandes ncnn elles-mêmes, sans attribuer chaque dispatch à une convolution.

En parallèle, la correction privée des horodatages du ring et de la timeline partagée passe **154 assertions sur 5 cas** sur la RTX. Le vrai lecteur reprend le même RIFE et donne 214 images neuves, 76 passes et **29,82 / 33,37 ms** pour la fenêtre RIFE corrigée. La couche de validation Vulkan est absente. La correction reste en overlay séparé en attendant la comparaison de cadence à instrumentation équivalente. [Contrats et commande](../vulkan-stage-shared-timeline.md)

## Comparaison chaude avec les caches du pilote

Même extrait SNK, PTS 220 s, 8 s, travail 1080p et fenêtre 1280 × 720, SPAN Balanced + RIFE 4.25 ×4, grade HDR actif avant le warp et TemporalFix désactivé. Les deux bras utilisent RIFE ncnn, et A garde SPAN Vulkan de référence tandis que B sélectionne SPAN Slang scalaire. Les valeurs sont p50/p95 en ms, puis le nombre d'échantillons entre parenthèses.

| Partie | A · `attribution-warm-rife` | B · `attribution-warm-shared` |
|---|---:|---:|
| Visibles / neuves | 211/213 | 15/18 |
| Débit visible | 26,47 i/s | 2,05 i/s |
| Acquisition swapchain · fraîche | 0,011 / 0,405 (213) | 0,013 / 0,147 (18) |
| Composition et soumission hôte · fraîche | 2,093 / 69,366 (213) | 2,275 / 1 238,613 (18) |
| Composition et soumission hôte · redessin | 0,412 / 5,155 (18) | 0,300 / 2,465 (14) |
| Retour `swap_buffers` · fraîche | 0 / 0,001 (213) | 0 / 0,001 (18) |
| Retour soumission → confirmation Wayland | 17,861 / 76,115 (211) | 11,393 / 712,156 (15) |
| Affichage GPU lu avec retard · fraîche | 0,630 / 1,289 (213) | 0,451 / 1,042 (18) |
| Attente de scores de paire · hôte | 33,16 / 73,59 (153) | 0,75 / 1 178,87 (14) |
| Ingestion GPU | 0,115 / 0,450 (181) | 0,115 / 0,196 (24) |
| Analyse GPU de l'image | 0,093 / 0,217 (165) | 0,057 / 0,080 (20) |
| Mesures GPU de paire | 0,182 / 0,343 (207) | 0,182 / 0,308 (18) |
| Entrée RIFE GPU | 0,125 / 0,381 (73) | 0,125 / 0,305 (11) |
| Agrandissement GPU, scope rôle | 32,239 / 35,354 (154) | 533,471 / 629,184 (17) |
| Interpolation GPU, scope rôle | 30,254 / 34,557 (73) | 31,072 / 82,408 (11) |
| Écriture du ring GPU | 0,292 / 0,585 (320) | 0,262 / 0,611 (38) |
| Relecture du ring GPU | 1,645 / 2,260 (153) | 1,484 / 1,863 (16) |
| Warp et mélange GPU | 0,873 / 1,384 (147) | 0,855 / 1,313 (24) |
| Grade GPU avant warp · moyenne des sources | 1,105 (153) | 0,925 (16) |

L'écart dominant du couple chaud apparaît dans SPAN scalaire, avec une médiane **16,55×** celle de SPAN Vulkan de référence. RIFE garde une médiane proche, avec une queue plus longue dans B et une couverture de onze observations. Les petites acquisitions swapchain, les retours `swap_buffers` et les durées GPU d'affichage restent voisines. Les files plus rares du bras B donnent 15 confirmations seulement. Ce périmètre permet de localiser le ralentissement sans qualifier le débit ni la stabilité de cette recette. [Reçu du collecteur](../../../../build/kirari-bake/vulkan-shared-models-qualification-v1/host-attribution-warm-metrics-v1.json)

## Frontières mesurées

- **FFmpeg → ring.** Le journal atteste HEVC décodé par Vulkan. L'étage GPU `ingestion` commence côté moteur et couvre le travail Vulkan d'ingestion déjà instrumenté. La durée du décodage matériel, le temps de résidence de l'`AVFrame` avant ingestion et les réveils des files sont absents des journaux de cadence. Il faut relier les traces FFmpeg et les dépôts de timeline sur la file vidéo pour les mesurer.
- **Ring → libplacebo.** La session vérifie la disponibilité du slot par la timeline. `PlaceboRing::acquire` attache la dépendance au sémaphore du slot lors de sa reprise. L'attente des scores de paire est une mesure hôte explicite. Le temps d'attente des slots dispose de la plage de trace `ring.slot_wait`, sans durée dans les TSV actuels. `render_us` agrège reprise, grade et effets, overlays et UI, composition et retour de soumission. Les mesures d'affichage GPU de libplacebo ont une latence de lecture et restent des distributions séparées.
- **libplacebo → Wayland.** `host_us` date la fin de `swap_buffers`. Le temps du retour de soumission est `host_us - queue_wait_us`. Le début de l'appel écran est `host_us - queue_wait_us - render_us - acquire_us`. Les dates Wayland sont acceptées par le lecteur sur l'horloge monotone commune. Le collecteur utilise les dates de `frames.screen.tsv` et garde la soumission la plus récente pour une date partagée. Le délai jusqu'à la confirmation réunit le travail GPU restant et l'attente de présentation. `target_us` et `visible_us` du TSV principal décrivent le `feedback_id` relu par ce tour. Les relier directement au `present_id` du même tour serait erroné.
- **Entre appels.** La durée hors de `show` est calculée sur les présentations successives, avec une sous-population lorsque la prochaine est fraîche. Elle couvre travail amont, attente de l'horloge, image encore indisponible et tours de boucle sans présentation. Les compteurs de pertes et de manques sont reproduits séparément. Les stages GPU sont conservés avec leur échantillonnage, et les totaux des scopes `rôle` et `moteur` ne sont pas additionnés.

## Relecture CPU

```bash
job=reports/portabilite-kirari-20261130/diagnostic-nvidia-x4/vulkan-reader-host
run=build/kirari-bake/vulkan-shared-models-qualification-v1
python -B "$job/collect.py" "$run/shared-real" "$run/reference-reader-v2" "$run/load-refusal-reader-v2"
```

La relecture a été effectuée sur six archives de qualification et trois diagnostics d'attribution. Le test du raccord Wayland couvre les retours hors ordre, l'abandon, le rejet d'identifiants dupliqués et le dernier identifiant à une date partagée. Les JSON sont `host-qualification-metrics-v2.json` et `host-attribution-metrics-v2.json` dans le dossier du banc.
