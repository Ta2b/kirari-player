# Raccordement à PlaceboScreen sur Wayland HDR10

La sonde utilise `PlaceboScreen::open` pour créer la fenêtre SDL3, la swapchain, le retour `wp_presentation`, le grade et le ring du lecteur. Elle exige le pilote vidéo Wayland de SDL et vérifie après une présentation que la cible accepte HDR10 PQ. Le grade par défaut passe par `app::play::grade_of` avec les valeurs standard de `PlaySettings` et un pic de repli de 1000 nits.

Le producteur doit utiliser le `VkDevice` et la file de calcul retournés par `render()`. Il soumet le tampon RVB FP16 planaire dense `[3,H,W]`, avec `width × height × 6` octets et un décalage valide pour un descripteur storage. Il transmet à `present()` la vue du tampon, le sémaphore timeline de production et le `RingFrame` portant le PTS réel. La commande Vulkan attend ce point et la restitution précédente du slot, puis copie les trois plans vers l’image RGBA16 du ring. Sa valeur de sortie `input_done` signale la fin de lecture du tampon RVB. Garder l’allocation et le sémaphore producteur vivants jusque-là.

Le cycle passe par `PlaceboScreen::show` et `PlaceboScreen::retire`. La restitution suivante du slot utilise la valeur renvoyée par le lecteur. La sonde conserve chaque commande de copie jusqu’à son remplacement dans le même slot. Un producteur qui utilise `decode_device()` peut regrouper les deux points FFmpeg avec `join_decoded()`. Pour adopter l’appareil dans NCNN, `ncnn_render()` expose les mêmes poignées et relaie les verrous de la file de calcul. `ncnn_submissions()` compte les tentatives de soumission de NCNN avec ces rappels. `render()` donne la description d’origine au décodeur et aux commandes du ring. Fermer les ressources du producteur et le contexte NCNN emprunté avant de fermer la sonde.

`Receipt::timing` préserve les valeurs du lecteur. `cadence()` calcule séparément la fréquence des soumissions et celle des confirmations positives exposées via `ScreenTiming`. Le lecteur peut relire plusieurs retours en une fois. Le TSV `screen_stamps` conserve tous les retours relus, y compris les refusés avec une date nulle. Un appel de présentation qui demande un instantané emploie la route `presented` de production. Elle sauvegarde les codes de la composition réellement envoyée à la swapchain, vers un fichier `.pq.ppm` en HDR.

## Compilation et contrôle

```bash
p="$PWD/reports/portabilite-kirari-20261130/kirari-bake/rife-capture-bridge/production-present"
out=/tmp/kirari-production-present
python3 -B "$p/build.py" --build "$PWD/build/linux-prefix-cuda-release" --out "$out"
"$out/screen_smoke" --cpu-self-test
```

Le script relie les bibliothèques du lecteur déjà construites et conserve la ligne de liaison dans `screen_smoke.link.json`. Il accepte aussi `--entry-object MAIN.o`, `--extra-object AUX.o` et `--extra-link=ARG` répétés pour relier un producteur existant à `production_screen.o` et aux mêmes bibliothèques.

Sur un créneau GPU réservé avec la session Wayland déverrouillée et une sortie HDR active, la sonde autonome présente un dégradé planaire sur plusieurs passages du ring.

```bash
ring_shader="$PWD/build/linux-prefix-cuda-release/src/gpu/vulkan/backend/kirari_vk_backend_spirv/ring_store_f16.spv"
SDL_VIDEODRIVER=wayland timeout -k 5s 45s "$out/screen_smoke" \
  "$ring_shader" "$out/screen.pq.ppm" "$out/screen.tsv" 90
```

## Premier passage matériel

La RTX 4070 Ti (pilote NVIDIA 620.73.04) a ouvert une fenêtre Wayland en HDR10 PQ BT.2020. Sur 12 soumissions de la mire, 7 retours positifs ont traversé `ScreenTiming` pendant la boucle. Le journal de fin et le TSV portent 8 retours positifs et 0 écarté. La capture exacte de la cible à 83 334 µs a été écrite avec le grade HDR anime, dont les passes figurent dans le journal. Ce passage contrôle l’affichage et les retours du compositeur sur une mire. [Journal de production](../../../../../build/kirari-bake/rife-motion-runtime/production-hdr-smoke-v1/stderr.log) · [TSV Wayland](../../../../../build/kirari-bake/rife-motion-runtime/production-hdr-smoke-v1/screen.tsv) · [Instantané PQ](../../../../../build/kirari-bake/rife-motion-runtime/production-hdr-smoke-v1/gradient.pq.ppm)

## Rejeu SPAN Balanced et RIFE 4.25

Depuis la racine du dépôt, compiler avec le mode `screen` du script du [rejeu](../build_presentation.sh). Il compile aussi les variantes hors écran et relie la sonde au binaire de production via les arguments de liaison de Ninja.

```bash
bash "$REJEU/build_presentation.sh" "$SORTIE_BUILD" "$NCNN_SDK" "$NCNN_ASYNC" "$KIRARI_BUILD" "$DEPS" screen
SDL_VIDEODRIVER=wayland "$SORTIE_BUILD/motion_replay_wayland" \
  "$RIFE_PAQUET" "$SHADERS" "$P010" "$RESULTAT" --screen-media-p010 "$RING_SPV" "$SPAN_PAQUET"
```

Le rejeu du 1er décembre décode deux images P010 1080p à 0 et 200 000 µs, passe par SPAN Balanced et RIFE 4.25, puis soumet les instants 1/4, 1/2 et 3/4 au ring 3840×2160. La fenêtre HDR10 produit trois instantanés PQ 16 bits en 2560×1440. Le retour Wayland confirme deux images avant fermeture. La remise des slots est vérifiée à chaque instant. NCNN soumet huit fois pour préparer la paire et une fois par instant suivant, sans soumission implicite. Les journaux du lecteur confirment l'exécution du grade anime. Ce scénario vérifie le passage d'une paire dans le rendu réel. Les échéances, les coupes, le débit et les longues lectures demandent une campagne séparée. [Journal](../../../../../build/kirari-bake/rife-motion-runtime/production-p010-combined-v3.txt) · [TSV Wayland](../../../../../build/kirari-bake/rife-motion-runtime/production-p010-combined-v3/screen.tsv)

Le même chemin accepte le paquet B4 coopératif en dernier argument. Avec l'affichage FPS actif, trois images sont soumises et deux sont confirmées. La comparaison des instantanés vidéo PQ contre la voie NCNN de référence donne 95,26, 93,51 et 88,02 dB aux trois instants. Le premier essai atteint la limite de durée après avoir écrit les instantanés. La répétition avec une limite de 110 s sort normalement et mesure 22,65 s pour fermer l'écran. La fermeture est aussi lente sans B4 (21,90 s). [Journal B4](../../../../../build/kirari-bake/rife-motion-runtime/production-p010-combined-b4-v2.txt)

## Rejeu à la cadence ×4

Le mode `--screen-sequence-p010` lit neuf images 1080p et planifie chaque source SPAN et les trois quarts RIFE depuis les PTS FFmpeg. Les deux tampons d'entrée tournent entre les paires. Chaque nouveau slot réutilisé conserve son sémaphore et incrémente sa valeur une fois l'ancien consommateur terminé. Après la première paire, seuls le nouvel encodage et le nouveau SPAN sont calculés. Le grade et l'OSD FPS restent actifs. Aucun instantané ni transfert d'image vers le CPU n'est demandé. La fixture est une mire animée encodée par FFmpeg en HEVC Main10 24 i/s, BT.2020/PQ.

Le test B4 coopératif confirme sur RTX 4070 Ti la grille entière, avec 9 sources et 24 images interpolées, 33 soumissions et 31 confirmations positives. Les 33 soumissions arrivent avec au moins une période nominale de retard. Le retard médian de soumission est de 876 ms et celui des confirmations de 899 ms. Ce rejeu sérialise chaque instant et ses retraites sur le CPU. Il quantifie le retard de cette sonde et reste insuffisant pour mesurer le débit de lecture continu ou attribuer le retard aux convolutions. [Vérificateur](check_sequence.py) · [Données](../../../../../build/kirari-bake/rife-motion-runtime/production-p010-sequence-b4-v2/summary.json)

Le premier traçage isole 21,240 s dans `pl_vulkan_destroy`. Un second rejeu qui intercepte aussi les appels Vulkan termine avec les mêmes 31 confirmations pour 33 soumissions. Il mesure 24,949 s dans `vkDestroyDevice` sur les 24,960 s de `pl_vulkan_destroy`. L'attente se produit après la libération des ressources tracées. La cause interne au pilote reste inconnue. Le premier essai, arrêté au recyclage de la deuxième paire, avait fermé le même écran en 171 ms. [Trace Vulkan](../../../../../build/kirari-bake/rife-motion-runtime/production-p010-sequence-close-vk-v1.log)

Le relevé des lots Vulkan avec Nsight Systems 2026.5.2 bloque avant la première présentation et atteint la limite de durée de 110 s. Son collecteur résiduel a été arrêté après identification de ses deux verrous. Le passage sans cette instrumentation termine la séquence. La tentative Nsight ne fournit aucun temps GPU exploitable. [Journal Nsight](../../../../../build/kirari-bake/rife-motion-runtime/production-p010-sequence-nsys-v2/profile.log)

```bash
mkdir "$RESULTAT"
SDL_VIDEODRIVER=wayland "$SORTIE_BUILD/motion_replay_wayland" \
  "$RIFE_PAQUET" "$SHADERS" "$P010_9_IMAGES" "$RESULTAT" --screen-sequence-p010 \
  "$RING_SPV" "$SPAN_PAQUET" "$B4_PAQUET" >"$RESULTAT.log" 2>&1
ffprobe -v error -select_streams v:0 -show_entries frame=best_effort_timestamp_time \
  -of json "$P010_9_IMAGES" >"$RESULTAT.source.json"
python -B "$REJEU/production-present/check_sequence.py" \
  "$RESULTAT" "$RESULTAT.source.json" "$RESULTAT.log"
```

### SPAN Slang dans le rejeu

Les variantes `--present-media-slang-span-p010`, `--screen-media-slang-span-p010` et `--screen-sequence-slang-span-p010` prennent le paquet SPAN natif en argument. Les sources RGB du décodeur et les résultats 4K sont des vues allouées par le rejeu NCNN sur le périphérique du lecteur. Chaque SPAN Slang attend RIFE et signale sur la même timeline avant la consommation par le warp. Les deux enregistrements et les sorties mises en cache restent en vie jusqu'au retrait de leurs consommateurs. [Contrat du raccord SPAN](../../span-native-graph/SHARED.md)

Le contrôle P010 hors écran sur la même paire, avec le même B4 coopératif et le même warp, donne 79,67 et 79,66 dB face à SPAN NCNN sur les deux sorties RGBA16 4K. L'alpha est identique. Le premier instant demande deux soumissions NCNN et deux soumissions Slang au lieu de huit soumissions NCNN, sans soumission NCNN implicite. [Comparaison RGBA16](../../../../../build/kirari-bake/rife-motion-runtime/paired-rife-span-slang-v1/rgba16-comparison.json)

Sur huit paires en HDR avec le SPAN Slang scalaire, les 33 soumissions suivent la grille, 30 sont confirmées, une est écartée et deux restent sans retour. Le rejeu soumet 32 fois à NCNN et 9 fois à SPAN Slang, contre 59 soumissions NCNN dans le témoin. Le retard médian de soumission de ces passages exploratoires est de 2,73 s avec SPAN Slang et de 0,88 s avec NCNN. Le nombre de soumissions reflète la réutilisation attendue et le surcoût observé impose de garder cette variante dans le banc expérimental. [Grille et retours Slang](../../../../../build/kirari-bake/rife-motion-runtime/production-p010-sequence-slang-span-v1/summary.json)

Les nouveaux horodatages placés dans les commandes Vulkan existantes vérifient le chemin GPU sur la paire P010 hors écran. Ils mesurent 329,37 ms cumulés pour les six soumissions SPAN NCNN. Avec SPAN Slang scalaire, l'enveloppe entre la dernière estampille RIFE et la première du warp prend 1 044,25 ms et inclut les intervalles d'ordonnancement. Le passage où SPAN est déjà en cache mesure 21,18 ms pour RIFE et 0,40 ms pour le warp chez NCNN. Chaque chiffre correspond à un seul rejeu instrumenté. [Horodatages Vulkan](../gpu-phase-timestamps/README.md) · [Données de la paire](../../../../../build/kirari-bake/rife-motion-runtime/phases-span-slang-time-v1)

La mise à jour de l'instant RIFE ne modifie que le premier mot du plan 6 quand les deux sources sont retenues. Sur la même paire, ses deux sorties 4K sont bit-identiques aux sorties avec préparation intégrale. Elle enlève 8 159 groupes de la soumission par instant réutilisé. Le passage instrumenté ne démontre aucun gain de durée. La variante reste activée par la présence du shader expérimental `update_pair_time.spv`. [RIFE](../../rife-entry/update_pair_time.slang) · [Échantillon brut](../../../../../build/kirari-bake/rife-motion-runtime/phases-span-slang-time-v1/sparse-v2.json)
