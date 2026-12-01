# Fenêtre TemporalFix S1 autonome — backend Vulkan de Kirari

30/11/2026. **Implémentation compilée, qualification GPU restante.** Expérience isolée : aucune source ni route lecteur modifiée, aucune nouvelle bibliothèque, pas d'autotune, pas de GPU exécuté à ce stade. Elle assemble les cinq pièces ONNX stock et les shaders de colle du [dossier parent](../README.md), sans reconstituer un runtime ONNX. Première forme S1 demi-1080p : sept images CHW FP16 à 1920×1080, réseau 960×540, six appuis, plans NCHW stock.

## Contrats et identité

[`qualify.py`](qualify.py) réutilise la fonction `manifests(1)` de `tfix_portable_import.py`: manifeste encoder (`.tfixfused`, 1 pièce) et manifeste window (4 pièces), format, rôle, half, hauteur/largeur, taille et SHA vérifiés. La source S1 entière est `90deed0d4b672c918e112a760107455a9a1689db22b5b45311b23953ab3dd35f`. Chaque pièce est comparée aux preuves d'import 30/30 de `tfix-stock-import-20261130/summary.json`, pas à un ONNX nouvellement recoupé ou retouché. [`cpu-plan.json`](cpu-plan.json) épingle modèles et pièces, huit SHA SPIR-V, SHA exécutable et les vrais oracles. `window.cpp` vérifie à l'import puis au chargement que chaque graphe a exactement une entrée/sortie FP16 NCHW aux formes suivantes (issues de `kernels/spec/tfix_fused.h`).

| Graphe | Entrée | Sortie | Dispatchs CPU abaissés (Ada synthétique fixe) |
|---|---|---|---:|
| encode | 1×3×540×960 | 1×4×540×960 | 5 |
| bloc0 | 6×15×68×120 | 6×11×17×30 | 7 |
| bloc1 | 6×26×135×240 | 6×11×34×60 | 11 |
| bloc2 | 6×26×270×480 | 6×11×68×120 | 11 |
| conf | 6×25×270×480 | 6×1×270×480 | 3 |

Les cinq importations/lowerings complets `prepare_graph → default_choices → lower → shader_hashes` ont réellement réussi CPU (`cpu-plan.log`). Les noyaux exposés sont `net_conv_coopmat_f16`, `net_conv_f16`, `net_resize_f16` ; aucun `scratch_bytes` graphe dans ces programmes CPU (ce n'est **pas** une arène nulle ni une estimation de VRAM de pointe). Cible physique et choix réels seront journalisés seulement au run GPU. Le build Release d'un seul TU réutilise les archives CMake déjà disponibles, identiques à `graph-vulkan`, avec `-Werror` ; première compilation refusée pour conversions signées/non signées, corrigées par conversions explicites bornées et `static_assert`, puis compilation et lien exit0. Aucun rebuild de bibliothèque : binaire 5,2 Mio SHA `b58eb21d5800647a8213efbec12e7bc99aea55863ccdd0611df11141fff55df0`.

## Assemblage réellement codé

`VulkanBackend::create/build/load/enqueue` charge les cinq `VulkanEngine` natifs de Kirari. Le cache de pipelines public `PipelineCache::get(PipelineDesc{.spirv=…})` accepte les modules externes qui vivent autant que le cache ; `Recorder::begin/dispatch/finish` et `BackendQueue::submit` enregistrent la colle sur la **même instance Vulkan, même VkDevice et même voie de soumission** que le moteur. On conserve `Lane::Upscale` pour toutes les étapes. La timeline de `BackendQueue` et les barrières de `Recording` ordonnent les dépendances sur GPU. Pas de deuxième device ni CPU entre les blocs. Aucun engagement sur le recouvrement, le nombre réel de soumissions internes ou l'absence d'attentes hôte internes au moteur ; ces points restent à observer.

```text
H2D RGB7 (une fois)
 └─[pool → encode graphe → pyramide] ×7 dans TfixPacked
     └─ X0 → bloc0 → X1 → bloc1 → X2 → bloc2
         └─ conf_full → conf → tête → blend → half_out
             └─ fin timeline + D2H net et RGB original corrigé
```

Tous les offsets suivent les fonctions C++ de production `tfix_packed`, `tfix_layout`, `tfix_level`, `tfix_block_x/y`, `tfix_in_ld/out_ld`, alignements 256 octets. Le demi-RGB, les traits et les pyramides des 7 images sont écrits directement dans des sous-vues alignées de packs (un seul `VkBuffer`). La vue de chaque entrée/sortie graphe est le **même VkBuffer** et son offset (type `Tensor.handle` / `Tensor.offset`), contrôlé en taille et transmis à `VulkanBackend::enqueue` : encoder entre image et traits, B0-B2 entre X et Y, conf entre entrée/sortie de tête. Contrairement aux harnais isolés, il n'y a pas de helper `seed` ni de copie hôte entre les frontières. Les graphes gardent cependant leurs arènes, poids et transformations : une vue directe ne prouve pas trafic nul, absence de reformat interne ou optimisation de chemin lecteur.

Les sept vues `packed` sont contiguës dans cette expérience ; une vraie intégration qui reçoit sept vues indépendantes du cache lecteur ne doit pas supposer leur contiguïté. Il faudra sept descripteurs ou une allocation persistante réellement compatible, sinon chiffrer la copie. De même le scratch de confiance matérialisé est pédagogiquement simple mais **coûteux**, alors que le CUDA optimisé réutilise une tuile partagée. Le code ne fusionne ni les graphes ni les dispatchs. Les temps de lecture et la parité temporelle ne sont pas mesurés.

| Allocation explicite (hors arènes/poids/cache driver) | Octets |
|---|---:|
| RGB source 7×3×1080×1920 | 87 091 200 |
| 7 × TfixPacked | 67 481 344 |
| TfixLayout + sortie RGB externe (jointe pour le harnais) | 110 969 600 |
| Scratch cellules confiance | 37 324 800 |
| Total explicite | 302 866 944 |

Ces quatre vues respectent des limites de range et d'alignement testées sur le device au démarrage ; refus si plage max insuffisante ou alignement ne divisant pas 256. L'expérience impose l'UUID RTX 4070 Ti attendu et FP16. Le prototype empoisonne toutes les destinations avant les calculs, refuse NaN/Inf des sorties, conserve les enregistrements, modules et buffers jusqu'à la fin timeline. La copie initiale H2D RGB est de 87 091 200 octets ; les copies D2H finales de deux sorties sont 3 110 400 et 12 441 600 octets. Les uploads de poids internes restent à l'ouverture de chaque graphe. Aucune copie interstage n'est **ajoutée par le harnais**, pas d'affirmation de zéro-copy lecteur. Les résultats CPU prouvent des interfaces compatibles, pas encore l'acceptation des descripteurs/pipelines ni la qualité GPU.

## Qualité préfixée de la vraie fenêtre et prochaine étape

Entrée réelle `first013` (PTS 0,542–0,792 s) conservée dans `/tmp/kirari-tfix-window-n2.lA0mNq/fixtures`, exactement la capture et la source S1 de `reports/tfix-window-n2-20261130/fixture-manifest.json`. Le wrapper relit *les trois fichiers* et vérifie SHA/tailles avant chaque run (RGB 87,1 Mo, net FP32, sortie finale FP32). Il ne les duplique pas. `--first 2` est l'autre vraie fenêtre déjà qualifiée par le banc CUDA ; aucun nouveau modèle/vidéo ni téléchargement. Si le scratch existant disparaît, la recette CPU `reports/tfix-window-n2-20261130/fixtures.py` peut le régénérer dans une zone RAM dédiée sous contrôle d'espace, pas en contaminant le cache lecteur.

La porte de qualification de cette **expérience de chaîne**, indépendante de celle de la colle synthétique, reprend à l'identique le PSNR minimal **52 dB** du banc fenêtre CUDA : sortie net 960×540 et sortie RGB 1080p, contre les deux oracles CPU FP32 (graphe S1 entier promu FP32, correction demi-résolution). Aucune valeur non finie, compte exact des codes, PSNR, RMS, max/p99 abs et SHA journalisés. Ne pas confondre la qualité réseau ponctuelle et une fidélité vidéo réelle ; les seuils de qualification du lecteur, variations temporelles/coupes/seeks restent à traiter. La fixture CPU observe les deux sorties sans prétendre à l'identité CUDA brut, notamment différences FMA et coins documentées dans la colle. Le run ne mesure aucun temps de performance; timeout 180 s, aucun reroll.

```bash
job="$PWD/reports/portabilite-kirari-20261130/slang-cubecl/tfix-glue/window-vulkan"
python "$job/build.py"             # CPU seul, un TU
python "$job/qualify.py" --cpu-record  # CPU seul, cinq graphes + SHA/oracles
# Après qualification séparée de la colle et réservation RTX explicite :
python "$job/qualify.py" --local-authorized --out "$job/gpu-first013-quality-20261130"
```

Le wrapper impose deux locks Kirari, driver et UUID, sorties neuves, cache isolé éphémère dans `/dev/shm`, et conserve seulement les deux sorties brutes RAM pour diagnostic même si la porte échoue, avec chemin dans le reçu. Il ne recharge aucun cache produit. Ne pas promouvoir une route sur un succès isolé. Si une porte échoue : conserver le résultat et localiser l'intermédiaire, commencer par la colle déjà préparée sous harnais indépendant. Si elle passe : reproduire sur `first002`, puis envisager un corpus plus riche, captures CUDA intermédiaires, tests vidéo et une vraie intégration résidente (mémoire/cache invalidation et interop) examinée séparément. Aucun classement de performance ni recommandation de runtime TFix n'est établi ici.
