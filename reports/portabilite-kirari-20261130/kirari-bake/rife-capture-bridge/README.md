# Frontières du rejeu RIFE 4.25 mouvement

Le prévol rattache les six captures CUDA de RIFE 4.25 mouvement aux six partitions ONNX authentifiées et à leurs paquets NCNN. La capture utilise une image remplie de 1088 × 1920. Le contrat du lecteur expose du FP16 planaire, une entrée de 11 plans et deux sorties, le flot de 4 plans et le masque de 1 plan. Le verdict du prévol est `verified_static_boundary` et la liaison en lecture reste `refused`.

| Partition | Entrée logique NCHW | Sortie logique NCHW |
|---|---|---|
| E | 1 × 3 × 1088 × 1920 | 1 × 4 × 1088 × 1920 |
| B0 | 1 × 15 × 136 × 240 | 1 × 52 × 68 × 120 |
| B1 | 1 × 28 × 136 × 240 | 1 × 52 × 68 × 120 |
| B2 | 1 × 28 × 272 × 480 | 1 × 52 × 136 × 240 |
| B3 | 1 × 28 × 544 × 960 | 1 × 52 × 272 × 480 |
| B4 | 1 × 28 × 1088 × 1920 | 1 × 52 × 544 × 960 |

PNNX convertit chaque partition à partir de son ONNX de production promu en FP32. Les six chargent sur CPU avec les blobs `in0` et `out0` et déclarent des couches compatibles Vulkan. Les formes sont établies par l'inférence de formes ONNX sur les fichiers authentifiés. La sonde de chargement NCNN ne renseigne aucune forme de blob. Ce prévol ne mesure ni les sorties numériques des partitions ni la précision ou la résidence Vulkan de leur exécution.

Les paquets NCNN entiers 4.25 et 4.22 lite présentent chacun une entrée de 11 plans et une sortie RGB de 3 plans. Leurs interfaces excluent leur substitution au moteur mouvement et elles ne permettent pas de réutiliser l'encodage d'une image. Le modèle 4.22 lite a de plus quatre blocs et sa propre découpe.

Le format de paire réserve les plans 0 à 5 aux deux images, le plan 6 à l'instant et les plans 7 à 10 aux constantes de grille. La colle fusionnée reconstruit sa grille en unités pixel. Le lecteur CUDA peut limiter la mise à jour de l'instant au premier élément du plan 6 quand seule la chaîne fusionnée en dépend. La liaison Vulkan doit fournir l'instant dans la forme lue par sa colle et respecter la fenêtre et le remplissage du lecteur.

## Ordres et durée de vie

Les intervalles ont pour source la capture brute et l'[inventaire de rejeu](../../graph-recipe-probe/rife-replay/rife-425-replay-v1.json). Les six captures totalisent 502 nœuds. Les intervalles opaques TensorRT sont rattachés par frontière ONNX. Les fusions CUDA hybrides `glue3+B3` et `glue4+B4+finish` sont décomposées en frontières logiques. La voie CUDA peut grouper les canaux par pixel ou conserver seulement le flot compact du dernier bloc, selon le moteur. Ces layouts internes ne constituent pas le format des tenseurs NCNN.

| Mode | Captures | Préfixe avant `entry → B0 → glue1 → B1 → … → B4 → finish` |
|---|---|---|
| Both | 0, 1, 2 | cast, E(A), E(B) |
| Second | 5, 6 | cast, transfert B précédent vers A, E(B) |
| None | 4 | réutilisation de E(A) et E(B) |

Le lecteur conserve la décision de réutilisation. `Second` exige la continuité d'ingestion A = B précédente et un encodage précédent valide. `None` exige les mêmes images et la même vue du tampon. Une coupe, un saut, une B lissée ou une passe en échec déclenche `Both` à la reprise. La clé doit inclure le moteur, la forme, la voie, l'identité et la génération du tampon, sa vue, ainsi que l'identité des deux images ou l'indice de continuité fourni par le lecteur. Les encodages sont publiés à la fin d'une passe réussie. Leur durée de vie couvre le dernier consommateur côté GPU.

Le mode chaud `first_block=2` reprend `Y0` et `Y1` seulement quand le lecteur l'autorise et que les tampons sont intacts. Chacun des trois modes garde son ordre de reprise segmenté à partir de `glue2`. Aucun intervalle CUDA n'atteste ce cas.

La règle partagée porte sur les encodages à recalculer et les données qui restent valides. Le backend CUDA permute les deux emplacements lors d'une paire suivante. Le backend Vulkan Kirari actuel soumet une copie de B vers A. Le nouveau chemin doit pouvoir lier les mêmes deux emplacements sous des rôles différents, avec un suivi du dernier consommateur avant réutilisation. Toute modification de la règle de réutilisation se qualifie ensuite dans les deux moteurs, avec les mêmes transitions de lecture.

## Frontière Slang

- `cast` convertit les six plans RGB d'entrée en FP32 pour E. L'instant est livré à la colle.
- `entry` mélange les images, leurs encodages et l'instant lors de la réduction d'entrée de B0.
- `glue{k}` lit A, B, l'instant, les deux encodages et chaque `Y0…Y{k−1}`. Elle assemble `X{k}` par réassemblage des 52 canaux, relèvement, cumul du flot en unités pixel, échantillonnage bilinéaire et réduction d'entrée.
- `finish` lit le flot cumulé aux canaux 24 à 27 de `X4` et la sortie `Y4`. Elle écrit le flot final et le masque après sigmoïde. La sortie RGB du graphe entier intervient en aval de cette frontière dans le contrat mouvement du lecteur.

La sonde Slang GridSample du paquet entier couvre une autre frontière. La preuve attendue ici inclut chaque colle fusionnée, les transitions FP16/FP32 aux entrées et sorties, les comparaisons de `Xk`, `Yk`, flot et masque, la conservation de la paire, puis un rejeu du lecteur sur son propre VkDevice.

La sonde d'entrée Slang et son pont vers B0 FP32 ont passé les quatre combinaisons de disposition sur le VkDevice de Kirari. Les deux sorties correspondent bit à bit à l'oracle sur 489 600 valeurs par combinaison, au profil de capture 1920 × 1088 → 240 × 136. Cette sonde utilise des tampons synthétiques et vérifie aussi le canal de remplissage du chemin HWC16. [Reçu RTX](../rife-entry/replay-borrowed-4070ti.txt)

## Reproduction du prévol

Depuis la racine du dépôt, sur le poste de preuve, avec les outils PNNX et NCNN déjà construits et les captures d'origine présentes.

```bash
set -eu
py="$HOME/.local/share/kirari-modelopt/venv/bin/python"
tools_dir=/tmp/kirari-bake-tools.70cB0H
bake=reports/portabilite-kirari-20261130/kirari-bake
models=build/chantier-nvidia/upgrade-11.5-20261130/rife-motion-b2-stage-v1/models
out=$(mktemp -d)
for stage in encode bloc0 bloc1 bloc2 bloc3 bloc4; do
  OMP_NUM_THREADS=1 "$py" -B "$bake/bake.py" \
    --onnx "$models/rife_v4.25-fusion3-1088x1920-de0fb71ae50fe082-$stage.onnx" \
    --pnnx "$tools_dir/pnnx" --audit "$tools_dir/ncnn_audit" --precision lift-fp32 \
    --output "$out/$stage.json" --artifact-dir "$out/$stage"
done
"$py" -B "$bake/rife-capture-bridge/verify.py" --partitions "$out" > "$out/bridge.json"
```

Le reçu de travail et les paquets expérimentaux se trouvent dans `build/kirari-bake/rife-capture-bridge-v1`. Le vérificateur de frontière accepte les chemins d'un autre prévol via `--generation` et `--partitions`, puis contrôle les empreintes, les intervalles, l'ordre, les formes ONNX et les blobs NCNN.

## Rejeu mouvement des six partitions sur le périphérique Kirari

`motion_replay.cpp` charge E et B0 à B4, vérifie que les couches s'exécutent en Vulkan, et enregistre le calcul et la colle Slang dans le même `VkCompute`. Les fichiers SPIR-V d'entrée et de sortie NCNN sont préparés par `prepare_motion_shaders.sh`. Le réflecteur NCNN 20261020 reconnaît le type des push constants par l'OpName `parameter`. La préparation ajuste exclusivement ce nom de débogage sur les shaders concernés et valide les modules pour Vulkan 1.2.

Sur la RTX 4070 Ti (pilote 620.73.04), les trois appels réutilisant les encodages ont calculé deux, zéro et un nouvel encodage respectivement. Les flots et masques du deuxième et du troisième appel sont identiques bit à bit à leurs recalculs complets. La seule entrée provient d'une fixture hôte. Les deux sorties sont lues après le calcul pour le contrôle numérique. Le contexte Kirari reste valide après arrêt de NCNN. [Journal et compteurs](motion-replay-gpu-v3.txt)

Le mode `--diagnose-tail` trace les entrées et sorties du dernier bloc d'une seule paire. `motion-fixture.py compare-capture` vérifie le SHA de la paire Nia, déclare le moteur de l'archive et compare les deux exécuteurs à ONNX Runtime. Le témoin archivé est le rejeu Vulkan B2 historique. Le flot accumulé à l'entrée de B4 diffère de 0,00066 pixel au p99. L'écart de masque avec le témoin et ONNX est d'environ 0,060 en moyenne. À entrée égale, le bloc B4 NCNN reproduit son sous-graphe ORT FP32 avec un écart maximum de 0,000053 sur les logits du masque. Les encodages E reproduisent leurs sous-graphes ORT à 0,00000132 près. Les principales différences apparaissent dans les caractéristiques d'encodage gauchies à l'entrée de B4. Le warp RGB, les surfaces du décodeur, l'affichage et la cadence sont hors du périmètre de ce rejeu.

Le diagnostic CPU à flot égal reproduit le warp RGB exactement sur 130 560 pixels. Les caractéristiques encodées concordent avec la version Slang à 0,000244 près. Remplacer les coordonnées pixel par la grille normalisée stockée dans la paire, comme dans l'ONNX, change sensiblement ces caractéristiques. Le témoin issu du moteur CUDA/TensorRT reste nécessaire pour établir la parité du port.

La finition utilise désormais l'arrondi FP16 explicite partagé avec l'entrée Slang. Sur les entrées GPU de B4, sa sortie de flot est bit à bit identique à la référence NumPy. Le masque diffère sur 146 mots d'un pas FP16 au plus. Les trois modes de réutilisation sont vérifiés de nouveau sans écart. L'écart de masque global avec le témoin B2 est toujours d'environ 0,060 en moyenne. [Reçu du rejeu et mesures](motion-ncnn-4070ti.json)

Le moteur NVIDIA du lecteur a ensuite calculé exactement la même paire, avec le cache et le verdict natif de l'archive de production. Les plans TensorRT de E à B4 ont conservé leurs empreintes. Vulkan et CUDA produisent des flots proches (erreur absolue moyenne de 0,000182 pixel) et des masques proches (erreur moyenne de 0,001159, p99 de 0,007324). Chacun des deux moteurs diffère du masque ONNX d'environ 0,060 en moyenne. Ce témoin chiffre la parité du port sur cette paire. La qualité à l'écran et les autres cas doivent encore être vérifiés. [Sonde du moteur du lecteur](cuda-witness/README.md) · [Comparaison](motion-ncnn-vs-cuda-4070ti.json)

Le même consommateur CPU indépendant `mixed_motion_cpu.physical_warp`, appliqué aux deux champs capturés sur GPU, donne 94,10 dB en 1080p et 93,71 dB en 4K. L'entrée RGB, le recadrage et l'arrondi du consommateur sont identiques. Ce contrôle isole l'effet des différences de flot et de masque sur cette image. La passe de warp GPU et la présentation HDR doivent encore passer le contrôle de lecture. [Reçu du consommateur CPU](motion-physical-warp-4070ti.json)

Le mode `--warp-direct` enregistre ensuite les deux passes dans le même `VkCompute` que le calcul du flot et du masque. Les shaders lisent directement ces tampons, et les deux téléchargements de contrôle concernent uniquement les images finales. Sur la RTX, les sorties 1080p et 4K sont bit à bit identiques au warp CPU indépendant appliqué aux champs Vulkan. Contre le warp CPU des champs CUDA/TensorRT, elles restent à 94,10 et 93,71 dB. Le cas 4K agrandit les deux entrées par répétition des pixels. SPAN, le grade HDR et la présentation ne sont pas exercés par cette sonde. [Reçu du warp GPU](motion-warp-direct-4070ti.json)

Le mode `--present-offscreen` adopte le périphérique créé par libplacebo et son verrou de file. Le calcul NCNN/Slang signale une timeline. Le shader Vulkan de production `ring_store_f16` lit directement le tampon résultant, écrit le vrai slot `PlaceboRing` et le publie. Libplacebo le reprend, en produit une texture de contrôle et rend le slot. Deux instants différents réutilisent le même slot, aux valeurs 1/2 puis 3/4. Avec les entrées 4K de diagnostic, le premier rendu est exact à zéro code RGBA16 et la seconde image diffère bien de la première. Seul le contrôle final lit vers l'hôte. Le test part de la paire Nia archivée et utilise un rendu hors écran. [Résultat libplacebo](motion-present-4070ti.json)

Avec le paquet SPAN Balanced en argument supplémentaire, le warp consomme les deux sorties SPAN 4K sans copie hôte. Le correctif NCNN initialise le score matériel de l'appareil emprunté avec la fonction standard (62 sur cette RTX). La limite de sécurité NCNN reste inchangée. Le premier instant utilise quatre soumissions explicites et déclenche encore quatre soumissions synchrones internes de NCNN pendant SPAN. L'instant suivant réutilise les deux résultats SPAN et les encodages RIFE, avec deux soumissions explicites et zéro implicite. Sur la sortie RGBA16 du premier instant, le rendu combiné donne 112,27 dB face à l'oracle ORT SPAN et au warp CPU à champs RIFE constants. Il reste à éliminer les quatre attentes, à qualifier les images FFmpeg sur le périphérique de présentation et à passer la lecture HDR dans la fenêtre. [Résultat combiné](motion-span-present-4070ti.json) · [Compilation](build_presentation.sh)

Le paquet partitionné conserve les mêmes poids NCNN et regroupe trois tranches par soumission sur cette RTX. Les deux sorties RGBA16 rejoignent le graphe monolithique bit à bit. Le premier instant demande huit soumissions explicites, le second une seule, tous deux sans soumission NCNN implicite. [Partitionnement](../../diagnostic-nvidia-x4/span-partitions/README.md)

### Vidéo matérielle et réseaux sur le même périphérique

Avec l'option `media` à la compilation, les modes `--present-media-p010` et `--present-media-nv12` relient les images FFmpeg au rejeu. La conversion RGB est celle de Kirari. Les deux points FFmpeg alimentent une jointure Vulkan, puis `prepare_pair.slang` prépare la paire directement sur GPU. Les deux encodages, les blocs mouvement, les deux SPAN Balanced et le warp rejoignent le ring réel. Seul le rendu de contrôle est lu vers l'hôte.

Sur l'extrait 1080p 10 bits, la comparaison contre le même pipeline alimenté par l'oracle RGB CPU donne 97,34 et 95,21 dB aux deux instants. Le parcours H.264 NV12 1080p passe aussi. Les deux essais sont hors écran et travaillent sur une paire sélectionnée. L'application du grade HDR, les coupes, la cadence et la reprise de lecture ne sont pas couvertes. [Mesures P010](motion-decoded-p010-4070ti.json) · [Journal NV12](motion-decoded-nv12-4070ti.txt)

Le paquet B4 optionnel conserve le corps NCNN FP32, prépare ses valeurs FP16 avec arrondi RTE et exécute la tête coopérative Slang. La variante est refusée si les fonctionnalités nécessaires ne sont pas activées. Sur le même extrait P010, elle donne 92,13 et 88,03 dB face à la tête NCNN du rejeu combiné. La première soumission passe de 4 059 324 à 3 726 048 groupes. Les comptages ne remplacent pas une mesure de lecture. En banc isolé sur la paire CUDA capturée, les deux médianes coopératives valent 0,179 ms, les médianes scalaires 3,35 et 3,25 ms. L'échange de tampons et la tête NCNN d'origine sont hors de ce dernier chronométrage. [Rendu B4 coopératif](motion-decoded-p010-b4-coop-4070ti.json) · [Mesures isolées B4](b4-native-head/timestamps-4070ti.json)
