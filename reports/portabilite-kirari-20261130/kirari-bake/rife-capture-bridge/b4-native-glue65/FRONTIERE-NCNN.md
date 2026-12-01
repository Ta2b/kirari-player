# Raccord de B4 au moteur Vulkan NCNN

Le candidat privé `GLUE65_NCNN_FRONTIER=1` lit directement les vues `VkMat` du moteur et enregistre la chaîne du nœud 65 à la tête dans un seul `VkCompute`. Il conserve la variante de capture CUDA, qui se recompile à l’identique après normalisation des métadonnées et identifiants SPIR-V. La voie de production reste celle de [MotionDevice](/home/ta2b/Documents/Ultimate-Anime-VideoPlayer/src/gpu/vulkan/backend/shared_models/rife_ncnn_device.cpp:422).

| Frontière | Vue de MotionDevice | Shader B4 privé |
| --- | --- | --- |
| Paire et instant | NCHW11 FP16 dense, 1920×1088, cstep 2 088 960 | Descripteur existant, sans conversion |
| Encodages A/B | 4 canaux FP32, 1920×1088, pack1 ou pack4, cstep en groupes | Lecture directe et arrondi FP16 RTE de chaque texel avant interpolation |
| Y0, Y1, Y2 et Y3 | 52 canaux FP32, pack1 ou pack4, 120×68, 120×68, 240×136 et 480×272 | Lecture CRD directe et arrondi FP16 RTE avant relèvement, sans padding des quatre canaux inutilisés |
| X4 et Y4 | X4 planaire 28×1088×1920 FP32, consommé par B4 NCNN. Y4 FP32 consommé par la finition. | Le nœud 65 garde X4 dans sa tuile. HWC16 FP16 960×544 vers 66 et HWC4 FP16 1920×1088 vers la tête. HWC32 FP16 480×272 du nœud 66 aux huit résiduels et à la tête. La tête garde Y4 intermédiaire dans le calcul. |
| Flot et masque | Quatre et un plans FP16 denses, 1920×1088 | Écriture dans les vues de sortie du lecteur |

Un `cstep` compte des groupes packés. Le descripteur conserve l’offset du `VkMat`, puis l’index scalaire est `((canal / pack) × cstep + pixel) × pack + canal % pack`. Le shader lit la phase CRD `4 × canal + 2 × (y & 1) + (x & 1)`. Le bloc de poussée de 48 octets transmet les six couples `pack,cstep` dans l’ordre A, B, Y0, Y1, Y2, Y3. `frontier_words` vérifie formes, type, refus des tailles impossibles et pas avant enregistrement.

Une conversion autonome de toutes les vues FP32 en copies CUDA denses ajouterait 104 186 880 octets de lecture et 53 529 600 octets d’écriture, soit 150,41 Mio de trafic logique pour des encodages neufs, hors accès aux entrées par le shader. La variante privée réalise ces conversions aux lectures, avec des arrondis qui peuvent être répétés en bord de tuile. X4 planaire représente 233 963 520 octets dans le moteur actuel, avant une éventuelle relecture par B4. Le chemin privé garde au plus 50 135 040 octets répartis entre les deux sorties du nœud 65 et deux tampons HWC32 alternés. Ces chiffres décrivent les tailles de vues. Ils ne mesurent ni DRAM ni cadence.

## Enregistrement privé

`ncnn_frontier.h::record_b4` reçoit le `VkCompute` existant, les six `VkMat` et les pipelines et poids créés au chargement. Après B3, le raccord proposé remplace l’allocation de X4, la colle logique du quatrième bloc, l’extraction NCNN B4 et la finition standard. Les nœuds 65, 66, les huit résiduels et la tête sont enregistrés dans le même lot. `Scratch` et les poids restent référencés jusqu’à la fence. La soumission asynchrone et ses points timeline restent sous la responsabilité du moteur. Si le raccord échoue après le début de l’enregistrement, celui-ci doit être abandonné en entier.

Les spécialisations des quatre pipelines sont `[1920,1088]` pour le nœud 65, `[960,544]` pour 66, `[480,272]` pour les résiduels et `[480,272,32,4,2088960,2088960]` pour la tête. Le descripteur de flot compact entre 65 et la tête reste HWC4. Le flot final reste planaire. Les quatre pipelines utilisent 128 fils et quatre sous-groupes de 32. Contrôler les capacités activées du VkDevice emprunté avant de choisir cette voie, notamment modèle mémoire Vulkan et portée Device, stockage 16 bits, shaderFloat16, matrices coopératives KHR FP16 M16N16K16 et au moins 12 descripteurs de stockage disponibles. Le pilote doit respecter la taille de sous-groupe requise par cette géométrie. Ces exigences vont au-delà du garde de stockage 16 bits du moteur NCNN actuel.

## Preuves CPU et limites

- Le shader de frontière compilé en C++ donne 1 904 lectures et conversions exactes contre le cast FP16 indépendant, pour deux largeurs de canaux et pack1/pack4 avec cstep rembourré. Les 44 gardes sont intactes. Le code hôte refuse une forme erronée et un cstep hors plage. La réflexion NCNN reconnaît 12 liaisons, 12 constantes de poussée et 2 spécialisations. `spirv-val` valide le module Vulkan 1.2.
- `prepare_frontier_weights.py` produit le filtre FP16 à 2 304 mots et ses 32 paramètres d’épilogue depuis le sous-graphe B4 authentifié. Le générateur hôte CUDA archivé a reproduit chaque mot de ce paquet à partir du manifeste du lecteur. Il a aussi reproduit les 2 304 mots et 64 paramètres du nœud 66 relevés en CUDA. La comparaison directe du tampon GPU du nœud 65 reste en attente. [Preuve indépendante du packer](POIDS-NATIFS.md)
- Le test à entrée CUDA départage l’indexation et l’arithmétique de la colle. Le test dans le moteur doit comparer séparément les mêmes valeurs FP32 de E/Y avec et sans matérialisation de la frontière, puis le résultat de bout en bout avec le témoin CUDA. Arrondir les Y du moteur NCNN restitue leur frontière FP16 et peut laisser un écart issu du calcul FP32 des réseaux en amont. L’ordre FMA du filtre est reproduit dans le code par `GLSL.std.450 Fma`. La garantie fusionnée sur d’autres pilotes reste à vérifier. [Contrat Vulkan](https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_shader_fma.html)

Les preuves et fichiers sont dans [rife-b4-ncnn-frontier-cpu-v1](/home/ta2b/Documents/Ultimate-Anime-VideoPlayer/build/kirari-bake/rife-motion-runtime/rife-b4-ncnn-frontier-cpu-v1/). Le module `glue65-ncnn-coop.spv` a pour SHA-256 `d5c7efcd756d2cc9035333589bdeaeb4e965dda6fdc5ea5a38ae29e02ef48714`. Aucun essai GPU ni branchement dans les sources du lecteur n’a été réalisé.

```bash
p=reports/portabilite-kirari-20261130/kirari-bake/rife-capture-bridge/b4-native-glue65
out=/tmp/kirari-b4-glue65-frontier-20261201
sdk=/tmp/kirari-ncnn-adopt-src/rife-install
export LD_LIBRARY_PATH="$PWD/build/rd-slang/usr/lib"
bash "$p/compile.sh" "$PWD/build/rd-slang/usr/bin/slangc" "$out"
bash "$p/check_frontier_cpu.sh" "$PWD/build/rd-slang/usr/bin/slangc" \
  "$PWD/build/rd-slang/usr/include/shader-slang" "$sdk" "$out"
model=build/chantier-nvidia/upgrade-11.5-20261130/rife-motion-b2-stage-v1/models/rife_v4.25-fusion3-1088x1920-de0fb71ae50fe082-bloc4.onnx
"$HOME/.local/share/kirari-modelopt/venv/bin/python" -B "$p/prepare_frontier_weights.py" "$model" \
  /tmp/kirari-b4-stride2-capture-20261201/nia-b4-native "$out/model-packet"
```
