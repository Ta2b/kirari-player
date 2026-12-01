# Portage Slang et NCNN dans Kirari

## Architecture

Le chemin visé garde le périphérique Vulkan du lecteur partagé avec FFmpeg et libplacebo.

```text
FFmpeg Vulkan Video → image NV12/P010 → Slang → VkMat → NCNN → VkMat → Slang → image du ring → libplacebo
                                       └──────────── même VkDevice et mêmes allocations ────────────┘
```

Le premier shader écrit les pixels directement dans le format d'entrée accepté par le réseau. Le post-traitement lit la sortie dans son format réel et écrit dans l'image de destination du ring. Cela retire les copies de frontière, sous réserve de qualifier aussi le packing interne de NCNN. Une transformation image → tenseur conserve sa lecture et son écriture GPU. Pour les sources décodées par une API incompatible avec le chemin Vulkan du lecteur, la copie déjà prévue par Kirari demeure mesurable. [Frontières Vulkan actuelles](../../../docs/ARCHITECTURE.md)

Le SDK NCNN 20261020 permet de chaîner les shaders Slang et l'inférence via `VkCompute::record_pipeline` et les entrées/sorties `VkMat`. En revanche, la présentation et le décodage de Kirari utilisent déjà un périphérique du lecteur, et l'API publique de NCNN crée son propre `VkDevice`. Deux objets Vulkan de la même carte ne partagent pas leurs handles. Pour le lecteur, le chemin privilégié est une adoption explicite du contexte Kirari par NCNN. Le chemin avec périphérique NCNN séparé reste un témoin compute. Un pont externe multi-OS apporterait un second appareil, des extensions supplémentaires et davantage de synchronisation. [Audit d'interop NCNN 20261020](../ncnn-mnn/interop-kirari.md)

Le correctif privé d'adoption NCNN a passé la sonde CPU avec des prises et libérations du verrou équilibrées, y compris sur les échecs injectés. Il ne détruit ni n'attend globalement le périphérique emprunté. Sur RTX, le `VkContext` de Kirari a créé le périphérique et prêté sa file à NCNN. La chaîne Slang–ReLU–Slang passe les 105 valeurs exactes. La file accepte une nouvelle soumission de Kirari après `destroy_gpu_instance`. La sonde est synchrone et utilise le contexte de calcul du lecteur hors présentation. Le partage avec libplacebo garde ses propres vérifications de durée de vie et de synchronisation. [Correctif d'adoption](adopt-device/README.md) · [Reçu GPU](zero-copy-kirari-owned-relu-4070ti.txt)

Le SDK officiel Linux est construit avec `NCNN_SIMPLEVK=1`. Une unité de compilation qui inclut à la fois ses déclarations Vulkan et les headers Vulkan de Kirari produit des définitions en double. Garder la frontière actuelle opaque entre les unités de compilation. Pour l'intégration qui emploie directement les deux API dans la même unité, valider une construction NCNN avec les headers Vulkan partagés et `NCNN_SIMPLEVK=OFF`.

## Ce que le lecteur doit prendre en charge

| Frontière | Point d'accueil et responsabilité |
|---|---|
| Appareil, files et capacités | Reprendre le contexte emprunté de `BackendInit::render` et le contrat de `vulkan::adopted_device`. Vérifier les extensions et fonctionnalités **activées**, la file et le verrou de soumission. Détruire le runtime, les pipelines, les allocateurs et les slots avant le périphérique Kirari. |
| Modèles et cache | Charger un paquet lié à l'empreinte du modèle, aux profils nommés, au format des buffers, à la précision et aux versions des outils. Vérifier les reçus lors de `prepare` et refuser le paquet entier en cas de contrat incompatible. Vérifier les couches sur l'appareil réel avant de déclarer la recette disponible. |
| Mémoire | Allouer un `VkMat` refcounté par slot. Respecter `elempack`, `elemsize`, `cstep`, offset aligné et taille. Valider chaque entrée et sortie dans `player_boundary.h`. Le premier shader écrit directement au format NCNN. Vérifier séparément les clones internes et les changements de packing. |
| Soumission | Commencer sur la file compute empruntée, avec dépendances écriture → lecture entre Slang et NCNN. Pour le lecteur, intégrer les points d'attente et de signalement existants à une soumission qui expose une complétion asynchrone. `submit_and_wait` permet le témoin compute. Son coût hôte doit compter à part en lecture. |
| Vie des images | Réutiliser les PTS et le ring du lecteur. Un slot est libre après le dernier consommateur, dont la présentation. Au seek, à la coupe ou au changement de recette, changer la génération, retirer les sorties périmées et laisser finir la lecture GPU des anciennes allocations. |
| Repli | Si un appareil, une couche, un layout ou une recette ne satisfait pas le contrat, remonter un refus nommé à l'appelant. Le moteur Vulkan actuel permet le repli sans chemin CPU silencieux de NCNN. |

Le lecteur garde le choix de cadence, la réutilisation par source/paire, les échéances et la politique HDR. La première intégration prépare la frontière de SPAN. RIFE doit ensuite conserver la distinction entre calcul par paire et calcul par instant, avec les mêmes conventions de flot et d'échantillonnage. TemporalFix doit conserver la fenêtre et les invalidations du lecteur. Le convertisseur peut détecter les opérateurs et préparer des sous-graphes, puis un shader Slang prend en charge les opérations qui demandent une implémentation spécifique.

## Politique de précision

1. **Référence.** Commencer avec activations et calcul FP32 côté GPU. Comparer à l'ONNX FP32 de référence, avec ses poids d'origine représentables exactement. Une promotion hors ligne de FP16 vers FP32 change les arrondis du calcul et reçoit une recette distincte.
2. **Profil de débit.** Tester d'abord le stockage FP16 avec calcul FP32. Tester ensuite l'arithmétique FP16 sur les blocs de convolutions qualifiés, en vérifiant les sommes de chaque implémentation et l'effet sur la sortie. Le stockage 16 bits et l'arithmétique FP16 font l'objet de vérifications distinctes. [Stockage Vulkan 16 bits](https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_16bit_storage.html) · [Arithmétique Vulkan FP16](https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_shader_float16_int8.html)
3. **Opérations sensibles.** Garder en FP32 les transformations de couleur, PQ et tone mapping, les coordonnées du warp, le calcul du flot et les réductions sensibles, jusqu'à preuve de parité du profil réduit. Écrire dans le format choisi à la frontière. Le modèle garde le domaine colorimétrique attendu par son entraînement. Le grade reste à sa place dans le lecteur.

La décision dépend de la fidélité des contours, du mouvement et du HDR, de la fréquence des copies et réorganisations, du coût de soumission, de la VRAM et du temps de présentation en lecture. Les seuils de qualité existants s'appliquent.

## Outil de conversion et audit

`convert_nvidia.py` assemble un dossier Vulkan à partir des captures CUDA attestées, des recettes des noyaux et des paquets NCNN. Le dossier contient les recettes, les poids, les shaders compilés et les empreintes des fichiers exportés. Le manifeste couvre aussi les étapes du backend NVIDIA situées hors capture, comme la lecture NV12/P010, le grade et le ring. Il rend le code 1 tant que la conversion du backend reste partielle, tout en conservant le dossier produit pour les essais.

```bash
bake=reports/portabilite-kirari-20261130/kirari-bake
py=/home/ta2b/.local/share/kirari-modelopt/venv/bin/python
"$py" -B "$bake/convert_nvidia.py" --out build/kirari-bake/nvidia-to-vulkan-local \
  --rife-proofs "$bake/rife-capture-bridge"
```

- **SPAN Balanced exact de la capture.** Les trois captures de 125 nœuds correspondent à la même recette. Le paquet refuse un modèle différent, ce que le témoin Sharp1 Performance vérifie. Le corps et l'épilogue SPAN s'exécutent dans NCNN entre deux shaders de disposition. Le rejeu du graphe 3 sur le périphérique Kirari emprunté passe l'oracle du cadre archivé avec une erreur maximale de 1,31 × 10⁻⁶. [Recette produite et rejeu](../../../build/kirari-bake/nvidia-to-vulkan-gpu-v2/span-balanced/recipe.json)
- **Warp CUDA spécialisé.** Le port Slang de `warp_blend<false,false>` garde les formats image, flot et masque FP16, calcule en FP32 et écrit avec arrondi RTE. La capture fixe deux dispatchs et leur dépendance. Chaque rejeu sur le périphérique emprunté donne 1 581 valeurs exactes par sortie, dont l'intermédiaire partagé, avec les gardes intactes. [Port et contrat](cuda-warp/README.md) · [Recette produite et rejeu](../../../build/kirari-bake/nvidia-to-vulkan-gpu-v2/warp-bilinear/recipe.json)
- **RIFE 4.25 mouvement.** Les six partitions authentifiées reprennent les frontières des 502 nœuds et trois ordres de réutilisation capturés. Les six sorties de partition passent l'oracle FP32 lors des essais isolés sur RTX. L'encodeur utilise l'image Nia et les cinq blocs utilisent des tenseurs synthétiques. Le graphe attend encore les shaders d'entrée, de transition et de sortie ainsi que la réutilisation des encodages. [Cartographie](rife-capture-bridge/README.md) · [Paquets et preuves](../../../build/kirari-bake/nvidia-to-vulkan-gpu-v2/rife-motion-425/recipe.json)

Le [convertisseur des captures CUDA](../graph-recipe-probe/kirari_convert.py) et la préparation NCNN ci-dessous ont chacun leur preuve. Le premier a régénéré 125 nœuds SPAN en 179 dispatchs et tiré trois ordres de rejeu de 502 nœuds RIFE 4.25 B2 sur le lecteur RC11. Son exécuteur cible l'ancien Vulkan Kirari. Les recettes décrivent les opérations, les ressources et les dépendances. Dans la nouvelle voie, les frontières TensorRT passent par les sous-graphes source, et les noyaux spécialisés doivent retrouver leurs contrats dans Slang. Le raccord des recettes historiques à ces nouveaux exécutants reste à faire. [Reçu du convertisseur CUDA Graph](../../../build/chantier-nvidia/graph-recipe-probe/kirari-convert-v1/conversion.json)

`bake.py` pilote PNNX 20261020 en prévol et appelle `ncnn_audit.cpp`. Le reçu enregistre les opérateurs ONNX, les formes d'entrée, les empreintes des outils et les erreurs de chargement ou de couches Vulkan. Le mode `direct` garde la précision du modèle source, et `lift-fp32` fait une seconde conversion explicite. Le verdict `cpu_loaded` indique un chargement NCNN et une vérification du registre Vulkan. `vulkan_pipeline` ajoute la création des pipelines sur la carte sélectionnée. L'inférence réelle avec preuve de résidence et comparaison indépendante est un contrôle supplémentaire.

L'option `--artifact-dir` sur un modèle seul crée un paquet expérimental avec `model.param`, `model.bin` et un manifeste versionné portant les empreintes et le reçu. Avec `--shader nom=source.slang --slangc chemin`, elle compile aussi les shaders SPIR-V, vérifie le binaire avec `spirv-val` et enregistre ses empreintes. Le dossier final est publié d'un bloc après réussite du prévol. La sélection côté lecteur doit également vérifier le modèle, le profil, la précision, les noms et le layout sur son propre contexte. Le test de paquet SPAN avec le shader de la sonde a vérifié les trois empreintes.

Les retouches manuelles de PNNX se font une fois par modèle. `--param-recipe` applique les changements seulement sur les empreintes ONNX et PNNX attendues, puis relance l'audit. Les deux ArtCNN remplacent `DepthToSpace` DCR ×2 par `PixelShuffle 0=2 1=1`. Les poids restent ceux de PNNX. Sur Nia, C4F16 et C4F32 ont chacun 24 883 200 valeurs dans la garde FP32 contre leur ONNX d'origine promu en FP32. Les erreurs maximales sont de 1,01 × 10⁻⁶ et 7,75 × 10⁻⁷. Les paquets sont conservés dans `build/kirari-bake/artifacts` avec leurs manifestes. [Recette ArtCNN](artcnn-param-recipe.json) · [C4F16](artcnn-C4F16-nia-4070ti.json) · [C4F32](artcnn-C4F32-nia-4070ti.json)

```bash
bake=reports/portabilite-kirari-20261130/kirari-bake
sdk=/chemin/ncnn-20261020-ubuntu-2404-shared
c++ -std=c++23 -O2 -Wall -Wextra -Wpedantic -Werror -isystem "$sdk/include" \
  "$bake/ncnn_audit.cpp" -L"$sdk/lib" -Wl,-rpath,"$sdk/lib" -lncnn -o /tmp/kirari-ncnn-audit
python "$bake/bake.py" \
  --corpus reports/portabilite-kirari-20261130/port-chaine-nvidia/import-kirari-full-v2/receipt.json \
  --pnnx /chemin/pnnx --audit /tmp/kirari-ncnn-audit --precision lift-fp32 --output /tmp/kirari-audit.json
c++ -std=c++23 -O2 -Wall -Wextra -Wpedantic -Werror -I src -isystem "$sdk/include" \
  "$bake/test_player_boundary.cpp" -L"$sdk/lib" -Wl,-rpath,"$sdk/lib" -lncnn -o /tmp/kirari-ncnn-boundary
/tmp/kirari-ncnn-boundary
```

## Premières vérifications

- **Tampon Slang–NCNN.** Sur RTX 4070 Ti, trois dispatches dans un seul `VkCompute`, une soumission de chaîne et une lecture hôte d'oracle. Le test FP32 sur 7 × 5 × 3 valide 105 valeurs sur 105. La couche ReLU en place conserve tampon et offset. L'Extractor avec alias renvoie une autre vue, d'offset 448 au lieu de 16 octets. L'adaptateur doit consommer la sortie réelle et préserver la durée de vie des deux vues. [Sonde et résultats](zero_copy_probe.md)
- **SPAN Sharp1 Performance.** Profil 1920 × 1080 en FP32, 53 couches vérifiées lors du chargement et de la création des pipelines Vulkan sur la RTX. Le test de préparation vérifie aussi les deux empreintes du paquet expérimental. [Reçu du modèle entier](audit-span-4070ti.json)
- **SPAN entier entre deux shaders Slang.** Sur l'image Nia attestée, le premier shader écrit le format planaire NCNN à partir de RGB entrelacé. Le second lit directement la sortie NCNN et écrit du RGB entrelacé en 4K. Les deux shaders et le réseau tiennent dans un seul `VkCompute`, avec zéro copie explicite à leurs deux frontières. Les soumissions d'upload et de lecture d'oracle sont distinctes. Les 24 883 200 valeurs de sortie sont bit pour bit identiques au témoin NCNN direct et passent la garde contre ONNX Runtime. La preuve utilise le périphérique créé par NCNN et des buffers RGB. L'interop avec les images FFmpeg et libplacebo reste à vérifier. [Chaîne Slang](span-nia-chain-slang-4070ti.json) · [Témoin direct](span-nia-chain-direct-4070ti.json)
- **SPAN sur le contexte emprunté.** La même composition entière tourne sur le périphérique créé par `VkContext` de Kirari. Sur Nia, les 24 883 200 valeurs passent la garde et l'erreur maximale contre ONNX Runtime FP32 vaut 1,55 × 10⁻⁶. Le SHA de la sortie diffère du témoin sur le périphérique NCNN séparé. Le premier SDK réduit omettait `Reshape`, requis en interne par les convolutions 1×1. Le SDK corrigé inclut cette dépendance et le prévol refuse l'ancien build. [Raccordement et commandes](span-borrowed.md) · [Reçu GPU](span-nia-chain-kirari-owned-r2-4070ti.json)
- **Parité SPAN sur Nia.** Le modèle entier produit une image 3840 × 2160. La sonde a contrôlé les 52 couches autres que l'entrée, avec un upload et une lecture hôte dédiés au banc. En FP32, zéro valeur ne dépasse la garde à `atol=rtol=1e-4` sur 24 883 200 et l'erreur maximale contre ONNX Runtime FP32 vaut 1,55 × 10⁻⁶. En stockage FP16, sans arithmétique FP16, elle vaut 2,36 × 10⁻³. Le test FP32 aléatoire sur [−1, 1] est rouge et le stockage FP16 y présente un écart beaucoup plus fort. La sortie Nia qualifie un cas FP32, avec une seule vraie image. [FP32 Nia](span-nia-fp32-4070ti.json) · [Stockage FP16 Nia](span-nia-fp16-storage-4070ti.json) · [Stress signé FP32](span-full-fp32-4070ti.json) · [Stress signé stockage FP16](span-full-fp16-storage-4070ti.json)
- **Stress SPAN borné à [0, 1].** Même modèle, forme et graine 20261130. Le FP32 reste dans la garde, avec 1,16 × 10⁻⁵ d'erreur maximale. Les écarts montent à 0,0185 en stockage FP16 et 0,0386 avec arithmétique FP16. Ces écarts sont diagnostiques, avec la même référence et sans seuil visuel FP16. Le premier raccordement garde donc le FP32. [FP32](span-unit-fp32-4070ti.json) · [Stockage FP16](span-unit-fp16-storage-4070ti.json) · [Arithmétique FP16](span-unit-fp16-arithmetic-4070ti.json)
- **Corpus des 16 ONNX.** En entrée directe, 15 paquets rejetés par NCNN et une conversion GMFSS interrompue au délai. Après promotion FP32, quatre SPAN passent le prévol, 11 paquets sont rejetés au chargement et la paire GMFSS standard dépasse la limite protobuf de 2 Go de PNNX. Les rejets désignent notamment `DepthToSpace`, `Tensor.slice`, `torch.tile`, des couches `Split` mal abaissées et `pnnx.Expression`. Cela identifie où agir sur l'abaissement avant de tester d'éventuels replis à l'exécution. [Prévol direct](audit-direct.json) · [Prévol FP32](audit-lift-fp32.json)
- **RIFE 4.22 Lite et 4.25.** La séparation des lots unitaires résout les `Split` mal abaissés. ONNX Runtime confirme la parité bit à bit de cet abaissement sur six cas. Le graphe entier charge réellement ses 8 ou 10 `GridSample` Slang et s'exécute dans un seul `VkCompute` sur le périphérique NCNN. Cinq cas sur six passent le contrôle FP32, dont Nia 1088 × 1920 pour les deux versions. RIFE 4.25 à 64 × 96 dépasse la garde sur 735 valeurs. Avec les convolutions directes, il reste 8 valeurs hors garde. Ce profil reste expérimental. Les candidats 1088 × 1920, leurs shaders et leurs manifestes sont préservés dans `build/kirari-bake/rife-candidates`. [RIFE 4.22 Lite sur Nia](rife-lowering/vulkan-4.22_lite-1088x1920-4070ti.json) · [RIFE 4.25 sur Nia](rife-lowering/vulkan-4.25-1088x1920-4070ti.json) · [Stress en convolutions directes](rife-lowering/vulkan-4.25-64x96-direct-4070ti.json)

La qualification suivante vérifie RIFE entier sur le périphérique emprunté, puis les sémaphores du ring et les images FFmpeg et libplacebo. Elle doit tracer aussi les copies et réorganisations internes, ainsi que les attentes hôte. La lecture comparative enchaîne ensuite SPAN, RIFE 4.25 ×4 et grade HDR, avec les FPS affichés et les mêmes PTS, en contrôlant seek, coupes, saturation, fin de fichier et repli.
