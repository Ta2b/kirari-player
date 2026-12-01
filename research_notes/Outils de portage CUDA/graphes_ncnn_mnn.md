# Migration automatique des graphes Kirari vers NCNN et MNN

30 novembre 2026. Recherche primaire et essais CPU locaux, puis qualification GPU NCNN FP32 sur créneau distinct autorisé (aucune mesure de classement). Les graphes originaux sont ceux attestés dans `reports/portabilite-kirari-20261130/fixtures.json`, sans modification.

## Que transfère-t-on de TensorRT, et avec quel outillage ?

### Conclusion

Le produit réutilisable est l'ONNX dérivé en amont de TensorRT : blocs et découpes exacts, valeurs de poids, forme et convention de données. Il faut convertir ce graphe dans chaque runtime ; ne pas supposer que ses formats/tactiques, épilogues, plugins ou moteurs sérialisés TensorRT sont transposables dans un autre runtime.

### Résultats sourcés

- Le [glossaire TensorRT](https://docs.nvidia.com/deeplearning/tensorrt/latest/reference/glossary.html) distingue le modèle ONNX des plans d'inférence sérialisés et rappelle leurs restrictions de plateforme. Même [TensorRT for RTX](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/inference-library/porting.html) requiert une reconstruction, incompatible avec les plans TensorRT standard. Ce n'est donc pas un format d'échange vers NCNN ou MNN.
- [Guide NCNN ONNX](https://github.com/Tencent/ncnn/blob/master/docs/how-to-use-and-FAQ/use-ncnn-with-pytorch-or-onnx.md) : PNNX transforme ONNX→.ncnn.param/.ncnn.bin. [L'ancien outil onnx2ncnn](https://github.com/Tencent/ncnn/tree/master/tools/onnx) est explicitement déconseillé au profit de PNNX. [PNNX](https://github.com/Tencent/ncnn/tree/master/tools/pnnx) expose les possibilités opératoires et options de conversion, notamment formes statiques et précision de stockage des poids. On fixe ici `device=cpu fp16=0 inputshape=[1,C,H,W]f32` après levée FP32.
- [Outils convertisseur MNN](https://github.com/alibaba/MNN/blob/master/docs/tools/convert.md) : `MNNConvert -f ONNX --modelFile input.onnx --MNNModel output.mnn --bizCode biz` ; options pour conserver le format d'entrée, l'optimisation de graphe et stocker les paramètres en FP16. [Documentation MNN compression](https://github.com/alibaba/MNN/blob/master/docs/tools/compress.md) : `--fp16` comprime les poids à la sauvegarde, tandis que `BackendConfig::Precision_Low` est un réglage distinct d'exécution. Ni l'un ni l'autre ne démontre des arrondis FP16 identiques au modèle original.
- [Options NCNN](https://github.com/Tencent/ncnn/blob/master/src/option.h) distinguent Vulkan, FP16 storage/packed/arithmetic et packing. Le choix de stockage et l'ordre d'accumulation doivent figurer séparément dans une future comparaison.

### Mesuré sur les trois graphes

Environnement : Python 3.12.16, numpy 2.5.5, ONNX 1.21.0, ORT 1.30.0 CPU uniquement, deux threads, PNNX 20261020, NCNN 1.0.20261020.

1. Les trois imports directs ONNX FP16 par PNNX se terminent avec code 0 mais produisent une couche `Conv` inconnue de NCNN ; le chargement du paramètre est réellement testé retour -1 pour TFix, SPAN et RIFE. RIFE contient également ConvTranspose. Les journaux contiennent des attributs de convolution ignorés. Code retour du convertisseur ≠ import fonctionnel.
2. Une levée déterministe FP32 convertit les constantes binaires FP16 en valeurs FP32 exactement représentables, fixe types/forme de sortie par ONNX shape inference et laisse les sources originales intactes. C'est une variante numérique, car les arrondis intermédiaires FP16 ne sont plus préservés.
3. Après levée, PNNX produit les opérations NCNN Convolution/ConvolutionDepthWise/Deconvolution et autres opérations permises. Les quatre graphes (synthetique, TemporalFix bloc2, SPAN bloc4, RIFE v4.25 bloc4) ont réellement exécuté NCNN CPU avec sortie, forme, fini et parité ORT FP32 validés. L'oracle utilise le graphe commun promu par un autre script. Ses SHA de sortie coïncident aussi avec celles du manifeste CPU ORT 1.32.0.

| Bloc | Sortie | Max abs (FP32) | RMSE | Hors garde |
|---|---|---:|---:|---:|
| synthétique | 1×2×5×7 | 2,38e-7 | 3,96e-8 | 0/70 |
| TemporalFix B2 | 1×11×68×120 | 8,77e-6 | 5,02e-7 | 0/89 760 |
| SPAN C64 B4 | 1×64×540×960 | 4,41e-6 | 2,48e-7 | 0/33 177 600 |
| RIFE 4.25 B4 | 1×52×192×320 | 1,07e-4 | 3,97e-6 | 0/3 194 880 |

Garde de sonde FP32 (non produit) : pour chaque élément `abs(delta) <= 1e-4 + 1e-4*abs(oracle)`. Les comptes et SHA exacts sont conservés dans `reports/portabilite-kirari-20261130/ncnn-mnn/logs/*.ncnn.cpu.json`.

4. MNN 3.6.2 officiel PyPI Linux CPython 3.12 x86_64 téléchargé et SHA contrôlé. Les extensions `_tools` (convertisseur) et `_mnncengine` (runtime) ont un `PT_GNU_STACK RWE` et leur import est refusé par glibc 2.44 : `cannot enable executable stack as shared object requires: Invalid argument`. Le blocage est préalable au graphe et touche même l'import Python. Aucune conversion réelle avec cette roue, aucune modification ELF et aucun relâchement des protections. Voir la compilation source sûre réussie ci-dessous.

5. Qualification réelle NCNN **Vulkan FP32** ensuite autorisée sur RTX 4070 Ti, SDK C++ 20261020 partagé officiel. Le lanceur compile C++23, prend ses entrées/sorties en VkMat et audite toutes les couches non-Input via `support_vulkan`. Selon [net.cpp de cette version](https://raw.githubusercontent.com/Tencent/ncnn/20261020/src/net.cpp), la voie CPU du dispatcher est choisie lorsque ce flag est faux ; le lanceur rejette un tel cas et vérifie l'identité du périphérique physique. Les trois graphes passent réellement les mêmes gardes :

| Bloc | Max abs GPU FP32 | RMSE | Hors garde | Couches non-Input |
|---|---:|---:|---:|---:|
| TemporalFix B2 | 6,646e-6 | 4,184e-7 | 0 | 31 |
| SPAN C64 B4 | 3,219e-6 | 1,777e-7 | 0 | 9 |
| RIFE 4.25 B4 | 2,527e-5 | 1,040e-6 | 0 | 51 |

Une soumission de données hôte→GPU au début et une GPU→hôte à la fin, pas de chronométrage (desktop actif), deux verrous habituels pris, SHA d'entrée/oracle égaux au manifeste. Reçus `logs/*.ncnn.vulkan.json` dans le dossier de rapport, script/versions/SHA au même endroit. Pas de trace des copies GPU internes et ce résultat FP32 ne qualifie pas le calcul FP16.

6. Variante NCNN officielle FP16 : [ncnnoptimize 20261020](https://raw.githubusercontent.com/Tencent/ncnn/20261020/tools/ncnnoptimize.cpp) accepte flag1/65536 pour le stockage ; [ModelWriter](https://raw.githubusercontent.com/Tencent/ncnn/20261020/tools/modelwriter.h) écrit les poids marqués FP16 (0x01306B47), tandis que les biais/MemoryData restent bruts FP32 ici. Vérification locale indépendante : les .param flag0/1 sont identiques, les bin flag0 sont byte-identiques aux originaux PNNX, topologie inchangée, les 31 680 (TFix), 114 688 (SPAN), 108 992 (RIFE) valeurs comprimées sont exactement représentables après décompression FP32 et les autres constantes restent byte-identiques. Les sorties CPU FP32 avec ces poids donnent les mêmes métriques qu'auparavant.

7. Deux modes de calcul Vulkan FP16 ensuite testés sous verrous, endpoint VkMat input/output 16 bits, sortie finie et forme correcte pour les six cas, sans chrono. Les options de stockage/packed activées et arithmetic désactivée ou activée ne démontrent pas l'accumulation interne de chaque shader. Erreurs observées vs oracle FP32 : 

| Bloc | Stockage FP16 max abs / RMSE | Arithmétique FP16 max abs / RMSE |
|---|---:|---:|
| TemporalFix B2 | 0,007675 / 0,0005982 | 0,021146 / 0,001617 |
| SPAN C64 B4 | 0,011204 / 0,0005585 | 0,016795 / 0,001023 |
| RIFE 4.25 B4 | 0,078283 / 0,003407 | 0,116372 / 0,005770 |

Sans seuil FP16 préétabli, aucune de ces lignes n'est un verdict de qualité. La garde FP32 n'a pas été abaissée et le lanceur interdit chronos FP16 avant une qualification définie. Les résultats bruts sont conservés dans `logs/*fp16-*.ncnn.vulkan.json`.

8. Alternatives MNN : sondage des en-têtes ELF des roues officielles via HTTP Range (11 ko chacune, sans télécharger entièrement ni exécuter) montre RWE pour les deux extensions en 3.0.0, 3.2.0, 3.5.0, 3.6.1 ; la release C++ officielle 3.6.2 (315 MB) montre aussi RWE sur libMNN.so Debug et Release. Ces sondes partielles ne vérifient pas le SHA entier. Compilation source upstream non modifiée (tag 3.6.2, commit 7e3c6fb5225d3ccf22807ee641332669df34650d), CPU+Vulkan Image, linker interdiction explicite toute pile exécutable : **réussie dans tmpfs à 116,5 Mio**, MNNConvert/libMNN.so/libMNNConvertDeps.so PT_GNU_STACK RW. Le build GCC 16 a nécessité CMAKE_CXX_EXTENSIONS=OFF pour résoudre le conflit __STRICT_ANSI__+gnu++11, et checkout creux de tools/audio + tools/cpp. Aucun changement aux sources ni à la politique exécutable. Les journaux et SHA sont dans le dossier de rapport.

9. MNN source réel a converti et exécuté CPU les trois graphes **relevés FP32**, ainsi que le synthétique. Les trois cas FP32 par défaut (Precision_High, hint Winograd3) dépassent la garde de notre sonde ; `--optimizeLevel 0` produit les mêmes erreurs exactes. Le [code source ConvolutionFloatFactory.cpp](https://github.com/alibaba/MNN/blob/3.6.2/source/backend/cpu/compute/ConvolutionFloatFactory.cpp) sélectionne la convolution dense si `WINOGRAD_MEMORY_LEVEL=0`; le même .mnn (optLevel1) avec ce seul hint passe les trois :

| Bloc | MNN défaut/opt0 : max abs / RMSE / hors garde | MNN dense hint0 max abs / RMSE / hors garde |
|---|---:|---:|
| TemporalFix B2 | 0,001309 / 3,362e-5 / 831 | 4,679e-6 / 4,877e-7 / 0 |
| SPAN C64 B4 | 0,002130 / 4,328e-5 / 897 794 | 2,801e-6 / 1,277e-7 / 0 |
| RIFE 4.25 B4 | 0,008470 / 1,457e-4 / 103 743 | 2,003e-5 / 9,086e-7 / 0 |

Même oracle, mêmes octets d'entrée, même seuil FP32, backend CPU explicitement attesté. Ce diagnostic démontre l'importance du choix Winograd sur ces fixtures et cette compilation, pas un résultat général d'architecture ou un classement. Pas de GPU MNN exécuté.

10. Le second backend Vulkan Buffer (`MNN_VULKAN_IMAGE=OFF`) a ensuite réellement compilé et lié en 60 étapes incrémentales à partir du même source, avec PT_GNU_STACK RW et scratch ~131 Mio. Ses trois imports FP32 et exécutions CPU dense0 reproduisent exactement les trois métriques vertes du build Image. Le contrat public MNNVulkanContext / MNNVulkanTensorContent est testé en syntaxe C++23 avec en-têtes Vulkan vendored ; la lib Buffer exporte bien Tensor::getDeviceInfo.

11. Une instrumentation locale du checkout privé MNN (2 fichiers, 69 lignes, 3 étapes de compilation) refuse chaque Execution non Vulkan, chaque copie bridge OpType_Copy et copie implicite d'entrée, expose le type effectif des VkBuffer, et atteste les commandes du passage `runSession`. Elle a permis une qualification réelle des trois graphes relevés FP32 sur RTX 4070 Ti, contexte VkDevice partagé explicite, Precision_High, tuning NONE, RECORD_BATCH, sous les deux verrous ; aucun chrono. Résultats et limites :

| Bloc | Commandes backend Vulkan | Max abs vs oracle FP32 | RMSE | Hors garde |
|---|---:|---:|---:|---:|
| TemporalFix B2 | 31 | 4,470e-6 | 4,850e-7 | 0 |
| SPAN C64 B4 | 10 | 2,742e-6 | 1,241e-7 | 0 |
| RIFE 4.25 B4 | 47 | 2,193e-5 | 9,362e-7 | 0 |

Les six endpoints sont réellement des VkBuffer FP32, un upload/download externe chacun ; zéro commande CPU, bridge, constante hôte dispatchée ou copie d'entrée implicite selon l'audit instrumenté. Les trois SHA d'entrée/oracle coïncident avec le manifeste commun. Le patch est distinct des binaires upstream NX préservés ; il ne modifie pas les calculs des commandes acceptées. Pas de trace GPU indépendante, pas de mesure de vitesse et pas de qualification de toute la chaîne Kirari. Détails dans le README et `logs/*.mnn-vulkan.audit.*` de la sonde.

### Inférences

Le port semi-automatique peut réutiliser les partitions ONNX de TFix, RIFE et SPAN déjà utiles au moteur NVIDIA, les poids et la recette de génération ; il ne doit pas exporter un plan TensorRT ni reprendre son allocation, les formats et layouts propriétaires. Le graphe NCNN FP32 est une preuve d'importabilité de la structure, pas une preuve de compatibilité FP16 directe ni de vitesse. Il est pertinent de tester un export ONNX FP32 avec poids demi-précision exacts et option de stockage/runtime FP16 séparée, accompagnés d'oracles indépendants et garde par modèle.

### Lacunes

Pas de mesure de performances GPU, pas de parité FP16 production, pas de graphes complets, pas de qualification de rendu/warp/cadence. Les imports MNN source CPU d'origine passent la garde FP32 seulement avec le hint dense ; les trois imports MNN Vulkan Buffer instrumentés passent eux la garde FP32 sans ce diagnostic CPU. Le bruit synthétique ne qualifie pas les images d'anime, les bords, les séquences temporelles ou les coupes.

## Peut-on récupérer les tampons Vulkan existants et garantir l'absence de repli CPU ?

### Conclusion

Les deux bibliothèques ont des interfaces Vulkan. NCNN expose un contrat plus directement exploitable de tenseurs Vulkan ; MNN nécessite un audit plus profond de l'interface de backend Vulkan. Dans les deux cas une future intégration doit prouver l'affectation des opérateurs et la durée de vie des ressources, pas se contenter d'une case Vulkan cochée.

### Résultats sourcés

- NCNN [net.h](https://github.com/Tencent/ncnn/blob/master/src/net.h) expose les surcharges `Extractor::input(..., const VkMat&)` et `extract(..., VkMat&, VkCompute&)`. [mat.h](https://github.com/Tencent/ncnn/blob/master/src/mat.h) fournit des constructeurs `VkMat` externes avec `VkBufferMemory*` et expose buffer, offset, capacity. Ce sont les briques à examiner pour éviter une copie hôte ; ce n'est pas en soi un mécanisme de réutilisation du VkDevice de Kirari ni une preuve de partage zéro-copie.
- [FAQ Vulkan NCNN](https://github.com/Tencent/ncnn/blob/master/docs/how-to-use-and-FAQ/FAQ-ncnn-vulkan.md) documente explicitement le repli CPU automatique des couches non supportées. [Contrat Layer](https://github.com/Tencent/ncnn/wiki/layer-support-behavior) présente `support_vulkan` et `support_vulkan_packing` ; la garde doit inspecter les couches réelles et tracer l'exécution, pas seulement `use_vulkan_compute=true`.
- [MNN Interpreter.hpp](https://github.com/alibaba/MNN/blob/master/include/MNN/Interpreter.hpp) indique `ScheduleConfig::backupType=MNN_FORWARD_CPU`, la possibilité de filtrer un chemin du graphe, `getSessionInfo(BACKENDS,...)` et des callbacks d'opérateurs. BACKENDS seul peut ne pas suffire pour distinguer un runtime CPU de secours créé mais inutilisé ; compléter avec l'audit par opérateur/trace et un refus explicite des replis. [Tensor.hpp](https://github.com/alibaba/MNN/blob/master/include/MNN/Tensor.hpp) distingue mémoire hôte/périphérique, NCHW/NC4HW4 et ID spécifique au backend. Un ID MNN de device n'est donc pas a priori un VkBuffer utilisable par Kirari.
- Le checkout source exact confirme une route d'interop plus intéressante : [MNNSharedContext.h 3.6.2](https://github.com/alibaba/MNN/blob/3.6.2/include/MNN/MNNSharedContext.h) expose MNNVulkanContext (VkInstance, PhysicalDevice, Device, Queue, QueueFamilyIndex) passé à `BackendConfig::sharedContext` dans [VulkanRuntime.cpp](https://github.com/alibaba/MNN/blob/3.6.2/source/backend/vulkan/runtime/VulkanRuntime.cpp). [Tensor.hpp 3.6.2](https://github.com/alibaba/MNN/blob/3.6.2/include/MNN/Tensor.hpp) expose `getDeviceInfo(void*, int forwardType)` ; le backend buffer [VulkanBackend.cpp](https://github.com/alibaba/MNN/blob/3.6.2/source/backend/vulkan/buffer/backend/VulkanBackend.cpp) remplit MNNVulkanTensorContent (VkBuffer, size, offset, realType). Le [CMake Vulkan](https://github.com/alibaba/MNN/blob/3.6.2/source/backend/vulkan/CMakeLists.txt) distingue Image (défaut) et Buffer (`MNN_VULKAN_IMAGE=OFF`). Ce candidat permet d'examiner un partage même dispositif/queue, pas une preuve que des tampons externes Kirari peuvent être attachés sans copie ni synchronisation.
- Attention précise : [Session.cpp 3.6.2](https://github.com/alibaba/MNN/blob/3.6.2/source/core/Session.cpp) montre que BACKENDS retourne uniquement le type principal des pipelines ; une session GPU crée malgré tout un backend CPU pour formes/opérations non supportées. [Pipeline.cpp 3.6.2](https://github.com/alibaba/MNN/blob/3.6.2/source/core/Pipeline.cpp) crée l'exécution de secours et certains appels sans OperatorInfo sautent les callbacks publics. Une qualification GPU stricte doit instrumenter le backend d'exécution de chaque commande effective ou faire une trace indépendante ; ne pas considérer BACKENDS ou backupType seuls comme preuve d'absence de CPU.

### Inférences et expérience réfutante

Parcours A (preuve d'import) : API Vulkan sur tenseur hôte avec transfers comptés, détection stricte de dispositif et absence de CPU fallback, forme/finis/parité ; arrêt si ces conditions ne sont pas atteintes. Parcours B : intégrer le buffer dans VkMat ou la primitive MNN réellement documentée, vérifier VkDevice/queue/allocateur, cstep/packing/stride, compatibilité d'accès, barrières et durée de vie jusqu'au dernier consommateur. Si le même VkDevice ne peut être partagé, mesurer le coût d'une copie GPU→GPU avant d'ajouter un pont ; ne pas annoncer zéro-copie.

### Lacunes

La roue Python NCNN seule ne permet pas le contrôle de chrono hors copies (les bindings ne fournissent pas VkMat/VkCompute) ; le paquet C++ partagé a permis la qualification GPU des trois graphes réels. Une trace indépendante, la précision/cadence du lecteur, le partage de ressources et les GPU non-NVIDIA/Windows ne sont pas qualifiés. Pour MNN, la roue officielle reste bloquée localement, mais les builds source CPU+Vulkan Image et Buffer NX ont débloqué les imports sans dégrader la sécurité du poste.
