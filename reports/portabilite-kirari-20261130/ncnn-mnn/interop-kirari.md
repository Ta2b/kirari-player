# NCNN 20261020 : frontière Vulkan avec Kirari

## Conclusion de périmètre

NCNN convertit et exécute déjà les trois graphes sur **son** dispositif Vulkan. Le passage à un lecteur Vulkan complet est un problème distinct. La version 20261020 accepte un tenseur externe `VkMat` et un allocateur personnalisé, mais **ne propose pas de constructeur public empruntant un `VkDevice`/`VkQueue` créé par le lecteur**. Il ne suffit pas que les deux dispositifs désignent la même carte. Cette lacune de l'API ne justifie pas d'écarter ou de retenir NCNN à elle seule : elle définit le coût d'intégration à comparer avec les autres runtimes.

La contre-proposition sans fork, faire fonctionner les noyaux auxiliaires Kirari sur le dispositif NCNN, est réaliste pour une petite **chaîne compute** sur ce dispositif, mais pas pour remplacer le dispositif de présentation/décodage de Kirari à l'identique. Et si les deux dispositifs restent séparés, il faut un vrai pont mémoire/synchronisation ; une copie Vulkan ordinaire ne franchit pas deux `VkDevice`.

## Attestations versionnées

Sources primaires Tencent, tag exact [20261020](https://github.com/Tencent/ncnn/releases/tag/20261020), et SDK Linux 20261020 effectivement employé par les sondes :

- [gpu.cpp, création instance et dispositif](https://github.com/Tencent/ncnn/blob/20261020/src/gpu.cpp#L3806-L4031) : le constructeur choisi par index construit un dispositif propre, choisit ses extensions et familles compute/transfer, puis initialise allocateurs, sampler et caches. Le [destructeur](https://github.com/Tencent/ncnn/blob/20261020/src/gpu.cpp#L4032-L4070) en est propriétaire. L'[instance](https://github.com/Tencent/ncnn/blob/20261020/src/gpu.cpp#L2861-L2958) est globale à NCNN.
- [gpu.h](https://github.com/Tencent/ncnn/blob/20261020/src/gpu.h) : seul constructeur public d'appareil par index ; `vkdevice()` expose le handle appartenant à NCNN, `acquire_queue`/reclaim obtiennent des files de son pool ; `set_vulkan_device(const VulkanDevice*)` reçoit l'objet NCNN, pas un VkDevice nu. L'export ELF de la bibliothèque confirme les signatures ; aucun constructeur externe public.
- [command.cpp](https://github.com/Tencent/ncnn/blob/20261020/src/command.cpp#L1714-L1865) et [command.h](https://github.com/Tencent/ncnn/blob/20261020/src/command.h) : VkCompute possède l'enregistrement, la soumission et l'attente fence, avec file obtenue de son objet device. Son API publique ne permet ni d'injecter un command buffer ou une queue existante, ni d'ajouter un sémaphore externe à la soumission.
- [mat.h](https://github.com/Tencent/ncnn/blob/20261020/src/mat.h) : VkMat expose buffer/offset/capacité, accepte un descripteur `VkBufferMemory` externe ; [allocator.h](https://github.com/Tencent/ncnn/blob/20261020/src/allocator.h) et [allocator.cpp](https://github.com/Tencent/ncnn/blob/20261020/src/allocator.cpp) définissent l'allocator et les états de mémoire. [net.cpp](https://github.com/Tencent/ncnn/blob/20261020/src/net.cpp#L3223-L3288) copie les métadonnées VkMat à l'entrée et restitue un VkMat calculé à la sortie. Le [guide Vulkan NCNN](https://github.com/Tencent/ncnn/blob/20261020/docs/how-to-use-and-FAQ/vulkan-notes.md) montre explicitement la chaîne inter-graphes sur un VkCompute commun.

**Attention propriété** : la vue externe directe a un compteur nul. Le chemin `NetPrivate::do_forward_layer` en lightmode [ligne 881 / 980](https://github.com/Tencent/ncnn/blob/20261020/src/net.cpp#L868-L990) déréférence ce compteur lors d'une opération en place. Ne jamais lui passer cette vue brute comme entrée générale. Un VkMat alloué normalement mais via un allocateur de descripteur emprunté, ou un clone D2D dans un VkMat propriétaire, évite ce défaut de contrat. Ne pas bricoler le membre privé d'un VulkanDevice ni interposer la création à son insu.

## Preuve CPU locale

`ncnn_external_tensor_contract.cpp` compile contre le SDK officiel. Elle vérifie statiquement l'absence des constructeurs publics attendus d'un appareil/queue/command buffer étrangers, puis 14 contrôles de métadonnées :

- les vues brutes laissent le compteur nul et ne libèrent rien ; les copies ne prolongent donc pas la vie de la ressource ;
- un allocateur *one-shot* passé au constructeur VkMat ordinaire crée un vrai compteur dont une copie augmente la valeur ; la libération finale reprend seulement le descripteur externe, jamais le VkBuffer/mémoire du lecteur ;
- cstep respecte l'alignement de 16 octets de chaque plan packé ; le contrôle impair 2×3×5 ajoute 4 octets FP16 ou 8 FP32 à un NCHW nu ;
- les six frontières des trois fixtures sont sans padding de plan dans les formats observés. TFix reste pack1 ; les sorties/entrées FP16 SPAN et RIFE ont réellement été attestées **pack4** sur RTX. Pack4 intercale quatre canaux ; taille égale ne signifie pas disposition NCHW égale.

Ces objets factices n'ouvrent **aucun** Vulkan et ne sont jamais dispatchés. La classe one-shot n'est pas un allocateur général de workspace NCNN, ni un import mémoire entre devices. Un vrai pont devra conserver l'objet allocateur et le propriétaire du buffer jusqu'à la dernière fence, et enregistrer/synchroniser ses états mémoire. Le code ne garantit pas encore qu'un graphe n'effectue pas de clone ou réorganisation interne.

```bash
p=reports/portabilite-kirari-20261130/ncnn-mnn
sdk=/tmp/kirari-ncnn-mnn.2OnqRB/ncnn-20261020-ubuntu-2404-shared
clang++ -std=c++23 -O2 -Wall -Wextra -Werror -isystem "$sdk/include" \
  "$p/ncnn_external_tensor_contract.cpp" -L"$sdk/lib" -Wl,-rpath,"$sdk/lib" -lncnn \
  -o /tmp/kirari-ncnn-mnn.2OnqRB/ncnn_external_tensor_contract-v2
/tmp/kirari-ncnn-mnn.2OnqRB/ncnn_external_tensor_contract-v2
```

Sortie CPU : `logs/ncnn_external_tensor_contract.cpu.log`, 14 lignes de cas et `CPU_ONLY_NO_VULKAN_CALLS`. Binaire v2 (avec assertions statiques API) SHA-256 `d4e7ac86c91e9245f9906c92f447feb5984c91ab8308b1c699cba3a498f2b1da`.

## Intégrations possibles et coût de maintenance

| Option | Intégration | Verdict de faisabilité présent, sans classement |
|---|---|---|
| A — emprunter le dispositif actuel du lecteur | Les noyaux du lecteur et NCNN opèrent sur le même device ; VkMat expose les buffers au producteur/consommateur. Il faut une API NCNN d'adoption explicite. | Pas exposée par upstream 20261020. Un constructeur seul ne suffit pas. |
| B — inverser : créer les noyaux compute Kirari sur NCNN | Allocations/commandes propres au lecteur sur `vkdevice()`, queues obtenues/restituées au pool NCNN, même device pour la chaîne interne, VkMat et/ou D2D. | Petit prototype plausible sans fork **pour la partie compute**, mais le chemin vers le compositing/décodage demeure un autre device. |
| C — conserver les deux dispositifs et partager des allocations Vulkan | Pont d'allocations exportées/importées et sémaphores ; VkBuffer différent côté NCNN, même allocation matérielle ; transitions ownership. | Extensions requises non activées par NCNN tel quel sur bureau, d'où changement upstream ou option prévue. |
| D — copies via staging hôte | Transferts déjà supportés, pas de fork ; l'intégration peut rester au niveau composant. | Fonctionnelle en principe, coût en bande passante/latence et synchronisation, pas une preuve de lecture vidéo temps réel. |

### A : adoption du device, pas une conversion de handle

Kirari possède déjà `core/gpu_device.h::VulkanDevice` contenant l'instance, le device, les chaînes d'extensions/features **activées**, les familles réellement créées, les refs de queue, et un protocole `lock_queue`/unlock si file partagée. [docs/ARCHITECTURE.md](../../../docs/ARCHITECTURE.md) indique les ressources/consommateurs qui en dépendent. Une proposition amont propre pourrait prendre une vue `ExternalVulkanContext` qui porte ces informations et un contrat de vie :

1. associer l'instance/physicalDevice effectivement créés par le lecteur, et non une copie de handles depuis un autre VkInstance ; vérifier identité physique via `deviceUUID` et `driverUUID`, séparément de pipelineCacheUUID ;
2. dériver des fonctionnalités NCNN à partir des seules fonctionnalités et extensions réellement activées ; distinguer ce qui est supporté par le pilote de ce qui est activé sur ce dispositif ; refuser un chemin storage/arithmetic FP16 non activé ;
3. fournir les familles/queues effectivement créées, et faire respecter le mutex commun autour de chaque soumission, y compris `VkTransfer` ; ne jamais verrouiller une file autour d'une attente circulaire ou de `vkDeviceWaitIdle` ;
4. rendre la destruction du dispositif/instance conditionnelle à la propriété, tout en détruisant allocateurs, caches et pipelines NCNN avant la destruction du dispositif Kirari ;
5. soit garder une première intégration synchronisée à la fence (plus simple, coûte une attente CPU), soit ajouter explicitement aux soumissions les wait/signal timeline nécessaires, sans modifier la cadence du lecteur.

Il faut donc au moins remanier création de contexte, info/capabilities, choix/pool de queue, vie du device et soumission. Une greffe forcée des deux handles ne serait ni portable ni testable. Estimation **d'ingénierie**, non mesurée : environ cinq frontières à maintenir et une multiplication des contrats par OS/driver ; une modification courte de constructeur ne résout qu'un sous-ensemble. Avant de financer un fork, proposer ce contrat upstream et comparer l'API officielle des autres runtimes déjà testés. Un changement upstream bien versionné pourrait rendre ce candidat intéressant ; l'absence actuelle n'est pas un verdict définitif.

### B : le modèle inverse

NCNN est déjà capable d'offrir le VkDevice et des files à un code externe ; des shaders auxiliaires du lecteur pourraient créer leurs ressources **sur ce même device**, s'enchaîner avec des VkMat, conserver les états de buffers et exclure les copies hôtes pour cette partie. Le propriétaire reste NCNN ; il ne faut pas créer de ressources sur le device de présentation puis présenter leur handle à ce device. Pour une preuve simple, choisir une seule queue compute, enregistrer un petit producteur, terminer sa soumission, exécuter un graphe puis un consommateur, vérifier les sorties ; un vrai dispositif et les Validation Layers restent nécessaires.

Ce modèle ne permet pas d'utiliser tel quel le device NCNN comme device global de Kirari. La création NCNN favorise la compute, n'alloue que familles compute/transfer ; le fait qu'elle [active éventuellement VK_KHR_swapchain](https://github.com/Tencent/ncnn/blob/20261020/src/gpu.cpp#L3860-L3875) ne garantit ni file de présentation ni support de surface. L'instance active la surface générique mais aucun `VK_KHR_xcb_surface` ou `VK_KHR_wayland_surface` dans ce fichier exact (Android est traité à part) ; timelineSemaphore et Vulkan Video ne font pas partie de la création étudiée. Le lecteur, lui, crée l'appareil de rendu avec libplacebo, le partage avec FFmpeg et le ring timeline, et arbitre les files vidéo/graphique/compute. Inverser globalement cet ordre imposerait de reconfigurer présentation, décodage, export et ABI de ressources, au-delà d'une petite adaptation locale. Sous Apple/MoltenVK l'instance, extensions et famille de présentation diffèrent encore.

### C : deux devices, partage explicite

Dans ce `gpu.cpp` exact, NCNN active potentiellement `VK_KHR_external_memory`, `VK_EXT_external_memory_host` et la voie AHardwareBuffer Android, mais aucune activation `VK_KHR_external_memory_fd`, `VK_KHR_external_memory_win32`, `VK_KHR_external_semaphore_fd` ou Win32. Le [contrat Vulkan external-memory](https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_external_memory_fd.html) et les [sémaphores import/export FD](https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_external_semaphore_fd.html) exigent ces capacités de dispositif, qu'un allocateur ne peut activer après vkCreateDevice. Sur Apple, des mécanismes distincts existent, p.ex. [VK_EXT_external_memory_metal](https://docs.vulkan.org/refpages/latest/refpages/source/VK_EXT_external_memory_metal.html), à qualifier avec la version de MoltenVK ; ne pas présumer qu'ils procurent automatiquement un équivalent timeline/FD.

Kirari sait déjà exporter des allocations et timeline sur Linux (`src/gpu/vulkan/backend/device_tensor.cpp`, `src/gpu/vulkan/compute/context_create.cpp`) ; réutiliser ce contrat côté bridge évite un changement de son interface publique. Proposition minimale future : NCNN active explicitement les extensions de partage réellement supportées de son device, le composant Kirari importe chaque allocation externe **à ce device** via un VkBuffer séparé, puis utilise l'allocator adaptateur ; une vraie transition queue-family external et synchronisation wait/signal sont nécessaires. La [spécification Ownership](https://docs.vulkan.org/spec/latest/chapters/synchronization.html#synchronization-queue-transfers) impose le release/acquire et une dépendance d'exécution appropriée. Sans injection de sémaphores dans VkCompute, des soumissions auxiliaires et fences sont possibles sur une file de calcul identique attestée, mais multiplient les attentes/risques et ne sont pas une garantie multi-queue. N'introduire qu'un bridge isolé après preuve ; sinon l'architecture A évite une partie de la complexité inter-device.

Une extension `VK_EXT_external_memory_host` peut aussi importer une allocation **hôte** au besoin, sous condition de disponibilité et d'alignement de part et d'autre. Elle ne partage pas magiquement l'allocation VRAM du lecteur ; le trafic et les transitions demeurent. Sur une UMA, la documentation NCNN `VkMat::mapped` offre une voie intéressante à tester, mais il faut qualifier mémoire partagée, cohérence et trafic ; le nom zero-copy ne démontre pas l'absence de coût.

## Facture de trafic, pas une mesure

Pour un bloc, frontière FP16 brute commune et copie de l'entrée puis de la sortie :

| Bloc | entrée / sortie logiques | trafic total 2×(entrée+sortie) |
|---|---:|---:|
| TFix B2 | 6 739 200 / 179 520 octets | 13,20 Mio |
| SPAN B4 | 66 355 200 / 66 355 200 | 253,13 Mio |
| RIFE B4 | 13 762 560 / 6 389 760 | 38,44 Mio |

Pour D2D local, le dernier chiffre représente lecture + écriture des deux copies (pas forcément trafic DRAM effectivement payé, cache possible). Pour staging host inter-device, il représente les quatre passages de frontière GPU↔hôte, auxquels s'ajoutent les éventuelles copies CPU, les conversions, les dépendances et le téléchargement/upload des images si la frontière choisie change. FP32 aux frontières double les volumes logiques ; un cast à intégrer peut changer le facteur réel. Une vraie allocation partagée supprime ces copies explicites, **pas** les lectures/écritures des noyaux ni les caches, synchronisations ou transitions. SPAN/RIFE pack4 exigent encore un pack/unpack si le consommateur attend NCHW brut. Mesurer distinctement ces coûts; ne pas déduire la performance de lecture ou d'une carte UMA à partir de la bande passante théorique Ada.

## Prochain test réfutable

Si le moteur reste candidat : petit producteur/consommateur compute sur device NCNN, buffer externe pack1 et taille impaire, vue refcountée et clone D2D témoin, une soumission à la fois, oracle exact, deux verrous. Puis seulement choisir shared-context upstream ou bridge inter-device explicite, tester sur AMD/Intel/Apple ciblés. Pour le premier test de chaîne : un vrai slot producteur → modèle → stage consommateur → slot de présentation, UUID et familles prouvés, ownership, valeur timeline, fin de vie jusqu'au dernier consommateur, erreurs, seek et génération. La preuve CPU d'aujourd'hui est volontairement plus petite ; **aucune** injection effective de device, interop, mesure de copies ou validation matérielle n'a été réalisée.
