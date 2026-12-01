# MNN Buffer 3.6.2 : entrée résidentielle corrigée par D2D

Route expérimentale distincte, RTX 4070 Ti / pilote 620.70.06, 30/11/2026. Le premier banc sans restauration a échoué aux trois modèles ; aucun de ses chronos n'est réutilisé. La cause a été **observée** : `logs/tfix.mnn.residence-input-diagnostic.stderr` montre que les plages entrée/sortie se chevauchent dans le même VkBuffer MNN. Hash d'entrée avant calcul `c01cb99450fa8ebe`, puis `74b4c0e6dc774ae6` et `773446a55c352bf1` ; 1 952 624 valeurs modifiées après chaque run. Le modèle unitaire était pourtant correctement calculé.

## Pourquoi ne pas simplement passer en Session_Input_User

Source amont MNN tag 3.6.2 commit `7e3c6fb5225d3ccf22807ee641332669df34650d` :

- [Interpreter.hpp](https://github.com/alibaba/MNN/blob/7e3c6fb5225d3ccf22807ee641332669df34650d/include/MNN/Interpreter.hpp) définit `Session_Input_User` comme entrée allouée par utilisateur avant resize. [Pipeline.cpp](https://github.com/alibaba/MNN/blob/7e3c6fb5225d3ccf22807ee641332669df34650d/source/core/Pipeline.cpp) n'alloue alors plus les workInputs et ne relâche pas les entrées extérieures. Ce mode ne constitue cependant pas un import Vulkan.
- [Tensor.cpp](https://github.com/alibaba/MNN/blob/7e3c6fb5225d3ccf22807ee641332669df34650d/source/core/Tensor.cpp) : `Tensor::createDevice` crée une description, pas une allocation physique. `setDevicePtr` écrit seulement le champ device ; [VulkanBackend.cpp](https://github.com/alibaba/MNN/blob/7e3c6fb5225d3ccf22807ee641332669df34650d/source/backend/vulkan/buffer/backend/VulkanBackend.cpp) traite ensuite ce champ comme pointeur vers son objet interne `VulkanBuffer`, non comme un VkBuffer brut. L'exemple upstream GpuInterTest trouvé concerne AHardwareBuffer Android. Aucun contrat import VkBuffer bureau stable n'a été trouvé dans cette révision. Ne pas passer un handle brut en espérant qu'il soit interprété correctement.
- En revanche, MNN expose le VkBuffer, offset, capacité de l'entrée sur contexte Vulkan partagé ; le pool [VulkanRuntime.cpp](https://github.com/alibaba/MNN/blob/7e3c6fb5225d3ccf22807ee641332669df34650d/source/backend/vulkan/runtime/VulkanRuntime.cpp) crée ses buffers avec STORAGE/TRANSFER_SRC/TRANSFER_DST. Cela permet une remise à neuf D2D explicite, sans fork moteur.

## Route et garde

Dans `mnn_vulkan.cpp`, mode D2D isolé :

1. L'unique H2D de l'entrée FP16 relevée FP32 remplit l'entrée de session. Nous créons un second VkBuffer device-local privé **hors du pool MNN**, et en faisons un snapshot D2D avant tout calcul. Sa mémoire et son command pool restent sous propriété de la sonde.
2. Avant chaque `runSession`, on contrôle l'identité Vulkan et la même plage mémoire d'entrée MNN, puis copie le tampon stable vers elle via `vkCmdCopyBuffer`. Barrières ALL_COMMANDS→TRANSFER et TRANSFER→ALL_COMMANDS, même VkDevice et même queue du contexte MNN, fence attendue. La commande reset est enregistrée une fois et réutilisée séquentiellement.
3. Le modèle MNN peut réutiliser sa zone entrée ; seule l'entrée privée est immuable. La sortie doit être consommée avant la prochaine restauration si les zones se chevauchent. Le résultat final rentre une seule fois à l'hôte pour l'oracle.
4. Première qualification : 2 passages consécutifs restaurés sur le build instrumenté, même compte de dispatch par passage que l'audit unitaire, zéro CPU/bridge/constante hôte. Puis qualification du build upstream non instrumenté sans chrono, 3 warmups + 10 services mesurés **incluant** reset D2D, runSession et complétion GPU. La sortie brute après répétitions doit être identique au contrôle sans chrono, et garde FP32 inchangée (atol/rtol 1e−4).

Ce n'est pas une route zéro-copy ; pas de CPU roundtrip entre répétitions, mais D2D à chaque fois. Pas de claim d'absence de fallback observée sur le binaire upstream lui-même : le jumeau instrumenté atteste la route, le timed runner valide endpoints/queue/device et parité exacte. Reçu de dispatch distingue les copies Vulkan explicites de la sonde des éventuels bridge internes MNN (0).

## Résultats réels

| Bloc | Dispatch audité (2 runs) | max abs / RMSE FP32 | Service p50/p95/p99 ms, reset inclus |
|---|---:|---:|---:|
| TFix B2 | 62 (2×31), CPU 0 | 4,470e−6 / 4,850e−7 | 7,969 / 14,156 / 15,212 |
| SPAN B4 | 20 (2×10), CPU 0 | 2,742e−6 / 1,241e−7 | 1107,830 / 1190,975 / 1197,235 |
| RIFE B4 | 94 (2×47), CPU 0 | 2,193e−5 / 9,362e−7 | 22,951 / 32,082 / 34,167 |

Trois audits et trois séries exit 0. Tous les résultats sont bit-identiques en sortie brute au contrôle unitaire du même binaire, 0 valeur hors garde, et même max/RMSE qu'au test unitaire précédent. Reçus `logs/{tfix,span,rife}.mnn.d2d-reset.{audit,timing}.{json,stderr}`.

Chaque série (sonde timed) effectue 1 H2D, 1 D2H, 1 snapshot D2D hors chrono, et 13 restaurations (3 warmups + 10 mesures). Par restauration, copie logique d'entrée FP32 : 13 478 400 / 132 710 400 / 27 525 120 octets (TFix/SPAN/RIFE) ; trafic read+write théorique 25,71 / 253,13 / 52,50 Mio. Le compteur total D2D de 14 copies est respectivement 188 697 600 / 1 857 945 600 / 385 351 680 octets. La mémoire privée supplémentaire est une copie d'entrée à cette précision, plus l'alignement pilote. Pas de mesure séparée du coût reset, ni de quantiles robustes : série courte descriptive, bureau non qualifié au repos. Télémétrie ponctuelle pendant cette tranche : 46,09 °C, SM 2850 MHz, 80,86 W à 100% util ; pas de relevé pré/post de chaque cellule, contrairement à matrice principale.

Le reset est une correction fonctionnelle, pas une preuve d'un moteur rapide. SPAN MNN FP32 Buffer présent reste de l'ordre d'une seconde sur notre route ; aucun comparatif de qualité vidéo égale, autres modes MNN/architectures GPU non mesurés. Pour améliorer une future intégration, prioriser une API public user-owned device tensor réellement attestée ou un producteur écrivant directement l'entrée session au moment de chaque appel (évite snapshot+reset quand c'est sémantiquement possible), sans lire l'ancienne donnée après que MNN l'a réutilisée. Ne pas masquer la durée de vie de l'output qui peut aliaser, ni annoncer un contrat stable pour le VkBuffer externe avant qualification.

## FP16 Vulkan Buffer : existe, mais pas activé sur la route partagée actuelle

Le mode officiel `BackendConfig::Precision_Low` existe, de même que `Precision_Normal`. [VulkanBackend.cpp](https://github.com/alibaba/MNN/blob/7e3c6fb5225d3ccf22807ee641332669df34650d/source/backend/vulkan/buffer/backend/VulkanBackend.cpp) choisit `mUseFP16` lorsque la précision n'est pas High et que `getFP16Support()` est vrai ; la taille des buffers flottants devient 2 octets et des shaders/poids FP16 sont sélectionnés. Ce n'est pas une option de stockage seul attestée distincte de l'arithmétique.

**Limite exacte 3.6.2** : le [constructeur propriétaire de VulkanDevice](https://github.com/alibaba/MNN/blob/7e3c6fb5225d3ccf22807ee641332669df34650d/source/backend/vulkan/component/VulkanDevice.cpp) sélectionne le premier GPU et passe par `checkFP16`, qui exige shaderFloat16 et storageBuffer16BitAccess, puis active ces features lors de la création. Le constructeur à cinq arguments qui emprunte le VkInstance/VkPhysicalDevice/VkDevice/queue, utilisé par `VulkanRuntime::create` lorsque `BackendConfig::sharedContext` est fourni, ne renseigne que propriétés, mémoire et subgroup : **aucun appel à checkFP16**. Dans [VulkanDevice.hpp](https://github.com/alibaba/MNN/blob/7e3c6fb5225d3ccf22807ee641332669df34650d/source/backend/vulkan/component/VulkanDevice.hpp), `mFP16Info{}` est initialisé et supportFP16 reste faux. Donc mettre Low sur le contexte partagé de la sonde ferait du FP32 malgré le nom du réglage, y compris si les fonctionnalités FP16 étaient activées par le lecteur. La garde réelle de taille/precision rejetterait ce faux témoin.

Le device MNN propriétaire constitue une voie FP16 différente, mais ne donne pas le même choix exact de device/queue ni une API publique d'export de contexte permettant de réutiliser les commandes D2D/handoffs du lecteur. Aucun test FP16 de cette route n'a été lancé. Ne pas modifier le runtime local seulement pour faire apparaître un résultat concurrent.

Correction amont envisageable, **conditionnelle** : le contrat versionné `MNNVulkanContext` d'un appareil emprunté doit déclarer *les features réellement activées* sur ce VkDevice (distinctes des capacités physiques), les extensions et la queue ; le wrapper pourrait alors renseigner les branches FP16 et déclarer leur résultat, sans inventer d'activation a posteriori. Appeler directement `checkFP16` sur les capacités physiques seules serait insuffisant et pourrait générer du SPIR-V lancé avec des features non activées. Demander en même temps un export de precision/range réellement employée. Après éventuelle correction upstream, refaire uniquement la preuve de route FP16 (audit de chaque commande, taille 16 bits et garde numérique indépendante). Ne pas extrapoler le temps FP32 au FP16 ni le rejeter sans essai admissible.

## Rejeu uniquement sous créneau GPU explicite

`resident-mnn-d2d.sh` vérifie les empreintes des deux builds MNN et runners, GNU_STACK RW, les deux verrous et les reçus distincts ; aucune répétition automatique d'un refus. Les bibliothèques sont le même source upstream Buffer et le jumeau instrumenté déjà attestés, sans modification du moteur pour le reset.

```bash
p=reports/portabilite-kirari-20261130/ncnn-mnn
# qualification uniquement (déjà effectuée)
for stem in tfix span rife; do
  bash "$p/resident-mnn-d2d.sh" --authorized-gpu audit "$stem" || break
done
# uniquement si garde répétée de ce modèle valide, reçus neufs
for stem in tfix span rife; do
  bash "$p/resident-mnn-d2d.sh" --authorized-gpu timing "$stem" || break
done
```

Compilation stricte C++23 -O2 -Werror, source `mnn_vulkan.cpp`, lib upstream / instrumentée :

- `/dev/shm/kirari-mnn-source.1KvvnM/mnn_vulkan_d2d_audit` SHA-256 `65866d885e54759d4ffedc332359e67d169030241ecd3733664ee7293588973d`
- `/dev/shm/kirari-mnn-source.1KvvnM/mnn_vulkan_d2d_timing` SHA-256 `ab32066e30ab2dd0599741a3a2b3769e19affd686f3d32db705b36b276c5ee0a`

GPU libéré après ce groupe ; aucune modification de production ni relance des anciennes routes.
