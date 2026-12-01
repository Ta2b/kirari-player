# NCNN 20261020 sur le dispositif Vulkan de Kirari

Le [patch](ncnn-20261020-borrowed-device.patch) ajoute un emprunt explicite du contexte Vulkan au runtime NCNN. L'[adaptateur](kirari_adopt.h) s'appuie sur le contrat `kirari::VulkanDevice` du lecteur et laisse au propriétaire la destruction de l'instance et du dispositif. Les fichiers sont confinés au rapport. Base du patch et SDK de référence [Tencent NCNN 20261020, commit `7e36d25cb153092ba87a60530455c7376fedf452`](https://github.com/Tencent/ncnn/tree/7e36d25cb153092ba87a60530455c7376fedf452).

## Contrat et durée de vie

1. Le lecteur crée Vulkan et garde le chargeur actif. Il établit le couple dispositif physique/logique, les files effectivement créées, les fonctionnalités FP16 activées et le mode de sérialisation des soumissions. L'adaptateur valide la file dans `kirari::VulkanDevice::families` et obtient le `VkQueue` sur ce dispositif.
2. Appeler `ncnn::adopt_gpu_instance(context)` avant tout accès Vulkan NCNN qui pourrait initialiser le singleton. Le patch vérifie que le physique figure parmi ceux de l'instance, que la file est compute et que la file retrouvée côté dispositif égale la poignée fournie. L'identité logique s'établit par égalité de `VkDevice`. Le lien de création entre ce physique et ce dispositif relève du contrat de l'appelant. Aucun test indépendant de `deviceUUID` ou `driverUUID` n'est effectué.
3. Vérifier `get_gpu_device(0)->is_valid()` avant de charger un réseau. NCNN crée ses allocateurs, command buffers, fences et cache sur le dispositif emprunté. `VkCompute` et `VkTransfer` utilisent la même file compute. Sur file partagée, NCNN prend le même verrou que le lecteur et le libère immédiatement après chaque `vkQueueSubmit`, y compris quand Vulkan retourne une erreur. L'appelant entre sans détenir ce verrou. Les attentes de fence suivent le déverrouillage. Avec `QueueUse::Exclusive`, l'appelant garantit lui-même la sérialisation de toutes les opérations sur cette file, par exemple via un seul thread de soumission.
4. Le lecteur arrête les soumissions NCNN et détruit ses réseaux, commandes et tenseurs après leur dernière consommation. `ncnn::destroy_gpu_instance()` libère les objets NCNN puis rend le contexte. Dans ce mode il saute `vkDeviceWaitIdle`, `vkDestroyDevice` et `vkDestroyInstance`. Le propriétaire peut continuer à utiliser les poignées.

Le SDK standard définit son propre sous-ensemble des types Vulkan avec `NCNN_SIMPLEVK=ON`. Compiler l'adaptateur dans une unité séparée des en-têtes Vulkan complets du lecteur. L'unité Kirari qui voit la chaîne activée dérive les trois booléens FP16 et les transmet par le contrat neutre.

## Périmètre du prototype

- Vulkan 1.2 ou ultérieur sur l'instance et le physique, `NCNN_SIMPLEVK=ON`, une instance NCNN globale et une seule file compute. La branche d'emprunt refuse les builds `NCNN_COVERAGE`.
- Calcul par buffers FP32 et fonctionnalités FP16 explicitement activées. Le runtime vérifie les demandes FP16 contre le support physique puis n'expose que les bits déclarés. Le lecteur valide ensuite son profil via `supports_precision` avant d'attacher les tenseurs. Le profil ferme les chemins qui dépendraient de fonctionnalités ou extensions supplémentaires telles que subgroup, matrices coopératives, push descriptors et stockage image.
- La protection du verrou est au niveau de la soumission CPU. Les barrières mémoire producteur → VkMat → consommateur restent indispensables. Aucune injection de wait/signal timeline, gestion des slots du ring, intégration des replis ou qualification de présentation dans ce patch. Le dispositif importé reste utilisable par le lecteur sous son propre contrat.
- Le bénéfice de partager le contexte est de pouvoir soumettre des ressources résidentes sur le même dispositif. Le format, le packing et les copies internes du réseau dépendent du graphe et de la composition.

## Reproduire la preuve CPU

Le test remplace les appels Vulkan par un chargeur factice. Il construit les vrais objets `VulkanDevice`, `VkCompute` et `VkTransfer`, sans charger de pilote Vulkan. Le build réduit suffit pour le test et pour les couches du graphe SPAN dans le rapport. Le build standard NCNN peut conserver toutes ses couches.

```bash
repo="$PWD"
p="$repo/reports/portabilite-kirari-20261130/kirari-bake/adopt-device"
t="$(mktemp -d)"
curl -fSsL https://codeload.github.com/Tencent/ncnn/tar.gz/refs/tags/20261020 -o "$t/source.tar.gz"
tar -xzf "$t/source.tar.gz" -C "$t"
src="$t/ncnn-20261020"
git -C "$src" apply "$p/ncnn-20261020-borrowed-device.patch"

layers=(binaryop concat convolution gemm input packing padding pixelshuffle relu reorg reshape split tanh)
mapfile -t all_layers < <(sed -nE 's/^ncnn_add_layer\(([[:alnum:]]+)( [A-Z]+)?\)$/\L\1/p' "$src/src/CMakeLists.txt")
layer_flags=()
for layer in "${all_layers[@]}"; do
  enabled=OFF
  for selected in "${layers[@]}"; do
    if [[ "$layer" == "$selected" ]]; then enabled=ON; break; fi
  done
  layer_flags+=("-DWITH_LAYER_${layer}=${enabled}")
done
cmake -S "$src" -B "$t/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DNCNN_VERSION=20261020 -DNCNN_VULKAN=ON -DNCNN_SIMPLEVK=ON -DNCNN_SYSTEM_GLSLANG=ON \
  -DNCNN_SHARED_LIB=ON -DNCNN_BUILD_TOOLS=OFF -DNCNN_BUILD_EXAMPLES=OFF \
  -DNCNN_BUILD_BENCHMARK=OFF -DNCNN_BUILD_TESTS=OFF -DNCNN_COVERAGE=OFF \
  -DNCNN_RUNTIME_CPU=OFF -DNCNN_AVX512=OFF -DNCNN_XOP=OFF -DNCNN_AVXVNNI=OFF -DNCNN_AVXVNNIINT8=OFF \
  -DNCNN_AVXVNNIINT16=OFF -DNCNN_AVXNECONVERT=OFF "${layer_flags[@]}"
cmake --build "$t/build" -j2
cmake --install "$t/build" --prefix "$t/install"
g++ -std=c++23 -O2 -Wall -Wextra -Werror -I "$repo/src" -isystem "$t/install/include" \
  "$p/borrowed_device_cpu.cpp" -L"$t/install/lib" -Wl,-rpath,"$t/install/lib" -lncnn \
  -o "$t/borrowed_device_cpu"
"$t/borrowed_device_cpu"
```

Le premier build minimal omettait `Gemm`, une dépendance de la convolution INT8 sur x86. Les convolutions Vulkan 1×1 instancient aussi `Reshape` même si le graphe ne déclare aucune couche de ce type. Avec le choix local `NCNN_RUNTIME_CPU=OFF`, il faut désactiver les familles d'instructions absentes d'un hôte donné. La commande reproduit le profil AVX2 du poste d'essai.

## Résultat de la sonde

Release Linux x86-64, GCC 16.2.1, glslang 16.6.0. La sonde injecte trois erreurs `-4`. Elle vérifie le déverrouillage après une erreur de soumission et le nettoyage du runtime après une erreur pendant l'initialisation. Les deux cycles d'emprunt vérifient le filtrage FP16 entre fonctionnalités physiques et activées, puis la libération des ressources du runtime.

```text
vkQueueSubmit failed -4
vkQueueSubmit failed -4
vkQueueSubmit failed -4
VulkanDevice create_dummy_buffer_image failed -1
CPU_ONLY submits=8 locks=8 unlocks=8 fence_waits=6 live_resources=0 destroy_device=0 destroy_instance=0 device_wait=0
CPU_ONLY failed_initialization_released_runtime_objects preserved_owner_handles
```

La sonde CPU qualifie le contrat d'emprunt et les deux voies unifiées de soumission. La validation Vulkan sur matériel reste nécessaire pour la composition des ressources du lecteur et de NCNN et pour les autres pilotes.
