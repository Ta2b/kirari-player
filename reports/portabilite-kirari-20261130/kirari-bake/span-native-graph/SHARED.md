# Enregistrement SPAN sur le périphérique du lecteur

`SharedSpan` emprunte le `VkDevice`, la file compute et les callbacks annoncés par `GpuDevice`. Les shaders, les poids et la recette sont ceux du paquet v2 de capture. Le même enregistrement que la sonde autonome lie une entrée et une sortie fournies par le lecteur, puis enregistre les 126 dispatchs et leurs dépendances. Les six allocations HWC64 de travail restent internes. Seuls les poids immuables sont transférés depuis l’hôte à la création. [Graphe natif v2](README.md).

L’entrée RGB FP16 NCHW 1920×1080 occupe 12 441 600 octets. La sortie RGB FP16 NCHW 3840×2160 occupe 49 766 400 octets. Les plans sont contigus, sans rembourrage de canal. Un `BufferRange` contient le handle du `VkBuffer`, l’offset et le nombre d’octets disponibles. Les buffers sont alloués sur le `VkDevice` emprunté avec l’usage stockage, leurs offsets suivent l’alignement du périphérique et les plages ne doivent pas se superposer. La sonde détecte le chevauchement lorsqu’il s’agit du même handle. L’appelant garantit aussi l’absence d’alias entre des handles différents qui borneraient une même mémoire.

```cpp
namespace span = kirari::bake::span_native;

span::SharedSpan graph(package_v2, renderer_device);
auto frame = graph.bind(rgb_input, rgb_output);
frame->submit({timeline, source_ready}, {timeline, span_done});
```

`bind` enregistre une paire de vues à l’avance et renvoie un `std::unique_ptr<SpanPass>`. Une passe peut être resoumise avec de nouvelles valeurs timeline et deux passes peuvent partager le même graphe. Le premier signal indique que le producteur a fini d’écrire l’entrée. Le second permet au consommateur aval de prendre la sortie. Les points peuvent appartenir à deux sémaphores du même périphérique ou au même sémaphore avec valeurs strictement croissantes. Si l’aval tient encore la sortie, le lecteur joint également son point de retrait au point de dépendance. Chaque passe conserve ses descriptors jusqu’à leur retraite. L’application maintient le `VkDevice`, les callbacks, les ressources et les sémaphores jusqu’à la fin des usages concernés.

Le lecteur soumet les passes depuis le même fil d’ordonnancement. La file compute et la barrière finale de chaque enregistrement sérialisent leurs écritures dans les six allocations internes. `submit` effectue la soumission et rend la main sans attendre le GPU. `drain` sert au retrait. La durée de vie imposée au tampon de sortie s’étend jusqu’à la fin des consommateurs aval.

```bash
d="$PWD/reports/portabilite-kirari-20261130/kirari-bake/span-native-graph"
bash "$d/build-shared.sh" "$PWD/build/linux-prefix-cuda-release" /home/ta2b/ajp-deps-main \
  "$PWD/build/kirari-bake/span-native-graph/package-v2" "$PWD/build/kirari-bake/span-native-shared"
```

Le raccord compile avec `-Werror`. Le prévol valide l’enregistrement de référence, refuse un lecteur sans périphérique et vérifie tailles, offsets, chevauchements, débordements et ordre des points timeline sans initialiser de GPU. Le binaire autonome d’origine et ses résultats v2 restent conservés. Le rejeu du raccord dans le lecteur ou une chaîne partagée reste à qualifier matériellement. [Contrôle CPU](shared-preflight.txt).

Pour intégrer, compiler `shared_span.cpp` avec les mêmes en-têtes et options Vulkan que les autres sondes natives, puis lier `libkirari_vk_compute.a`, `libkirari_core_log.a`, `libkirari_core_os.a` et leurs dépendances. Le script produit aussi `libkirari_span_shared.a`, à placer avant ces archives lors du lien.
