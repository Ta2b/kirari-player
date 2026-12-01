# SPAN Balanced scalaire sur le backend Vulkan

Le moteur sélectionne le SPAN Balanced AnimeJaNai dont l'empreinte ONNX est `b308e93c…`, en FP16 à forme fixe `[1,3,1080,1920]`. Il écrit directement dans le tenseur NCHW FP16 `[1,3,2160,3840]` alloué par le backend. Les 126 appels et les six tampons de travail viennent du rejeu Slang scalaire v2 qualifié. Les descripteurs utilisent le `VkBuffer` et l'offset fournis. Le cache d'enregistrements suit les destructions de tampon et `BackendQueue::submit` prend en compte les dépendances entre voies.

## Ressource et sélection

Produire la ressource à partir du paquet scalaire v2 dans le cache utilisé par le lecteur.

```bash
python3 src/gpu/vulkan/backend/shared_models/span_slang_package.py \
  build/kirari-bake/span-native-graph/package-v2 \
  "$KIRARI_CACHE/shared-models/span-balanced/span-balanced.ajpspan"
```

Le script vérifie les empreintes des shaders, des poids et du plan. La ressource compacte pèse 2 710 204 octets et porte l'empreinte SHA-256 `d664fc559e3cf9e09437fd75c39b54bd045a7e7fa51238110d82403f18bb08bd`. À la construction, le backend vérifie aussi l'ONNX et copie les octets authentifiés dans son cache d'artefacts. Au chargement, l'empreinte et la version de cet artefact sont revérifiées. Un profil, un périphérique ou une ressource hors de ce périmètre est laissé à la voie Vulkan de référence.

La sélection exige un paquet explicite. La validation par rejeu privé v2 couvrait une entrée 1080p et une sortie 4K. Le raccord via le moteur du lecteur attend la qualification intégrée.
