# Correctif expérimental du comparateur de référence de trtexec 11.5

Le `trtexec` officiel 11.3 et 11.5 compare le volume logique de sortie au début contigu du tampon réel, sans les
strides ni le canal vectorisé. Une sortie HWC8 paddée ne peut donc pas être validée correctement, même contre
sa propre sortie NCHW. Le patch s'applique au tag public NVIDIA [`v11.5`](https://github.com/NVIDIA/TensorRT/tree/v11.5)
et réutilise `dataOffsetFromDims` pour chaque valeur de la sortie logique, avec un chemin contigu rapide et une
vérification de la taille des tampons. Le format du fichier de référence reste NCHW logique, FP16 little-endian
pour les cas Kirari. Les bibliothèques officielles et les moteurs déjà produits restent inchangés.

Préparer les sources du tag `v11.5`, le paquet officiel 11.5.0.63 CUDA 13.5 (headers, bibliothèques runtime,
parsing, plugins et ressources de la carte), ainsi que `nlohmann/json` v3.11.3. Utiliser un dossier de travail
séparé, jamais le paquet de production. Depuis ce dépôt :

```sh
patch -d /chemin/TensorRT-11.5 -p1 < tools/bench/span_native/trtexec_patch/hwc8-reference.patch
cmake -S tools/bench/span_native/trtexec_patch -B /chemin/build-trtexec -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DTRT_OSS_SOURCE=/chemin/TensorRT-11.5 \
  -DTRT_PACKAGE=/chemin/TensorRT-11.5.0.63 -DNLOHMANN_JSON_INCLUDE_DIRS=/chemin/json/include
cmake --build /chemin/build-trtexec --target trtexec
```

La RTX 4070 Ti utilise SM89 ; adapter l'architecture au poste. Avec les bibliothèques exactes de ce paquet et
le GPU réservé à cet essai, exécuter :

```sh
LD_LIBRARY_PATH=/chemin/TensorRT-11.5.0.63/lib:/opt/cuda/lib64 \
  python tools/bench/span_native/test_trtexec_reference_layout.py \
  --trtexec /chemin/build-trtexec/trtexec --out /chemin/nouvelle-qualification
```

Le test accepte la référence exacte, rejette une erreur du dernier pixel et contrôle les layouts effectifs
via Inspector (CHW et HWC8). Le fichier `results.json` porte le SHA du CLI : `qualify_trt_linear.py` ne réactive
le filtre HWC8 que si l'option `--layout-aware-filter` le désigne et si le SHA/cas correspondent. Le contrôle
indépendant ORT CPU FP32 demeure obligatoire avant de retenir un candidat. Ce patch n'est pas une modification
du runtime, ni une qualification des autres formats, plateformes ou sorties à forme dynamique.
