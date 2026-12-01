# Témoin CUDA RIFE 4.25 sur la paire Nia

La sonde charge le module CUDA/TensorRT du lecteur dont le SHA-256 est `bf9eff90…`, la base du module instrumenté utilisé pour la capture `production-v2`. Elle reprend les six plans trouvés dans le journal de ce lecteur, leur reçu d’intégrité et le verdict natif gardé. La sonde refuse un appareil d’UUID différent, une ABI différente ou un chargement qui ne rapporte pas précisément les rôles capturés. Elle appelle `Backend::load` directement avec l’artefact cache et active le mode cache seul. [Capture CUDA et inventaire](../../../graph-recipe-probe/rife-replay/rife-425-replay-v1.json)

Le verdict demandé garde E natif FP32, B0–B2 TensorRT FP16, B3 natif mixte avec tête FP32 et B4 natif FP16 avec fin fondue. La sonde ouvre un moteur neuf et lui passe une seule paire froide, avec encodage de A et B. L’entrée est `both.f16`, FP16 planaire 1×11×1088×1920 à 0,5, SHA-256 `31d9093da3c9696c53942f65540cea85e937ea83070bba6bb087874a48607cc7`. Les deux sorties `flow` et `mask` sont empoisonnées avant l’appel. Le flot doit être fini et le masque compris dans [0,1] sur les dimensions complètes.

## Préparation et exécution

```bash
p="$PWD/reports/portabilite-kirari-20261130/kirari-bake/rife-capture-bridge/cuda-witness"
out="$(mktemp -d /tmp/kirari-rife-cuda.XXXXXX)"
python3 -B "$p/prepare.py" --out "$out"
# Sur le créneau GPU réservé, avec les deux verrous habituels de Kirari.
timeout -k 5s 90s bash "$out/run.sh"
```

La préparation compare les empreintes des fichiers, compile le lanceur C++ contre les en-têtes d’ABI archivés et produit `receipts-cpu.json`. L’ABI CPU vérifiée est 66 et le layout `0xb7be1118b57903de`. Le cache privé copie le verdict et les reçus, et lie les plans originaux en lecture. Les sorties de la sonde sont `nia-cuda/flow.f16` (8 355 840 valeurs) et `nia-cuda/mask.f16` (2 088 960 valeurs), ce qui permet une comparaison directe avec le rejeu portable et avec les deux oracles ONNX ou Vulkan distincts.

## Résultat sur RTX 4070 Ti

Le module TensorRT 11.5 a repris le verdict gardé et produit les deux tenseurs finis. Les mesures comparent le témoin CUDA aux sorties indiquées sur la fenêtre centrale active de 1920×1080. L’écart de flot est exprimé en pixels, par composante. [Journal GPU](../../../../../build/kirari-bake/rife-motion-runtime/nia-gpu-cuda-witness-v1.log)

| Sortie comparée au témoin CUDA | MAE flot | Maximum flot | MAE masque | Maximum masque |
| --- | ---: | ---: | ---: | ---: |
| NCNN + Slang RTE | 0,00018244 | 0,00598145 | 0,00115901 | 0,03271484 |
| Vulkan B2 mixte à grille normalisée | 0,00773474 | 0,21267699 | 0,06019127 | 0,64221191 |
| ONNX Runtime FP32 | 0,00773584 | 0,21284042 | 0,06017010 | 0,64282310 |
