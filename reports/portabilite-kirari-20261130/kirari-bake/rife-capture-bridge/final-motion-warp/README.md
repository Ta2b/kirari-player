# Warp physique RIFE sur les tenseurs NCNN résidents

Le shader reprend le warp CUDA `Exact` bilinéaire vers un tenseur, avec `from_middle=false`, sans pan, pose ni calques. `TensorRtBackend::warp` choisit cette branche pour un mouvement estimé à l'instant de sortie. Le déplacement lu dans le flot est mis à l'échelle de l'image, le masque pèse A et le résultat FP32 est stocké en FP16 avec arrondi au plus proche et départage au pair. La géométrie est celle de `warp_blend`, avec un calcul non contracté pour reproduire l'oracle. [Choix du noyau CUDA](../../../../../src/gpu/cuda/backend/tensorrt_warp.cpp) · [Calcul CUDA](../../../../../src/gpu/cuda/backend/warp_kernels.cu)

La fixture Nia contient un mouvement FP16 de 1920×1088, dont la fenêtre active est `(0,4,1920,1080)`. Les quatre voisins du flot et du masque sont bornés **dans cette fenêtre**. La sortie 1× lit les plans RGB de la paire au même cadrage. La sortie 2× de la sonde réplique virtuellement les pixels des plans RGB, comme `mixed_motion_cpu.physical_warp`. Pour de vraies images agrandies, renseigner leurs vues à la résolution de sortie et garder la répétition à 1. [Oracle physique](../../../rife-fused-diagnostic/mixed_motion_cpu.py)

## Interface du shader

Les liaisons 0 à 4 du set 0 sont A, B, flot, masque et RGB de sortie. Ce sont des tampons FP16 planaires pack1. Utiliser un dispatcher 2D et des groupes `16×16×1`. Aucun transfert intermédiaire n'est requis entre le moteur de mouvement et le warp lorsque les deux restent dans le même `VkCompute` et utilisent les mêmes `VkMat` de flot et de masque.

| Constantes de spécialisation | Valeurs |
| --- | --- |
| 0–1 | Largeur et hauteur du RGB de sortie |
| 2–3 | Largeur d'une ligne de mouvement, `cstep` des quatre plans du flot |
| 4–7 | Coordonnées x/y et largeur/hauteur de la fenêtre active du mouvement |
| 8–9 | `cstep` de A et de B, exprimés en éléments FP16 |
| 10–11 | Origines de A et de B dans leurs tampons, en éléments FP16 |
| 12 | `cstep` de la sortie RGB |
| 13 | Répétition du backing RGB, 1 pour les vues à taille cible, 2 pour le plus proche voisin de la sonde |

Pour lier sans copie la paire Nia aux deux emplacements d'entrée, utiliser `pair.cstep` pour A et B et les origines `4×1920` et `3×pair.cstep + 4×1920`. La largeur physique d'une ligne RGB est la largeur de sortie divisée par la répétition. La hauteur de sortie doit également être divisible par cette répétition. Le masque occupe un seul plan.

## Reproduction

Les commandes supposent un SDK NCNN 20261020 d'adoption et le build Kirari utilisés par les autres sondes. Elles compilent Slang et C++ sans ouvrir de périphérique.

```bash
root="$PWD/reports/portabilite-kirari-20261130"
p="$root/kirari-bake/rife-capture-bridge/final-motion-warp"
out=/tmp/kirari-final-motion-warp
sdk=/tmp/kirari-ncnn-adopt-src/span-install
deps=/home/ta2b/ajp-deps-main
kirari="$PWD/build/linux-prefix-cuda-release/src"

bash "$p/compile_shader.sh" "$PWD/build/rd-slang/usr/bin/slangc" "$out"
c++ -std=c++23 -O2 -Wall -Wextra -Werror -I "$PWD/src" -isystem "$deps/include" \
  -DVK_NO_PROTOTYPES -DSPDLOG_COMPILED_LIB -DSPDLOG_USE_STD_FORMAT \
  -Wno-missing-field-initializers -c "$root/kirari-bake/kirari_context_probe.cpp" \
  -o "$out/kirari_context_probe.o"
c++ -std=c++23 -O2 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror \
  -I "$PWD/src" -isystem "$sdk/include" "$p/replay.cpp" "$out/kirari_context_probe.o" \
  "$kirari/gpu/vulkan/compute/libkirari_vk_compute.a" "$kirari/core/libkirari_core_log.a" \
  "$kirari/core/libkirari_core_os.a" "$deps/lib/libspdlog.a" \
  -L "$sdk/lib" -Wl,-rpath,"$sdk/lib" -lncnn -ldl -pthread -o "$out/replay"
"$out/replay" "$out/final_motion_warp.spv" --verify-spv
```

Sur un créneau GPU réservé, exécuter le rejeu autonome. Les deux tailles lisent les mêmes `VkMat` FP16, puis les sorties RGB sont lues uniquement pour le contrôle. Le module emprunte le `VkDevice` de Kirari.

```bash
pair=build/kirari-bake/rife-motion-fixture/both.f16
fields=build/kirari-bake/rife-motion-runtime/nia-gpu-cache-rte-v1
gpu="$out/nia-gpu"
timeout -k 5s 45s "$out/replay" "$out/final_motion_warp.spv" "$pair" \
  "$fields/both.flow.f16" "$fields/both.mask.f16" "$gpu"
"$HOME/.local/share/kirari-modelopt/venv/bin/python" -B "$p/verify.py" "$pair" \
  "$fields/both.flow.f16" "$fields/both.mask.f16" "$gpu/warp1.f16" "$gpu/warp2.f16" \
  --json "$out/verify-gpu.json"
```

Le comparateur exige des sorties finies et au plus un ULP FP16 d'écart contre l'oracle utilisant **les mêmes** champs. Cette mesure isole le warp. Les écarts dus à l'inférence du mouvement CUDA ou NCNN sont mesurés séparément. [Comparaison des champs](../motion-physical-warp-4070ti.json)

## Résultat intégré sur RTX 4070 Ti

Le rejeu `--warp-direct` a enregistré RIFE et les deux warps dans le même `VkCompute`, avec deux lectures RGB de contrôle et une soumission. Les 6 220 800 mots RGB à 1× et les 24 883 200 à 2× sont bit à bit identiques à l'oracle physique utilisant le flot et le masque NCNN. La comparaison au même oracle en remplaçant seulement les champs par ceux du moteur CUDA donne 94,10 dB à 1× et 93,71 dB à 2×, avec une erreur absolue maximale de 0,00048828125 dans les deux cas. [Reçu du rejeu direct](../../../../../build/kirari-bake/rife-motion-runtime/nia-gpu-warp-direct-v1/result.json) · [Journal](../../../../../build/kirari-bake/rife-motion-runtime/nia-gpu-warp-direct-v1.txt)
