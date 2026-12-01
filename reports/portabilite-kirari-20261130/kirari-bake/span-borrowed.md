# SPAN complet sur le VkContext de Kirari

La sonde prête la file compute de Kirari à NCNN en accès exclusif et vérifie l'identité du `VkDevice`. Le prétraitement Slang, le réseau SPAN et le post-traitement Slang sont enregistrés dans le même `VkCompute`. Une soumission préalable charge l'entrée RGB et une soumission finale lit la sortie pour ONNX Runtime. Après destruction des objets et du runtime NCNN, Kirari soumet une nouvelle commande à sa file. Le format est RGB FP32. Le périmètre couvre le contexte de calcul du lecteur et ses buffers, hors décodage vidéo et présentation.

## Construire

Se placer à la racine du dépôt. Le SDK local contient les couches décrites dans le correctif d'adoption. Les six convolutions 1×1 de ce paquet instancient `Reshape` dans NCNN. La première construction réduite avait omis cette couche interne et l'essai matériel s'est arrêté dans `Convolution_vulkan::create_pipeline`. Le banc vérifie désormais la disponibilité de `Reshape` avant d'ouvrir le contexte Kirari. [Correctif d'adoption](adopt-device/README.md) · [Trace du premier essai](span-borrowed-missing-layer.gdb.log)

```bash
p="$PWD/reports/portabilite-kirari-20261130"
sdk=/tmp/kirari-ncnn-adopt-src/span-install
out="$PWD/build/kirari-bake/span-borrowed"
kirari="$PWD/build/linux-prefix-cuda-release/src"
deps=/home/ta2b/ajp-deps-main
mkdir -p "$out"
c++ -std=c++23 -O2 -g -Wall -Wextra -Werror -I "$PWD/src" -isystem "$sdk/include" \
  -DKIRARI_NCNN_ADOPT_CONTEXT -c "$p/ncnn-mnn/ncnn_vulkan.cpp" -o "$out/ncnn_vulkan.o"
c++ -std=c++23 -O2 -Wall -Wextra -Werror -Wno-missing-field-initializers \
  -I "$PWD/src" -isystem "$deps/include" -DVK_NO_PROTOTYPES \
  -DSPDLOG_COMPILED_LIB -DSPDLOG_USE_STD_FORMAT \
  -c "$p/kirari-bake/kirari_context_probe.cpp" -o "$out/kirari_context_probe.o"
c++ "$out/ncnn_vulkan.o" "$out/kirari_context_probe.o" \
  "$kirari/gpu/vulkan/compute/libkirari_vk_compute.a" "$kirari/core/libkirari_core_log.a" \
  "$kirari/core/libkirari_core_os.a" "$deps/lib/libspdlog.a" \
  -L "$sdk/lib" -Wl,-rpath,"$sdk/lib" -lncnn -ldl -pthread -o "$out/ncnn_vulkan"
```

## Comparer à l'oracle

Exécuter au créneau GPU réservé. L'entrée et les trois artefacts sont les mêmes que dans le [témoin SPAN sur le dispositif NCNN](span-nia-chain-slang-4070ti.json). La garde FP32 est `atol=rtol=1e-4` sur 24 883 200 valeurs de sortie. Le reçu indique `borrowed_kirari_vkdevice`, le journal indique `file_kirari_valide_apres_arret_ncnn=1`.

```bash
m="$PWD/build/kirari-bake/artifacts/span-sharp1-performance1080"
oracle=/tmp/kirari-bake-tools.70cB0H/span-sharp1-oracle.onnx
input="$PWD/reports/nvidia-stack-upgrade-20261130/gmfss-split-product/midpoint-triplet18/B.f16"
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json \
  /home/ta2b/.local/share/kirari-modelopt/venv/bin/python -B "$p/ncnn-mnn/probe.py" vulkan-ncnn \
  --require-gpu --runner "$out/ncnn_vulkan" --device-index 0 --vendor 0x10de \
  --device-name 'NVIDIA GeForce RTX 4070 Ti' --slang-layout "$m/shaders/layout.spv" \
  "$oracle" "$m/model.param" --weights "$m/model.bin" --input "$input" \
  --input-sha f95b3ed5ec525a09140a4c733c741cceca9bc4005aa905c1111d1b2946000486
```

## Résultat sur RTX 4070 Ti

Sur l'image Nia 1080p, les 24 883 200 valeurs de sortie 4K passent la garde contre ONNX Runtime 1.30.0. L'erreur maximale est de 1,55 × 10⁻⁶ et la RMSE de 6,09 × 10⁻⁸. Le `VkDevice` emprunté, les 52 couches auditées sur Vulkan, la soumission unique de la chaîne et la soumission Kirari après l'arrêt de NCNN sont attestés. L'empreinte de sortie diffère du témoin sur le dispositif créé par NCNN. Les deux sorties passent la même garde contre le même oracle. [Reçu](span-nia-chain-kirari-owned-r2-4070ti.json) · [Journal](span-nia-chain-kirari-owned-r2-4070ti.log)
