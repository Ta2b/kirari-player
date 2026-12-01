# Qualification des 36 étapes SPAN Balanced en Slang

`build.sh` compile les cinq shaders des extrémités, des portes et de la projection. Il vérifie la taille des filtres bruts et biais produits par `triton_span/network.py`. `package.py` ajoute les deux convolutions 3×3 du corps et les poids réordonnés associés. Côté Vulkan, toutes les liaisons sont des SSBO du set 0 à partir du binding 0. Les push constants sont deux entiers `uint32` W et H de l’espace intermédiaire (960×540 pour la source 1920×1080). Tous les groupes ont 128 fils.

| Shader | Liaisons dans l’ordre | Groupes X × Y | Appels |
|---|---|---:|---:|
| unshuffle | RGB NCHW, entrée HWC16 | ceil(WH/128) × 1 | 1 |
| stem | HWC16, w0 KRSC, b0, HWC64 | ceil(W/16) × ceil(H/4) | 1 |
| relu | HWC64, filtre du corps réordonné, biais, HWC64 | ceil(W/32) × ceil(H/4) | 16 |
| plain | mêmes liaisons que relu | ceil(W/32) × ceil(H/4) | 8 |
| gate | entrée du bloc, résidu, poids 1×1 OC×IC, biais, sortie du bloc | ceil(WH/64) × 1 | 8 |
| project | stem, dernier bloc, premier bloc, ReLU A du dernier bloc, w33 OC×256, b33, HWC64 | ceil(WH/64) × 1 | 1 |
| pixel | HWC64, w34 KRSC, b34, RGB NCHW | ceil(W/16) × ceil(H/4) | 1 |

Les convolutions d’entrée et de sortie utilisent un halo nul. Le pixel-shuffle de sortie écrit les quatre sous-pixels horizontaux d’une ligne dans un seul `half4`. La porte supporte l’alias sortie/entrée de bloc utilisé dans le plan. Les phases non linéaires, les biais et les saturations sont calculés en FP32 après le produit FP16.

## Compilation RADV STRIX1

Les shaders du paquet attendent quatre sous-groupes de 32 fils. Sur le profil STRIX1, RADV propose 64 par défaut. Activer `subgroupSizeControl` sur le périphérique, vérifier `requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT` et la plage de tailles, puis associer `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` avec la valeur 32 à chaque étape de pipeline. La sonde crée un layout de huit SSBO et une plage push de huit octets, compile chaque pipeline avec cette contrainte et récupère la taille effective, les statistiques et l’ISA via `VK_KHR_pipeline_executable_properties`. Elle n’alloue aucune image et ne soumet aucune commande de calcul.

```sh
ulimit -c 0
p=build/zml/mesures/portabilite-c64/slang-span
src=tools/bench/kernel_portable/slang_span
c++ -std=c++20 -O1 -I/home/ta2b/ajp-deps-main/include "$src/inspect_radv.cpp" \
  tools/bench/kernel_portable/pipeline_stats.cpp -lvulkan -o "$p/inspect-radv"
radv="$PWD/build/rd-radv/usr"
XDG_CACHE_HOME="$PWD/$p/radv-strix1-wave32/cache" \
VK_DRIVER_FILES="$radv/share/vulkan/icd.d/radeon_icd.json" LD_LIBRARY_PATH="$radv/lib" \
LD_PRELOAD="$radv/lib/x86_64-linux-gnu/libamdgpu_noop_drm_shim.so" AMDGPU_GPU_ID=strix1 \
  python3 "$src/radv.py" "$p/paquet" "$p/radv-strix1-wave32" --inspect "$p/inspect-radv"
```

Sur le profil simulé Radeon 890M, les sept exécutables renvoient 32 fils par vague et zéro scratch. Les comptes statiques de `v_wmma_f16_16x16x16_f16` sont 0, 36, 32, 32, 16, 64 et 12 dans l’ordre du tableau. Les boucles expliquent pourquoi le nombre d’instructions statiques varie entre convolutions. Le rapport lie le SHA du SPIR-V, le nombre d’appels du plan et le fichier de désassemblage pour chaque étape. Les temps et les images AMD requièrent un GPU réel. Ce profil 890M est distinct du 860M du Ryzen AI 7 350.

`build.sh SORTIE PAQUET metal` génère aussi les cinq sources MSL avec matrices de 8×8. `build.sh SORTIE PAQUET cuda` émet les cinq sources CUDA pour SM 8.9. Le rapport de compilation RADV porte sur le SPIR-V du paquet.
