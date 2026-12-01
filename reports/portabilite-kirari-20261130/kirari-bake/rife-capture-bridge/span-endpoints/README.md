# Deux reconstructions SPAN Balanced avant le warp 4K

Le helper charge le paquet NCNN du SPAN Balanced authentifié pour les captures CUDA. Le modèle reconstitué s’exécute en FP32 sur le `VkDevice` emprunté de Kirari. Les deux appels `record` ajoutent chacun un recadrage FP16 vers FP32, une inférence SPAN et une écriture FP16 arrondie au plus proche. Les pixels source proviennent des plans RGB originaux de Nia, des lignes 4 à 1083 du tenseur RIFE. [Qualification du paquet NCNN](../../span-capture-bridge-v1-4070ti.json)

Les vues RGB `output_f16` peuvent être directement liées au warp 4K avec leurs propres `cstep`, les deux origines à zéro et `image_repeat=1`. Les copies de format et le recadrage restent sur le GPU. La préparation des poids du `Net` se fait une fois, avant les commandes de lecture. Le helper conserve les résultats FP32 bruts à la sortie du réseau et les arrondit vers FP16 sans écrêter les excursions de couleur. L'oracle Nia observe par exemple A entre −0,00446 et 1,00648, ce qui doit rester représentable avant la conversion UNORM de présentation. [Contrat du warp](../final-motion-warp/README.md)

## Interface et durée de vie

```cpp
kirari::bake::SpanEndpoints span(device, blob, staging, span_package, shader_dir);
std::array<kirari::bake::SpanEndpoint, 2> endpoints;
ncnn::VkCompute commands(device);
span.record(commands, pair, 0, endpoints[0]);
span.record(commands, pair, 3, endpoints[1]);
// Lier endpoints[0].output_f16 et endpoints[1].output_f16 au warp avant soumission.
```

Les slots de départ doivent être vides. Ils gardent les deux entrées intermédiaires, les sorties et les extracteurs NCNN. Le `Net`, les pipelines, les slots, la paire et les allocateurs restent vivants jusqu'au retrait des commandes et du dernier consommateur. Le helper n’effectue aucune soumission pour un appel `record`. La sortie fait 3×2160×3840, chaque plan est pack1.

## Vérification reproductible hors GPU

```bash
root="$PWD/reports/portabilite-kirari-20261130"
p="$root/kirari-bake/rife-capture-bridge/span-endpoints"
out=/tmp/kirari-span-endpoints
sdk=/tmp/kirari-ncnn-adopt-src/rife-install
package=build/kirari-bake/nvidia-to-vulkan-gpu-v2/span-balanced
pair=build/kirari-bake/rife-motion-fixture/both.f16
py="$HOME/.local/share/kirari-modelopt/venv/bin/python"

bash "$p/compile_shaders.sh" "$PWD/build/rd-slang/usr/bin/slangc" "$out"
c++ -std=c++23 -O2 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror \
  -isystem "$sdk/include" -c "$p/span_endpoints.cpp" -o "$out/span_endpoints.o"
c++ -std=c++23 -O2 -Wall -Wextra -Wpedantic -Werror -isystem "$sdk/include" \
  "$p/check_cpu.cpp" -L "$sdk/lib" -Wl,-rpath,"$sdk/lib" -lncnn -o "$out/check_cpu"
"$out/check_cpu" "$package/model.param" "$package/model.bin"
"$py" -B "$p/verify.py" "$package" --pair "$pair" --out "$out/nia-ort"
```

Les deux shaders passent `spirv-val` Vulkan 1.2 et la réflexion NCNN en stockage 16 bits. Le registre CPU vérifie 79 couches Vulkan du paquet et `Reshape`, instanciée en interne. Le recadrage Slang traduit en C++ élargit exactement les 12 441 600 valeurs FP16 des deux images actives. L’oracle ONNX Runtime exécute séparément A et B en FP32 puis stocke les sorties attendues en FP16. `oracle.json` garde les empreintes des entrées et sorties.

`verify_warp.py` compare le RGB 4K produit par le rejeu au warp physique indépendant en utilisant les deux sorties SPAN désignées et les mêmes champs FP16. Pour isoler le warp, fournir les sorties SPAN GPU lues uniquement par la sonde. Pour qualifier la chaîne, fournir les deux sorties de l'oracle ORT. Le warp Slang traduit en C++, alimenté par ces sorties ORT et les champs NCNN mesurés, a donné le même résultat sur les 24 883 200 mots. La comparaison accepte des excursions de couleur finies jusqu'au rendu.

```bash
"$py" -B "$p/verify_warp.py" "$out/nia-ort/span-a.f16" "$out/nia-ort/span-b.f16" \
  /chemin/flow.f16 /chemin/mask.f16 /chemin/span-warp.f16 --json "$out/warp-oracle.json"
```
