# Sonde Slang, ReLU NCNN, Slang

La sonde utilise le périphérique et l'enregistreur Vulkan de NCNN 20261020. Le premier calcul Slang génère directement sur GPU un tenseur FP32 pack1 de 7 × 5 × 3. Ses plans logiques de 35 éléments occupent chacun `VkMat::cstep` éléments, bourrage compris. Une allocation témoin maintenue en vie force le tenseur à occuper un offset non nul dans le tampon. Le calcul Slang final consomme les mêmes métadonnées et chaque résultat logique est comparé exactement à un oracle C++ sur 105 valeurs.

| Mode | Passage ReLU | Condition vérifiée à la frontière |
| --- | --- | --- |
| `inplace` | `Layer::forward_inplace` sur le `VkMat` du producteur | Même paire `VkBuffer` et offset |
| `extractor` | Graphe `Input → ReLU` avec `lightmode` et une référence au tenseur maintenue côté producteur | NCNN doit rendre une vue distincte, comme prévu pour une entrée partagée |

Dans les deux modes, la sonde enregistre trois dispatches dans un seul `VkCompute` et appelle une fois `submit_and_wait` pour la chaîne, après l'enregistrement de la seule lecture vers le CPU. Le compteur NCNN cumule les groupes de travail. La sonde vérifie sa progression à chaque dispatch et l'absence de dispatch supplémentaire pour la lecture. Le chargement préalable du graphe est hors de ce périmètre. La lecture finale peut passer par un tampon de transfert si la mémoire du tenseur n'est pas mappable. Les résultats rapportent l'identité des vues et la parité, sans chronométrage.

La copie dans le graphe est une décision de NCNN pour préserver l'entrée partagée d'une couche en place. Les liaisons et barrières des shaders restent sous la responsabilité de `VkCompute` dans cette sonde. La frontière testée concerne un seul périphérique et son allocation NCNN. Le partage d'un appareil déjà créé par le lecteur, ses textures de décodage et de composition et les transitions entre files restent à tester. [Graphe NCNN 20261020](https://github.com/Tencent/ncnn/blob/20261020/src/net.cpp#L869-L885) · [ReLU Vulkan](https://github.com/Tencent/ncnn/blob/20261020/src/layer/vulkan/relu_vulkan.cpp#L39-L54) · [Enregistreur Vulkan](https://github.com/Tencent/ncnn/blob/20261020/src/command.cpp)

## Reproduction

```bash
bake=reports/portabilite-kirari-20261130/kirari-bake
out=/tmp/kirari-bake-tools.70cB0H
sdk="$out/ncnn-20261020-ubuntu-2404-shared"
slangc=build/rd-slang/usr/bin/slangc
"$slangc" "$bake/zero_copy_stage.slang" -target spirv -profile spirv_1_0 -entry main \
  -o "$out/zero_copy_stage.spv"
spirv-val --target-env vulkan1.0 "$out/zero_copy_stage.spv"
c++ -std=c++23 -O2 -Wall -Wextra -Wpedantic -Werror -isystem "$sdk/include" \
  "$bake/zero_copy_probe.cpp" -L"$sdk/lib" -Wl,-rpath,"$sdk/lib" -lncnn -o "$out/zero_copy_probe"
"$out/zero_copy_probe" "$out/zero_copy_stage.spv" --verify-spv
timeout 30s "$out/zero_copy_probe" "$out/zero_copy_stage.spv" 0
timeout 30s "$out/zero_copy_probe" "$out/zero_copy_stage.spv" 0 extractor
```

Le SPIR-V de Slang v2026.18.2 passe `spirv-val` et le lecteur de métadonnées NCNN sur CPU. Slang émet un avertissement pour le profil SPIR-V 1.0. Ce profil produit la liaison de tampon `BufferBlock` reconnue par NCNN. La compilation C++ passe avec `-Werror`.

## Résultats sur RTX 4070 Ti

| Mode | Pas de plan | Offsets entrée → sortie | Groupes de travail | Oracle |
| --- | ---: | ---: | ---: | ---: |
| En place | 36 FP32 | 16 → 16 octets | 5 | 105/105 |
| Extractor, entrée partagée | 36 FP32 | 16 → 448 octets | 5 | 105/105 |

Le mode en place a conservé le même tampon et le même offset. Le graphe Extractor a séparé sa vue de sortie tout en conservant la parité exacte. Chaque chaîne a été soumise une fois avec une seule lecture finale.
