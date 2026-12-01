# Tête de mouvement CUDA RIFE B4 portée directement en Slang

La capture 2 lance au nœud 75 `finish_conv_kernel<32,2,Acc::kF16>`, grille 15×34×4, 128 fils et 23 760 octets de mémoire partagée CUDA. Les captures 4, 5 et 6 utilisent aussi la fin native du bloc B4. Le port reprend `rife_native_finish.cu`, son transfert de filtre dans `rife_native_weights.cu`, les sommes de `rife_native_kernels.cuh` et l'épilogue mouvement de `rife_finish.cuh`. Il réalise la transposée 4×4 de pas 2, le réassemblage des 20 canaux utilisés et l’écriture du flot et du masque. La tête intermédiaire Y reste hors de la mémoire globale. [Capture et symboles](../../../graph-recipe-probe/rife-replay/rife-425-replay-v1.json)

Chaque phase a quatre prises, chacune en deux tranches K16 à accumulation FP16. Le biais FP32 est ajouté avant l'arrondi du résultat de convolution en FP16. À l’épilogue, les quatre canaux de flot ajoutent le flot accumulé et le cinquième calcule le masque par sigmoïde. Les deux sorties ont un arrondi FP16 explicite au plus proche et départage au pair. Le chemin coopératif Slang assemble deux fragments N8 CUDA en une tuile Vulkan M16N16K16. Il relève le halo en mémoire partagée et le réutilise pour les sommes avant l’écriture finale. Le chemin scalaire garde les mêmes frontières FP16 et utilise une réduction FP32 linéaire à l’intérieur de K16. Le parallélisme interne Tensor Core NVIDIA et la sigmoïde CUDA approchée restent des différences possibles, à mesurer face au noyau original.

## Interface commune

Les dimensions de référence sont 480×272 en entrée native, 960×544 pour la tête doublée et 1920×1088 pour le mouvement. Utiliser `vkCmdDispatch(ceil(w/32), ceil(h/8), 4)` avec les groupes `128×1×1`. Avec `VkCompute`, la forme logique du dispatcher est largeur `128×ceil(w/32)`, hauteur `ceil(h/8)`, canaux `4`.

| Liaison du set 0 | Ressource |
| --- | --- |
| 0 | Dernières activations B4 HWC32 FP16, 480×272, `input_pitch` ≥ 32 |
| 1 | Vrais poids CUDA `packed_weights(..., 32)`, 16 384 mots `uint32` avec les deux tuiles originales pour chaque phase |
| 2 | Biais CUDA FP32, `[4 phases][64 canaux complétés]` |
| 3 | Flot accumulé FP16, HWC4 compact, HWC32 aux canaux 24–27 ou plans 24–27 |
| 4 | Flot de sortie FP16 à quatre plans, `flow_cstep` éléments par plan |
| 5 | Masque de sortie FP16 à un plan contigu |

Les spécialisations 0 à 5 sont `input_width`, `input_height`, `input_pitch`, `x_pitch` (4, 32 ou 0), `x_cstep` et `flow_cstep`. Les pas sont en éléments FP16. Le chemin CUDA natif B4 consomme `x_pitch=4`. Le shader lit directement le pack de poids de fragments, et la fixture de contrôle l’obtient par conversion des poids authentifiés de la partition B4. La copie du pack conserve aussi les canaux qui ne sont pas lus, pour garder les pas CUDA inchangés.

La variante scalaire exige le stockage 16 bits. La variante coopérative exige en plus `VK_KHR_cooperative_matrix`, une tuile 16×16×16 à portée sous-groupe avec A/B/C/résultat FP16 sans saturation, quatre sous-groupes de 32, 20 032 octets de mémoire partagée, l’arithmétique Float16 et `vulkanMemoryModel` avec portée périphérique. Le mode `check_gpu --cooperative` demande ces fonctionnalités au contexte de la sonde, puis vérifie la tuile annoncée par le pilote Vulkan avant l’adoption par NCNN. Le chemin par défaut crée le même contexte scalaire qu’auparavant.

## Compiler et contrôler sur CPU

```bash
root="$PWD/reports/portabilite-kirari-20261130"
p="$root/kirari-bake/rife-capture-bridge/b4-native-head"
out=/tmp/kirari-b4-native-head
sdk=/tmp/kirari-ncnn-adopt-src/rife-install
deps=/home/ta2b/ajp-deps-main
kirari="$PWD/build/linux-prefix-cuda-release/src"
slangc="$PWD/build/rd-slang/usr/bin/slangc"
model=build/chantier-nvidia/upgrade-11.5-20261130/rife-motion-b2-stage-v1/models/rife_v4.25-fusion3-1088x1920-de0fb71ae50fe082-bloc4.onnx

bash "$p/compile_shaders.sh" "$slangc" "$out"
"$HOME/.local/share/kirari-modelopt/venv/bin/python" -B "$p/prepare.py" "$model" "$out/fixture"
bash "$p/check_cpu.sh" "$slangc" "$PWD/build/rd-slang/usr/include/shader-slang" "$out" "$out/fixture"
c++ -std=c++23 -O2 -Wall -Wextra -Werror -I "$PWD/src" -isystem "$deps/include" \
  -DVK_NO_PROTOTYPES -DSPDLOG_COMPILED_LIB -DSPDLOG_USE_STD_FORMAT \
  -Wno-missing-field-initializers -c "$root/kirari-bake/kirari_context_probe.cpp" \
  -o "$out/kirari_context_probe.o"
c++ -std=c++23 -O2 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror \
  -Wno-missing-field-initializers -I "$PWD/src" -isystem "$sdk/include" -isystem "$deps/include" \
  "$p/check_gpu.cpp" "$p/timestamps.cpp" "$out/kirari_context_probe.o" \
  "$kirari/gpu/vulkan/compute/libkirari_vk_compute.a" "$kirari/core/libkirari_core_log.a" \
  "$kirari/core/libkirari_core_os.a" "$deps/lib/libspdlog.a" \
  -L "$sdk/lib" -Wl,-rpath,"$sdk/lib" -lncnn -lvulkan -ldl -pthread -o "$out/check_gpu"
"$out/check_gpu" "$out/b4-scalar.spv" --verify-spv
"$out/check_gpu" "$out/b4-coop.spv" --verify-spv
```

Les deux modules passent `spirv-val` Vulkan 1.2 et la réflexion NCNN reconnaît six tampons et six spécialisations. La fixture réduite utilise des activations synthétiques 7×5 et les vrais poids B4. Son oracle utilise les positions de `ConvTranspose` issues de la définition ONNX, puis un `DepthToSpace` CRD sur les 20 canaux. Le shader scalaire traduit en C++ produit les 8 400 mots FP16 exacts, pour les trois formats de flot accumulé et les quatre phases, avec les gardes intactes. La correspondance avec le CUDA à pleine résolution et l’accumulation matérielle de la variante coopérative restent à qualifier.

La petite sonde scalaire se lance sur un créneau GPU réservé. Elle exige au plus un ULP sur la même fixture, et utilise le cache et le `VkDevice` de la sonde Kirari hors lecteur.

```bash
timeout -k 5s 45s "$out/check_gpu" "$out/b4-scalar.spv" "$out/fixture"
```

Le 1er décembre 2026, la RTX 4070 Ti (pilote NVIDIA 620.73.04) a reproduit les 2 800 mots FP16 de la fixture compacte. L’écart maximal vaut 0 ULP pour le flot et pour le masque. Les matrices coopératives étaient annoncées par la carte et désactivées sur ce `VkDevice`. [Journal brut](../../../../../build/kirari-bake/rife-motion-runtime/rife-b4-native-scalar-rtx-v1.txt)

## Comparaison avec la capture native pleine résolution

Il faut relever les deux entrées du même lancement natif de `finish_conv_kernel<32,2,Acc::kF16>`, puis les deux sorties après ce lancement. Dans les arguments CUDA, `rife_native::Params::in` est l’activation après la dernière unité résiduelle de B4. Sa coupe ONNX est `/block4/convblock/convblock.7/relu/LeakyRelu_output_0`. La seconde entrée est `FusedFinishParams::x_last` avec `x_pitch=4`. Une instrumentation dédiée peut faire les copies sur le flux du noyau en garantissant la durée de vie des pointeurs jusqu’à leur lecture. Les journaux de topologie existants contiennent les noms et dimensions de lancement. Les fichiers `x4.f32` et `y4.f32` du rejeu représentent respectivement l’entrée de B4 et la sortie de sa tête transposée.

| Fichier à placer dans la fixture | Disposition contiguë | Octets |
| --- | --- | ---: |
| `activation.f16` | `[272,480,32]` HWC32 | 8 355 840 |
| `accumulated.f16` | `[1088,1920,4]` HWC4 | 16 711 680 |
| `expected-flow.f16` | `[4,1088,1920]` planaire | 16 711 680 |
| `expected-mask.f16` | `[1088,1920]` | 4 177 920 |
| `cuda_weights.u32` | Le pack produit par `prepare.py` | 65 536 |
| `bias.f32` | Les biais produits par `prepare.py` | 1 024 |

```bash
mkdir -p "$out/native-capture"
cp "$out/fixture/cuda_weights.u32" "$out/fixture/bias.f32" "$out/native-capture/"
# Ajouter les quatre fichiers FP16 issus du même lancement CUDA.
timeout -k 5s 45s "$out/check_gpu" "$out/b4-scalar.spv" --full-native "$out/native-capture"
```

Le mode pleine résolution vérifie la grille 15×34×4, les tailles et la finitude des sorties. Il rapporte le maximum ULP, les nombres de mots différents et au-delà d’un ULP, ainsi que l’erreur absolue maximale et moyenne pour le flot et le masque. Le seuil d’un ULP sert au contrôle réduit.

### Obtenir les instantanés CUDA sur la paire Nia

`prepare_capture.py` relie une copie privée du module TensorRT 11.5 à partir des objets archivés. Le point d’interception est le stub hôte `__cudaLaunchKernel` de CUDA 13.5.37. La sonde réutilise le lanceur du [témoin Nia](../cuda-witness/README.md) et arme le relevé après la préparation de la paire, avant l’unique inférence froide. Elle contrôle le symbole CUDA complet, la grille, le bloc, la mémoire partagée dynamique, les dimensions, les strides et les adresses de l’entrée de paire et des deux sorties.

Le relevé copie l’activation, le flot compact et les vrais poids et biais dans des tampons hôtes épinglés sur le flux du noyau, juste avant le lancement original. L’écriture de la fixture se fait après la fin des travaux CUDA. Les deux sorties de la même inférence sont celles du témoin gardé. La sonde requiert exactement un lancement correspondant hors capture CUDA Graph. Ce relevé sert à comparer les résultats numériques.

```bash
cap="$(mktemp -d /tmp/kirari-b4-native-cuda.XXXXXX)"
python3 -B "$p/prepare_capture.py" --out "$cap"
# Prendre les deux verrous GPU Kirari avant chacun des passages ci-dessous.
timeout -k 5s 90s bash "$cap/run.sh"
timeout -k 5s 45s "$out/check_gpu" "$out/b4-scalar.spv" --full-native "$cap/nia-b4-native" \
  --dump "$cap/nia-b4-slang"
```

L’option `--dump` écrit `flow.f16` et `mask.f16` dans un dossier neuf, en plans contigus.

La préparation CPU a vérifié l’ABI 66 et l’objet CUDA de fin B4 dans l’archive de liaison. Le désassemblage hôte du module privé montre que le stub archivé `finish_one<32,2,Acc::kF16>` appelle l’interception. Le SASS de cette fonction GPU est identique dans le module de base et celui du relevé. L’objet CUDA original indique SM89, 102 registres, 0 octet de pile, 0 octet local et 576 octets constants pour ce noyau. La mémoire partagée de 23 760 octets est fournie au lancement. Les commandes, empreintes et journaux de construction sont enregistrés dans le dossier `cap`. [Empreintes du désassemblage](../../../../../build/kirari-bake/rife-motion-runtime/rife-b4-native-cuda-v1-fixture/sass-proof.txt)

### Résultat sur la capture Nia, RTX 4070 Ti

Le relevé du noyau B4 gardé a produit les six fichiers attendus. Le flot et le masque sont identiques octet pour octet au témoin CUDA sans relevé. Les poids rangés et les biais CUDA sont aussi identiques à ceux reconstruits de la partition ONNX. [Journal CUDA](../../../../../build/kirari-bake/rife-motion-runtime/rife-b4-native-cuda-v1.log) · [Empreintes des six fichiers](../../../../../build/kirari-bake/rife-motion-runtime/rife-b4-native-cuda-v1-fixture/SHA256SUMS)

Le shader scalaire a traité les mêmes entrées sur la grille 15×34×4. Le flot est exprimé en pixels par composante. Le masque est une valeur dans [0,1]. [Mesures brutes](../../../../../build/kirari-bake/rife-motion-runtime/rife-b4-full-native-rtx-v1.txt)

| Sortie | Mots FP16 | Mots différents | Au-delà d’un ULP | ULP maximal | MAE | Écart absolu maximal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Flot | 8 355 840 | 5 053 414 | 4 105 692 | 1 536 | 0,00000579274 | 0,000137329 |
| Masque | 2 088 960 | 361 986 | 33 880 | 21 | 0,0000697394 | 0,00146484 |

L’écart absolu du flot est borné ici à 0,000138 pixel par composante. Les deux sorties ont des écarts en mots FP16. La somme linéaire et celle du Tensor Core ainsi que les calculs de sigmoïde peuvent contribuer à l’écart. Une mesure avant l’épilogue permettrait de distinguer ces contributions.

### Effet des écarts B4 sur l’image de la paire Nia

Le même warp CPU indépendant a lu successivement les champs CUDA et les champs Slang, sur les mêmes images source et la fenêtre active centrale. Le x2 du contrôle du consommateur duplique les pixels des sources avant le warp. Les mesures portent sur le RVB de sortie, avant et après conversion en FP16. [Mesures et empreintes des champs](../../../../../build/kirari-bake/rife-motion-runtime/rife-b4-full-native-image-cpu-v1.json)

| Échelle | PSNR unité FP32 | PSNR unité FP16 | Mots RVB FP16 différents | Écart absolu maximal FP16 |
| --- | ---: | ---: | ---: | ---: |
| x1 | 126,58 dB | 106,40 dB | 10 567 | 0,00048828125 |
| x2 | 127,40 dB | 107,29 dB | 35 045 | 0,00048828125 |

```bash
base="$PWD/build/kirari-bake/rife-motion-runtime"
"$HOME/.local/share/kirari-modelopt/venv/bin/python" -B "$p/compare_images.py" \
  --cuda "$base/rife-b4-native-cuda-v1-fixture" --slang "$base/rife-b4-full-slang-dump" \
  --out /tmp/nia-b4-image-cpu.json
```

### Comparer le chemin coopératif

Sur le créneau GPU réservé, commencer par la fixture réduite puis reprendre les six fichiers CUDA de la pleine résolution. Le programme contrôle que `--cooperative` correspond à la capacité déclarée dans le module SPIR-V.

```bash
base="$PWD/build/kirari-bake/rife-motion-runtime"
timeout -k 5s 45s "$out/check_gpu" "$out/b4-coop.spv" --cooperative "$out/fixture"
timeout -k 5s 45s "$out/check_gpu" "$out/b4-coop.spv" --cooperative --full-native \
  "$base/rife-b4-native-cuda-v1-fixture" --dump "$out/nia-b4-coop"
```

Le pilote NVIDIA 620.73.04 de la RTX 4070 Ti a confirmé la tuile 16×16×16 FP16 et le contexte a activé les matrices coopératives KHR. Le passage réduit a échoué au seuil de 1 ULP fixé pour l’oracle synthétique. Le flot présente 347 mots au-delà de 1 ULP, une erreur maximale de 0,000244141 pixel et une MAE de 0,00002063 pixel. Le masque reste à 1 ULP maximum, avec 42 mots différents. [Journal réduit](../../../../../build/kirari-bake/rife-motion-runtime/rife-b4-coop-reduced-rtx-v1.txt)

Sur les entrées de la capture CUDA Nia, les 8 355 840 mots FP16 de flot sont identiques. Pour le masque, 30 mots sur 2 088 960 diffèrent d’au plus 1 ULP, avec un écart absolu maximal de 0,00048828125 et une MAE de 0,00000000560985. Le passage garde l’échec du contrôle synthétique et mesure séparément la concordance sur le noyau CUDA réel. [Journal pleine résolution](../../../../../build/kirari-bake/rife-motion-runtime/rife-b4-full-coop-rtx-v1.txt)

Le même warp CPU appliqué aux champs coopératifs et CUDA donne un mot RVB FP16 différent à x1 et un à x2 avec duplication des pixels source. Le PSNR unité en sortie FP16 vaut 140,19 dB à x1 et 152,23 dB à x2. Les maxima absolus sont de 0,000244140625 et 0,0001220703125, respectivement. [Mesures et empreintes des champs](../../../../../build/kirari-bake/rife-motion-runtime/rife-b4-full-coop-image-cpu-v1.json)

### Chronométrer le dispatch isolé

L’option `--timestamps` contrôle les résultats NCNN puis soumet le même pipeline et les mêmes vues de stockage sur la file exclusive de la sonde. Les deux variantes utilisent un contexte qui active la tuile coopérative. La mesure couvre 32 dispatchs après 8 passages à chaud et imprime chaque durée lue par les compteurs Vulkan. Les écritures dans les mêmes sorties sont ordonnées entre dispatchs. La mesure concerne ce noyau isolé, données déjà résidentes sur le GPU.

```bash
fixture="$PWD/build/kirari-bake/rife-motion-runtime/rife-b4-native-cuda-v1-fixture"
timeout -k 5s 45s "$out/check_gpu" "$out/b4-scalar.spv" --timestamps --full-native "$fixture"
timeout -k 5s 45s "$out/check_gpu" "$out/b4-coop.spv" --cooperative --timestamps --full-native "$fixture"
```

Alterner les passages scalaire, coopératif, coopératif et scalaire sur un créneau réservé. Conserver les séries et les conditions du poste.
