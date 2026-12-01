# Corps B4 NCNN et frontière de la tête Slang

Le paquet isole le corps de B4 du RIFE 4.25 mouvement déjà qualifié. Il reprend les 51 premières couches NCNN du graphe FP32 et **331 752 octets de poids identiques**. La dernière couche `deconv_20` et ses 106 708 octets ont été retirés. Le générateur contrôle les SHA du modèle ONNX, des paramètres et des poids du paquet d’origine, les paramètres de la transposée et le format du bloc de poids détaché. Il conserve le nom d’activation d’origine. [Descripteur du paquet](body-v1.json)

| Port | Nom | Forme logique | Valeurs |
|---|---|---|---|
| Entrée NCNN | `in0` | 1 × 28 × 1088 × 1920 | FP32 |
| Sortie NCNN | `58` | 1 × 32 × 272 × 480 | FP32 |
| Entrée de la tête Slang | Liaison 0 | 272 × 480 × 32 contigu | FP16 HWC32, arrondi au plus proche au pair |

La sortie NCNN correspond à `/block4/convblock/convblock.7/relu/LeakyRelu_output_0` dans le modèle ONNX. Elle doit rester sur le même périphérique et dans le même lot que sa conversion HWC32, ou être reliée à la conversion par une timeline. Le pont lit le `cstep` effectif du `VkMat`, identifie le plan par canal divisé par `elempack` et la voie par son reste, et n’emprunte que la plage validée du tampon NCNN. La tête reçoit un pas de 32 éléments par pixel. Le `elempack=1` mesuré côté CPU ne présume pas de l’empaquetage Vulkan. [Contrat de la tête](../../kirari-bake/rife-capture-bridge/b4-native-head/README.md)

## Vérification de l’activation

Le contrôle CPU donne **4 177 920 valeurs FP32 identiques bit à bit** au corps du paquet entier, sur X4 extrait d’une vraie paire Nia avec Vulkan. ONNX Runtime CPU FP32 exécute indépendamment le graphe original arrêté à la même activation. L’écart maximal est **1,92 × 10⁻⁵**, le p99 **2,86 × 10⁻⁶**, avec zéro valeur hors tolérance absolue et relative de **10⁻⁴**. Le contrôle couvre le découpage NCNN et l’activation de cette paire. La tête Slang possède une comparaison CUDA séparée à activations égales. Leur enchaînement sur GPU reste à qualifier. [Comparaison NCNN](ncnn-cpu.txt) · [Oracle ONNX Runtime](ort-cpu-v1.json)

## Pont de format pour la tête coopérative

Deux dispatchs du même shader remplissent le HWC32 pour l’activation et le HWC4 pour le flot accumulé issu de X4. La liaison 0 est la vue source FP32 et la liaison 1 le tampon FP16 contigu. Les offsets sont pris en compte dans les descripteurs Vulkan. Les cinq spécialisations sont le nombre de pixels, le `cstep` NCNN, l’`elempack` NCNN, le premier canal source et le nombre de canaux à écrire. Aucun push constant n’est demandé. [Shader](pack_head.slang) · [Validation des formes et plages](pack_head_abi.h)

| Vue | Spécialisations | Threads utiles par dispatch | Groupes de 256 | Octets de sortie |
|---|---|---:|---:|---:|
| Corps `58`, pack1 ou pack4 | 130 560, cstep, pack, 0, 32 | 4 177 920 | 16 320 | 8 355 840 |
| X4 planaire, plans 24 à 27 | 2 088 960, cstep, 1, 24, 4 | 8 355 840 | 32 640 | 16 711 680 |

Un descripteur commençant au premier plan de X4 doit couvrir 233 963 520 octets au pas de plan minimal. Le dispatch ne lit que les quatre derniers plans, soit 33 423 360 octets utiles. Le corps lit 16 711 680 octets au pas minimal. L’interface calcule le dernier mot requis avant tout dispatch et refuse les bornes ou formes incohérentes, notamment un X4 empaqueté. Le lecteur doit aussi vérifier la limite de portée du périphérique et l’alignement de l’offset du descripteur. Avec la tête, utiliser `input_pitch=32` et `x_pitch=4`.

Le SPIR-V passe `spirv-val` Vulkan 1.2 et la réflexion NCNN 20261020 reconnaît deux liaisons et cinq spécialisations. Il demande le stockage de tampons 16 bits et porte un arrondi RTE explicite. Le test CPU du même adressage Slang compare **18 100 mots FP16 exacts**, avec des sous-normaux, des valeurs à mi-chemin, des pas de plans non contigus et des canaris. Cette preuve ne mesure pas le pont Vulkan en charge. [Résultat CPU](pack-cpu-v1.log) · [Réflexion](pack-reflection-v1.txt)

```bash
base=reports/portabilite-kirari-20261130/diagnostic-nvidia-x4/rife-b4-body
whole=build/kirari-bake/nvidia-to-vulkan-gpu-v2/rife-motion-425/bloc4
out=build/kirari-bake/rife425-b4-body-v1
x4=build/kirari-bake/rife-motion-runtime/nia-gpu-tail-rte-v1/both.x4.f32
sdk=/tmp/kirari-ncnn-adopt-src/rife-install
python_kirari=/home/ta2b/.local/share/kirari-modelopt/venv/bin/python
python -B "$base/split.py" "$whole" "$out"
c++ -std=c++23 -O2 -Wall -Wextra -Wpedantic -Werror -isystem "$sdk/include" \
  "$base/check_cpu.cpp" -L "$sdk/lib" -Wl,-rpath,"$sdk/lib" -lncnn -o "$out/check_cpu"
"$out/check_cpu" "$whole" "$out" "$x4" "$out/activation-cpu.f32"
onnx=$(jq -r '.onnx_source' "$out/body.json")
"$python_kirari" -B "$base/check_ort.py" "$onnx" "$x4" "$out/activation-cpu.f32" --out "$out/ort-cpu-v1.json"
bash "$base/build_pack.sh" build/rd-slang/usr/bin/slangc build/rd-slang/usr/include/shader-slang "$out/bridge"
```
