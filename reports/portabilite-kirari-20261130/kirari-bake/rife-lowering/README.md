# RIFE 4.22 Lite et 4.25 sous NCNN

Les deux graphes complets passent le chargement des paramètres et des poids NCNN après abaissement. Le registre Vulkan du SDK 20261020 refuse uniquement leurs couches GridSample, au nombre de huit pour 4.22 Lite et dix pour 4.25. L'abaissement conserve exactement les sorties ONNX Runtime FP32 sur les six cas vérifiés. L'exécution NCNN CPU franchit la garde sur cinq cas, dont la paire Nia à 1080p pour les deux variantes. [Relevé et empreintes](results.json)

## Origine de l'échec

Dans RIFE 4.22 Lite, `/Split_4` sépare les deux images après le dernier GridSample. Son équivalent dans 4.25 est `/Split_5`. L'entrée est réellement de forme `[2,3,H,W]`, et les sections `[1,1]` le long de l'axe ONNX N fournissent les deux images `[1,3,H,W]` pondérées par le masque. PNNX 20261020 abaisse chacune en `Slice` NCNN avec `1=-233`. NCNN valide les axes `[-4,3]`, d'où les rejets `split_8` et `split_10`. Le lot N=2 est aussi présent dans l'encodeur et tous les warps intermédiaires.

Le script remplace les reshapes qui transfèrent les deux images entre lot et canaux par des découpages et concaténations sur C dans le même ordre. Il réplique les opérations indépendantes sur les deux lots unitaires et partage leurs poids ONNX. Les coordonnées normalisées, les échelles, la bilinéaire avec `align_corners`, les bords répétés et l'ordre du mélange restent ceux des graphes d'origine. Le dernier découpage `[4,1,8]` du bloc de flot produit une branche de huit canaux sans consommateur. Deux tranches explicites sur les canaux utiles évitent que NCNN présente cette branche comme une seconde sortie. Le contrat obtenu est `in0` vers `out0` pour chaque modèle. [Audit d'origine](../audit-lift-fp32.json) · [Dérivation](lower_pair_batch.py)

## Comparaison CPU FP32

Deux entrées synthétiques dans [0,1] utilisent la graine 20261201 à des instants distincts. La paire réelle Nia A–C à t=0,5 utilise le calage 1088×1920 du lecteur. ORT 1.32.0 exécute le graphe livré promu en FP32 et le graphe abaissé. NCNN charge les poids FP32 et exécute le graphe complet avec le GridSample CPU du SDK. La garde vaut `atol=rtol=1e-4`.

| Modèle | Entrée réseau et instant | Max. absolu ORT abaissé | Max. absolu NCNN | Valeurs hors garde NCNN |
|---|---|---:|---:|---:|
| 4.22 Lite | 64×96, t=0,25 | 0 | 6,99 × 10⁻⁶ | 0 |
| 4.22 Lite | 96×128, t=0,75 | 0 | 9,35 × 10⁻⁶ | 0 |
| 4.22 Lite | Nia 1088×1920, t=0,5 | 0 | 1,34 × 10⁻⁵ | 0 |
| 4.25 | 64×96, t=0,25 | 0 | 2,02 × 10⁻³ | 747 / 18 432 |
| 4.25 | 96×128, t=0,75 | 0 | 9,36 × 10⁻⁶ | 0 |
| 4.25 | Nia 1088×1920, t=0,5 | 0 | 1,76 × 10⁻⁵ | 0 |

Dans le cas 4.25 à 64×96, les entrées des premiers warps diffèrent déjà entre NCNN et ORT. Le troisième warp de l'image 1 est le premier à dépasser la garde, sur 266 valeurs. Le dernier warp reçoit les deux images RGB à l'identique et des grilles qui diffèrent jusqu'à 6,54 × 10⁻⁵ en coordonnées normalisées. La sortie de ce warp présente des écarts jusqu'à 2,10 × 10⁻³. Un essai diagnostique sur CPU avec Winograd et SGEMM désactivés dans NCNN réduit le maximum final à 6,16 × 10⁻⁴ et laisse 274 valeurs hors garde. Ces mesures n'établissent pas l'erreur attendue du chemin Vulkan. [Trace du cas divergent](rife425-64x96-trace.json)

## Raccordement Slang au GridSample

- Enregistrer la couche avec `net.register_custom_layer("GridSample", creator, destroyer, userdata)` avant `load_param`. L'API du SDK examine le registre de remplacement avant les registres Vulkan et CPU. Elle conserve l'index de type intégré et, quand Vulkan est activé, affecte `layer->vkdev` avant `load_param`. Une sonde hôte qui charge les deux paramètres 1080p confirme que les 8 et 10 couches sont remplacées et conservent leurs indicateurs. [Sonde de registre](probe_registration.cpp)
- Initialiser `one_blob_only=false`, `support_inplace=false`, `support_vulkan=true` et `support_vulkan_packing=false`. Valider exactement `0=1 1=2 2=1 3=1` dans `load_param`. Le profil d'essai utilise pack1 FP32 et désactive les options FP16, BF16 et INT8. `support_vulkan_packing=false` force le registre NCNN à livrer du pack1 à cette couche si une opération amont a utilisé du packing. Cette conversion éventuelle est enregistrée sur GPU.
- Implémenter `forward(const std::vector<ncnn::VkMat>&, std::vector<ncnn::VkMat>&, ncnn::VkCompute&, const ncnn::Option&) const`. L'entrée image est `W×H×C`, avec C=7 pour chaque warp intermédiaire et C=3 pour chaque warp final. L'autre entrée contient deux plans de coordonnées X puis Y. La valeur `3=1` de la couche indique cette disposition. Vérifier `dims=3`, `elempack=1`, `elemsize=4`, `C(grid)=2` et les dimensions avant d'allouer le résultat avec `opt.blob_vkallocator`. Utiliser le `cstep` en éléments de chacune des trois vues. Les descripteurs du `VkCompute` suivent l'offset réel du `VkMat`.
- Créer le pipeline SPIR-V sur `layer->vkdev`. Enregistrer les bindings image, grille et sortie dans le `VkCompute` fourni. Le dispatch couvre la sortie. Côté hôte, `extractor.input("in0", input_gpu)` et `extractor.extract("out0", output_gpu, cmd)` permettent de garder le graphe entier dans la même séquence de commandes. La préparation du paquet doit vérifier le registre de l'instance remplacée et le chargement de ses pipelines sur le périphérique choisi.

Le chargement de ce remplacement Vulkan, sa conformité au registre après création des pipelines et le graphe RIFE complet sur GPU restent à mesurer. La paire Nia et le cas synthétique rouge fournissent deux témoins de comparaison distincts.

## Reproduction du cas 4.25 à 64×96

Depuis la racine du dépôt, avec PNNX et le SDK NCNN 20261020 disponibles localement.

```bash
repo="$PWD"
proof="$repo/reports/portabilite-kirari-20261130/kirari-bake"
tools=/tmp/kirari-bake-tools.70cB0H
sdk="$tools/ncnn-20261020-ubuntu-2404-shared"
py="$HOME/.local/share/kirari-modelopt/venv/bin/python"
src="$repo/build/lecteur-zml/src/app/models/rife/rife_v4.25.onnx"
work=$(mktemp -d)
cd "$work"
PYTHONPATH="$repo/tools/bench/qualite" "$py" -c \
  'import onnx,sys; from fp32 import promote; onnx.save(promote(onnx.load(sys.argv[1])), "lift.onnx")' "$src"
"$py" "$proof/rife-lowering/lower_pair_batch.py" lift.onnx lowered.onnx
OMP_NUM_THREADS=1 "$tools/pnnx" lowered.onnx 'inputshape=[1,11,64,96]f32' fp16=0 device=cpu
"$tools/ncnn_audit" lowered.ncnn.param lowered.ncnn.bin > audit.json
c++ -std=c++17 -Wall -Wextra -Werror "$proof/rife-lowering/run_ncnn_cpu.cpp" \
  -I"$sdk/include" -L"$sdk/lib" -Wl,-rpath,"$sdk/lib" -lncnn -o "$work/run_ncnn_cpu"
OMP_NUM_THREADS=1 "$py" "$proof/rife-lowering/check_cpu.py" \
  lift.onnx lowered.onnx "$work/run_ncnn_cpu" lowered.ncnn.param lowered.ncnn.bin --shape 64 96
OMP_NUM_THREADS=1 "$py" "$proof/rife-lowering/trace_rife425_case.py" \
  lowered.onnx "$work/run_ncnn_cpu" lowered.ncnn.param lowered.ncnn.bin
```

L'audit retourne 1 pour les GridSample Vulkan absents. Le contrôle numérique retourne 1 pour le cas NCNN à 64×96. Pour Nia, convertir à `[1,11,1088,1920]f32`, puis employer `--shape 1088 1920 --nia "$repo/reports/nvidia-stack-upgrade-20261130/gmfss-split-product/midpoint-triplet18"`.
