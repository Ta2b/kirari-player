# TemporalFix S1, S2 et S3 sous NCNN

Les trois graphes réparés exécutent leurs 1 901 couches sur CPU pour une fenêtre RGB 1 × 21 × 540 × 960. Les poids de chaque modèle restent distincts. Aucune modification du lecteur ou des ONNX livrés.

Le convertisseur émettait deux `pnnx.Expression` sans données qui désignaient les axes ONNX H et W. Il émettait aussi huit `CumSum` avec une entrée d'axe dynamique, et quatre `Crop` incorrects pour la sélection de l'image centrale et des six voisines. Un essai avec deux couches `Input` provisoires à la place des expressions a révélé le rejet de `CumSum` par le chargeur.

- [Abaissement ONNX](lower.py). Les trois empreintes ONNX livrées sont épinglées. La référence conserve les poids exacts promus en FP32 par `tools/bench/qualite/fp32.py`. Le profil fixe les formes avant le pliage des expressions de forme par ONNX Runtime. La sélection des sept images part de tranches RGB de l'entrée. L'encodeur et l'alignement appliquent leurs opérations à chaque image individuellement. Les trois sommes temporelles deviennent des additions successives dans l'ordre des six voisines.
- [Recette des paramètres](repair_param.py). Les fichiers PNNX et NCNN intermédiaires sont chacun identiques pour S1, S2 et S3. La recette vérifie leurs SHA-256, remplace les 48 scans par `KirariPrefixSum` sur des vecteurs H ou W et retire les quatre couches servant exclusivement à passer les axes constants. Le scan est inclusif et accumule en FP32 dans l'ordre du vecteur. La recette remet aussi les axes de 48 sommes spatiales d'après le même vecteur d'entrée que le scan correspondant et les axes des six normes L2 du flot. Le binaire de poids émis par PNNX est réutilisé intégralement.
- [Contrôle CPU](check_cpu.py). L'oracle est le graphe livré promu en FP32 exécuté par ONNX Runtime CPU. Le contrôle compare aussi le graphe abaissé à l'oracle et vérifie que les sorties sont finies. Il inscrit le point du pire écart et le nombre de valeurs hors de la garde de travail existante à `atol=rtol=1e-4`. Le binaire [NCNN CPU](run_tfix_cpu.cpp) utilise la couche de scan personnalisée, au profil pack1 FP32.

Avant la réparation des axes de réduction, S1 tournait sur CPU avec un PSNR de 14,95 dB contre l'oracle sur l'entrée uniforme. Les sorties de réduction conservaient le vecteur entier au lieu de sa somme, et les grilles obtenues étaient majoritairement hors de l'image. Le graphe recopiait l'image centrale, à trois valeurs près. Le chargement seul n'aurait pas détecté ce défaut.

## Mesures CPU au profil de l'audit

| Modèle | Entrée | Valeurs hors garde / 1 555 200 | Écart max | p99 | PSNR |
|---|---|---:|---:|---:|---:|
| S1 | Uniforme [0,1], graine 42 | 44 | 4,42 × 10⁻⁴ | 3,33 × 10⁻⁵ | 100,84 dB |
| S2 | Uniforme [0,1], graine 42 | 0 | 5,16 × 10⁻⁵ | 5,78 × 10⁻⁶ | 116,35 dB |
| S3 | Uniforme [0,1], graine 42 | 0 | 6,05 × 10⁻⁵ | 6,79 × 10⁻⁶ | 114,63 dB |
| S1 | Nia, triplet réfléchi | 0 | 6,62 × 10⁻⁶ | 1,42 × 10⁻⁷ | 145,08 dB |
| S2 | Nia, triplet réfléchi | 0 | 5,81 × 10⁻⁶ | 1,19 × 10⁻⁷ | 146,10 dB |
| S3 | Nia, triplet réfléchi | 0 | 7,75 × 10⁻⁶ | 1,64 × 10⁻⁷ | 144,12 dB |

[Reçu numérique et empreintes des trois graphes](results-cpu.json). Le cas Nia vérifie les empreintes des trois images RGB du témoin GMFSS, moyenne leurs blocs 2 × 2 en FP32, puis applique la réflexion C, B, A, B, C, B, A. La source locale de l'épisode référencée dans le reçu GMFSS n'était pas disponible pour décoder sept PTS consécutifs. Le test représente ainsi une fenêtre sur un clip de trois images. La garde de S1 reste rouge en synthèse. Le graphe ONNX abaissé était déjà légèrement différent de l'oracle (max 1,76 × 10⁻⁴ sur S1), et la différence NCNN subsiste face à ce graphe abaissé (max 4,43 × 10⁻⁴). Les résultats ne localisent pas encore cet écart.

Le SDK NCNN 20261020 ne propose pas de `GridSample` Vulkan. Le graphe abaissé nécessite 30 warps bilinéaires à bord zéro et convention demi-pixel (`align_corners=0`). Dix-huit grilles sont planaires (`3=1`) et douze sont entrelacées (`3=0`). Il manque également la variante Vulkan des 48 scans inclusifs (`KirariPrefixSum` enregistré uniquement sur CPU dans cette sonde). L'audit Vulkan, la fenêtre complète sur GPU et la fidélité sur sept images consécutives restent à vérifier.

## Reproduction

Depuis la racine du dépôt. PNNX utilisé ici a l'empreinte `4db234cb90a27dc15e04e0d0edf5706c7a488ab8e6235cf8c146c6ec80fd9355`. ONNX 1.21.0, ONNX Runtime 1.30.0 et NumPy 2.5.5.

```bash
repo="$PWD"
proof="$repo/reports/portabilite-kirari-20261130/kirari-bake/temporalfix-lowering"
models="$repo/build/lecteur-zml/src/app/models/temporalfix"
nia="$repo/reports/nvidia-stack-upgrade-20261130/gmfss-split-product/midpoint-triplet18"
tools=/tmp/kirari-bake-tools.70cB0H
sdk="$tools/ncnn-20261020-ubuntu-2404-shared"
py="$HOME/.local/share/kirari-modelopt/venv/bin/python"
work=$(mktemp -d)

names=(temporalfix_s1_v1.1_op18_fp16.onnx temporalfix_s2_v1_op18_fp16.onnx temporalfix_s3_v1_op18_fp16.onnx)
for index in 0 1 2; do
  strength=$((index + 1))
  "$py" -B "$proof/lower.py" "$models/${names[$index]}" "$work/s$strength" || exit
  (
    cd "$work/s$strength" || exit
    OMP_NUM_THREADS=1 "$tools/pnnx" lowered.onnx 'inputshape=[1,21,540,960]f32' fp16=0 device=cpu > pnnx.log 2>&1 || exit
    "$py" -B "$proof/repair_param.py" lowered.ncnn.param lowered.pnnx.param repaired.ncnn.param
  ) || exit
done
c++ -O2 -std=c++17 -Wall -Wextra -Werror "$proof/run_tfix_cpu.cpp" \
  -I"$sdk/include" -L"$sdk/lib" -Wl,-rpath,"$sdk/lib" -lncnn -o "$work/run_tfix_cpu"
OMP_NUM_THREADS=1 "$py" -B "$proof/check_cpu.py" "$work/run_tfix_cpu" \
  "$work/s1" "$work/s2" "$work/s3" --nia "$nia" --output "$work/results-cpu.json"
```

Le contrôle écrit le reçu puis retourne 1 si une valeur est hors garde. La reproduction des résultats ci-dessus doit donc retourner 1 à cause de S1. Les paramètres finaux des trois graphes ont le même SHA-256 `5529c2436929b04dca6bd35f6d70582eee32bdddf0145838714b8b9544c925b2`.
