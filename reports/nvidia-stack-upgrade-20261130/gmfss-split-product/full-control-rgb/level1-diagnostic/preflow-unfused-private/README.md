# GMFlow mixte, frontières matérialisées autour de Resize

Les deux Inspector historiques du préfixe translation, exportés au build et après désérialisation, ont la même liste ordonnée de 630 noms, types, tactiques, métadonnées et streams. L'Inspector après désérialisation montre deux liaisons linéaires FP32 directement utilisables comme cibles d'inventaire.

| Liaison ONNX | Forme | Producteur et consommateur dans l'Inspector |
|---|---|---|
| `__m3_precision__1106` | 2 × 2 × 36 × 60 | Couche 246, puis `/flownet/Resize` |
| `__m3_precision__1109` | 2 × 2 × 72 × 120 | `/flownet/Resize`, puis couche 248 |

Les indices commencent à zéro. Les huit autres noms ONNX demandés dans le passage neuf taps, dont le flot après multiplication par deux, n'apparaissent sur aucune liaison sous leur nom exact. Le résultat renseigne sur les noms dans l'Inspector. Les callbacks peuvent employer d'autres noms internes.

Sous ORT CPU 1.31.0, les SHA historiques du coarse avant Resize et du flot après multiplication par deux sont reproduits. Une seconde extraction ONNX exécute uniquement Resize et la multiplication sur les mêmes octets de coarse et retrouve les deux sorties au byte près. L'empreinte d'oracle de la sortie immédiate de Resize est `d9feac258de935386164b66b82ec7bcda0b98a45d7c8bb6745a554ca6e072da6`. [Reçu du contrôle CPU](cpu-v1.json)

## Inventaire TensorRT sous garde d'identité

TensorRT 11.5 permet de marquer les tenseurs non fusionnés pour le débogage sans empêcher les fusions du compilateur. Le binaire exact archivé prend en charge `--markUnfusedTensorsAsDebugTensors` et `--saveAllDebugTensors=summary`. Le préfixe ONNX et ses deux seules sorties restent identiques. L'option de marquage demande une nouvelle construction avec la recette historique et un cache temporaire neuf. [Documentation TensorRT 11.5](https://docs.nvidia.com/deeplearning/tensorrt/11.5.0/inference-library/engine-tools.html#debug-tensors)

Le harnais exige la signature des 630 couches et le contrat d'interface historiques dès le build. Le même plan est ensuite désérialisé une fois avec le débogage coupé et une fois avec le débogage actif. À chaque rejeu, la signature Inspector, le SHA du plan et les trois SHA des bindings effectivement lus sont vérifiés. Un écart rend le code 3 et interdit la lecture du résumé des callbacks. Quatre essais simulés sur CPU ont exercé le rejet Inspector, le rejet des empreintes à chacun des deux rejeux et l'accès au résumé après les deux acceptations.

La sortie d'un passage accepté donne le nombre de callbacks et les noms observés ayant le type et la forme des deux liaisons. Une concordance de forme seule laisse l'identité du tenseur indéterminée. Le résumé reste temporaire. Une attribution numérique exige ensuite une capture bornée des octets sous la même garde, puis le rejeu ORT sur le coarse effectivement capturé. Un écart d'abord présent à l'entrée de Resize situe la dérive en amont. Une sortie TensorRT divergente au regard de la coupe ORT à entrée commune localise une contribution du calcul Resize sur cette mire et ce préfixe. Cette expérience vise le préfixe séparé et sa propre identité. La limite M3 reste de 17 flips par masque.

## Reproduction

Depuis la racine du dépôt.

```bash
P=reports/nvidia-stack-upgrade-20261130/gmfss-split-product/full-control-rgb/level1-diagnostic/preflow-unfused-private
PY=/home/ta2b/ajp-nvof-venv/bin/python
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  timeout --kill-after=5s 90s nice -n 10 "$PY" -B "$P/probe_unfused.py" --cpu-check "$P/cpu-replay.json"
```

Le passage RTX reste à exécuter. Après réservation exclusive, prévoir une construction bornée à 540 secondes et jusqu'à deux inférences bornées à 90 secondes chacune. Le plan, le cache et le résumé restent dans `/tmp`. Le dossier du résultat doit être neuf.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY" -B "$P/probe_unfused.py" \
  --run-local-authorized "$P/gpu-v1"
```
