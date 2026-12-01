# GMFlow mixte, coupe CPU du préflot sur la mire translation

Le préfixe ONNX mixte rejoué sous ORT CPU 1.31.0 reproduit à l’octet six valeurs de l’oracle stock promu FP32, avec les poids livrés et la même entrée. Il s’agit du flot coarse avant et après le Resize ×2, du résidu local à 81 offsets, de leur somme Add_28, du préflot final et des features du CNN. Les contrôles sans intervention des trois coupes retrouvent les mêmes sorties, et l’aval CPU retrouve les deux flots et les deux masques d’oracle. Le TensorRT mixte entier archivé reste à **174 / 175** flips. La limite M3 reste de **17 par masque**, avec les mêmes gardes de flot. [Résultats et empreintes](translation-cpu-v2.json)

## Portée de l’ancien Add_28

Sur real-ab et le modèle stock Half, une substitution du flot fine avait rétabli les masques avec les probabilités de propagation stock. La nouvelle capture Add_28, censée séparer coarse et résidu, a changé sept des neuf sorties stock et les quatre taps de contrôle. Ses valeurs C/R restent inadmissibles pour une attribution. [Propagation stock](../../../gmflow-propagation-localization/README.md) · [Capture Add_28 refusée](../../../gmflow-add28-localization/README.md)

Sur le graphe exact de la mire translation, le Resize align_corners, le warp, les 81 produits/réductions sur 128 canaux, le masque, le Softmax, le MatMul d’espérance, la soustraction absolue, Add_28 et la dernière propagation sont déjà typés **FP32**. Dans l’Inspector du préfixe, Resize a deux frontières Float, le warp et le Softmax sont abaissés en kgen avec interfaces Float, l’espérance locale et l’application de la propagation ont des interfaces GEMM Float. Ces métadonnées documentent des interfaces et des tactiques. Le coarse alimente aussi la grille du warp, influence les features du second transformer, puis le résidu et les poids de propagation. L’ancienne piste de promotion FP32 des scores locaux correspond donc ici à la recette existante. Le matcher centré historique 21/36 et global-acc 8/36 portent sur d’autres recettes. [Inspector](../prefix-chain-private/gpu-v1/prefix-infer/layers.json) · [Bilan M3 antérieur](../../../../AUDIT-OBJECTIF-NVIDIA.md)

## Interventions sur les mêmes entrées CPU

La référence de chaque bras est l’ONNX mixte exact exécuté sur CPU. Les substitutions arrondissent le résultat de frontière en FP32. Pour le résidu, le suffixe de propagation de 87 nœuds reprend les mêmes probabilités FP32 et le CNN aval est recalculé. Pour le Resize couplé et le warp, les suffixes recalculent aussi features, résidu et poids de propagation. L’oracle indépendant de la corrélation vérifie la grille entière, les 81 offsets, l’ordre x/y et le masque de bord avant de calculer les scores.

| Substitution isolée | Préflot max | Préflot p99 | Flips |
|---|---:|---:|---:|
| Resize FP64, coarse injecté seulement dans Add_28 | 5,72 × 10⁻⁶ | 1,91 × 10⁻⁶ | 0 / 0 |
| Resize FP64, coarse injecté aussi dans le warp | 9,63 × 10⁻⁵ | 1,05 × 10⁻⁵ | 3 / 6 |
| GridSample FP64, même grille normalisée et mêmes features d’entrée | 1,06 × 10⁻⁴ | 1,14 × 10⁻⁵ | 3 / 3 |
| Espérance absolue du résidu FP64, mêmes probabilités | 1,72 × 10⁻⁵ | 5,66 × 10⁻⁶ | 6 / 6 |
| Résidu centré FP64, mêmes probabilités | 2,29 × 10⁻⁵ | 7,63 × 10⁻⁶ | 6 / 8 |
| Softmax FP64 et résidu centré, mêmes scores | 2,29 × 10⁻⁵ | 7,63 × 10⁻⁶ | 6 / 8 |
| Scores FP64, Softmax FP64 et résidu centré, mêmes features | 2,29 × 10⁻⁵ | 7,70 × 10⁻⁶ | 6 / 8 |
| Préflot réel du préfixe TensorRT, avec features et aval CPU de référence | 1,63 × 10⁻² | 1,60 × 10⁻³ | 158 / 156 |

Le calcul du Resize seul s’écarte de 5,72 × 10⁻⁶ en sortie, et sa propagation dans le warp amplifie cet écart d’un facteur 17 au maximum en sortie préflot. Les interventions à mêmes entrées CPU restent toutes sous 9 flips par masque. Leur plus grand écart p99 de préflot est plus de 130 fois inférieur au p99 du préfixe TensorRT. Ce sont des sensibilités mesurées autour des entrées CPU de cette mire. Les erreurs GPU sur les entrées de ces opérations, la génération de la grille, la précision effective des tactiques et une amplification sous entrées TensorRT restent inconnues. [Comparaison des trois plans](../prefix-chain-private/gpu-v1/decision.json)

## Frontière à vérifier avant toute variante de précision

La prochaine coupe discriminante enregistre **le flot avant Resize**, **le coarse après Resize**, **les deux entrées du warp et sa sortie**, puis **Add_28**. Contrôler d’abord l’identité byte à byte des deux sorties historiques du préfixe avec leurs empreintes archivées, puis vérifier les interfaces d’origine dans l’Inspector du préfixe instrumenté. Si elles changent, archiver le refus. Si elles tiennent, introduire les mêmes octets TensorRT dans les opérateurs CPU pour situer le premier écart local. Une première dérive sur le coarse avant Resize remonte vers le matching ou la propagation coarse. Un coarse exact et une grille divergente ciblent la génération de coordonnées. Une grille exacte et un warp divergent isolent l’échantillonnage. Si l’écart commence après le warp, les features de la corrélation et les deux termes d’Add_28 départagent la seconde transformation et le résidu. La réparation doit franchir la garde 17 sur le préfixe et les flots, puis repasser le contrôle entier. Cette expérience vise le préfixe séparé et sa propre identité.

## Reproduction CPU

Depuis la racine du dépôt, choisir un fichier de sortie neuf. Les coupes s’exécutent en mémoire. La commande écrit seulement un reçu JSON.

```bash
P=reports/nvidia-stack-upgrade-20261130/gmfss-split-product/full-control-rgb/level1-diagnostic/preflow-cpu-private
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  timeout --kill-after=5s 120s nice -n 10 /home/ta2b/ajp-nvof-venv/bin/python -B \
  "$P/probe_preflow.py" --out "$P/translation-cpu-replay.json"
```
