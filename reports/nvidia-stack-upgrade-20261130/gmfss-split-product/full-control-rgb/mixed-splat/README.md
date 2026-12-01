# GMFSS — projection CUDA avec flots FP32 et métrique FP16

Le [candidat GMFlow](../README.md) conserve les six flots avant leur arrondi. `consumer.patch` prépare leur consommation dans les deux noyaux de projection à grille identique. Un travail peut lire le mouvement historique à trois plans FP16, ou deux plans XY contigus FP32 et un plan métrique FP16. La métrique, la normalisation FP32, les pixels de sortie FP16 et la convention de déplacement en pixels du niveau sont conservés. Le chemin indexé inclut les deux adresses dans la comparaison de projections afin que des flots différents ne partagent pas les poids. Le remaillage et le splat tiré gardent leur chemin historique.

## Preuve compilateur

Compilation `Release` CUDA 13.5.37 et `ptxas` 13.5.37 pour `sm_89`, avec les arguments de la base de compilation RC11, dont `-O3` et `--warn-on-spills`. Les hachages des trois sources d'origine correspondent à la base de compilation. Les deux unités CUDA et le consommateur C++ `tensorrt_gmfss.cpp` compilent en mode candidat. Le correctif et les fichiers compilés sont privés. Les journaux, arguments et empreintes sont conservés dans `build/chantier-nvidia/gmfss-mixed-splat-compiled-v2/`.

| Noyau | Registres/thread témoin → candidat | Mémoire partagée (octets) | Mémoire constante 0 témoin → candidat (octets) |
|---|---:|---:|---:|
| Projection atomique | 64 → 56 | 11 532 | 960 → 1 024 |
| Projection atomique, variante avec fenêtre recadrée | 64 → 64 | 11 552 | 960 → 1 024 |
| Indexation | 34 → 34 | 0 | 480 → 488 |
| Projection dense indexée | 42 → 43 | 0 | 481 → 489 |

Les 19 entrées CUDA par bras ont zéro stack et zéro spill signalés. Les registres seuls ne déterminent ni la latence ni l'occupation effective.

## Parité préparée

`probe.cpp` utilise la référence CPU `kernels/ref/gmfss.cpp`. La mire à largeur impaire fait varier un déplacement gauche entre `−0,9999` et `−1,0001`. Les deux valeurs sont `−1` après arrondi FP16. La valeur FP32 légèrement supérieure à `−1` conserve près de 1 en couleur et en couverture sur le bord, les deux autres cas donnent 0. Le lot passe une projection FP16 et deux projections FP32 consécutives, qui partagent la métrique et l'instant mais utilisent des flots différents. Il couvre aussi superposition, bords et flots non finis. Le mode CPU du binaire confirme que l'oracle distingue ces trois cas. Les deux routes CUDA devront respecter l'oracle à erreur maximale < 0,001 et conserver la différence de bord.

```bash
case_dir=reports/nvidia-stack-upgrade-20261130/gmfss-split-product/full-control-rgb/mixed-splat
out=build/chantier-nvidia/gmfss-mixed-splat-compiled-v2
py=/home/ta2b/ajp-nvof-venv/bin/python
CUDA_VISIBLE_DEVICES='' "$py" -B "$case_dir/run.py" "$out"
# Après disponibilité confirmée de la RTX, sous verrou GPU :
"$py" -B "$case_dir/run.py" "$out" --local-authorized
"$py" -B "$case_dir/run.py" "$out" --local-authorized --memcheck
```

Le mode CPU passe. Le test CUDA, Compute Sanitizer, les mesures et la fusion dans le lecteur sont encore à exécuter. L'inclusion du nouveau contrat dans `tensorrt_gmfss.cpp` compile et son appel existant continue de sélectionner la route FP16. Le branchement complet nécessitera une vue XY typée jusqu'aux deux consommateurs, intégrée à la banque de la paire, puis un essai du chemin pur GMFSS, des seeks, du repli et de la cadence. Attendre la qualification des sorties réelles TensorRT avant de changer l'ABI lecteur/backend ou d'allouer les nouvelles vues dans le lecteur.

La mire GPU a ensuite passé les six travaux sous CUDA 13.5.37, puis sous Compute Sanitizer avec zéro erreur. Les deux routes ont donné 0 / 0,99902344 / 0 au bord attendu. L'erreur maximale sur toute la mire et sa couverture vaut 0,00009501. Reçus `build/chantier-nvidia/gmfss-mixed-splat-compiled-v2/{gpu-parity-v1,memcheck-v1}/`. Ces résultats couvrent la parité du noyau privé sur la mire.
