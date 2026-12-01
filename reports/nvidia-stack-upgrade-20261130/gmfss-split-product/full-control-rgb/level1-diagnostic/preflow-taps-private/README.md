# GMFlow mixte, capture des frontières avant et après le warp

La coupe ajoute neuf sorties FP32 au préfixe ONNX déjà exécuté sur la mire translation. Après retrait de leurs déclarations, le modèle est identique au préfixe source. Ses 11 730 nœuds, 120 poids ou constantes, entrée Half et deux sorties historiques restent vérifiés avant préparation. Le modèle instrumenté est produit dans le dossier temporaire du rejeu. [Préfixe source, recette et résultat](../prefix-chain-private/README.md)

| Mesure | Frontière |
|---|---|
| Coarse avant Resize et après Resize ×2 | `__m3_precision__1106`, `__m3_precision__1111` |
| Features et coordonnées normalisées données au warp, puis sa sortie | `/flownet/Cast_28_output_0`, `/flownet/Concat_37_output_0`, `/flownet/GridSample_output_0` |
| Clé du score local, résidu, Add_28 et probabilités de propagation | `__m3_precision__1766`, `__m3_precision__2029`, `__m3_precision__2030`, `__m3_precision__2059` |

La tentative Add_28 antérieure marquait des activations du plan entier stock Half sur real-ab. Sept sorties stock et quatre taps historiques avaient changé, et son refus est conservé. Cette coupe emploie les sorties explicites du préfixe mixte FP32 sur translation, avec les deux sorties préfixe déjà publiées comme contrôle. La mesure CPU précédente avait isolé Resize, le warp à grille commune et le calcul local à mêmes features. Le plus grand écart p99 de préflot de ces bras était plus de 130 fois inférieur à celui du préfixe réel. La capture prépare la localisation de cette divergence à partir des entrées GPU réellement calculées. [Capture stock refusée](../../../gmflow-add28-localization/README.md) · [Interventions CPU précédentes](../preflow-cpu-private/README.md)

## Contrôle d’identité et attribution

Le harnais vérifie la recette historique, le runtime effectivement chargé, les types, formes et layouts des onze sorties et le profil fixe de l’entrée. La comparaison de l’Inspector entre construction et désérialisation inclut les noms, types et tactiques de couche. Le harnais compare ensuite le SHA de l’entrée effectivement lue et les **deux** SHA historiques des sorties réelles, préflot et features. Il lit les nouveaux taps seulement si les trois empreintes passent. Une divergence donne l’état `identity_rejected` et le code 3. La décision et les journaux sont conservés dans le dossier indiqué.

Après une identité acceptée, les taps sont comparés à l’oracle CPU attesté, puis six coupes ONNX sont exécutées avec les octets capturés aux frontières correspondantes.

- Resize ×2 à coarse d’entrée commun.
- Génération de grille et des features d’entrée du warp à mire et coarse communs.
- Échantillonnage à entrée et grille communes.
- Calcul du résidu à clé et requête de corrélation communes.
- Add_28 à coarse et résidu communs.
- Application de la propagation à flot fine et probabilités communes.

Le CNN et son application sont rejoués sur les sorties historiques comme contrôle de fermeture. Les gardes du niveau 1 restent identiques, dont **17 flips par masque**. Sur un résultat admissible, le comparatif à l’oracle distingue une divergence déjà présente à l’entrée du Resize ou du warp d’une divergence créée par leur calcul à entrées communes. Si les écarts apparaissent après le warp, les taps de features, résidu et Add_28 permettent de suivre la divergence jusqu’à la propagation. Les résultats portent sur le préfixe séparé et ses interfaces observées.

## Reproduction

Le prévol CPU vérifie les onze SHA de l’oracle, les deux refus sous le SHA TensorRT historique et les trois mutations d’un octet. Il fait aussi passer un contrôle positif avec les seuls SHA de l’oracle, puis les six rejouements à entrées communes octet pour octet et l’aval exact à **0 / 0 flips**. L’Inspector de test reprend les interfaces historiques et ajoute les nouvelles déclarations. Cet essai vérifie le contrat logiciel sur CPU. [Reçu du prévol CPU](cpu-preflight-v2.json)

```bash
P=reports/nvidia-stack-upgrade-20261130/gmfss-split-product/full-control-rgb/level1-diagnostic/preflow-taps-private
PY=/home/ta2b/ajp-nvof-venv/bin/python
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  "$PY" -B "$P/capture_preflow.py" --cpu-check "$P/cpu-preflight-replay.json"
```

Sous réservation explicite de la carte, le mode de capture prend les verrous existants. Une construction froide et un seul rejeu sont prévus. La construction est bornée à 540 s et le rejeu à 90 s. Le budget de travail est de 224 Mio sur `/tmp`. Le modèle, le plan et les bruts restent temporaires. La conservation des preuves est bornée à environ 25 Mio, décision comprise. Cette capture GPU reste à exécuter.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  "$PY" -B "$P/capture_preflow.py" --run-local-authorized "$P/gpu-v1"
```
## Premier passage RTX

La construction et le rejeu sont allés au bout. Les données d'entrée sont celles du témoin. Les deux sorties historiques ont changé d'empreinte dès l'ajout des taps. Le harnais a rendu `identity_rejected` et arrêté l'attribution avant de lire les neuf nouvelles sorties. Les journaux, les deux Inspectors et les SHA sont conservés. Une autre coupe ou une autre recette ne peut servir à attribuer l'écart de ce plan qu'après une preuve d'identité du témoin. [Décision RTX](gpu-v1/decision.json)
