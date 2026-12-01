# GMFlow mixte, attribution des trois plans au niveau 1

La coupe ONNX remonte les dépendances des deux entrées exactes du CNN final dans le modèle mixte. Elle garde 11 730 nœuds et 120 poids ou constantes byte pour byte, dans leur ordre d’origine. Le flot FP32 a la forme 2 × 2 × 72 × 120. Les caractéristiques FP32 ont la forme 2 × 128 × 72 × 120. Les 8 985 600 octets produits alimentent l’isolat CNN v4, puis le flot intermédiaire et les logits du CNN alimentent l’isolat d’application v4. L’entrée du préfixe reste le tenseur FP16 de la mire translation, de forme 1 × 6 × 1152 × 1920. [Prévol et empreintes](prepared/receipt.json)

Le harnais construit seulement le préfixe avec la recette mixte TensorRT 11.5. Il reprend les deux plans v4 et leurs contrats Inspector. Il vérifie l’empreinte des entrées effectivement lues par chacun des trois plans. Les fichiers bruts et le préfixe construit vivent dans un dossier temporaire. Les commandes, journaux, Inspector et empreintes sont conservés dans le dossier du résultat. Le budget temporaire déclaré est 320 Mio. La conservation des preuves est bornée à 24 Mio.

Les contrôles CPU isolent les différences de flot et de caractéristiques en amont, de logits du CNN et de l’application finale. Ils rejouent aussi des substitutions croisées avec les taps de l’oracle stock. Le seuil M3 de 17 changements par plan binaire reste celui du témoin. Les comparaisons avec le TensorRT mixte entier portent sur ses sorties historiques observées. Les trois plans séparés ont leurs propres tactiques. Le contrôle CPU a reproduit exactement les sept bras d’oracle, avec zéro changement, et le contre-témoin mixte archivé reste rouge. [Contrôle CPU des bras](cpu-attribute-control.json)

## Reproduction

Depuis la racine du dépôt.

```bash
P=reports/nvidia-stack-upgrade-20261130/gmfss-split-product/full-control-rgb/level1-diagnostic/prefix-chain-private
PY=/home/ta2b/ajp-nvof-venv/bin/python
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY" -B "$P/prefix_chain.py" --prepare
```

Sous réservation de la carte, le harnais prend les verrous existants. La construction est bornée à 540 secondes par défaut et chaque inférence est limitée à un seul rejeu.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY" -B "$P/prefix_chain.py" \
  --run-local-authorized "$P/gpu-v1"
```

## Résultat TensorRT sur la mire translation

Le préfixe 11.5 se construit et rejoue. Son plan fait 24 495 956 octets. L'Inspector retrouve 630 couches et les trois exécutions lisent exactement les octets attendus aux frontières. La chaîne de trois plans donne **177 / 174 flips**, pour une limite de 17 par masque. Le plan mixte entier archivé est à **174 / 175**.

| Intervention sur le préfixe | Flips des deux masques |
|---|---:|
| Sorties du préfixe TensorRT, CNN et pondération CPU | 177 / 175 |
| Préflot TensorRT seul, features et aval CPU | 158 / 156 |
| Features TensorRT seules, préflot et aval CPU | 39 / 54 |
| Sorties du préfixe, CNN et pondération TensorRT | 177 / 174 |

À entrées communes du préfixe, le CNN TensorRT s'écarte au maximum de **5,91 × 10⁻⁵** des logits CPU. La pondération TensorRT sur les mêmes données s'écarte d'au plus **6,11 × 10⁻⁵** du flot CPU. La dérive se reproduit donc quand le calcul des sorties finales reste côté CPU. Le préflot domine sur cette coupe, et les features contribuent aussi. Ce résultat porte sur la mire et le préfixe reconstruit, dont les tactiques et les activations ne sont pas celles attestées du moteur entier. [Décision et résultats bruts](gpu-v1/decision.json) · [Inspector du préfixe](gpu-v1/prefix-infer/layers.json)
