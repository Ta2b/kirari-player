# GMFlow niveau 1 sur la mire de translation

Les deux flots FP32 proviennent du plan TensorRT mixte non instrumenté, avec son SHA, ses deux Engine Inspector et ses neuf bindings réattestés. L’oracle indépendant repart du modèle stock promu en FP32 sous ORT CPU 1.31.0. Les neuf bindings de cet oracle avec sorties supplémentaires retrouvent les octets archivés. La coupe indépendante recalcule les poids de l’agrandissement sur cette même entrée et reproduit les deux flots oracle bit à bit. Aucun nouveau plan ni replay GPU. [Reçu du plan](../mixed-flow-trt-v1/decision.json).

## Résultats

L’écart RMS observé entre les deux flots concaténés est de 0,003058 en pixels de flot. Sa projection sur le redimensionnement bilinéaire `half_pixel` ×2 laisse une RMS de 0,000002546, soit 6,93 × 10⁻⁷ de l’énergie. Les deux contrôles positifs, à amplitude de flot voisine, laissent respectivement 6,71 × 10⁻⁷ et 6,15 × 10⁻⁷. Le redimensionnement final est compatible avec le bruit numérique du rejeu et ne ressort pas comme levier prioritaire.

| Rejeu des vraies sorties | Énergie résiduelle en sortie | RMS résiduelle | Flips des masques recalculés après retrait de la composante ajustée |
|---|---:|---:|---:|
| Variation du préflot avec logits oracle fixes | 7,64 % | 0,000845 | 32 / 37 |
| Variation du préflot dans le CNN et dans la somme, features oracle fixes | 6,52 % | 0,000781 | 33 / 41 |

Le binding TensorRT avait 174 / 176 flips. Le rejeu CPU sur les deux flots réels donne 174 / 175 flips. La limite existante reste à 17 par plan. Le retrait numérique de la composante ajustée ne permet pas de franchir cette porte. Le pire écart après rejeu couplé reste de 0,04684. [Projection à logits fixes](receipt-v1.json) · [Rejeu couplé](receipt-coupled-v1.json).

### Contrôles de localisation

- À logits fixes, le contrôle où seul le préflot varie laisse 6,01 × 10⁻⁷ de l’énergie finale. Le contrôle où seuls les logits varient laisse 76,66 %. En ajustant sur une moitié en damier des pixels intermédiaires, le résidu sur la moitié tenue à l’écart est de 14,71 % / 12,47 % pour la capture réelle, et de 2,93 × 10⁻⁶ / 2,94 × 10⁻⁶ pour le contrôle préflot.
- Le CNN des logits reçoit effectivement `Concat(préflot, features fines 128 canaux)`. La seconde sonde coupe les deux convolutions avec leurs vrais poids, recalcule ce CNN à chaque rejeu et retrouve les logits oracle bit à bit. Elle estime la variation de flot par une jacobienne 3×3 à différences centrées, puis rejoue trois corrections avec la même jacobienne. Le contrôle qui injecte la même variation du préflot dans les deux branches laisse 1,23 × 10⁻⁶ de l’énergie et 0 / 0 flip. Sur la partie du damier écartée pour l’ajustement, la capture réelle conserve 13,23 % / 10,69 % de l’énergie intermédiaire, contre 3,61 × 10⁻⁶ / 3,75 × 10⁻⁶ pour le contrôle.
- L’Inspector de la capture indique deux tactiques de convolution `f32f32`. Il place le Softmax et la réduction pondérée dans des couches générées distinctes. Ces éléments décrivent la recette et ne prouvent pas la parité des valeurs internes.

## Portée de la mesure

Un préflot approché peut expliquer l’essentiel de l’énergie observée. Le résidu local à features fixes, même avec les convolutions des logits recalculées, reste nettement supérieur au contrôle et suffit à dépasser le garde des masques de cette mire. Cela écarte une correction centrée uniquement sur le préflot comme prochain levier **unique** dans ce rejeu local. Une différence des features du transformer fin, des logits ou de l’arithmétique qui applique ces logits reste compatible avec la mesure. Le préflot ajusté est une estimation calculée à partir des sorties capturées. La sonde laisse ces causes à départager et se limite au voisinage du préflot oracle sur la mire translation. L’occlusion, le RGB et la cadence restent à mesurer. Le garde M3 à neuf sorties reste à 34/36 pour le plan réel.

Une comparaison future des deux convolutions et de la pondération à **entrées identiques** départagerait ces causes. Elle doit d’abord prouver l’identité du témoin si elle repose sur un plan instrumenté. Les taps rejetés par le protocole [Add_28](../../gmflow-add28-localization/README.md) ne servent à aucun calcul ici.

## CNN TensorRT isolé à entrées communes

Le plan CNN isolé passe l'Inspector FP32 et la vérification des octets d'entrée effectifs. Les logits ont un écart maximal de **5,53×10⁻⁵** face à ORT. Remplacés dans le même opérateur ORT de pondération, ils produisent les deux flots du niveau 1 à environ **151,2 dB** et donnent **0/0 flips**. Ce test indique que l'arithmétique du CNN isolé suffit à respecter le garde avec des features oracle. Le plan du second isolat, qui applique la pondération, dépasse le plafond de sérialisation observé de 128 Mio. Son arithmétique n'a pas été qualifiée par ce test. [Reçu CNN](isolated-cnn-gpu-v1/decision.json) · [Construction du second isolat](isolated-tail-gpu-v3/apply/build.log)

Le nouvel essai a donné au builder une limite de 256 Mio dans `/tmp`. La recette FP32 et la fixture restent identiques. Le plan de pondération finalement retenu ne fait que 81 Kio, après plusieurs constructions internes dont les tailles diffèrent. Les trois combinaisons CPU/TensorRT passent sur la RTX avec les SHA des entrées effectivement consommées et l'Inspector. Le CNN TensorRT puis la pondération TensorRT donnent **150,56 / 150,60 dB**, **0 / 0 flip**. La pondération TensorRT seule sur logits oracle atteint **151,39 / 151,52 dB** et également **0 / 0 flip**. Les deux étapes isolées sont éligibles avec des entrées communes. Le résultat ne couvre ni les activations effectives du plan GMFlow entier ni sa reconstruction à froid. [Décision GPU et empreintes des plans](isolated-tail-gpu-v4/decision.json) · [Journal du constructeur](isolated-tail-gpu-v4/apply/build.log)

Une deuxième construction à froid, à fixture et arguments identiques, a bâti un plan de pondération de 214 Mio. L'Inspector passe de 13 à 17 couches et relève notamment un softmax, des constantes et des reformats dans ce second plan. Les sorties diffèrent, mais les trois bras passent encore. Le bras tout TensorRT donne **150,29 / 150,34 dB**, **1 / 0 flip** pour une limite de 17 par masque. Deux reconstructions préservent la garde de fidélité de cet isolat malgré une forte variation du plan. Cette variation empêche d'en déduire une empreinte disque typique ou une latence stable. Le gros plan est conservé en Zstandard, vérifié par décompression et SHA-256 du flux exact. [Seconde décision](isolated-tail-gpu-v5/decision.json) · [Second Inspector](isolated-tail-gpu-v5/apply/layers.json)

## Isolats prêts pour une comparaison à entrées communes

La fixture de 29 581 138 octets contient deux coupes ONNX FP32, trois entrées oracle et les sorties de référence. Les deux convolutions produisent les logits exacts sur le préflot et les features fines oracle. L’application des poids produit les deux flots exacts sur le préflot et les logits oracle. Le contrôle parité passe avec 0 / 0 flip et le témoin négatif du plan mixte est rejeté avec 174 / 175 flips recalculés. Le prévol CPU vérifie SHA, dimensions et types de tous les bindings. Le contrôle hôte de la lecture de l’Inspector a accepté les deux contrats valides et refusé, pour chacun, un binding FP16, un profil d’entrée de mauvaise forme et une tactique explicitement TF32. [Reçu de fixture](isolated-tail-fixture/receipt.json).

Le harnais GPU prépare une construction par coupe avec `--noTF32`. Il vérifie l’Inspector à la construction et à la désérialisation, l’identité du plan avant et après rejeu, et le SHA des entrées effectivement lues. Trois bras s’appuient sur les mêmes références CPU. Ils combinent CNN TensorRT et pondération CPU, CNN CPU et pondération TensorRT, puis les deux isolats TensorRT. La comparaison conserve les gardes M3 des deux flots et la limite de 17 flips par masque. Une divergence isolée localise une étape pour ces entrées données. Une parité isolée écarte cette étape à ces entrées et à cette recette isolée. L’identité d’un intermédiaire avec le plan entier reste à prouver séparément.

Le prévol CPU a abouti. Le banc RTX utilise une allocation dédiée. En mode temporaire, il vérifie qu'il dispose de la place pour le plafond de 256 Mio et deux marges de 64 Mio sur le volume temporaire. Il conserve les plans inspectés et les reçus de contrôle sur le volume de travail.

```bash
d=reports/nvidia-stack-upgrade-20261130/gmfss-split-product/full-control-rgb/level1-diagnostic
py=/home/ta2b/ajp-nvof-venv/bin/python
CUDA_VISIBLE_DEVICES='' "$py" -B "$d/isolated_tail.py"
# Après réservation exclusive de la RTX, avec un dossier de résultat neuf.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$py" -B "$d/isolated_tail.py" \
  --execute-temporary-authorized "$d/isolated-tail-trt-v1"
```

## Reproduction CPU

Depuis la racine du dépôt. Les deux `--out` doivent désigner de nouveaux fichiers. Les scripts lisent les captures et modèles déjà présents, sans produire de tenseur brut, moteur ni cache.

```bash
d=reports/nvidia-stack-upgrade-20261130/gmfss-split-product/full-control-rgb/level1-diagnostic
py=/home/ta2b/ajp-nvof-venv/bin/python
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  timeout --kill-after=5s 90s nice -n 10 "$py" -B "$d/probe_level1.py" --out /tmp/gmflow-level1.json
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  timeout --kill-after=5s 90s nice -n 10 "$py" -B "$d/probe_coupled.py" --out /tmp/gmflow-level1-coupled.json
```
