# RIFE 4.25 MLIR Vulkan, 1920 × 1088

Le module privé enregistre l’intégralité de la passe B2 mouvement dans le Recorder Vulkan. Les six réseaux E et B0 à B4 réutilisent les liaisons, blobs de poids, arènes et constantes des artefacts B2 qualifiés. Le catalogue MLIR couvre les **115 dispatchs réseau**, avec 110 contrats distincts vérifiés à l’enregistrement. Il remplace aussi le cast, l’entrée, les quatre colles et la fin flot/masque. La réutilisation Second conserve la copie Vulkan des quatre plans B de l’encodage vers A. Les modes Both, Second, None et le départ au bloc 2 utilisent les mêmes règles de réutilisation que le rejeu B2. Le module refuse un dispatch qui ne correspond pas au programme attendu. [Contrats et modules SPIR-V](compiled/receipt.json) · [Intégration et compilation](runtime/receipt.json).

Les **58 programmes SPIR-V** proviennent de MLIR GPU et passent la validation Vulkan 1.3. Les vérifications statiques couvrent la taille des groupes, les liaisons, les plages push et les liaisons en lecture seule utilisées par le suivi des accès du Recorder. Les convolutions lisent les formats de poids direct et coopératif de B2 et couvrent les tranches K, la réduction, le biais, le résiduel, LeakyReLU et DepthToSpace. L’accumulation reste en FP32. L’ordre scalaire des FMA diffère de celui des matrices coopératives. La comparaison numérique reste nécessaire, notamment pour B3 et B4. Les quatre colles gardent la géométrie ONNX du B2 et ses arrondis aux frontières FP32 et FP16.

| Passe | FMA valides de convolution | GFLOP de convolution |
|---|---:|---:|
| Both depuis B0 | 51 880 962 304 | 103,762 |
| Second depuis B0 | 48 052 775 632 | 96,106 |
| None depuis B0 | 44 224 588 960 | 88,449 |
| Both depuis B2 | 43 050 890 464 | 86,102 |
| Second depuis B2 | 39 222 703 792 | 78,445 |
| None depuis B2 | 35 394 517 120 | 70,789 |

Ces comptes découlent des formes et des prises valides des artefacts. Ils excluent la réduction, les épilogues, les transferts, la colle et le warp consommateur. Le Vulkan B2 optimisé mesurait environ 25,8 ms par passe RIFE sur la lecture ×4. Ce témoin utilise des chemins vectorisés et coopératifs. Le coût du candidat scalaire doit être mesuré séparément. [Témoin lecteur](../rife-replay/RESULTATS-LECTURE-X4.md)

## Reproduction

Depuis la racine du dépôt, ces commandes compilent les shaders, relient le module et préparent les tests de fixture sur CPU.

```bash
P=reports/portabilite-kirari-20261130/graph-recipe-probe/rife-mlir
python3 -B "$P/build.py" "$P/compiled"
python3 -B "$P/build_runtime.py" "$P/compiled" "$P/runtime"
python3 -B "$P/build_probe.py" "$P/runtime" "$P/probe"
```

La sonde GPU propose les filtres `[.rife_mlir_quality_stress]` et `[.rife_mlir_quality_nia]`. Chaque filtre produit 183 244 800 octets dans le dossier `probe/quality/stress1080` ou `probe/quality/nia1080`, qui doit être vide au départ. Le filtre `[.rife-mlir-replay]` compare les différentes réutilisations au même programme MLIR avec encodage complet et vérifie le rejeu après empoisonnement des sorties. [Prévol des sondes](probe/receipt.json)

`qualify.py CAPTURE SCÈNE REÇU` compare le flot, le masque, la reconstruction RGB, la fin et les deux warps à l’oracle ONNX complet et à ses consommateurs CPU. Il garde le seuil de 55 dB et le contrôle exact du ring. Son contrôle sur la capture B2 stress reproduit 69,104 dB en RGB et 69,673 / 67,147 dB sur les warps 1× / 2×. La clause de comparaison contre l’ancienne route image requiert le buffer exact en option `--image-baseline`. Le fichier historique était absent de l’espace temporaire au prévol. [Contrôle CPU sur B2](b2-stress-quality-control.json)

La compilation et les prévols ont été exécutés sur CPU. Les résultats GPU du candidat et son délai en lecture restent à relever dans les reçus de mesure.
## Vérification RTX et essai lecteur

Le rejeu Stress complet passe 126 assertions sur RTX 4070 Ti. Le comparateur retrouve **68,82 dB** pour l'image recadrée et **69,44 / 66,95 dB** pour les warps physiques ×1 / ×2 face à l'oracle complet FP32. Le ring et le consommateur à champs fixés sont exacts. La garde de comparaison avec l'ancien rendu image seul attend toujours son fichier de référence authentifié. [Reçu Stress](probe/stress-qualification.json).

Le module privé relie aussi le SPAN MLIR entier et ses frontières FP16 au vrai lecteur. L'essai SPAN + RIFE 4.25 ×4/HDR active le marqueur SPAN à 179 dispatchs, puis le lecteur s'arrête après quatre secondes de blocage en présentation. Il ne valide aucune mesure de débit MLIR en lecture. [Journal du lecteur MLIR](../../../../build/chantier-nvidia/graph-recipe-probe/player-mlir-complete-v2/reader-x4-v1/1-vulkan-rejeu/reader.log).
