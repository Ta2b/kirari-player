# Convolution SPAN C64 tuilée en MLIR

Le candidat exécute `/block_1/c1_r/eval_conv/Conv` du SPAN Balanced FP16, nœud 42 du modèle ONNX. La forme est 1 × 64 × 540 × 960 en NCHW, noyau 3 × 3, pas 1, rembourrage 1, poids OIHW d’origine. Activations, poids, biais et sorties sont stockés en FP16. Le calcul se fait en FP32. Le shader traite quatre pixels adjacents et deux canaux de sortie par fil. Un poids alimente quatre produits et un vecteur d’activations alimente deux séries de produits. Le candidat garde les quatre tampons existants et la taille de groupe 16 × 8 × 1. Sa grille est 15 × 68 × 32 au lieu de 60 × 68 × 64. [Reçu du compilateur](compiled/receipt.json)

### Ordre du calcul

Pour une invocation `(u,y,z)`, les coordonnées de sortie sont `(2z+c,y,4u+l)`, pour `c = 0,1` et `l = 0,1,2,3`. La hauteur est gardée avant les lectures et la largeur 960 est multiple de quatre. Chaque coordonnée de sortie a donc une seule invocation.

Le témoin du corpus parcourt `k = 9ci + 3ky + kx`. Le candidat parcourt `ci` en boucle et déroule les neuf prises dans le même ordre. Pour chaque canal de sortie et lane, le terme lit les mêmes indices NCHW et OIHW. À l’intérieur, les neuf prises du paquet sont dans l’image. Au bord, une lane hors image ne lit pas le tampon et conserve son accumulateur. Les opérations vectorielles sont par composante. Chaque sortie conserve donc le même produit, la même somme FP32 et le même ordre que le témoin. Les deux bras ajoutent le biais après la réduction et convertissent en FP16 à la sortie.

Le binaire initial du corpus émet multiplication puis addition sans décoration `NoContraction`. Le témoin compilé ici et le candidat appliquent cette décoration aux deux opérations pour comparer le seul tuilage. Le SPIR-V candidat contient 36 multiplications et 38 additions vectorielles statiques, toutes décorées. Le SPAN entier de référence utilise la FMA explicite et initialise ses sommes au biais dans un autre contrat FP32. La parité de ce banc porte sur la convolution FP16 du corpus. [Témoin scalaire](compiled/ordered-scalar/conv.spvasm) · [Candidat](compiled/tiled/conv.spvasm) · [SPAN entier](../span_replay.mlir)

LLVM 23.1.6 déclare les opérations de matrices coopératives KHR dans le dialecte SPIR-V. La spécification laisse l’ordre interne de l’instruction de multiplication-accumulation à l’implémentation. Une conversion vers cette instruction ne peut donc pas démontrer la même série de produits et d’additions FP32. [Spécification Khronos](https://github.khronos.org/SPIRV-Registry/extensions/KHR/SPV_KHR_cooperative_matrix.html)

La forme comprend 33 177 600 sorties et 19 073 449 984 termes valides. Avant les réutilisations du compilateur et les caches, la tuile divise par deux les lectures d’activations par terme valide et approche un facteur quatre pour les poids. Le bord calcule puis écarte 36 847 616 termes de lanes dont les prises sortent. Ces comptes ne mesurent ni le trafic DRAM ni la latence.

### Reproduire et mesurer

```bash
P=reports/portabilite-kirari-20261130/graph-recipe-probe/span-mlir-tile
python3 -B "$P/build.py" "$P/compiled"
OPENBLAS_NUM_THREADS=1 /home/ta2b/.local/share/kirari-modelopt/venv/bin/python -B \
  "$P/build_probe.py" "$P/compiled" "$P/probe"
```

La sonde réutilise les vrais poids du nœud 42 et génère une seule activation déterministe pour les deux bras. Elle vérifie les 33 177 600 sorties bit à bit avec deux poisons distincts et les confronte à 512 échantillons de l’oracle CPU avant de mesurer. Les mesures GPU alternent ABBA, avec horodatage Vulkan autour du dispatch complet et p50, p95 et valeurs brutes dans le JSON. Les quatre tampons partagés entre les deux bras consomment 132 784 256 octets de mémoire locale visible. La sonde ne produit aucun fichier brut. [Prévol des deux shaders](probe/receipt.json)

### Résultat sur RTX 4070 Ti

Les **33 177 600 codes FP16** sont identiques entre les deux bras et les 512 échantillons passent l’oracle CPU. Sur six mesures par bras, le p50 passe de **46,33 à 7,07 ms** et le p95 de **250,13 à 31,40 ms**. Les premiers échantillons tirent fortement les p95 de cette courte série. Le résultat établit une accélération sur le témoin MLIR scalaire à calcul égal pour cette convolution. Il reste à qualifier le calcul tuilé face au Vulkan optimisé et au contrat FMA du rejeu SPAN entier. [Mesures brutes](probe/rtx-paired-v1.log)

Sous réservation de la carte, depuis la racine du dépôt.

```bash
timeout 60 "$P/probe/paired_probe" pair "$UUID" "$P/probe" \
  "$P/compiled/ordered-scalar/conv.spv" "$P/compiled/tiled/conv.spv" 3
```
