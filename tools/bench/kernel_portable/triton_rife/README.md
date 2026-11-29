# Fin de RIFE en Triton

Le noyau reçoit les deux images RVB en plans FP16, le flot accumulé du dernier bloc et la sortie de sa tête avant `DepthToSpace`. Il lit le flot en plans, en HWC8 ou par pixel compact à quatre canaux. Il lit la tête en plans ou en HWC8. Il produit soit l'image, soit les quatre plans de flot et le plan de masque. Les deux prises bilinéaires ou Catmull-Rom sont bornées à la fenêtre source. Le Catmull-Rom garde le bornage anti-oscillation sur les quatre valeurs centrales. Le code de calcul est commun à CUDA et ROCm.

Lancer depuis la racine du dépôt, dans l'environnement Python avec PyTorch CUDA et Triton 3.8.

```sh
d=build/triton-rife
mkdir -p "$d"
nvcc -std=c++20 -O3 -arch=sm_89 -shared -Xcompiler=-fPIC -I src \
    tools/bench/kernel_portable/triton_rife/native.cu src/gpu/cuda/backend/rife_fused_kernels.cu \
    -o "$d/native.so"
python tools/bench/kernel_portable/triton_rife/bench.py --native "$d/native.so" --bench 80
python tools/bench/kernel_portable/triton_rife/bench.py --compile-amd "$d/gfx1152"
```

Le banc GPU prend le verrou Kirari. Seule la compilation en HSACO a été vérifiée sur la cible `gfx1152`. La comparaison sur RTX 4070 Ti utilise le même lanceur CUDA que le lecteur et des entrées synthétiques résidentes. Elle vérifie les bords impairs, une fenêtre découpée, la forme 1×1 et les trois dispositions du flot. Les mesures de chaque passage ABBA sont le coût par rejeu sur 12 séries de 80 graphes. Le cubique gagne environ 8 % entre grille linéaire et tuiles 32×8.

| Fin seule, entrée 1920×1088 | CUDA, médianes | Triton 32×8, médianes | Écart FP16 |
|---|---:|---:|---:|
| Image bilinéaire | 0,225–0,229 ms | 0,221–0,221 ms | 0 sur 6 266 880 |
| Image Catmull-Rom | 0,286–0,292 ms | 0,326–0,326 ms | 20 sur 6 266 880, maximum 0,00048828125 |
| Flot et masque | 0,172–0,187 ms | 0,177–0,179 ms | 0 sur 10 444 800 |

Les 12 petits cas sont bit à bit identiques. La fusion automatique des flottants est désactivée avec `FINISH_OPTIONS` pour conserver l'arrondi FP16 de chacun des deux produits du mélange. Les FMA internes aux warps sont explicites.

[Rejeu 32×8](../../../../build/lecteur-zml/triton-rife/rapport-32x8.jsonl) · [Rejeu linéaire](../../../../build/lecteur-zml/triton-rife/rapport.jsonl) · [Fin CUDA](../../../../src/gpu/cuda/backend/rife_finish.cuh)

## Contrat pour fusionner l'entrée du dernier IFBlock

Pour RIFE 4.25 complet à 1920×1088, les quatre `Y` qui alimentent le dernier bloc ont des échelles `[8,8,4,2]` et des grilles `[(68,120),(68,120),(136,240),(272,480)]`, avec 52 canaux utiles et un pas HWC8 de 56. Les 16 premiers canaux de chaque `Y` codent les quatre composantes de flot aux quatre parités. Pour le dernier `Y`, lire aussi le masque et les huit attributs aux canaux 16 à 51. [Formes et échelles](../../../../src/kernels/spec/rife_fused.h)

Pour chaque point entier `(x,y)` de pleine résolution, calculer les coordonnées demi-pixel `(x+0,5)/d−0,5` et `(y+0,5)/d−0,5` en FP32. Borner sur la grille `Z` de taille double de `Y`. Un voisin `Z[c,zy,zx]` se lit dans `Y[zy//2,zx//2,4*c+2*(zy%2)+zx%2]`. Interpoler les quatre voisins en FP32, arrondir en FP16 à la sortie du Resize, multiplier le flot par son échelle, puis additionner les quatre contributions dans l'ordre des blocs avec un arrondi FP16 après chaque addition. Le flot sert aux warps de chaque image RVB et de ses quatre caractéristiques. Utiliser `(x,y)+flot` en FP32 et borner sur tout le tenseur rempli. Arrondir chaque valeur warpée en FP16. La fenêtre découpée s'utilise pour le warp de la **fin** du réseau. [Calcul du flot et des canaux](../../../../src/gpu/cuda/backend/rife_glue.cuh)

Présenter les 32 canaux de la tuile d'entrée dans cet ordre.

| Canaux | Valeur |
|---|---|
| 0–5 | RVB de A puis B |
| 6–13 | Caractéristiques de A puis B |
| 14 | Instant lu au premier élément du plan 6 de l'entrée |
| 15 | Canal 4 du dernier `Z` agrandi, masque avant sigmoïde |
| 16–23 | Canaux 5–12 du dernier `Z` agrandi |
| 24–27 | Flot accumulé FP16 |
| 28–31 | Zéros et poids nuls |

La couche `block4.conv0.0.0` de l'ONNX 4.25 a des poids `[16,28,3,3]`, un biais de 16 éléments, un pas de 2 et une bordure zéro de 1. Pour une sortie `(ox,oy)`, un tap `(tx,ty)` lit le point `(2*ox+tx−1,2*oy+ty−1)`. Un stencil hors du tenseur rempli vaut zéro. La sortie est `[544,960,16]` en HWC, avec sommes FP32 sur la référence CUDA directe de la RTX. Le biais s'ajoute avant conversion FP16. Le LeakyReLU de pente `0,2` lit cette valeur convertie, applique le produit en FP32 et écrit de nouveau en FP16. Si l'on compare au mode CUDA à sommes FP16, garder l'ordre par tranche K16 puis par tap. [Poids et paramètres de la couche](../../../../tools/bench/zml/canaux_rife425.py) · [Épilogue CUDA](../../../../src/gpu/cuda/backend/rife_native_kernels.cuh)

Une tuile de sorties `32×4` lit un rectangle d'entrée `65×9` commençant à `(2*ox−1,2*oy−1)`. Le CUDA partage la tuile entre les neuf produits matriciels et la sépare en deux tranches K16. Pour le portage, former les valeurs du rectangle une seule fois par tuile avant les produits et contrôler les transferts de disposition et déversements de registres à la compilation. Écrire le flot compact à quatre canaux en excluant la première colonne et la première ligne du halo. Chaque pixel est ainsi écrit une fois pour la fin du réseau. Le banc d'intégration doit observer la sortie de la convolution et ce flot, puis comparer le réseau complet. La fusion évite l'écriture et la relecture d'un tenseur de 134 Mo. [Fusion CUDA](../../../../src/gpu/cuda/backend/rife_native_glue.cu)

### Première implémentation Triton du D1

Le noyau traite une bande horizontale d'une ligne de sorties, avec son halo. Il prépare les trois lignes d'entrée au fil des produits matriciels dans deux tranches K16 et conserve les sommes en FP32. Il écrit le résultat et le flot compact sans écrire la concaténation de 32 canaux. Les deux tranches sont ordonnées par ligne d'entrée, ce qui peut changer l'arrondi final de la somme FP32 face au CUDA. Le noyau CUDA du banc utilise les poids ONNX rangés par le code de production et appelle directement la fusion du lecteur à sommes FP32.

```sh
nvcc -std=c++20 -O3 -arch=sm_89 -shared -Xcompiler=-fPIC -I src \
    tools/bench/kernel_portable/triton_rife/native_d1.cu \
    src/gpu/cuda/backend/rife_native_glue.cu src/gpu/cuda/backend/rife_native_weights.cu \
    -o "$d/native-d1.so"
python tools/bench/kernel_portable/triton_rife/bench_d1.py \
    --native "$d/native-d1.so" --onnx /chemin/rife_v4.25.onnx --bench 60
python tools/bench/kernel_portable/triton_rife/bench_d1.py --compile-amd "$d/d1-gfx1152"
```

Les entrées synthétiques utilisent les poids réels. Le banc accepte aussi `--fixture` avec un NPZ. Celui du panoramique à 1280×768 contient les images tirées de [la paire de référence](../../../../build/zml/mesures/warp-final-rife422-complet/rapport.json), les caractéristiques de `/encode/cnn3/ConvTranspose_output_0` et les quatre têtes `/blockN/lastconv/lastconv.0/ConvTranspose_output_0` du modèle 4.25 calculées sur CPU. Le NPZ contient les entrées `frames` (7 plans), `a` et `b` (HWC4), `y0` à `y3` (HWC56).

| D1 seul sur RTX 4070 Ti | CUDA fusionné, médianes | Triton fusionné, médianes | Erreur de l'activation Triton |
|---|---:|---:|---:|
| 1920×1088, synthétique | 0,51–0,55 ms | 1,91–2,02 ms | RMS 1,27e−5, maximum 0,00390625 |
| 1280×768, paire réelle | 0,19–0,20 ms | 0,85–0,90 ms | RMS 5,90e−6, maximum 0,001953125 |

Les 8 355 840 codes du flot synthétique et les 3 932 160 codes du flot réel sont identiques. Le découpage K16 ramène l'usage du SM89 de 255 à 168 registres par fil et supprime les déversements. Le HSACO gfx1152 utilise des WMMA FP16 avec accumulation FP32, 2 Kio de mémoire partagée et aucun octet privé. Le temps sur Radeon reste à mesurer. [Banc D1](../../../../build/lecteur-zml/triton-rife/d1-k16-rapport.jsonl)

Le rangement par parité réduit les échanges `shfl` statiques, mais remonte le temps à 1,13–1,19 ms en huit warps sur la même paire, avec la même sortie. Le banc garde les indices directs. [Essai par parité](../../../../build/lecteur-zml/triton-rife/d1-parite-rapport.jsonl)

### Deux lignes et relèvement des quatre têtes

Le candidat Gluon calcule 16 pixels sur deux lignes par bloc GPU. Il relève dans la mémoire partagée les quatre régions de têtes nécessaires et calcule une seule fois la ligne d'entrée commune aux deux convolutions. Les tranches K16 passent par un tampon partagé que les produits matriciels lisent directement. Le SM89 utilise 164 registres par fil et le gfx1152 utilise 220 VGPR. Les deux compilations réservent 13 Kio partagés et ne déversent aucun registre.

Sur les mêmes entrées que le D1 de référence, les deux sorties sont identiques bit à bit sur trois tailles, dont 1920×1088 synthétique et la paire réelle 1280×768. Sur cette paire réelle, l'ordre une ligne, deux lignes, deux lignes, une ligne donne **0,862 / 0,923 / 0,944 / 0,909 ms**. Le temps médian augmente d'environ 5,4 %. Le PTX statique compte 113 instructions de lecture globale et 246 de lecture partagée, contre 169 et 15 respectivement pour la référence. Le nombre de barrières statiques passe de 26 à 62. Le D1 de référence reste le chemin principal du banc.

```sh
python tools/bench/kernel_portable/triton_rife/bench_d1_tile.py \
    --onnx /chemin/rife_v4.25.onnx --fixture "$d/d1-panoramique-ort.npz"
python tools/bench/kernel_portable/triton_rife/bench_d1_tile.py \
    --compile "$d/d1-tile-gfx1152" --arch gfx1152
```

[Banc à deux lignes](../../../../build/lecteur-zml/triton-rife/d1-halo-rapport.jsonl) · [Descripteurs Gluon](https://triton-lang.org/main/gluon/api/generated/triton.experimental.gluon.language.shared_memory_descriptor.html)

## Huit ResConv C32 du dernier IFBlock

Les huit couches de RIFE 4.25 réutilisent un même noyau AOT de convolution 3×3 avec sommes FP32. La préparation replie le bêta dans les poids et le biais comme le CUDA natif. Les poids repassent en FP16. Après la convolution, le noyau ajoute le biais puis arrondit en FP16, ajoute l'entrée en FP32, applique LeakyReLU et écrit en FP16. La variante directe réutilise le bloc central déjà lu pour la convolution. La variante Gluon charge la tuile et son halo en mémoire partagée.

Sur RTX 4070 Ti, les huit états de chaque variante sont identiques bit à bit au CUDA résident FP32, sur la capture 480×272 (33 423 360 codes) et son recadrage 47×19 (228 608 codes).

| Huit ResConv sur 480×272 | Médianes Triton | Médianes CUDA résident du même ABBA |
|---|---:|---:|
| Direct K32 | 0,401–0,413 ms | 0,310–0,321 ms |
| Halo partagé Gluon | 0,550–0,553 ms | 0,303–0,322 ms |
| Deux prises par dot K64, essai écarté | 0,437–0,461 ms | 0,296–0,319 ms |

Le paquet direct est le réglage par défaut. Il compile sans déversement sur SM89 et `gfx1152` et réserve 6 Kio partagés. Le plan JSON donne l'architecture, les dimensions HWC32 fixes, le symbole, la grille et la mémoire partagée. Le lanceur passe cinq pointeurs dans l'ordre entrée, poids, biais, pente, sortie, suivis des deux pointeurs nuls de Triton. Chaque couche utilise une tranche des fichiers de poids `[8,9,32,32]`, biais `[8,32]` et pente `[8,32]`. Alterner deux tampons HWC32 entre les huit lancements. L'entrée et la sortie d'un lancement doivent être distinctes.

Le rejeu du paquet direct charge le CUBIN et les poids depuis le disque et lance les huit couches par le pilote CUDA, sans recompilation. Les 33 423 360 valeurs intermédiaires sont identiques au CUDA de référence. Les huit couches représentent 19,25 GFLOP utiles. Au pic FP16 avec accumulation FP32 de 86,75 TFLOP/s, le calcul seul est borné à 0,222 ms, et 90 % de ce débit correspond à 0,247 ms. La comparaison exclut les autres blocs RIFE et la composition. [Vérification du CUBIN AOT](../../../../build/lecteur-zml/triton-rife/residual-aot.log)

```sh
python tools/bench/kernel_portable/triton_rife/bench_residual.py \
    --onnx /chemin/rife_v4.25.onnx --compile "$d/resconv-sm89" --arch sm89
python tools/bench/kernel_portable/triton_rife/bench_residual.py \
    --onnx /chemin/rife_v4.25.onnx --compile "$d/resconv-gfx1152" --arch gfx1152
```

Pour le banc, le dossier de capture contient `shape.txt` (hauteur et largeur) et `input.f16` en HWC32. Le témoin charge la variante résidente si l'en-tête correspondant existe dans le checkout CUDA utilisé. Sa présence est consignée dans le rapport.

```sh
nvcc -std=c++20 -O3 -arch=sm_89 -shared -Xcompiler=-fPIC -I "$cuda_tree/src" \
    tools/bench/kernel_portable/triton_rife/native_residual.cu \
    "$cuda_tree/src/gpu/cuda/backend/rife_native_weights.cu" -o "$d/native-residual.so"
python tools/bench/kernel_portable/triton_rife/bench_residual.py \
    --onnx /chemin/rife_v4.25.onnx --fixture "$d/capture" --native "$d/native-residual.so" --halo
```

[Comparaison avec CUDA résident](../../../../build/lecteur-zml/triton-rife/residual-rapport.jsonl) · [Essai K64](../../../../build/lecteur-zml/triton-rife/residual-paires-rapport.jsonl)

### Prototype à deux résidus par lancement

Sur une tuile de 16×4 pixels, le premier résidu calcule le halo de 18×6
et écrit les résultats FP16 en mémoire partagée. Le second résidu relit
ses neuf prises et le raccourci depuis ce halo. Chaque convolution
conserve les sommes FP32 et l'arrondi FP16 après le biais. Le contrôle
CPU du découpage, des bords et des arrondis donne 10 080 codes identiques
aux deux passes pour une image synthétique de 35×9.

Regrouper les huit couches évite quatre allers-retours intermédiaires,
soit 66,85 Mo de données logiques. Le tampon d'une activation C32 fait
8,36 Mo et une partie du trafic peut déjà être servie par le L2. Le
premier étage occupe 128 lignes de MMA pour 108 pixels, puis le second
64 lignes. Le nombre de lignes de MMA augmente de 50 % au total. À
86,75 TFLOP/s, le calcul Tensor seul est borné à 0,333 ms pour les
huit couches, contre 0,370 ms mesurées pour les huit noyaux directs.

Sur SM89, le compilateur réserve 119 registres et 16 Kio partagés, face
à 72 registres et 6 Kio pour le noyau direct. Le PTX comporte 96 sites
`ld.shared` et 14 sites `bar.sync` pour la paire, contre 4 et 13 dans le
noyau direct, avec des structures de boucle différentes. Sur `gfx1152`,
le compilateur réserve 169 VGPR sans espace privé. Le prototype reste
hors catalogue et a été évalué hors ligne.

```sh
python tools/bench/kernel_portable/triton_rife/bench_residual_pair.py \
    "$d/rife-c32-paire-sm89" --arch sm89
```

## Paquet AOT du dernier IFBlock jusqu’au mouvement

Le paquet regroupe les quatre binaires de la chaîne. La seconde convolution effectue un 3×3 à pas 2 avec 16 entrées et 32 sorties, biais et LeakyReLU. La transposée lit les 32 canaux du huitième ResConv, calcule les quatre 2×2 de phase d’un 4×4 à pas 2, puis produit les quatre plans de flot et le masque FP16 en pleine résolution. Les vingt canaux utiles de la tête passent directement de l’accumulateur FP32 au DepthToSpace, à l’addition du flot et à la sigmoïde. La tête n’écrit pas de tenseur intermédiaire à 52 canaux.

Les quatre premières têtes, les images et leurs encodages sont les entrées du paquet. La chaîne comporte onze lancements et alterne deux tampons C32. Le plan indique grille, mémoire partagée, symbole et nombre de pointeurs. Chaque lancement reçoit les pointeurs ci-dessous, suivis de deux nuls.

| Noyau | Ordre des pointeurs |
|---|---|
| `d1` | images, caractéristiques A et B, sorties Y0 à Y3, poids, biais, flot compact de sortie, activation C16 |
| `second` | activation C16, poids, biais, activation C32 |
| `residual` | activation C32, poids, biais, pente, sortie C32 |
| `tail` | activation C32, poids, biais, flot compact, flot de sortie, masque de sortie |

```sh
python tools/bench/kernel_portable/triton_rife/bench_tail.py \
    --compile "$d/dernier-bloc-sm89" --arch sm89 --height 768 --width 1280 --onnx /chemin/rife_v4.25.onnx
python tools/bench/kernel_portable/triton_rife/bench_tail.py \
    --compile "$d/dernier-bloc-gfx1152" --arch gfx1152 --onnx /chemin/rife_v4.25.onnx
nvcc -std=c++20 -O3 -arch=sm_89 -shared -Xcompiler=-fPIC -I src \
    tools/bench/kernel_portable/triton_rife/native_tail.cu \
    src/gpu/cuda/backend/rife_native_finish.cu src/gpu/cuda/backend/rife_native_weights.cu \
    -o "$d/native-tail.so"
python tools/bench/kernel_portable/triton_rife/bench_tail.py \
    --paquet "$d/dernier-bloc-sm89" --fixture "$d/d1-panoramique-ort.npz" \
    --native-d1 "$d/native-d1.so" --native-body "$d/native-residual.so" --native-tail "$d/native-tail.so"
```

Le banc charge les CUBIN et les poids par le pilote, sans JIT Triton, et compare au code CUDA natif. Sur la paire réelle 1280×768, la seconde convolution (1 966 080 codes) et la tête isolées (4 915 200 codes) produisent exactement les mêmes valeurs sur les mêmes entrées. Sur la chaîne CUBIN, le flot accumulé reste exact et l’erreur RMS atteint 0,000220 pour le flot final et 0,000224 pour le masque. Les écarts débutent au D1. Le paquet `gfx1152` compile pour 1920×1088 et les deux nouveaux noyaux émettent des WMMA FP16 avec sommes FP32. La lecture Radeon reste à qualifier.

| Partie sur RTX 4070 Ti, paire 1280×768 | Triton AOT | CUDA natif |
|---|---:|---:|
| Dernier IFBlock jusqu’au mouvement | 1,147–1,148 ms | 0,435–0,469 ms |
| Transposée et sortie de mouvement | 0,0611–0,0613 ms | 0,0392–0,0394 ms |

Calculer la sigmoïde sur la sous-tuile des quatre logits uniquement réduit l’usage de 72 à 60 registres par fil. La transposée suivie du mouvement passe de 0,089 à 0,061 ms. Sur la même entrée, les 4 915 200 valeurs sont identiques avant et après la modification. Le premier passage CUDA du dernier ABBA a un p95 de 2,24 ms. Le second donne 0,437 ms.

[Mesure du paquet final](../../../../build/lecteur-zml/triton-rife/dernier-bloc-final-rapport.jsonl) · [Mesure initiale](../../../../build/lecteur-zml/triton-rife/dernier-bloc-rapport.jsonl) · [Comparaison des épilogues](../../../../build/lecteur-zml/triton-rife/tete-region-rapport.jsonl)

### Préparation séparée du flot D1

Sur la même paire à 1280×768, le D1 isolé prend 0,855–0,897 ms en Triton et 0,191–0,203 ms en CUDA. La tête prend environ 0,061 et 0,039 ms. Les mesures proviennent de bancs séparés. Elles situent l’essentiel de l’écart de 0,71 ms du dernier IFBlock dans le D1, en amont des ResConv.

Le D1 Triton lance 15 360 blocs GPU de 16×1 sorties, contre 1 920 blocs de 32×4 en CUDA. Les 1 518 169 points d'entrée valides comptés avec leurs halos sollicitent environ 194,3 Mo d'opérandes FP16 pour les quatre agrandissements de flot en Triton. Le relèvement des quatre régions en mémoire partagée donne au plus 18,8 Mo d'opérandes de têtes en CUDA. Ces comptes ne déduisent pas les succès en cache. Dans un profil CUDA différent, à 1920×1088, le nœud D1 isolé a transféré 132,5 Mo en DDR et 238,2 Mo au L2. Cette mesure couvre toutes ses lectures et écritures, et le rejeu d’un nœud change les caches du graphe entier. [Mesures CUDA](../../../../../../.codex/worktrees/kirari-165hz/Ultimate-Anime-VideoPlayer/docs/rife-plafonds.md)

Le candidat prépare le flot compact HWC4 une seule fois sur les pixels de la grille entière, dans le tampon déjà utilisé par la tête. Le noyau suivant relit ce flot et conserve le warp et la convolution fusionnés. À 1280×768, le compte logique passe de 194,3 à 125,8 Mo d'opérandes d'agrandissement et ajoute 12,1 Mo de lectures du flot. Un lancement GPU s'ajoute. Aucun tampon d'activation supplémentaire n'est nécessaire.

Le noyau de flot utilise 40 registres en SM89 et 61 VGPR en `gfx1152`. Le noyau warp/convolution à 16 sorties utilise 168 registres et 229 VGPR, sans débordement dans les deux compilations. La tuile de 32 sorties monte à 246 registres sur SM89 et déverse 136 octets privés par fil sur `gfx1152`. Le lot comparatif utilise 16 sorties pour isoler l'effet de la séparation. L’interpréteur CPU a vérifié les 6 144 codes de flot et autant d’activation sur une tuile partielle 48×32. [Interpréteur Triton](https://triton-lang.org/main/programming-guide/chapter-3/debugging.html)

```sh
python tools/bench/kernel_portable/triton_rife/bench_d1_split.py \
    --reference "$d/dernier-bloc-final-sm89" --compile "$d/d1-split-sm89-16"
python tools/bench/kernel_portable/triton_rife/bench_d1_split.py \
    --reference "$d/dernier-bloc-final-gfx1152" --compile "$d/d1-split-gfx1152-16"
python tools/bench/kernel_portable/triton_rife/bench_d1_split.py \
    --reference "$d/dernier-bloc-final-sm89" --candidat "$d/d1-split-sm89-16" \
    --fixture "$d/d1-panoramique-ort.npz"
```

Sur la RTX 4070 Ti et la paire 1280×768, les deux lancements D1 prennent **0,7525–0,7531 ms** contre **0,8515–0,8679 ms** pour le noyau fusionné, soit 12,4 % de moins sur la moyenne des deux médianes. Le calcul isolé du flot prend 0,0335 ms. Les 7 864 320 codes des deux sorties sont identiques. Le dernier IFBlock complet prend **1,048–1,050 ms** contre **1,159–1,232 ms** dans un second ABBA. Le gain est d'au moins 9,4 % en prenant les médianes les plus proches. Le p95 du candidat atteint 1,063–1,070 ms. Le premier passage de référence présente un p95 de 2,34 ms. Flot compact, activation D1, flot final et masque final donnent les mêmes 12 779 520 codes. [ABBA D1](../../../../build/lecteur-zml/triton-rife/d1-split-abba.jsonl) · [ABBA du bloc complet](../../../../build/lecteur-zml/triton-rife/dernier-bloc-split-abba.jsonl)

Avec `--compile --bloc`, le préparateur crée un paquet séparé qui conserve les poids et les trois binaires de la seconde convolution, des résidus et de la tête. La séquence de calcul commence par `prepare_flow(Y0,Y1,Y2,Y3,Flow)` et `d1_from_flow(Frames,A,B,Y3,Weights,Bias,Flow,Output)`, puis reprend la seconde convolution, les huit résidus et la tête. Chaque lancement reçoit les deux pointeurs nuls de Triton en plus des entrées indiquées. Le banc utilise `--bloc` pour mesurer cette chaîne.

## Encodeur RIFE 4.25

L’encodeur prend trois plans RGB FP16 contigus et produit directement quatre caractéristiques FP16 entrelacées par pixel (HWC4), à la même résolution paire. La séquence `rgb`, `middle`, `middle`, `head` alterne deux tampons HWC16 à demi-résolution. Les trois premières convolutions appliquent le biais, arrondissent en FP16 puis appliquent le LeakyReLU. La dernière transforme la convolution transposée 4×4 à pas 2 en un stencil 3×3 avec quatre groupes de sorties correspondant aux parités de ligne et de colonne. Elle écrit chaque groupe directement dans le tampon HWC4 du réseau.

Le préparateur vérifie les quatre convolutions et leurs connexions dans l’ONNX. Le paquet contient les poids réordonnés et trois binaires. L’ABI de chaque lancement prend l’entrée, les poids, le biais et la sortie, suivis de deux pointeurs nuls. Les binaires `gfx1152` 1920×1088 utilisent des instructions WMMA FP16 avec sommes FP32, 54 à 57 VGPR et zéro octet de mémoire privée. La lecture sur Radeon reste à mesurer.

```sh
python tools/bench/kernel_portable/triton_rife/bench_encoder.py \
    --compile "$d/encodeur-sm89" --height 768 --width 1280 --onnx /chemin/rife_v4.25.onnx
python tools/bench/kernel_portable/triton_rife/bench_encoder.py \
    --compile "$d/encodeur-gfx1152" --arch gfx1152 --onnx /chemin/rife_v4.25.onnx
nvcc -std=c++20 -O3 -arch=sm_89 -shared -Xcompiler=-fPIC -I "$cuda_tree/src" \
    tools/bench/kernel_portable/triton_rife/native_encoder.cu \
    "$cuda_tree/src/gpu/cuda/backend/rife_native_pick.cu" \
    "$cuda_tree/src/gpu/cuda/backend/rife_native_weights.cu" -o "$d/native-encoder.so"
python tools/bench/kernel_portable/triton_rife/bench_encoder.py \
    --paquet "$d/encodeur-sm89" --fixture "$d/d1-panoramique-ort.npz" \
    --native "$d/native-encoder.so"
```

Les **31 457 280 valeurs FP16** des quatre étapes sur les deux images du panoramique 1280×768 sont identiques à celles du CUDA natif. Le contrôle de la sortie face à l’ONNX CPU donne une erreur RMS de 0,000120 à 0,000121. L’ABBA sur RTX 4070 Ti rejoue le graphe d’encodage d’une nouvelle image, selon l’usage en lecture où les caractéristiques de l’image précédente sont réutilisées. Triton AOT prend **0,1267–0,1301 ms** en médiane et **0,1418–0,1476 ms** en p95. Le CUDA natif prend **0,0772–0,0782 ms** en médiane et **0,0842–0,0882 ms** en p95. [Rapport complet](../../../../build/lecteur-zml/triton-rife/encodeur-rapport.jsonl)

Avec `bench_encoder.py --compile … --rgb-k32`, les 27 couples
prise/canal du premier étage RGB sont regroupés en un produit K32.
Sur RTX, le premier étage seul passe de 0,059–0,061 à 0,043–0,044 ms
en 1080p. Le graphe complet gagne environ 0,01–0,02 ms en médiane et
les p95 se recouvrent. Le PSNR du RGB final atteint 83,18–88,99 dB
face au Triton direct. Cette option reste au banc.
[ABBA K32](../../../../build/lecteur-zml/triton-rife/encodeur-k32.Xlzbs6/abba.log)

## Premier IFBlock RIFE 4.25

Le noyau d’entrée prend les six plans RGB, l’instant et les deux encodages HWC4. Il calcule la moyenne des quatre pixels centraux des caractéristiques et des images à l’échelle 8. Il écrit les quinze canaux utiles suivis d’un zéro, en HWC16. Les deux convolutions 3×3 à pas 2 les font passer à 96 puis 192 canaux. Huit ResConv C192 alternent deux tampons. La transposée produit directement la tête Y0 en HWC56 à l’échelle 16, avec 52 canaux utiles et quatre zéros.

Le paquet contient douze lancements. Le premier reçoit les plans RGB et l’instant, les caractéristiques A, les caractéristiques B et X0. Les onze autres reçoivent l’entrée, les poids, les biais, les pentes et la sortie. La pente est ignorée par la transposée. Chaque appel ajoute deux pointeurs nuls.

Les paquets SM89 1280×768 et 1920×1088 ainsi que `gfx1152` 1920×1088 compilent. Les quatre convolutions AMD émettent des WMMA FP16 avec sommes FP32, avec 54 à 68 VGPR et zéro octet de mémoire privée. Sur un recadrage 128×96 du panoramique, l’interpréteur Triton donne exactement les mêmes entrées que la moyenne de référence. Chaque convolution a été comparée à l’opération PyTorch équivalente sur la même entrée et avec les arrondis CUDA. Le plus grand écart RMS local est de 0,0000105.

```sh
python tools/bench/kernel_portable/triton_rife/bench_ifblock.py \
    --compile "$d/premier-bloc-sm89" --height 768 --width 1280 --onnx /chemin/rife_v4.25.onnx
python tools/bench/kernel_portable/triton_rife/bench_ifblock.py \
    --compile "$d/premier-bloc-gfx1152" --arch gfx1152 --onnx /chemin/rife_v4.25.onnx
nvcc -std=c++20 -O3 -arch=sm_89 -shared -Xcompiler=-fPIC -I "$cuda_tree/src" \
    tools/bench/kernel_portable/triton_rife/native_ifblock.cu \
    "$cuda_tree/src/gpu/cuda/backend/rife_native_pick.cu" \
    "$cuda_tree/src/gpu/cuda/backend/rife_native_weights.cu" \
    "$cuda_tree/src/gpu/cuda/backend/rife_fused_kernels.cu" -o "$d/native-ifblock.so"
python tools/bench/kernel_portable/triton_rife/bench_ifblock.py \
    --paquet "$d/premier-bloc-sm89" --fixture "$d/d1-panoramique-ort.npz" \
    --native "$d/native-ifblock.so"
```

Sur la RTX 4070 Ti, l’ABBA mesure les douze lancements de l’entrée jusqu’à Y0 sur une paire réelle à 1280×768. Le témoin emploie la colle CUDA native et des formes fixes de ses convolutions FP32, à distinguer du réglage automatique du lecteur. L’entrée X0 et la première descente donnent les mêmes 614 400 codes FP16. Le plus grand écart sur Y0 vaut 0,001221, avec une RMS de 0,00007768 sur 215 040 valeurs. Sur les 52 canaux utiles, la comparaison de Y0 à l’ONNX CPU donne une RMS de 0,000114.

| Voie | Médiane par bloc | p95 |
|---|---:|---:|
| Triton AOT | 0,1823–0,1903 ms | 0,1970–0,1994 ms |
| CUDA natif, formes fixes | 0,2692–0,2947 ms | 0,2793–0,3093 ms |

À cette résolution, le modèle de borne CUDA Winograd et fusion donne **0,03446 ms** pour ce bloc, en supposant 86,75 TFLOP/s et 25 % du trafic logique en DDR. Le noyau Triton actuel calcule les convolutions directes. [Mesure complète](../../../../build/lecteur-zml/triton-rife/premier-bloc-rapport.jsonl) · [Borne par bloc](../../../../build/lecteur-zml/triton-rife/premier-bloc-borne.txt)

### Raccord des trois IFBlocks intermédiaires

Les trois variantes compilent aussi en SM89 et `gfx1152` à 1920×1088 avec `--bloc 1`, `--bloc 2` ou `--bloc 3`. Leur noyau d’entrée reçoit `Frames,A,B,Y0,Y1,Y2,X`, puis les deux nuls de l’ABI Triton. Il demande une, deux ou trois têtes selon le bloc. Chaque tête produite reste dans son propre tampon HWC56, car les blocs suivants relisent les quatre canaux de déplacement à chaque échelle. La réduction moyenne les quatre points centraux et écrit X1, X2 ou X3 en HWC32. Le test CPU retrouve exactement 129 024 valeurs face à une référence NumPy indépendante.

Les caractéristiques A et B peuvent rester dans deux tampons HWC4 hors mémoire de travail. Sur une nouvelle paire source consécutive, le B précédent devient A en permutant les emplacements et seul le nouveau B passe par l’encodeur. Sur un autre instant de la même paire, les deux encodages sont réutilisables.

## Chaîne complète RIFE 4.25 mouvement

Le préparateur assemble les deux encodages et les cinq IFBlocks. Le plan
`rife-triton-motion-v1` attend `input` en 1920×1088 avec 11 plans FP16 et
rend le flot à quatre plans (`/Add_7_output_0`) et le masque à un plan
(`/Sigmoid_output_0`). Il contient 29 noyaux et 68 lancements, avec les deux
pointeurs nuls attendus par l’ABI Triton. Le préparateur vérifie l’identité
des nœuds et des poids entre l’ONNX exporté et sa dérivation mouvement.
Il recalcule les poids réordonnés de chaque morceau et contrôle les
sommes de contrôle du paquet. Le vérificateur relit le TSV utilisé par
le lecteur, contrôle les sous-vues et l’ordre des écritures et des lectures.

```sh
python tools/bench/kernel_portable/triton_rife/bench_chain.py assembler \
    "$d" "$d/chaine-sm89" --arch sm89 --onnx "$rife" --mouvement "$motion" --grille-onnx
python tools/bench/kernel_portable/triton_rife/bench_chain.py assembler \
    "$d" "$d/chaine-gfx1152" --arch gfx1152 --onnx "$rife" --mouvement "$motion" --grille-onnx
python tools/bench/kernel_portable/triton_rife/bench_chain.py reference \
    "$motion" "$video_1080p" "$d/reference.npz" --start 0.5 --instant 0.375
python tools/bench/kernel_portable/triton_rife/bench_chain.py mesurer \
    "$d/chaine-sm89" "$d/reference.npz"
```

Sans `--grille-onnx`, les quatre warps internes utilisent des coordonnées
pixel exactes, comme les premiers essais de noyaux. Sur une paire réelle,
l’écart RMS face à l’ONNX atteint 0,01885 px pour le flot et 0,05747 pour
le masque. Remplacer dans l’ONNX CPU les quatre plans quantifiés FP16 par
une grille et des pas FP32 reproduit presque exactement cet écart.
La variante qualifiée lit les quatre plans normalisés FP16 et applique la
transformation `GridSample` avec `align_corners`. Les seuls noyaux modifiés
sont les colles des blocs 1 à 3 et la première convolution du dernier bloc.

Sur deux paires réelles 1080p aux instants 0,375 et 0,625, l’écart RMS
face à l’ONNX CPU atteint **0,000086–0,000090 px** pour le flot et
**0,000449–0,000527** pour le masque. Le RGB recalé depuis les mêmes
images et les deux sorties donne **83,05–88,95 dB**. En rejeu résident
sur RTX 4070 Ti, un passage avec deux nouveaux encodages prend
**5,835–5,860 ms**. Un nouvel encodage B prend **5,595–5,612 ms**
et le réemploi des deux prend **5,339–5,353 ms**. Ces temps s’arrêtent
au flot et au masque. Avec un nouvel encodage, le graphe atteint
**10,83–10,86 %** de la borne commune Winograd et fusion à 0,6077 ms.
Le paquet AMD compile et l’essai sur Radeon reste à faire.
[Qualification sur deux paires](../../../../build/lecteur-zml/triton-rife/chaine-grille-onnx.jsonl)

### Profil des noyaux avec un nouvel encodage

Le profil Nsight Systems capture douze rejeux des 64 noyaux exécutés
lorsque seul B est réencodé. Le graphe résident contient l'encodage B
et la sortie mouvement, comme la borne de 0,6077 ms. Le script recolle
les événements au plan par identifiant de nœud, symbole et grille CUDA.
Il mesure l'union des durées pour tenir compte des recouvrements
d'horodatage.

| Étape | Médiane du profil | Borne Winograd et fusion | Rendement |
|---|---:|---:|---:|
| Encodeur B | 0,239 ms | 0,04219 ms | 17,7 % |
| B0 | 0,363 ms | 0,07323 ms | 20,2 % |
| B1 | 0,248 ms | 0,03617 ms | 14,6 % |
| B2 | 0,550 ms | 0,08741 ms | 15,9 % |
| B3 | 1,377 ms | 0,17685 ms | 12,8 % |
| B4 | 2,407 ms | 0,19187 ms | 8,0 % |
| Graphe | 5,198 ms | 0,6077 ms | 11,7 % |

Les intervalles entre noyaux pèsent **0,001986 ms**, soit **0,038 %**
du temps tracé. La première convolution B4 prend **1,811 ms**, dont les
warps calculés dans chaque tuile. La colle B3 prend **0,703 ms** et ses
huit résidus **0,449 ms**. B4 première convolution et B3 colle expliquent
ensemble environ 2,51 ms. Ces mesures ciblent les noyaux par rapport
aux rejeux non profilés de 5,595–5,612 ms.
[Trace groupée](../../../../build/lecteur-zml/triton-rife/chaine-nsys-etapes.json) · [Bornes par étape](../../../../build/lecteur-zml/triton-rife/chaine-nsys-borne.tsv)

```sh
nsys profile --trace=cuda --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi \
    --capture-range-end=stop --cuda-graph-trace=node --output "$d/chaine-nsys" \
    python tools/bench/kernel_portable/triton_rife/bench_chain.py tracer "$d/chaine-sm89" "$d/reference.npz"
nsys export --type=sqlite --output "$d/chaine-nsys.sqlite" "$d/chaine-nsys.nsys-rep"
python tools/bench/kernel_portable/triton_rife/profil_chain.py "$d/chaine-sm89" "$d/chaine-nsys.sqlite"
```

### Matérialisation de l'entrée D1 en 28 canaux

La première convolution du bloc B4 utilise plusieurs fois les mêmes
pixels déformés quand leurs positions se recouvrent dans les halos.
Un passage Triton prépare chaque position une seule fois dans un tampon
HWC28 FP16. Il applique les mêmes warps avec la grille ONNX, puis range
le temps, les attributs et le flot. La convolution lit le tampon avec
les mêmes poids et le même ordre de sommes par tranches K16.
À 1920×1088, la préparation passe de 3 227 749 positions lues avec
répétitions à 2 088 960. Le nouveau tampon occupe 116 981 760 octets.

Le paquet de banc compte 30 noyaux et 69 lancements. Les deux nouveaux
noyaux remplacent l'ancien `b4_first` et prennent 64 et 48 registres sur
SM89, contre 168 pour le noyau fusionné. Les binaires `gfx1152` occupent
73 et 45 VGPR, avec zéro octet de mémoire privée. Le contrôle CPU sur
les tuiles partielles donne trois codes différents sur 21 504 et une
erreur absolue maximale de 0,000061.

Sur les deux mêmes paires 1080p de référence, les **37 601 280 valeurs
FP16** vérifiées sont identiques au plan ONNX avec warp intégré.
Ce total couvre l'activation de la convolution, le flot et le masque.
Le graphe résident avec un nouvel encodage garde le même périmètre.

| Périmètre | Warp intégré | Entrée HWC28 |
|---|---:|---:|
| Première convolution et warp | 1,900–1,921 ms | 0,911–0,926 ms |
| Graphe avec un nouvel encodage | 5,573–5,617 ms | 4,633–4,690 ms |
| Graphe, p95 | 5,619–5,661 ms | 4,687–4,765 ms |
| Rendement du graphe face à la borne de 0,6077 ms | 10,82–10,90 % | 12,96–13,12 % |

[Comparaison ABBA sur deux paires](../../../../build/lecteur-zml/triton-rife/d1-hwc28-abba.jsonl)

```sh
python tools/bench/kernel_portable/triton_rife/bench_d1_packed.py assembler \
    "$d/chaine-sm89" "$d/d1-hwc28-sm89"
python tools/bench/kernel_portable/triton_rife/bench_d1_packed.py mesurer \
    "$d/chaine-sm89" "$d/d1-hwc28-sm89" "$d/reference.npz"
python tools/bench/kernel_portable/triton_rife/bench_d1_packed.py lecteur \
    "$d/d1-hwc28-sm89" "$d/lecteur-hwc28-sm89"
```

La dernière commande produit une copie avec l'en-tête du lecteur et met
à jour le manifeste. Les binaires GPU et leurs poids restent identiques
aux octets utilisés par le banc.

### Partage de l'activation entre les 64 sorties des résidus D2

Dans les huit résidus du bloc B3, chaque groupe traite 32 positions et
les 64 sorties. Le plan précédent lance deux groupes de 32 sorties sur
les mêmes positions. Les prises, les tranches K32, les poids et
l'épilogue FP32 restent les mêmes. Ce changement retire 298,5 Mo de
requêtes logiques d'activation répétées sur huit résidus.
Le binaire SM89 passe de 52 à 64 registres, et le binaire `gfx1152`
de 66 à 84 VGPR. Les deux compilent sans débordement.

L'ABBA prend comme témoin le plan qui inclut la matérialisation HWC28
de D1 et la colle D2 sur des carrés de 2×2. Sur les deux paires 1080p,
les **54 312 960 valeurs FP16** contrôlées sont identiques, soit les
huit activations résiduelles, le flot et le masque. Pour mesurer les
résidus seuls, le banc inclut la seconde descente commune, qui restaure
leur entrée à chaque rejeu.

| Périmètre | N32, témoin | N64 |
|---|---:|---:|
| Seconde descente et huit résidus D2 | 0,494–0,507 ms | 0,428–0,447 ms |
| Graphe avec un nouvel encodage | 4,516–4,528 ms | 4,419–4,473 ms |
| Graphe, p95 | 4,560–4,590 ms | 4,460–4,550 ms |
| Rendement du graphe face à la borne de 0,6077 ms | 13,42–13,46 % | 13,59–13,75 % |

Le plan conserve son en-tête lecteur. La préparation change seulement
le binaire `b3_residual`, sa géométrie de lancement et les sommes
de contrôle. L'exécution Radeon reste à qualifier.
[ABBA des résidus C64](../../../../build/lecteur-zml/triton-rife/residus-c64-abba.jsonl)

Dans Kirari à ×8 sous Wayland, la médiane du rôle interpolation passe de
4,79–4,84 à 4,61–4,64 ms. Les 377 images exportées sont identiques bit à
bit. [Lecture](../../../../build/lecteur-zml/triton-rife/lecture-residus.log)

```sh
python tools/bench/kernel_portable/triton_rife/bench_residual_c64.py assembler \
    "$d/d1-d2-sm89" "$d/residus-n64-sm89"
python tools/bench/kernel_portable/triton_rife/bench_residual_c64.py mesurer \
    "$d/d1-d2-sm89" "$d/residus-n64-sm89" "$d/reference.npz"
```

Dans Kirari, on a vérifié séparément la reprise des encodages sur le
paquet expérimental en coordonnées pixel. Sur la même source 1080p à ×8,
elle fait passer la médiane de 5,81–5,82 à 5,45–5,46 ms, avec un seul
nouvel encodage sur 93 passes et deux réemplois sur 180 passes dans chaque
rejeu. Les 377 images exportées sont bit à bit identiques.
[Reprise des encodages](../../../../build/lecteur-zml/triton-rife/reprise-lecteur.log)

Le lecteur principal charge le paquet qualifié à grille ONNX et applique la
même reprise. En ABBA à ×8, sur une source 1080p à 23,976 i/s et sans SPAN,
Triton prend 5,88–5,89 ms de médiane pour le rôle interpolation, contre
2,83–2,85 ms en CUDA natif direct. La cadence d'images nouvelles soumises
atteint 159,40–162,23 i/s en Triton et 162,50–162,62 i/s en CUDA. Le PSNR
minimal des 377 images alignées est de 60,24 dB. Cette comparaison avec
composition se lit séparément du rendement du graphe GPU.
[Lecture et exports](../../../../build/lecteur-zml/triton-rife/lecture-complete.log)

Nsight Systems a mesuré douze rejeux à un nouvel encodage. Les 64 noyaux
occupent environ 5,197 ms et leurs intervalles totalisent 1,99 µs, soit
0,038 % du temps du graphe. Le bloc D2 prend 1,377 ms, dont 0,703 ms
pour sa colle. La première convolution avec recalage du bloc D1 prend
1,811 ms à elle seule. Ces deux groupes concentrent environ 3,19 ms.
[Profil par étage](../../../../build/lecteur-zml/triton-rife/chaine-nsys-etapes.json)

### D1 matérialisé et prises D2 partagées

D1 calcule le recalage une seule fois par pixel et écrit 28 canaux HWC
dans un tampon de 116 981 760 octets. La convolution suivante garde le
même ordre d'accumulation. Les deux étapes passent de 1,90–1,92 à
0,91–0,93 ms, avec une activation D1 identique sur les deux paires.
D2 partage les quatre prises d'une tête entre les pixels d'un carré de
2×2, tout en conservant la grille ONNX et les arrondis FP16.

Avec les deux changements, les médianes du graphe avec un encodeur B
passent de 5,571–5,587 à 4,537–4,576 ms. Le rendement face à la même
borne de 0,6077 ms passe de 10,88–10,91 % à 13,28–13,40 %. L'entrée D2,
le flot et le masque sont identiques bit à bit sur les deux paires.
[Mesures appariées](../../../../build/lecteur-zml/triton-rife/d1-d2-rapport.log)

Dans Kirari à ×8 sous Wayland, la médiane du rôle interpolation passe de
5,83–5,84 à 4,76–4,81 ms. CUDA natif donne 2,83–2,85 ms dans la même
série. Les 377 images des deux variantes Triton sont identiques bit à
bit. [Lecture](../../../../build/lecteur-zml/triton-rife/lecture-d1-d2.log)

Pour reconstruire les deux variantes d'architecture, passer `--grille-onnx
--d2-quad` à l'assembleur du graphe, puis produire le paquet HWC28 avec
`bench_d1_packed.py assembler` et le convertir au format lecteur avec
`bench_d1_packed.py lecteur`. Le paquet lecteur garde le même contrat de
tenseurs FP16 et lance 30 noyaux en 69 appels.

Sur SM89, passer de 16 à 32 carrés par groupe (`--d2-tile 32`) ramène
la colle D2 de 0,677–0,684 à 0,640–0,643 ms dans les passages appariés.
Avec les résidus C64, le graphe avec un nouvel encodage prend
4,381–4,431 ms, soit 13,72–13,87 % de la borne de 0,6077 ms.
Dans le lecteur, la médiane passe de 4,61–4,63 à 4,57–4,58 ms et les 377
images exportées restent identiques. La variante 32 compile aussi pour
`gfx1152`. Ce paquet conserve la tuile 16 dans le lecteur local en
attendant une mesure sur Radeon.
[ABBA RTX](../../../../build/lecteur-zml/triton-rife/d2-quad/tuile-32.log)
· [Lecture](../../../../build/lecteur-zml/triton-rife/lecture-tuile32.log)

### Tampon D1 réutilisé par bande

D1 produit et consomme huit bandes de 136 lignes successivement. Le même
tampon HWC28 de 14 730 240 octets reçoit chaque bande et sa ligne de halo.
Le tampon intégral prenait 116 981 760 octets. Le modèle, les poids, les
prises et l'ordre des accumulations restent identiques.

| Périmètre RTX 4070 Ti, médianes ABBA | HWC28 intégral | HWC28 par bandes |
|---|---:|---:|
| Recalage et première convolution D1 | 0,909–0,948 ms | 0,646–0,664 ms |
| Graphe mouvement avec un nouvel encodage | 4,377–4,389 ms | 4,106–4,169 ms |
| Graphe, p95 | 4,428–4,539 ms | 4,146–4,223 ms |
| Rendement face à la borne de 0,6077 ms | 13,85–13,88 % | 14,58–14,80 % |

La première activation D1, le flot et le masque sont identiques sur les
deux paires, soit 37 601 280 codes FP16 vérifiés. CUDA natif direct atteint
23,33 % de la même borne (2,6048 ms à un nouvel encodage). Les deux noyaux
compilent hors ligne pour `sm89` et `gfx1152`. La latence et la précision
de cette variante sur Radeon restent à mesurer.
[ABBA des bandes](../../../../build/lecteur-zml/triton-rife/d1-bandes-abba.jsonl)

En lecture Wayland à ×8, le rôle interpolation passe de 4,47–4,56 à
4,26 ms de médiane. Le p95 passe de 5,31–5,62 à 4,73–4,85 ms et les
377 images exportées restent identiques bit à bit. Le lecteur local
active ce paquet sur SM89.
[Lecture et export](../../../../build/lecteur-zml/triton-rife/lecture-bandes.log)

### D2 réparti et résidus B0 à B2 par paires

Le nouveau profil Nsight du plan par bandes suit 79 lancements par rejeu.
La colle D2 représente 0,601 ms et le recalage D1 0,423 ms en médiane.
Les intervalles entre noyaux totalisent 0,0028 ms. La colle conserve le
partage des prises Resize sur des carrés de 2×2. Trois groupes GPU
traitent les deux images et les attributs de sortie indépendamment.
À 32 carrés par groupe, SM89 passe de 249 à 40 registres par fil et de
4 à 1 Kio de mémoire partagée. La colle seule passe autour de
0,643 ms à 0,433–0,445 ms et les deux paires de capture conservent tous
les codes FP16 de l'entrée D2, du flot et du masque. Les tuiles de 64 et
128 carrés donnaient des temps de graphe comparables à celle de 32.
[Trace Nsight](../../../../build/lecteur-zml/triton-rife/profil-bandes.ZFRoPT/etapes.json)
· [ABBA D2](../../../../build/lecteur-zml/triton-rife/d2-partage.eyPtKh/abba-32.log)

Pour reconstruire la colle, passer `--grille-onnx --d2-quad --d2-tile 32
--d2-partition` à `bench_chain.py assembler`, puis appliquer la préparation
des bandes et les substitutions de résidus. La combinaison à un nouvel
encodage prend 3,676–3,693 ms, soit **16,45–16,53 %** de la borne commune
de 0,6077 ms. CUDA atteint **23,33 %** à 2,6048 ms au banc de référence.
Le RGB recalé donne 83,06–88,97 dB face à ONNX Runtime.
[Rejeu du paquet combiné](../../../../build/lecteur-zml/triton-rife/d2-partition-paires-rejeu.jsonl)

En lecture à ×8, la médiane d'interpolation passe de 4,29 à
3,79–3,82 ms et le p95 de 4,75–4,85 à 4,12–4,17 ms. CUDA atteint
2,84–2,85 ms dans la même série. Sur 377 images, le PSNR minimal vaut
84,14 dB face au Triton précédent et 60,26 dB face à CUDA. Le paquet
combiné est actif sur SM89. Le paquet gfx1152 a été vérifié hors ligne.
[Lecture et exports](../../../../build/lecteur-zml/triton-rife/lecture-d2-partition-paires.log)

Sur les paquets combinés, Nsight situe le recalage D1 à 0,432 ms en
4.25 et 0,429 ms en 4.22 Lite. Les huit résidus fins D2 et D1 cumulent
respectivement environ 0,773 et 0,785 ms. La colle D2 représente
0,385 ms en 4.25 et 0,381 ms en Lite. Ces médianes des noyaux profilés
sont distinctes des rejeux non instrumentés.
[Profil 4.25](../../../../build/lecteur-zml/triton-rife/profil-combine.ClXP8d/complet.json)
· [Profil Lite](../../../../build/lecteur-zml/triton-rife/profil-combine.ClXP8d/lite.json)

`bench_residual_pairs.py assembler --fins d2` partage les colonnes
centrales du halo entre deux pixels et conserve les 64 sorties dans
chaque groupe. Le banc isole les huit résidus en rejouant leur seconde
convolution d'entrée avant chaque série. En 4.25, le groupe passe de
0,441–0,456 à 0,359–0,369 ms. L'essai à deux blocs a mesuré, avec le
même périmètre, 0,416–0,430 ms avant et 0,472–0,479 ms après pour C32.
La variante C64 seule compile en SM89 et gfx1152 et garde les poids,
les tampons et les 83 ou 71 lancements des paquets précédents.
[Comparaison par étage](../../../../build/lecteur-zml/triton-rife/residus-fins.IvDOcA/abba-etapes.jsonl)

Les paquets RTX sélectionnent C64 par paires dans les deux modèles.
Avec un nouvel encodage, 4.25 mesure 3,615–3,636 ms (16,71–16,81 % de
0,6077 ms) et Lite 3,597–3,625 ms (17,35–17,48 % de 0,6288 ms).
Sous Wayland ×8, 4.25 passe de 3,78–3,81 à 3,70–3,71 ms en médiane
et de 4,27–4,29 à 4,33–4,34 ms au p95. Lite passe de 3,73 à
3,65–3,66 ms en médiane et de 4,03–4,23 à 4,00–4,14 ms au p95.
Les 377 images exportées par modèle atteignent au pire 81,73 dB
en 4.25 et 91,40 dB en Lite face au plan Triton précédent.
[ABBA 4.25](../../../../build/lecteur-zml/triton-rife/c64-fins-complet-abba.jsonl)
· [ABBA Lite](../../../../build/lecteur-zml/triton-rife/c64-fins-lite-abba.jsonl)
· [Lecture 4.25](../../../../build/lecteur-zml/triton-rife/lecture-c64-fins-complet.log)
· [Lecture Lite](../../../../build/lecteur-zml/triton-rife/lecture-c64-fins-lite.log)

La même répartition du recalage dans les bandes D1 conserve le flot,
le masque et l'activation bit à bit, mais porte le couple recalage et
convolution de 0,664–0,672 à 0,846–0,859 ms. Le prototype D1 reste au banc.
[ABBA D1](../../../../build/lecteur-zml/triton-rife/d1-partage.qJgJBA/abba.log)

```sh
python tools/bench/kernel_portable/triton_rife/bench_d1_stripes.py assembler \
    "$d/d1-bandes-sm89" --arch sm89
python tools/bench/kernel_portable/triton_rife/bench_d1_stripes.py mesurer \
    "$d/mouvement-1080-tuile32-sm89" "$d/d1-bandes-sm89" "$d/reference.npz"
python tools/bench/kernel_portable/triton_rife/bench_d1_stripes.py lecteur \
    "$d/mouvement-1080-tuile32-sm89" "$d/d1-bandes-sm89" "$d/lecteur-bandes-sm89"
```

### RIFE 4.22 lite

Le graphe Lite utilise trois IFBlocks aux échelles 8, 4 et 2, puis un
bloc terminal à pleine résolution. Le paquet reprend l'encodeur, la colle
D2 par carrés, les résidus C64 et le tampon D1 par bandes. Les poids
proviennent du modèle Lite de Kirari. Le plan `rife-lite-triton-motion-v1`
déclare 25 noyaux et 71 lancements, une entrée FP16 de onze plans et les
sorties `/Add_5_output_0` et `/Sigmoid_output_0` en 1920×1088.

L'interpréteur CPU a vérifié les deux colles, le flot avant D1 et les
bandes déformées face aux activations ONNX du même état en 64×64. Les
écarts RMS restent sous 5,24×10⁻⁵ pour les activations
et 2,45×10⁻⁶ pixel pour le flot avant D1. Le contrôle des fichiers du
paquet couvre l'encodeur, les descentes, les résidus et les têtes.

Sur deux paires 1080p de la RTX 4070 Ti, le jeu de tests du graphe donne
82,71–87,67 dB de PSNR sur le RGB reconstruit par rapport à ONNX Runtime.
Le flot s'écarte de 0,000089–0,000099 pixel RMS et le masque de
0,000370–0,000405 RMS. Avec un nouvel encodage, la médiane est de
4,122–4,160 ms et le p95 de 4,219–4,238 ms. Triton atteint 15,11–15,25 %
du plafond estimé de 0,6288 ms avec fusion et Winograd. CUDA natif direct
atteint 24,93 % sur le même périmètre, à 2,5219 ms. Le paquet `gfx1152`
compile hors ligne. Son exécution reste à vérifier sur Radeon.
[Rejeu GPU](../../../../build/lecteur-zml/triton-rife/lite-rapport.jsonl)

Dans Kirari à ×8 sous Wayland, le rôle interpolation prend 4,26–4,27 ms
en Triton et 2,67–2,73 ms en CUDA direct. Les deux chaînes soumettent
environ 162 images neuves par seconde. Le PSNR minimal des 377 images
exportées et alignées est de 63,55 dB entre les deux moteurs. Le paquet
Lite est actif dans le lecteur local.
[Lecture et exports](../../../../build/lecteur-zml/triton-rife/lecture-422-lite.log)

Le lecteur NVIDIA combine maintenant `bench_lite.py --d2-partition`
avec les résidus par paires de B0 et B1. Le rejeu à un nouvel encodage
prend **3,664–3,674 ms**, soit **17,11–17,16 %** de la borne commune de
0,6288 ms. Le RGB recalé atteint 82,65–87,66 dB face à ONNX Runtime.
Dans la série Wayland ×8, la médiane passe de 4,20–4,23 à
3,73–3,74 ms, avec CUDA à 2,68–2,71 ms. Les 377 images exportées
atteignent au pire 84,97 dB face au Triton précédent et 63,57 dB
face à CUDA. Le paquet combiné Radeon compile hors ligne.
[Rejeu du paquet combiné](../../../../build/lecteur-zml/triton-rife/lite-partition-paires-rejeu.jsonl)
· [Lecture et exports](../../../../build/lecteur-zml/triton-rife/lecture-lite-partition-paires.log)

```sh
python tools/bench/kernel_portable/triton_rife/bench_lite.py \
    "$d/lecteur-lite-sm89" --arch sm89 --onnx "$original_lite" --mouvement "$mouvement_lite"
python tools/bench/kernel_portable/triton_rife/bench_chain.py reference \
    "$mouvement_lite" "$video" "$d/reference-lite.npz"
python tools/bench/kernel_portable/triton_rife/bench_chain.py mesurer \
    "$d/lecteur-lite-sm89" "$d/reference-lite.npz"
```

### Pixels voisins dans les résidus B0, B1 et B2 de RIFE 4.25

Une seule convolution Triton couvre C192, C128 et C96. Chaque CTA calcule
16 paires de pixels et 32 canaux de sortie. Pour chaque ligne de filtre
et tranche K, la paire charge quatre pixels au lieu de six. Les deux
pixels centraux et les fragments de poids sont réemployés. Le noyau
accumule en FP32 et garde le biais saturé et arrondi en FP16, l'addition
du skip en FP32 et la pente PReLU par canal. L'ordre de sommation varie
avec le parcours des trois prises horizontales dans chaque tranche K.

Les binaires SM89 et gfx1152 contiennent les instructions matricielles
FP16 à sommes FP32, sans mémoire privée. La mémoire partagée passe de
4 à 10 Kio par CTA. Sur SM89, les registres passent de 48 à 64 en B0,
de 48 à 54 en B1 et de 60 à 48 en B2.

| Graphe mouvement sur RTX 4070 Ti | Direct, bandes D1 | Résidus par paires |
|---|---:|---:|
| Un nouvel encodage B, médianes des deux scènes | 4,101–4,126 ms | 3,907–3,919 ms |
| Un nouvel encodage B, p95 des quatre passages | 4,183–4,708 ms | 3,924–3,979 ms |
| Deux encodages repris, médianes des deux scènes | 3,880–3,894 ms | 3,658–3,663 ms |
| Rendement Winograd et fusion avec un nouvel encodage B | 14,73–14,82 % | 15,51–15,55 % |

Le calcul du rendement utilise la borne de 0,6077 ms pour le graphe
mouvement avec un nouvel encodage. CUDA natif direct atteint 23,33 %
sur ce périmètre au dernier comparatif cité. Sur deux scènes, le
RGB recalé par le flot et le masque candidats atteint 83,06–88,97 dB
de PSNR face à ONNX Runtime et 83,22–89,16 dB face au direct Triton.
L'écart RMS du flot est au plus de 0,000090 pixel face à ONNX Runtime
et de 0,000088 pixel face au direct Triton. Pour le masque, ces valeurs
sont de 0,000526 et 0,000453. L'écart absolu du RGB reste inférieur
à 0,000977 sur les deux comparaisons.
[ABBA et qualité](../../../../build/lecteur-zml/triton-rife/residus-paires-b012-abba.jsonl)

```sh
python tools/bench/kernel_portable/triton_rife/bench_residual_pairs.py assembler \
    "$plan_bandes" "$plan_paires"
python tools/bench/kernel_portable/triton_rife/bench_residual_pairs.py mesurer \
    "$plan_bandes" "$plan_paires" "$capture1" "$capture2"
```

Le paquet candidat conserve les 83 appels, les poids et la géométrie
du plan par bandes. Trois modules remplacent les 24 appels résiduels
de B0 à B2. La combinaison avec D2 partition 32 compile sur les deux
cibles. Les mesures ci-dessus isolent les résidus par paires.

### Résidus par paires dans RIFE 4.22 Lite

Le même préparateur reconnaît le plan mouvement Lite et remplace les
huit résidus C192 de B0 et les huit résidus C128 de B1, aux échelles
8 et 4. Il conserve les résidus C64 de B2. La comparaison cible le flot
`/Add_5_output_0`, le masque et le RGB recalé.

L'option `--d2-partition32` remplace aussi la colle `b2_entry` par sa
variante partitionnée avec `LITE=True`, une tuile de 32 et trois
groupes. Le plan conserve 25 modules et 71 appels. Les variantes
résidus seuls et résidus avec D2 compilent pour SM89 et gfx1152, avec
leurs manifestes SHA-256 vérifiés. Sur un cas synthétique Lite
32×48, l'interpréteur CPU rend les 12 288 codes de la colle identiques
entre D2 partitionné et D2 direct.

```sh
python tools/bench/kernel_portable/triton_rife/bench_residual_pairs.py assembler \
    "$plan_lite" "$plan_lite_paires"
python tools/bench/kernel_portable/triton_rife/bench_residual_pairs.py assembler \
    "$plan_lite" "$plan_lite_combine" --d2-partition32
python tools/bench/kernel_portable/triton_rife/bench_residual_pairs.py mesurer \
    "$plan_lite" "$plan_lite_paires" "$capture_lite1" "$capture_lite2"
```

Sur RTX 4070 Ti, avec D2 d'origine et un nouvel encodage B, les deux
médianes appariées passent de 4,10529 à 3,86621 ms et de 4,12870 à
3,89151 ms. Le gain est de 237 à 239 µs. Le p95 des quatre passages va
de 4,150–4,199 à 3,904–4,007 ms. Le rendement face à la borne
Winograd et fusion de 0,6288 ms passe de 15,23–15,32 à 16,16–16,26 %.
Le CUDA direct publié atteint 24,93 % sur ce périmètre. En réutilisant
les deux encodages, les deux médianes passent de 3,86709 à 3,61678 ms
et de 3,90059 à 3,62259 ms.

Sur les mêmes scènes, le RGB recalé atteint 82,65–87,66 dB de PSNR face
à ONNX Runtime et 82,92–87,75 dB face au direct Triton. L'écart RMS du
flot est au plus de 0,000098 pixel face à ONNX Runtime et de 0,000085
pixel face au direct. Pour le masque, les deux valeurs sont de
0,000409 et 0,000393. Ces mesures isolent les résidus par paires.
[ABBA Lite et qualité](../../../../build/lecteur-zml/triton-rife/lite-residus-paires-abba.jsonl)

### Partage des prises dans le recalage D1

Les groupes de 2×2 à ancre impaire partagent les quatre prises de
l'agrandissement du masque et des huit attributs. Le recalage des couleurs
et caractéristiques conserve ses coordonnées et le même tampon HWC28 par
bande. Les 155 335 680 codes des bandes, de l'activation terminale, du flot
et du masque sont identiques sur deux paires 1080p de RIFE 4.25.

Les demandes logiques de ces neuf canaux baissent de 151,37 à 38,19 Mo
par passe. Sur SM89, les sites `ld.global` dans le PTX passent de 71 à
47, ceux de `st.global` de 2 à 7 et les sites de barrière de 2 à 4.
Les registres passent de 64 à 56, et les VGPR de 73 à 62 sur `gfx1152`.

| Périmètre, médianes ABBA | Bandes directes | Prises partagées |
|---|---:|---:|
| Recalage et première convolution D1 | 0,659–0,730 ms | 0,795–0,808 ms |
| Graphe mouvement avec un nouvel encodage | 3,597–3,646 ms | 3,748–3,782 ms |
| Rendement face à la borne de 0,6077 ms | 16,67–16,89 % | 16,07–16,22 % |

Le lecteur conserve le recalage direct. Les paquets expérimentaux
compilent pour SM89 et `gfx1152` sur RIFE 4.25 et 4.22 Lite. Le lot ABBA
couvre RIFE 4.25 sur la RTX 4070 Ti. CUDA natif atteint 23,33 % de la même
borne (2,6048 ms à un nouvel encodage).
[ABBA et contrôle FP16](../../../../build/lecteur-zml/triton-rife/d1-quad-abba.jsonl)
