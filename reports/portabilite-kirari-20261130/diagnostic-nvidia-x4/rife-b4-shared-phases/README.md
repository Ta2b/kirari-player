# RIFE 4.25 — Mutualisation des lectures de tuiles B4

La tête CUDA de sortie produit quatre phases entrelacées. La sonde réutilise le fragment d’entrée de la colonne commune aux deux phases horizontales voisines. Chaque phase conserve l’ordre de ses produits matriciels, leur accumulation FP16 et la fonction `finish_tile` de Kirari. Le témoin utilise `finish_four` dans la même unité de compilation. Cette sonde utilise le chemin qui produit le flux et le masque.

## Preuves statiques

Le vérificateur de planning retrouve les mêmes adresses et le même ordre de 256 fragments par bloc. Il compte 64 lectures `ldmatrix` par warp avant mutualisation et 48 après. Les deux variantes utilisent une grille de 15 × 68 blocs de 128 threads et 26 560 octets de mémoire partagée dynamique par bloc sur la forme 1920 × 1088.

| CUDA 13.5.37, `ptxas` SM89 | Témoin | Variante |
|---|---:|---:|
| Registres par thread | 94 | 154 |
| Pile et débordements de registres | 0 | 0 |
| `cmem[0]` en octets | 576 | 576 |

Le surcoût de 60 registres par thread et l’ordonnancement des instructions peuvent annuler l’économie de lectures. La résidence effective reste à vérifier avec la mémoire partagée applicable. La sonde est indépendante des plans TensorRT.

## Résultats RTX 4070 Ti

Le témoin et la variante reproduisent exactement les 10 444 800 mots de la capture. Compute Sanitizer relève zéro erreur pour memcheck, synccheck et initcheck et zéro danger pour racecheck. [Parité](../../../../build/kirari-bake/rife425-b4-shared-phases-v1/rtx-parity-v1/parity.log) · [Contrôles](../../../../build/kirari-bake/rife425-b4-shared-phases-v1/rtx-abba-v1)

Le contrôle de chronométrage isolé détecte deux contextes graphiques qui utilisent aussi CUDA. Trois passages exploratoires sous les mêmes verrous montrent une variation de 68 µs à plus de 900 µs sur le témoin. Les deux blocs où les répétitions de chaque bras diffèrent de moins de 5 % donnent 67,56 → 63,88 µs puis 68,41 → 68,48 µs. Le gain de 5 % ne se reproduit pas. La variante reste dans le banc expérimental. [Mesures exploratoires](../../../../build/kirari-bake/rife425-b4-shared-phases-v1/rtx-abba-v1)

## Reproduction

Depuis la racine du dépôt, compiler puis qualifier la capture CUDA originale sous les verrous de banc partagés.

```bash
report=reports/portabilite-kirari-20261130/diagnostic-nvidia-x4/rife-b4-shared-phases
out=build/kirari-bake/rife425-b4-shared-phases-v1
bash "$report/build.sh" "$PWD" "$out"
bash "$report/run_locked.sh" --local-authorized verify
bash "$report/run_locked.sh" --local-authorized memcheck
bash "$report/run_locked.sh" --local-authorized synccheck
bash "$report/run_locked.sh" --local-authorized racecheck
bash "$report/run_locked.sh" --local-authorized timing
```

Le banc authentifie la capture de `finish_conv<32,2,F16>` et exige que chaque variante reproduise les 10 444 800 mots FP16 du flux et du masque bit à bit. Le mode chronométré vérifie de nouveau la parité puis mesure quatre séquences ABBA de 64 lancements par bras, allocations et copies hors mesure. Les sorties de compilation, les sources hachées, le désassemblage et le contrôle d’adresses sont dans le dossier `out` ci-dessus.

Ce premier tri mesure des moyennes par lot. Un gain inférieur à 5 % ou instable entre les passages écarte la variante dans ce premier tri. Un gain stable justifie de mesurer la latence de la tête dans le rejeu RIFE, puis le p95 en lecture SPAN Balanced + RIFE 4.25 ×4 avec le HDR actif.
