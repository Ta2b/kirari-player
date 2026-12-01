# RIFE 4.25 — Deux fragments conservés entre phases B4

La variante C reprend la boucle séquentielle du témoin A. Elle conserve les deux fragments K16 de la dernière prise de chaque phase gauche jusqu’à la troisième prise de la phase droite suivante. Ces deux prises accèdent à la même adresse. Une seule phase accumule à la fois, avec le même ordre de produits FP16 et le même `finish_tile` qu’A. La variante B reste la fusion existante de deux phases entières.

## Compilation et vérification statique

Les trois variantes ont été recompilées ensemble avec CUDA 13.5.37 pour SM89. Leur grille est de 15 × 68 blocs de 128 threads, avec 26 560 octets de mémoire partagée dynamique par bloc. Les trois consomment 576 octets de `cmem[0]` et ont zéro octet de pile, de lecture et d’écriture de débordement.

| Variante | Registres/thread | Lectures `ldmatrix` par warp | Instructions `LDSM` / `HMMA` / `BAR` dans le SASS |
|---|---:|---:|---:|
| A, témoin séquentiel | 94 | 64 | 4 / 16 / 3 |
| B, deux phases simultanées | 154 | 48 | 12 / 64 / 5 |
| C, deux fragments conservés | 96 | 60 | 4 / 16 / 3 |

Le vérificateur de planning compare 256 fragments par bloc et retrouve la même séquence d’adresses de produits dans les trois bras. Les lectures par warp tiennent compte des boucles et des conditions. Dans le désassemblage de C, `@!P3 LDSM` à `0x1300` et le saut `0x1410` au-delà du `LDSM` à `0x1420` matérialisent les deux lectures élidées lors de chaque transition gauche-droite. `ptxas` donnait 114 registres pour un essai à deux corps distincts. La boucle unique conserve quatre `LDSM`, seize `HMMA` et trois barrières statiques comme A, avec un branchement de plus. Le gain de 6,25 % porte sur les lectures `ldmatrix`. La latence dépend aussi des sélections et du branchement.

## Qualification sur la capture CUDA originale

Sur RTX 4070 Ti, les trois variantes reproduisent exactement les 10 444 800 mots FP16 de la capture. Compute Sanitizer relève zéro erreur dans memcheck, synccheck et initcheck et zéro danger dans racecheck. Le test exploratoire sous activité du bureau donne à C un gain de 7,98 % au premier bloc A/C, puis un ralentissement lors des trois blocs suivants. Les blocs B/C changent aussi de signe. Le gain ne se reproduit pas et C reste dans le banc expérimental. [Journaux RTX](../../../../build/kirari-bake/rife425-b4-carried-fragments-v1/rtx-v2)

```bash
report=reports/portabilite-kirari-20261130/diagnostic-nvidia-x4/rife-b4-carried-fragments
out=build/kirari-bake/rife425-b4-carried-fragments-v1
bash "$report/build.sh" "$PWD" "$out"
bash "$report/run_locked.sh" --local-authorized verify
bash "$report/run_locked.sh" --local-authorized memcheck
bash "$report/run_locked.sh" --local-authorized synccheck
bash "$report/run_locked.sh" --local-authorized racecheck
bash "$report/run_locked.sh" --local-authorized initcheck
bash "$report/run_locked.sh" --local-authorized timing-ac
bash "$report/run_locked.sh" --local-authorized timing-bc
```

Le banc exige 10 444 800 mots FP16 exacts par bras. Il réutilise la fixture et les verrous existants. Chaque comparaison chronométrée relance la parité puis exécute quatre séquences ABBA avec 64 lancements par bras. Les preuves de compilation et le désassemblage sont dans `out`. La parité GPU, les sanitizers et le débit de C restent à mesurer.
