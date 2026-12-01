# GMFSS — diagnostic CPU des réductions ordonnées

Dans le splat indexé actuel, l'indexation des premières entrées, la liste de débordement et les atomiques denses ne fixent pas tous un ordre. `order_oracle.py` conserve les **mêmes** contributions, trie par destination puis par identifiant `4 × source + coin`, et compare une somme FP32 séquentielle dans l'ordre reçu, la somme FP32 canonique et un témoin FP64 indépendant. Les tests montrent une différence FP16 avec des entrées finies et des poids strictement identiques, couvrent les frontières stock 12/128 et refusent les contributions mal formées. C'est un diagnostic de non-associativité, pas une estimation de vitesse ni une qualification des vrais GPU.

```sh
cd reports/tfix-libaji033-20261130/gmfss-ordered-splat
python -B -m unittest -v test_order.py
python -B order_oracle.py capture.npz --pixels N
```

Format : `dst` int64, `key` uint64 (identifiant global unique), `weights` float32 **après** la projection et l'exponentielle, `values` float16 `[contribution, canal]`. Le dernier canal de résultat est la couverture. Pour la route dense, l'ordre fourni simule une accumulation scalaire et n'émule pas son arbre d'addition de warp : ne pas interpréter la sonde comme un replay GPU bit à bit. Le validateur n'infère rien sur GMFlow, sur l'ordre des projections ou sur le débit. Prochain test : sortir une petite zone de la vraie liste de contributions, tester les deux ordres et le témoin élevé à mêmes entrées, et seulement si cela isole le problème concevoir un challenger GPU borné, avec la garde modèle existante.
