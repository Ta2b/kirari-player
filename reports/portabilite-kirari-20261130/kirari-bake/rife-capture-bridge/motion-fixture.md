# Entrées et oracle mouvement RIFE 4.25

| Appel | Images archivées | PTS source (ms) | Instant |
|---|---|---|---:|
| `both` | A, C | 751, 834 | 0,50 |
| `times` | A, C | 751, 834 | 0,75 |
| `next` | C, B | 834, 792 | 0,50 |

Les trois entrées sont des tenseurs FP16 little-endian en 11 × 1088 × 1920. La fenêtre active commence à la ligne 4 et occupe 1920 × 1080 pixels. `both` retrouve exactement les octets de la fixture historique. `times` conserve tous ces octets sauf la valeur FP16 à l'élément 0 du plan 6. Les trois premiers plans de `next` reprennent exactement C, la deuxième image de l'appel précédent. L'ordre C→B est synthétique et sert au test de réutilisation, indépendamment de l'ordre des PTS du triplet.

L'oracle exécute le graphe ONNX complet de RIFE 4.25 avec les poids d'origine promus en FP32, via `CPUExecutionProvider`. Il expose le flot de quatre canaux et le masque d'un canal aux frontières `/Add_7_output_0` et `/Sigmoid_output_0`, comme l'oracle physique historique. Il diffuse l'instant scalaire sur le plan 6 attendu par ONNX. Les reçus `inputs.json` et `oracles.json` contiennent les empreintes des fichiers, le modèle, les images du triplet et les versions utilisées.

```bash
py="$HOME/.local/share/kirari-modelopt/venv/bin/python"
fixture=reports/portabilite-kirari-20261130/kirari-bake/rife-capture-bridge/motion-fixture.py
"$py" -B "$fixture" prepare --threads 4
"$py" -B "$fixture" compare /chemin/aux/sorties --out /chemin/aux/sorties/residuals.json
```

Le dossier par défaut est `build/kirari-bake/rife-motion-fixture`. Le comparateur lit les cinq paires de sorties `{both,times,next,times_cold,next_cold}.{flow,mask}.f16`. La comparaison cache contre recalcul est bit à bit. Le rapport donne aussi les résidus de chaque appel contre ONNX sur les tenseurs complets et la fenêtre active, ainsi que l'erreur de déplacement par image en pixels. Le code de sortie échoue sur une différence cache contre recalcul, une taille invalide, une valeur non finie ou un masque hors de [0, 1]. Les écarts à ONNX sont des mesures descriptives.
