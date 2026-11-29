# Flux NVIDIA — oracle hors ligne uniquement

Le lecteur stable ne lie ni ne charge NVOF. L'ancien prototype d'interpolation, son entraînement et la carte
de scène vivent dans la branche de développement `dev/nvof`.

Seul `nvof_dump` reste ici, comme outil de mesure indépendant du lecteur : `tools/bench/qualite/scintillement.py`
peut comparer les paires aux flux de RIFE ou à ceux de NVOF ; le rejeu des tuiles SPAN conserve aussi son
oracle historique pour comparer la méthode par pixels. Ces outils se construisent séparément, ne font pas
partie du paquet Kirari et ne peuvent activer aucun chemin de lecture.

Pour construire l'outil de comparaison sur un poste NVIDIA :

```sh
cmake -S tools/nvof_interp/nvof_dump -B build/nvof_dump -DCMAKE_BUILD_TYPE=Release
cmake --build build/nvof_dump
```
