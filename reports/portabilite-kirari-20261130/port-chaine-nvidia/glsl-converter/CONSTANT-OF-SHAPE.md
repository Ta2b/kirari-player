# ConstantOfShape pour l’import Vulkan

Le convertisseur spécialise l’entrée des trois modèles TemporalFix S1, S2 et S3 à `1×21×540×960`. Il suit les producteurs du vecteur de dimensions, lit les formes déduites par ONNX après suppression des métadonnées intermédiaires dans la copie d’inférence, puis évalue les petits calculs de forme avec le moteur de référence ONNX. Un `ConstantOfShape` dont le vecteur est entièrement résolu est remplacé par un tenseur initialisé du même nom et type. Le modèle dérivé conserve l’ordre et la sérialisation des autres nœuds, ainsi que chaque poids, et repasse le validateur ONNX complet. Une forme dépendante de données à l’exécution reste dans le graphe. [Passe de conversion](constant_of_shape.py)

Les 42 nœuds des modèles livrés sont résolus. Les constantes INT64 représentent 61 valeurs par modèle. Le seul tenseur volumineux par modèle est le masque de uns FP16 `6×1×540×960` utilisé par `GridSample`. Les valeurs sont comparées bit à bit à l’opérateur ONNX de référence avant sérialisation, soit 6 221 288 octets par modèle. Aucun dispatch GLSL de remplissage ne s’ajoute à ce profil. Les vérifications supplémentaires couvrent le zéro signé d’un scalaire, une dimension nulle, les types FP16 et INT64, une forme d’exécution conservée et un remplissage au-delà du budget.

La passe plie aussi les 13 `Equal` et les 13 `Where` de chaque force quand tous leurs opérandes sont statiques. Le résultat concorde à l’octet avec la référence ONNX. Les booléens neufs dont les consommateurs ont disparu sont écartés. Un booléen exporté en sortie du modèle reste conservé. Chaque branche d’évaluation traite au plus 64 valeurs de forme et les constantes ajoutées occupent au total 6 221 776 octets par force. Les tests de forme dynamique ont confirmé que les deux opérateurs restent présents quand une entrée dépend de valeurs fournies à l’exécution.

Les six essais CPU avec le même importateur RC11 avancent jusqu’à `OperatorUnknown : Expand`, en mode direct comme matriciel. Le premier `/Expand` de S1 étend une constante de `1×6×1×1×1` vers `1×6×1×540×960`. Dix-huit des 23 `Expand` de S1 dépendent des valeurs des images. Le premier d’entre eux est `/aligner/Expand_3`. Aucun GPU n’a été ouvert. [Reçu final et journaux](../../../../build/chantier-nvidia/upgrade-11.5-20261130/glsl-constant-of-shape-v4/receipt.json) · [Reçu de la passe ConstantOfShape seule](../../../../build/chantier-nvidia/upgrade-11.5-20261130/glsl-constant-of-shape-v1/receipt.json)

```bash
d=reports/portabilite-kirari-20261130/port-chaine-nvidia/glsl-converter
s=build/chantier-nvidia/upgrade-11.5-20261130/glsl-constant-of-shape-nouveau
py=/home/ta2b/.local/share/kirari-modelopt/venv/bin/python
OPENBLAS_NUM_THREADS=1 "$py" -B "$d/constant_of_shape.py" --out "$s"
```
