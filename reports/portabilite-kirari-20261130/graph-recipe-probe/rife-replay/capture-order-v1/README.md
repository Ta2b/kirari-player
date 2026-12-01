# Rejeu RIFE 4.25 dérivé des captures CUDA

Le générateur repart des six captures CUDA brutes RC115. Il vérifie leurs empreintes, celles du module, les symboles, les arêtes, l’ordre topologique et l’égalité avec l’inventaire. Il dérive ensuite trois tableaux d’opérations C++ des intervalles classifiés. Le moteur privé utilise ces tableaux pour dimensionner le Recorder et ajouter les opérations dans l’ordre capturé.

| Encodage | Captures | Dispatchs Vulkan | Copies Vulkan |
|---|---|---:|---:|
| Both | 0, 1, 2 | 126 | 0 |
| None | 4 | 117 | 0 |
| Second | 5, 6 | 122 | 1 |

Les plans TensorRT opaques sont repérés dans le reçu. Chaque intervalle opaque désigne un morceau ONNX avec un programme Vulkan B2 déjà implémenté et authentifié. La recette de lowering décompose les fusions hybrides explicites et adapte le cast et la rotation de vues aux liaisons Vulkan. Les six artefacts de remplacement sont vérifiés en préparation. Le moteur vérifie aussi le nom et l’index du nœud, le shader, la grille, le sous-groupe et le nombre de liaisons de chaque dispatch chargé avant de composer un nouvel enregistrement.

Les six captures commencent en B0 et couvrent 1920 × 1088 avec sortie flot et masque. La reprise en B2 après réutilisation de Y0/Y1 passe par le traitement segmenté. La sonde vérifie que cette reprise conserve sa sortie sans soumettre de nouvel enregistrement composé. Les autres formes et sorties gardent le chemin segmenté.

```bash
d=reports/portabilite-kirari-20261130/graph-recipe-probe/rife-replay/capture-order-v1
w=build/chantier-nvidia/graph-recipe-probe/rife-capture-order-v3
py=/home/ta2b/.local/share/kirari-modelopt/venv/bin/python
export OPENBLAS_NUM_THREADS=1

"$py" -B "$d/test_generate.py" -v
# Préparer une seule fois dans un nouveau dossier de travail.
"$py" -B "$d/generate.py" --out "$w" --build
"$py" -B "$d/prepare_validation.py" --work "$w"

# Sous réservation du GPU, vérifier les sorties Stress et Nia et la reprise segmentée.
timeout 150s "$w/rife-capture-probe" '[.rife-replay-private]'
```

Cinq tests CPU passent. Le module privé compile et se relie sous les drapeaux Release de RC115, avec les mêmes symboles exportés que le témoin. La sonde de qualité est compilée et détectée par Catch2. Le lecteur privé est disponible dans `reader-bin/kirari` et les empreintes des binaires dans `generation.json` et `validation.json`. La parité GPU et la cadence restent à mesurer.
## Validation RTX et exécution dans le lecteur

La sonde GPU a passé **134 assertions** sur Stress et Nia. Les captures Both, Second et None donnent les sorties attendues. La reprise en B2 a bien été routée vers le chemin segmenté sur chacun des deux cas, avec un refus de capture prévu par cas et les mêmes sorties. Dans un passage réel SPAN Vulkan optimisé + RIFE ×4 HDR, **57 passes générées** ont tourné sans refus (24 Both, 27 Second, six None), avec « Afficher les FPS ». [Sonde RTX](../../../../../build/chantier-nvidia/graph-recipe-probe/rife-capture-order-v3/gpu-v1/parity.log) · [Lecture RIFE généré](../../../../../build/chantier-nvidia/graph-recipe-probe/rife-capture-order-v3/reader-x4-smoke-v1/summary.json)

Le [module combiné](../../link_span_player.py) charge également le SPAN généré, 177 dispatchs de calcul et deux conversions NCHW FP16 aux frontières. La lecture a attesté le marqueur SPAN intégral, 11 passes SPAN et deux passes `Both` générées RIFE sans refus. Le passage échoue aux contrôles de présentation et de fenêtre média avec **3 instants confirmés sur 576** entre 220 et 226 s. La médiane SPAN est **899,44 ms** et la médiane des deux passes RIFE **28,18 ms**. Le calcul scalaire du SPAN sert de référence pour valider la génération. Il faut remplacer ce calcul par les noyaux optimisés avant un nouveau comparatif de lecture. [Lecture des deux graphes](../../../../../build/chantier-nvidia/graph-recipe-probe/player-capture-complete-v1/reader-x4-v1/summary.json)
