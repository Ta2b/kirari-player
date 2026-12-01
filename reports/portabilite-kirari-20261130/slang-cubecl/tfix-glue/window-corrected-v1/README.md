# Vraie fenêtre TemporalFix S1 Vulkan, trois corrections privées

Ce nouvel assemblage laisse le prototype historique `window-vulkan` intact. Les 92 cas de colle
GPU ont passé toutes les gardes originales : pyramide ratios hôte 8/8, blocs flot FP16 matérialisé
36/36, confiance/mélange RNE 48/48, tous bit-exacts. Les trois reçus sont authentifiés par le
wrapper avant tout GPU, et huit SPIR-V sont copiés **byte-identiques** des prototypes verts.

Adaptation minimale de la pyramide à `Recorder` : conserver binding2 Shape, ajouter les six
bits ratios aux huit mots historiques, offset32, ArrayStride4. Même buffer, aucun nouveau
descripteur, 14 mots host calculés en binary64 puis FP32. Shader neuf validé `spirv-val`, zéro
OpFDiv dans cette étape, 21 opérations FP restantes toutes NoContraction. Les ratios réels
960×540 sont contrôlés dans le log du programme et par NumPy indépendant.

Pour X1 et X2, `tfix_flow` puis `tfix_glue` partagent **un même Recording et une même zone**.
`DispatchOrder::AfterPrevious` détecte le recouvrement écrit→lu/écrit et insère la barrière ;
`Recording::barriers()>0` est obligatoire avant soumission, avec trace par niveau. Aucun nouveau
tampon ni copie interstage ou soumission additionnelle, deux dispatchs supplémentaires.
Les trois shaders finaux RNE sont exactement ceux de la matrice 48/48. Les `OpFDiv` des blocs
et de la fin non modifiés restent une variable si la fenêtre réelle s'écarte de l'oracle.

Les cinq ONNX stock, poids, shapes, backend et oracles FP32 indépendants restent identiques.
CPU build/relink Release réussi ; SHA exécutable
`7a5ba3b1ab7097db2f83facef5230a961141ea17ceaebb70c9ccc2c1b95c318f`, shader pyramide
`6c5db9645f59a10b24ae30c93ccc4f2de51cf047e0da8f32712c773827ace25d`. Les deux prévols
`cpu-plan-013.json` et `cpu-plan-002.json` attestent 5 importations/abaissements, 9 modules, ratios,
SHA des deux fixtures réelles en lecture seule. Aucune exécution GPU par moi à ce stade.

`window-corrected.delta.patch` compare des sources isolées, SHA
`461fa193a02f06bf3d72c7e2b89d1130397a84ed857653593ad00e21bf0825ef`.

```sh
d="$PWD/reports/portabilite-kirari-20261130/slang-cubecl/tfix-glue/window-corrected-v1"
OPENBLAS_NUM_THREADS=1 python -B "$d/qualify.py" --first 13 --cpu-record
OPENBLAS_NUM_THREADS=1 python -B "$d/qualify.py" --first 2 --cpu-record
# Seulement après réservation exclusive RTX :
OPENBLAS_NUM_THREADS=1 python -B "$d/qualify.py" --local-authorized --first 13 --out "$d/gpu-first013-v1" &&
OPENBLAS_NUM_THREADS=1 python -B "$d/qualify.py" --local-authorized --first 2 --out "$d/gpu-first002-v1"
```

Porte conservée strictement : net 960×540 et RGB 1080p ≥52 dB, aucune valeur non finie,
deux barrières réellement enregistrées et ratios exacts, cache privé éphémère, timeout180s.
Les sorties brutes restent en RAM pour la localisation en cas rouge ; stop au premier refus.
Ne pas conclure à un débit de lecture ni promouvoir à partir de cette expérience isolée.
