# Confiance et mélange : arrondi FP16 RNE explicite

Le premier passage `22x18-half-planar-conf-held` avait échoué : 1728 codes, SHA
`5b4b7fa6aed1cbef6917800ee8a328a81491c5237cdd37dfb67911f968b7bab4`.
`../diagnose_final_unrounded.py` reproduit exactement ce SHA et ces 1728 codes en omettant
l'arrondi FP16 de `down RGB` avant `abs(wi-ci)`, sans changer le reste de la zone. Le brut de
cette première expérience a disparu avec son scratch, mais le digest complet attribue la cause
sans relance. Les autres appels `round_half` de confiance/full/blend emploient la même construction
pack→unpack fragile ; une seule correction commune suffit.

Le nouveau `round_half_bits.glsl` réalise binary32→binary16 RNE→binary32 par entiers et bit-casts.
Signes de zéro/infini, sous-normaux et seuils de débordement sont explicites. NaN est calme
canonique avec signe conservé ; payload NaN non contractuel, les sorties non finies restent
refusées. Le stockage final `hcode` et les garde/oracles n'évoluent pas. Aucune allocation ou
dispatch supplémentaire. Coût d'une chaîne de quelques opérations entières et branches, à mesurer.

La **même source GLSL** est compilée en C++ par `rne_host.cpp`. Les 456016 valeurs d'entrée
CPU passent bit-exact NumPy (tous 65536 codes half, 190464 mi-ULP et voisins signés, 200000
bits FP32 aléatoires, 16 limites). Les 48 fixtures entières sont reconstruites en repassant
toutes les frontières de la formule par ce helper : 48/48 CPU exactes selon la référence
historique. Les trois SPIR-V recompilés passent `spirv-val`, capacité Shader seule, le corps
`round_half` ne contient ni Pack/Unpack, ni arithmétique FP ; `half_out`, seed inchangés.

**Qualification GPU fonctionnelle accomplie** : `gpu-quality-v1/summary.json` contient 48/48
passages verts, et **48/48 bit-exacts**, y compris motion (ancienne garde jusqu'à 1 ULP, inchangée).
Pas de chronométrage, seulement RTX 4070 Ti. L'ancien résultat rouge reste conservé.

Patch privé `rne-final.delta.patch` SHA
`bfbc77ab6feee97b9769ab1ca160ebf2cb0dc311b2bd42430eb36f46a44e57e5`. Aucun changement produit.
