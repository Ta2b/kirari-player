# Stabilisation temporelle (TemporalFix)

Vidéo > Agrandissement > Stabilité (`[image] temporal_fix` : `off`, `light`, `normal`, `strong` ; « pleine
taille » dans Avancé, demi-taille par défaut). Éteinte par défaut. TensorRT seulement.

TemporalFix (pifroggi, [vs_temporalfix](https://github.com/pifroggi/vs_temporalfix), Apache 2.0) retire le
scintillement d'une image à l'autre (grain, bruit de compression, traits qui bougent sans raison) : le réseau lit
sept images, trois avant et trois après, aligne les voisines par un flot et rend l'image du milieu stabilisée.
Forces : s1 (légère), s2 (normale), s3 (forte).

## Dans la chaîne

Avant tout le reste, à la taille de travail : SPAN, l'interpolation et le grade lisent l'image stabilisée. En
demi-taille, le réseau tourne sur les sept images moyennées 2 × 2 et seule sa correction est agrandie et ajoutée
à l'image pleine taille. Aux bords d'une époque (ouverture, saut, fin), la fenêtre se reflète comme `gen_shifts`
de vs_temporalfix. Les dessins tenus attendent la tenue suivante au lieu d'une passe (#1092).

## Fusionnée

Le modèle est coupé en cinq morceaux de convolutions (`src/prepare/tfix_split.*`) : l'encodeur, lancé une fois
par image ingérée, puis par fenêtre les trois blocs du flot et la tête de confiance, en lots de six appuis. Entre
eux, nos noyaux font la colle (Resize, flot doublé, warp des pyramides, Concat) et le mélange final
(`src/gpu/nvidia/nets/tfix`) ; la fenêtre entière est un graphe CUDA. Les convolutions tournent sous TensorRT ou
par nos noyaux (`--tfix-native`, essai). 1080p sur RTX 4070 Ti : 27,9 ms (graphe d'origine) → 10,85 ms (fusionné).

Relevé du 2 décembre 2026 : les passes au pixel de TemporalFix (tête de confiance 2,15 ms, colle 2 × 0,54 ms,
mélange 0,77 ms) font ~4 ms par image source, la plus grosse part au pixel de la chaîne recommandée ; la tête
perd 45 % de ses accès en mémoire partagée en conflits de banques.

## Ce qui manque

- Vulkan : l'import ne connaît pas encore ConstantOfShape, Equal, Where, Expand, CumSum, ReduceSum, ReduceL2, Abs.
- Son coût dans la calibration de l'Auto.
