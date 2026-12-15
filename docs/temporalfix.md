# Stabilisation temporelle (TemporalFix)

Vidéo > Agrandissement > Stabilité (`[image] temporal_fix` : `off`, `light`, `normal`, `strong` ; « pleine
taille » dans Avancé, demi-taille par défaut). Éteinte par défaut. Fusionnée sous CUDA et sous Vulkan.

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

Le modèle est coupé en cinq morceaux de convolutions (`src/onnx/tfix_split.*`) : l'encodeur, lancé une fois
par image ingérée, puis par fenêtre les trois blocs du flot et la tête de confiance, en lots de six appuis. Entre
eux, nos noyaux font la colle (Resize, flot doublé, warp des pyramides, Concat) et le mélange final
(`src/gpu/nvidia/nets/tfix`) ; la fenêtre entière est un graphe CUDA. Les convolutions tournent par nos noyaux
(`conv_native`). 1080p sur RTX 4070 Ti : 27,9 ms (graphe d'origine) → 10,85 ms (fusionné, convolutions alors
sous TensorRT, recette non notée). En natif, 6,1 ms au plancher et 8,6 ms en médiane sous charge (pleine taille) ;
la mesure de référence est à refaire avec sa recette.

Relevé du 2 décembre 2026 : les passes au pixel de TemporalFix (tête de confiance 2,15 ms, colle 2 × 0,54 ms,
mélange 0,77 ms) font ~4 ms par image source, la plus grosse part au pixel de la chaîne recommandée ; la tête
perd 45 % de ses accès en mémoire partagée en conflits de banques.

## Sous Vulkan

La même coupe (`src/gpu/vulkan/backend/nets/tfix/fused_engine.h`) : les cinq morceaux abaissés par l'import
commun (`src/lower`), reliés par les noyaux `src/kernels/glsl/tfix_fused_*.comp`. Avec matrices coopératives, les
colles écrivent les entrées des trois blocs et de la tête par pixel (Nhwc16), point par point en blocs de 16 octets,
comme les noyaux natifs : leurs Conv les lisent sans copie (en demi-taille 1080p, ~115 Mo de copies par fenêtre en
moins) ; sans matrices, elles restent en plans. RTX 4070 Ti, avec matrices, banc `[.tfix_fused_banc]`, 1080p : fenêtre
2,10 ms en demi-taille et 7,30 ms en pleine taille, contre 1,70 et 6,21 ms en CUDA natif (15 décembre 2026). L'écart
restant : la colle du bloc 2 et sa première Conv, que le CUDA fond (0,69 + 0,56 contre 0,87 ms en pleine taille), la
tête de confiance (2,35 contre 1,96 ms) et le mélange (0,55 contre 0,43 ms).

Quand la version fusionnée est refusée (taille hors des noyaux, refus du moteur), le graphe à cache de l'encodeur
tourne tel quel : Equal, Where et ConstantOfShape se plient une fois la taille fixée ; Abs, Expand, CumSum,
ReduceSum et ReduceL2 ont leur noyau (`net_unary`, `net_copy`, `net_cum_sum`, `net_reduce`). Les sept images
rangées en 1 × 7 × C × H × W sont ramenées au rang 4 et les Gather d'appuis deviennent des Slice
(`lower/pass_rank.cpp`). Les entrées libres de la fenêtre prennent la hauteur et la largeur de travail
(`net/build.cpp`).

Vérifié sous lavapipe : l'interpréteur rend le modèle s2 comme onnxruntime en FP16 (écart max 0,006 sur
96 × 64), l'appareil comme l'interpréteur (écart moyen 0,0006, max 0,019, tenseurs en float16) ; la lecture
construit, charge et fait tourner la fenêtre.

## Ce qui manque

- Sous Vulkan, la fusion. Mesuré en lecture (RTX 4070 Ti, pilote 620.85.02, 1080 × 1920, s2) : encodeur
  0,66 ms et fenêtre 12,0 ms par image source, contre 7,3 ms au banc isolé ; le ×2 de SPAN Balanced et
  RIFE 4.25 tient alors 48 i/s en 1080p, avec peu de marge (`interpolation.md`).
