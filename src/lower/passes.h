// Passes sur l'IR, après l'inférence des formes. Chacune préserve les sorties
// de l'interpréteur (à l'arrondi FP32 près) et l'ordre topologique des nœuds.
#pragma once

#include <expected>

#include "core/types.h"
#include "lower/ir.h"

namespace kirari::lower {

// Pliage des constantes : un nœud dont toutes les entrées sont constantes,
// ou un Shape d'une forme connue, devient une constante. Renvoie le nombre de nœuds pliés.
std::expected<int, Refusal> fold_constants(Graph& graph);

// Retire les nœuds dont aucune sortie n'atteint une sortie du graphe, puis les tenseurs orphelins.
int eliminate_dead_code(Graph& graph);

// Retire Identity et les nœuds sans effet : Cast vers le même type (hors F16,
// où il arrondit), Reshape, Unsqueeze ou Squeeze qui gardent la forme, Transpose
// identité, Slice entier, Pad nul, Resize d'échelle 1, Concat d'une entrée, Split d'une sortie.
int eliminate_identities(Graph& graph);

// Reconnaît Reshape, Transpose, Reshape de rang 6 : pixel_shuffle et pixel_unshuffle
// de PyTorch (CRD), ou leurs équivalents ONNX (DCR), en DepthToSpace et SpaceToDepth.
int fuse_pixel_shuffles(Graph& graph);

// GridSample dont la grille sort d'un Transpose (0, 2, 3, 1), celui de warp dans RIFE : la grille
// est lue dans le tenseur [N, 2, H, W] d'avant (GridSampleAttrs::grid_nchw), sans copie.
int fold_grid_transposes(Graph& graph);

// Conv suivie de Add, Sub, Mul ou Div par une constante par canal : fondue dans
// les poids et le biais de la Conv.
int fuse_conv_bias(Graph& graph);

// Conv suivie d'un Add avec une activation de même forme : le résiduel entre dans l'épilogue.
int fuse_residuals(Graph& graph);

// Conv suivie de Relu, LeakyRelu, PRelu, Sigmoid, Tanh ou Clip : l'activation entre dans l'épilogue.
int fuse_activations(Graph& graph);

// FakeQuantInt8 à échelle constante que la Conv voisine absorbe : lecteur unique d'une Conv
// (ConvAttrs::in_quant), sinon sortie d'une Conv sans résiduel ni activation (out_quant). Avant
// fuse_residuals : le résiduel et l'activation qui suivent le nœud se fondent ensuite après.
int fuse_int8_quant(Graph& graph);

// Porte des blocs de SPAN, Mul(Add(x, r), Conv(x)) où la Conv garde la forme de x : le Mul et
// l'Add entrent dans l'épilogue de la Conv (Epilogue::gate). Après fuse_activations : l'activation
// de la Conv (Tanh dans SPAN) y est déjà. Deux dispatchs et deux tenseurs en moins par bloc.
int fuse_gates(Graph& graph);

// DepthToSpace lecteur unique d'une Conv (la fin de SPAN, une ConvTranspose réécrite) : la Conv
// écrit chaque valeur à sa place dans la sortie réarrangée (Epilogue::space). Un dispatch et une
// lecture et écriture de la plus grande image en moins.
int fuse_spaces(Graph& graph);

// Fin des modèles de luma enveloppés en RGB (tools/upscale/wrap_luma_rgb.py, ArtCNN) :
// Clip(Add(Resize(rgb − Concat(Y', Y', Y')), Concat(L, L, L))), Y' une Conv 1 × 1 sans biais de rgb, Resize
// linéaire demi-pixel ×2, L la luma agrandie ou son Clip à bornes constantes, devient un nœud LumaChroma
// (lower/ir.h) à la place du Clip final ; les nœuds devenus morts partent avec eliminate_dead_code. La Conv
// de Y' reste pour son autre lecteur, le réseau. Une lecture de rgb et de L, une écriture de la sortie, au
// lieu de sept passages dont quatre sur l'image agrandie.
int fuse_luma_chroma(Graph& graph);

// Range en Nhwc16 les activations internes de rang 4 que tous leurs nœuds savent
// lire et écrire ainsi ; un nœud garde une seule disposition pour ses activations
// internes. Entrées et sorties du graphe restent en Nchw. Renvoie le nombre de tenseurs Nhwc16.
int assign_layout(Graph& graph);

// Retire les Cast entre float et float16 qu'un moteur aux noyaux typés fait de lui-même, quand
// chaque noyau lit et écrit chaque tenseur dans son propre type et calcule en FP32 (Vulkan).
// Vers float, la conversion est exacte : les lecteurs autres que les convolutions lisent la
// source. Vers float16, le producteur du résultat, s'il en est le seul lecteur et n'est pas une
// convolution, l'écrit lui-même en float16, avec le même arrondi. Un Cast entre types égaux
// disparaît. Hors de optimize() : l'interpréteur n'arrondit qu'aux Cast, et le graphe obtenu n'est plus
// exécutable par lui quand un Cast retiré alimentait un opérateur binaire (Add, Sub, Mul…) qui lit aussi un
// opérande de l'autre type : infer_binary exige des types égaux (C44-01). Le graphe replié est celui des
// noyaux typés du moteur, pas celui de l'interpréteur ; pour l'exécuter, ne pas appeler cette passe.
// Renvoie le nombre de Cast retirés.
int fold_float_casts(Graph& graph);

// La grille de chaque GridSample en float : sa somme base + flot × pas, les Cast qui arrondissent ses
// termes et tout ce qui la porte jusqu'à GridSample (Cast, Transpose, Concat) quittent le float16. Une
// coordonnée normalisée dans [-1, 1] n'y a que 11 bits : un pas de 0,31 pixel à 1280 de large, de 0,47 à
// 1920, sur la moitié extérieure de l'image. Le graphe FP16 de DistilDRBA des premiers exports
// garde cette somme en float16 (A03-18, A44-01) ; ceux de RIFE et le DistilDRBA réexporté l'ont déjà en
// float (tools/rife/convert_rife_fp16.py), la passe n'y change rien. Le flot reste une donnée float16.
// Après infer_shapes (les types des activations) et avant optimize : le pliage des constantes
// arrondirait sinon la base à travers son Cast. Renvoie le nombre de tenseurs passés en float.
int promote_grid_chains(Graph& graph);

// ConvTranspose de pas s ≥ 2 sans groupe, dont la sortie fait s fois l'entrée : Conv de pas 1 aux
// s² × cout canaux (au plus max_channels) suivie d'un DepthToSpace, où se fond un DepthToSpace
// lecteur unique de la sortie. Pour un moteur dont seules les Conv passent par les matrices
// coopératives (OptimizeOptions). Renvoie le nombre de ConvTranspose réécrites.
// phases (V3) : quand les prises nulles des phases dépassent 40 % de la Conv unique (noyau 4 × 4
// de pas 2 : 4 prises utiles sur 9 par phase), s² Conv sans zéros, une par phase, de cout canaux
// chacune (au plus max_channels), concaténées dans l'ordre DCR puis un DepthToSpace de bloc s ; le
// DepthToSpace lecteur unique de la sortie reste alors à sa place.
int transposes_as_convs(Graph& graph, std::int64_t max_channels, bool phases = false,
                        std::int64_t phases_min_pixels = 0);

// DepthToSpace suivi du SpaceToDepth de même bloc et même ordre qui le lit seul : les deux s'annulent, le
// producteur de l'entrée du DepthToSpace écrit la sortie du SpaceToDepth (sa forme). Une ConvTranspose dont
// on veut les phases rangées sur les canaux (net/head_split.h, phase_major_output) : réécrite en Conv puis
// DepthToSpace (transposes_as_convs), elle écrit ses phases sans réarrangement. Renvoie le nombre de paires
// retirées.
int cancel_space_pairs(Graph& graph);

// Gather d'indices connus sur une activation : des Slice, réunis par Concat (indices non consécutifs) ou
// suivis d'un Reshape (indice scalaire). Renvoie le nombre de Gather réécrits (pass_rank.cpp).
int gathers_as_slices(Graph& graph);

// Tile dont chaque axe répété vaut 1 (le temps de GMFSS étendu à un plan) : un Expand, que Vulkan sait
// faire. Renvoie le nombre de Tile réécrits (pass_rank.cpp).
int tiles_as_expands(Graph& graph);

// Tenseurs de rang 5 de tête 1 (TemporalFix) ramenés au rang 4, nœuds recâblés ; tout ou rien, vérifié par
// infer_shapes. Renvoie le nombre de tenseurs ramenés (pass_rank.cpp).
int squeeze_unit_batch(Graph& graph);

// Entrée du graphe de rang 4, flottante, d'au moins kNhwcMinChannels canaux (pass_layout.cpp), que seules
// des Conv lisent comme image : une Identity la recopie juste avant son premier lecteur, et assign_layout
// range la copie en Nhwc16. Les Conv la lisent alors dans la disposition des variantes rapides (matrices
// coopératives, Winograd) au lieu du noyau direct sur des plans, comme l'empaquetage de X_2 du moteur
// CUDA de DistilDRBA. Une copie de l'entrée en plus par passage. Renvoie le nombre d'entrées copiées.
int inputs_as_nhwc(Graph& graph, std::int64_t min_channels = 0);
// Les mêmes entrées (quelle que soit leur taille en octets) déclarées en Nhwc16, sans copie : l'appelant les
// écrit ainsi. Après assign_layout ; le nombre d'entrées déclarées.
int inputs_as_nhwc_external(Graph& graph, std::int64_t min_channels = 0);
// Sortie du graphe de rang 4, flottante, d'au moins min_channels canaux, écrite par une Conv ou par un Concat
// dont les entrées sont en Nhwc16 : déclarée en Nhwc16, que l'appelant lit ainsi. Les entrées du Concat s'y
// écrivent en place, tranches de canaux (net/alias.cpp). Après assign_layout ; le nombre de sorties
// déclarées.
int outputs_as_nhwc_external(Graph& graph, std::int64_t min_channels = 0);

struct PassStats {
  int folded = 0;
  int dead = 0;
  int identities = 0;
  int pixel_shuffles = 0;
  int bias = 0;
  int quants = 0;
  int residuals = 0;
  int activations = 0;
  int gates = 0;
  int spaces = 0;
  int luma_chroma = 0;
  int grid_transposes = 0;
  int transposes = 0;
  int nhwc = 0;
  int input_copies = 0;
  int gathers = 0;
  int ranks = 0;
  int tiles = 0;
  int space_pairs = 0;
};

struct OptimizeOptions {
  std::int64_t transpose_conv_channels = 0;      // > 0 : transposes_as_convs, avant les fusions
  bool transpose_phases = false;                 // et une Conv sans zéros par phase quand c'est rentable,
  std::int64_t transpose_phases_min_pixels = 0;  // sur une entrée d'au moins tant de pixels
  bool input_nhwc = false;                       // inputs_as_nhwc, juste avant assign_layout
  std::int64_t input_nhwc_min_channels = 0;      // pour une entrée d'au moins tant de canaux (les deux)
  bool input_nhwc_external = false;              // inputs_as_nhwc_external à la place, après assign_layout
  bool output_nhwc_external = false;             // outputs_as_nhwc_external, après assign_layout
};

// Toutes les passes, dans l'ordre. Exige des formes connues (infer_shapes).
std::expected<PassStats, Refusal> optimize(Graph& graph, const OptimizeOptions& options = {});

}  // namespace kirari::lower
