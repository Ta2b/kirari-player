// Représentation interne (IR) d'un réseau : tenseurs nommés et opérations.
//
// Base commune du moteur Vulkan maison et du futur générateur Metal. Le jeu
// d'opérations se limite à SPAN, RIFE, DistilDRBA, TemporalFix et aux modèles
// AnimeJaNai ; tout autre opérateur est refusé dès l'import. Les paramètres qu'ONNX passe en
// entrée (formes de Reshape, bornes de Slice, échelles de Resize…) restent des
// entrées : le pliage des constantes les rend constants.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <variant>
#include <vector>

namespace kirari::lower {

enum class DataType : std::uint8_t { F32, F16, I64 };

using Dims = std::vector<std::int64_t>;

// Valeurs d'un tenseur en ordre ligne, sur la forme logique ONNX (NCHW).
// F32 et F16 vivent dans f, I64 dans i. Les constantes F16 importées sont
// représentables en F16 ; les valeurs calculées ne le sont pas forcément :
// l'interpréteur calcule toujours en FP32 et seul un Cast vers F16 arrondit.
struct Value {
  DataType type = DataType::F32;
  Dims dims;
  std::vector<float> f;
  std::vector<std::int64_t> i;
};

enum class TensorKind : std::uint8_t { Input, Constant, Activation };

// Rangement en mémoire d'un tenseur. Nchw : ordre logique ONNX, sans bourrage.
// Nhwc16 : canaux en dernier, leur nombre arrondi au multiple de 16 supérieur.
enum class Layout : std::uint8_t { Nchw, Nhwc16 };

struct Tensor {
  std::string name;
  TensorKind kind = TensorKind::Activation;
  DataType type = DataType::F32;
  Dims dims;           // -1 : dimension encore inconnue
  bool known = false;  // toutes les dimensions sont connues
  Value value;         // constantes seulement
  Layout layout = Layout::Nchw;
};

using TensorId = std::uint32_t;
inline constexpr TensorId kNoTensor = std::numeric_limits<TensorId>::max();

enum class OpKind : std::uint8_t {
  Conv,
  ConvTranspose,
  Add,
  Sub,
  Mul,
  Div,
  Mod,
  Relu,
  LeakyRelu,
  PRelu,
  Sigmoid,
  Tanh,
  Clip,
  Cast,
  Identity,
  Concat,
  Split,
  Slice,
  Reshape,
  Transpose,
  Unsqueeze,
  Squeeze,
  Shape,
  Gather,
  DepthToSpace,
  SpaceToDepth,
  Pad,
  Resize,
  GridSample,
  ReduceMean,
  AveragePool,
  Reciprocal,
  Range,  // plié : ses bornes viennent des formes, connues avant la construction
  // Paire Q/DQ INT8 à zéro nul fusionnée à l'import (onnx_int8.h) : x → sature(arrondi(x / échelle)) ×
  // échelle (int8.h).
  FakeQuantInt8,
  // TemporalFix (docs/temporalfix.md) : ses grilles et ses pondérations. Equal rend 0 ou 1 en I64, que
  // Where lit comme condition ; les formes fixées, Equal, Where et ConstantOfShape se plient.
  Abs,
  Equal,
  Where,
  Expand,
  ConstantOfShape,
  CumSum,
  ReduceSum,
  ReduceL2,
  // GMFSS (docs/interpolation.md) : signe des grilles et répétition des grilles de coordonnées.
  Neg,
  Tile,
  // GMFlow, le transformeur du graphe « paire » de GMFSS : ses encodages de position (Sin, Cos, Pow), ses
  // normalisations, son attention (MatMul, Softmax), son MLP (Erf), et la logique de ses fenêtres décalées
  // (comparaisons sur les formes, pliées une fois la taille fixée ; booléens en I64, 0 ou 1).
  Pow,
  Sin,
  Cos,
  Erf,
  Greater,
  Less,
  GreaterOrEqual,
  And,
  Not,
  MatMul,
  Softmax,
  LayerNormalization,
  InstanceNormalization,
  // Fin des modèles de luma enveloppés en RGB (tools/upscale/wrap_luma_rgb.py, ArtCNN), fondue par
  // fuse_luma_chroma, seule à poser ses LumaChromaAttrs : un nœud de ce nom lu dans un fichier est refusé.
  LumaChroma,
};
// La dernière valeur de OpKind : la borne des artefacts relus (gpu/vulkan/backend/net/artifact.cpp).
inline constexpr OpKind kLastOpKind = OpKind::LumaChroma;

enum class AutoPad : std::uint8_t { NotSet, SameUpper, SameLower, Valid };

// Activation appliquée en fin de convolution, après le biais et le résiduel.
enum class Activation : std::uint8_t { None, Relu, LeakyRelu, PRelu, Sigmoid, Tanh, Clip };

// DCR : profondeur, colonne, ligne (ONNX par défaut). CRD : ordre de
// pixel_shuffle et pixel_unshuffle de PyTorch.
enum class BlockMode : std::uint8_t { Dcr, Crd };

struct Epilogue {
  bool residual = false;  // ajoute l'entrée kConvResidual
  Activation act = Activation::None;
  float alpha = 0.0F;  // LeakyRelu
  float lo = 0.0F;     // Clip
  float hi = 0.0F;     // Clip
  // Porte de SPAN : la sortie activée multiplie (x + r), x l'entrée de la Conv au même élément
  // (sortie de la forme de x) et r l'entrée kConvResidual, qui n'est alors pas ajoutée avant
  // l'activation (residual reste faux).
  bool gate = false;
  // DepthToSpace fondu : la Conv écrit directement la sortie du DepthToSpace qui la lisait, en
  // blocs de space × space pixels rangés selon space_mode ; 0 : pas de réarrangement. Le résiduel
  // et la porte gardent la forme calculée par la Conv (conv_result_dims).
  std::int64_t space = 0;
  BlockMode space_mode = BlockMode::Dcr;
};

// Forme calculée par une Conv avant son DepthToSpace fondu : celle de son tenseur de sortie
// sans réarrangement.
inline Dims conv_result_dims(Dims out, const Epilogue& e) {
  if (e.space > 1 && out.size() == 4) {
    out[1] *= e.space * e.space;
    out[2] /= e.space;
    out[3] /= e.space;
  }
  return out;
}

// Entrées d'une Conv : les trois d'ONNX, puis celles qu'ajoutent les fusions.
inline constexpr std::size_t kConvX = 0;
inline constexpr std::size_t kConvW = 1;
inline constexpr std::size_t kConvB = 2;
inline constexpr std::size_t kConvResidual = 3;
inline constexpr std::size_t kConvSlope = 4;  // pente PRelu, une par canal de sortie

using Pair = std::array<std::int64_t, 2>;  // (hauteur, largeur)
using Quad = std::array<std::int64_t, 4>;  // (haut, gauche, bas, droite)

struct NoAttrs {};

struct ConvAttrs {
  Pair kernel{0, 0};  // 0 : déduit des poids
  Pair strides{1, 1};
  Pair dilations{1, 1};
  Quad pads{0, 0, 0, 0};
  AutoPad auto_pad = AutoPad::NotSet;
  std::int64_t group = 1;
  Epilogue epilogue;
  // INT8 (FakeQuantInt8 fusionnés par fuse_int8_quant) : in_quant > 0 lit x arrondi à la grille de cette
  // échelle (la porte de SPAN garde le x brut) ; out_quant > 0 arrondit de même le résultat, après le biais
  // et avant résiduel, activation et porte.
  float in_quant = 0.0F;
  float out_quant = 0.0F;
};

// La valeur rendue par l'arrondi d'une Conv : v sur la grille INT8 de l'échelle scale.
float quant_round(float v, float scale);

struct ConvTransposeAttrs {
  Pair kernel{0, 0};
  Pair strides{1, 1};
  Pair dilations{1, 1};
  Quad pads{0, 0, 0, 0};
  Pair output_padding{0, 0};
  Dims output_shape;  // vide : déduite des pads
  AutoPad auto_pad = AutoPad::NotSet;
  std::int64_t group = 1;
};

struct LeakyReluAttrs {
  float alpha = 0.01F;
};

struct AxisAttrs {  // Concat, Gather
  std::int64_t axis = 0;
};

struct SplitAttrs {
  std::int64_t axis = 0;
  std::int64_t num_outputs = 0;  // 0 : absent
};

struct ReshapeAttrs {
  bool allowzero = false;
};

struct TransposeAttrs {
  Dims perm;  // vide : ordre inversé
};

struct ShapeAttrs {
  std::int64_t start = 0;
  std::int64_t end = std::numeric_limits<std::int64_t>::max();
};

struct CastAttrs {
  DataType to = DataType::F32;
};

struct ModAttrs {
  bool fmod = false;
};

struct BlockAttrs {  // DepthToSpace, SpaceToDepth
  std::int64_t blocksize = 0;
  BlockMode mode = BlockMode::Dcr;
};

enum class PadMode : std::uint8_t { Constant, Reflect, Edge };

struct PadAttrs {
  PadMode mode = PadMode::Constant;
};

enum class ResizeMode : std::uint8_t { Nearest, Linear };
enum class CoordMode : std::uint8_t { HalfPixel, PytorchHalfPixel, AlignCorners, Asymmetric };
enum class NearestMode : std::uint8_t { RoundPreferFloor, RoundPreferCeil, Floor, Ceil };

struct ResizeAttrs {
  ResizeMode mode = ResizeMode::Nearest;
  CoordMode coord = CoordMode::HalfPixel;
  NearestMode nearest = NearestMode::RoundPreferFloor;
  Dims axes;  // vide : tous les axes
};

enum class GridMode : std::uint8_t { Bilinear, Nearest };
enum class GridPadding : std::uint8_t { Zeros, Border };

struct GridSampleAttrs {
  GridMode mode = GridMode::Bilinear;
  GridPadding padding = GridPadding::Zeros;
  bool align_corners = false;
  bool grid_nchw = false;  // grille [N, 2, H, W] : le Transpose qui la rangeait en [N, H, W, 2], replié
};

struct ReduceAttrs {
  bool keepdims = true;
  bool noop_with_empty_axes = false;
};

struct CumSumAttrs {
  bool exclusive = false;
  bool reverse = false;
};

struct FillAttrs {  // ConstantOfShape : un seul élément, 0.0 en F32 par défaut
  DataType type = DataType::F32;
  float f = 0.0F;
  std::int64_t i = 0;
};

struct NormAttrs {  // Softmax, LayerNormalization (axis), InstanceNormalization (epsilon seul)
  std::int64_t axis = -1;
  float epsilon = 1e-5F;
  bool flattened = false;  // Softmax d'avant l'opset 13 : x[axis:] normalisé d'un bloc, pas l'axe seul
};

struct PoolAttrs {
  Pair kernel{0, 0};
  Pair strides{1, 1};
  Quad pads{0, 0, 0, 0};
  AutoPad auto_pad = AutoPad::NotSet;
  bool count_include_pad = false;
};

// LumaChroma : entrées R'G'B' [N, 3, H, W] et luma agrandie [N, 1, 2H, 2W], sortie [N, 3, 2H, 2W]. Chaque
// valeur vaut borne(borne(luma, lo, hi) + couleur, out_lo, out_hi), la couleur étant R'G'B' − Y' (Y' = somme
// des poids luma par composante) agrandie en bilinéaire ×2, coordonnées demi-pixel bornées au bord : le
// Resize de l'enveloppe.
struct LumaChromaAttrs {
  std::array<float, 3> luma{};
  float lo = -std::numeric_limits<float>::infinity();  // Clip de la luma agrandie
  float hi = std::numeric_limits<float>::infinity();
  float out_lo = -std::numeric_limits<float>::infinity();  // Clip de la somme
  float out_hi = std::numeric_limits<float>::infinity();
};

using Attrs =
    std::variant<NoAttrs, ConvAttrs, ConvTransposeAttrs, LeakyReluAttrs, AxisAttrs, SplitAttrs, ReshapeAttrs,
                 TransposeAttrs, ShapeAttrs, CastAttrs, ModAttrs, BlockAttrs, PadAttrs, ResizeAttrs,
                 GridSampleAttrs, ReduceAttrs, PoolAttrs, CumSumAttrs, FillAttrs, NormAttrs, LumaChromaAttrs>;

struct Node {
  std::string name;
  OpKind op = OpKind::Identity;
  Attrs attrs;
  std::vector<TensorId> inputs;  // kNoTensor : entrée facultative absente
  std::vector<TensorId> outputs;
};

// Un graphe dont les nœuds sont toujours rangés en ordre topologique.
struct Graph {
  std::vector<Tensor> tensors;
  std::vector<Node> nodes;
  std::vector<TensorId> inputs;
  std::vector<TensorId> outputs;
  std::int64_t opset = 0;
};

}  // namespace kirari::lower
