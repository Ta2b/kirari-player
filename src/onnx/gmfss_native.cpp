#include "onnx/gmfss_native.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <iterator>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "lower/onnx_model.h"
#include "onnx/gmflow_onnx_view.h"
#include "onnx/onnx_conv_node.h"

namespace kirari::onnx {
namespace {

namespace ir = lower::onnx;

std::unexpected<Refusal> missing(std::string detail) {
  return std::unexpected(
      Refusal{RefusalCode::FieldMissing, "GMFSS natif : fusion non reconnue : " + std::move(detail)});
}

// The GridNet's named tensors: the inputs, then the sums of each row (64 channels at the fusion's size, 128
// at half, 192 at a quarter), in the order the exported graph writes them.
enum Named : int {
  kX0,
  kX1,
  kX2,
  kX3,
  kP,  // ligne 0
  kA,
  kB,
  kJ,
  kJ2,
  kL,
  kL2,
  kQ,  // ligne 1
  kD,
  kF,
  kF2,
  kI,
  kI2,
  kK,
  kK2,
  kR,  // ligne 2
  kE,
  kG,
  kG2,
  kH8,
  kH9,
  kNamedCount,
};

GmfssGridTensor named_tensor(int id) {
  switch (id) {
    case kX0:
      return {.level = 0, .channels = 16};
    case kX1:
      return {.level = 0, .channels = 2 * kGmfssFeatureChannels};
    case kX2:
      return {.level = 1, .channels = 256};
    case kX3:
      return {.level = 2, .channels = 384};
    default:
      break;
  }
  if (id < kQ) return {.level = 0, .channels = 64};
  if (id < kR) return {.level = 1, .channels = 128};
  return {.level = 2, .channels = 192};
}

// A block: PReLU, convolution (stride 1, stride 2, or stride-2 transposed), PReLU, 3 × 3 convolution; the
// output plus skip (-1: nothing).
enum class Kind : std::uint8_t { Same, Down, Up };
struct Block {
  std::string_view module;
  Kind kind = Kind::Same;
  int from = 0;
  int skip = -1;
  int to = 0;
};

// GMFSS Fortuna Union's FusionNet_u, column by column: heads and descent, then the ascent. A sum of two
// blocks (A = head0 + head1) is written in two steps: the first block writes alone, the second adds to it.
constexpr std::array<Block, 21> kBlocks{{
    {"residual_model_head1", Kind::Same, kX1, -1, kP}, {"residual_model_head0", Kind::Same, kX0, kP, kA},
    {"residual_model_01", Kind::Same, kA, kA, kB},     {"residual_model_head2", Kind::Same, kX2, -1, kQ},
    {"downsample_model_10", Kind::Down, kA, kQ, kD},   {"residual_model_head3", Kind::Same, kX3, -1, kR},
    {"downsample_model_20", Kind::Down, kD, kR, kE},   {"residual_model_11", Kind::Same, kD, kD, kF},
    {"downsample_model_11", Kind::Down, kB, kF, kF2},  {"residual_model_21", Kind::Same, kE, kE, kG},
    {"downsample_model_21", Kind::Down, kF2, kG, kG2}, {"residual_model_24", Kind::Same, kG2, kG2, kH8},
    {"residual_model_25", Kind::Same, kH8, kH8, kH9},  {"residual_model_14", Kind::Same, kF2, kF2, kI},
    {"upsample_model_14", Kind::Up, kH8, kI, kI2},     {"residual_model_04", Kind::Same, kB, kB, kJ},
    {"upsample_model_04", Kind::Up, kI2, kJ, kJ2},     {"residual_model_15", Kind::Same, kI2, kI2, kK},
    {"upsample_model_15", Kind::Up, kH9, kK, kK2},     {"residual_model_05", Kind::Same, kJ2, kJ2, kL},
    {"upsample_model_05", Kind::Up, kK2, kL, kL2},
}};

constexpr std::string_view kWeights = "gmfss.fusionnet.";

// The exported graph, and the name each named tensor of the network bears there, fixed at its first read.
struct Model {
  explicit Model(const ir::Model& parsed) : view(parsed) {}
  OnnxView view;
  std::array<std::string_view, kNamedCount> names{};
};

// Is named tensor id name? The first pass names it.
bool bind(Model& model, int id, std::string_view name) {
  std::string_view& bound = model.names[static_cast<std::size_t>(id)];
  if (bound.empty()) bound = name;
  return bound == name;
}

// The ONNX weights ([cout][cin][k][k], or [cin][cout][k][k] for the transposed one) stored [cout][k²][cin].
std::vector<float> reorder(const std::vector<float>& from, const GmfssGridConv& conv, int kernel) {
  const auto taps = static_cast<std::size_t>(kernel) * static_cast<std::size_t>(kernel);
  const auto cin = static_cast<std::size_t>(conv.cin);
  const auto cout = static_cast<std::size_t>(conv.cout);
  std::vector<float> out(from.size());
  for (std::size_t o = 0; o < cout; ++o)
    for (std::size_t c = 0; c < cin; ++c)
      for (std::size_t t = 0; t < taps; ++t) {
        const std::size_t at = conv.transposed ? (c * cout + o) * taps + t : (o * cin + c) * taps + t;
        out[(o * taps + t) * cin + c] = from[at];
      }
  return out;
}

// A convolution read: its stored weights, and its node in the graph.
struct Read {
  GmfssGridConv conv;
  const ir::Node* node = nullptr;
};

// Convolution "gmfss.fusionnet.<name>": its only node, with the block's attributes (3 × 3 of stride stride,
// or 4 × 4 transposed of stride 2), edge 1; its weights and its bias.
std::expected<Read, Refusal> read_conv(const Model& model, std::string_view name, bool transposed,
                                       int stride) {
  const std::string weight_name = std::format("{}{}.weight", kWeights, name);
  const std::string bias_name = std::format("{}{}.bias", kWeights, name);
  const ir::Tensor* weight = model.view.constant(weight_name);
  const ir::Tensor* bias = model.view.constant(bias_name);
  if (weight == nullptr || bias == nullptr) return missing(std::format("poids ou biais de {}", name));
  const std::string_view op = transposed ? "ConvTranspose" : "Conv";
  const auto nodes = onnx_convs_of(model.view, weight_name, bias_name, op);
  if (nodes.size() != 1) return missing(std::format("{} : une seule {} attendue", name, op));
  const int kernel = transposed ? 4 : 3;
  if (transposed) stride = 2;
  if (const char* why = onnx_conv_problem(*nodes[0], kernel, stride, 1); why != nullptr)
    return missing(
        std::format("{} : {} hors de la {}×{} de pas {} attendue", name, why, kernel, kernel, stride));
  const std::vector<std::int64_t>& d = weight->dims;
  if (d.size() != 4 || d[2] != kernel || d[3] != kernel)
    return missing(std::format("{0} : poids {1}×{1} attendus", name, kernel));
  GmfssGridConv conv{.transposed = transposed,
                     .cin = static_cast<int>(transposed ? d[0] : d[1]),
                     .cout = static_cast<int>(transposed ? d[1] : d[0]),
                     .stride = stride};
  const auto count = static_cast<std::size_t>(conv.cin) * static_cast<std::size_t>(conv.cout) *
                     static_cast<std::size_t>(kernel * kernel);
  if (weight->floats.size() != count || bias->floats.size() != static_cast<std::size_t>(conv.cout))
    return missing(std::format("{} : taille des poids ou du biais", name));
  conv.weights = reorder(weight->floats, conv, kernel);
  conv.bias = bias->floats;
  return Read{.conv = std::move(conv), .node = nodes[0]};
}

// A block read in the graph: PReLU, convolution, PReLU, convolution, then the sum with the residual. The
// tensor read and the one written are bound to their network names: wiring other than the table's is refused.
std::expected<void, Refusal> add_block(Model& model, const Block& block, GmfssGrid& grid) {
  const std::string m(block.module);
  auto first = read_conv(model, m + ".1", block.kind == Kind::Up, block.kind == Kind::Down ? 2 : 1);
  if (!first) return std::unexpected(std::move(first.error()));
  auto second = read_conv(model, m + ".3", false, 1);
  if (!second) return std::unexpected(std::move(second.error()));
  const auto s1 = onnx_prelu(model.view, first->node->inputs[0]);
  const auto s2 = onnx_prelu(model.view, second->node->inputs[0]);
  if (!s1 || !s2 || s2->input != first->node->outputs[0])
    return missing(m + " : PReLU, convolution, PReLU, convolution attendus");
  if (!bind(model, block.from, s1->input)) return missing(m + " : ne lit pas le tenseur de la table");
  std::string_view out = second->node->outputs[0];
  if (block.skip >= 0) {
    const ir::Node* sum = onnx_sum_of(model.view, out, model.names[static_cast<std::size_t>(block.skip)]);
    if (sum == nullptr) return missing(m + " : somme avec le résiduel de la table attendue");
    out = sum->outputs[0];
  }
  if (!bind(model, block.to, out)) return missing(m + " : n'écrit pas le tenseur de la table");
  GmfssGridConv& c1 = first->conv;
  GmfssGridConv& c3 = second->conv;
  // The output of the first convolution, stored at the size of the block's output.
  const int temp = static_cast<int>(grid.tensors.size());
  grid.tensors.push_back({.level = named_tensor(block.to).level, .channels = (c1.cout + 15) / 16 * 16});
  c1.in_slope = s1->slope;
  // After a transposed convolution, written by phases without activation, the PReLU moves to the next read.
  if (block.kind == Kind::Up)
    c3.in_slope = s2->slope;
  else
    c1.out_slope = s2->slope;
  grid.steps.push_back({.conv = std::move(c1), .from = block.from, .to = temp});
  grid.steps.push_back({.conv = std::move(c3), .from = temp, .skip = block.skip, .to = block.to});
  return {};
}

// Exported PixelShuffle: Reshape (N, C, 2, 2, H, W), Transpose (0, 1, 4, 2, 5, 3), Reshape; from from to to.
bool pixel_shuffle(const OnnxView& view, std::string_view from, std::string_view to) {
  const ir::Node* after = view.producer(to);
  if (after == nullptr || after->op_type != "Reshape" || after->inputs.empty()) return false;
  const ir::Node* turn = view.producer(after->inputs[0]);
  const ir::Attribute* perm = turn != nullptr && turn->op_type == "Transpose" && turn->inputs.size() == 1
                                  ? turn->attribute("perm")
                                  : nullptr;
  if (perm == nullptr || perm->ints != std::vector<std::int64_t>{0, 1, 4, 2, 5, 3}) return false;
  const ir::Node* before = view.producer(turn->inputs[0]);
  return before != nullptr && before->op_type == "Reshape" && !before->inputs.empty() &&
         before->inputs[0] == from;
}

// The tail: 64 → 64 convolution and PReLU, 64 → 256 convolution and PixelShuffle(2), 64 → 3 convolution.
std::expected<void, Refusal> add_tail(const Model& model, GmfssGrid& grid) {
  constexpr std::string_view kTail = "residual_model_tail";
  auto before = read_conv(model, std::format("{}.conv_before_upsample.0", kTail), false, 1);
  if (!before) return std::unexpected(std::move(before.error()));
  auto up = read_conv(model, std::format("{}.upsample.0", kTail), false, 1);
  if (!up) return std::unexpected(std::move(up.error()));
  auto last = read_conv(model, std::format("{}.conv_last", kTail), false, 1);
  if (!last) return std::unexpected(std::move(last.error()));
  if (before->node->inputs[0] != model.names[kL2]) return missing("queue : ne lit pas la dernière somme");
  const auto slope = onnx_prelu(model.view, up->node->inputs[0]);
  if (!slope || slope->input != before->node->outputs[0])
    return missing("queue : PReLU avant l'agrandissement");
  if (!pixel_shuffle(model.view, up->node->outputs[0], last->node->inputs[0]))
    return missing("queue : PixelShuffle(2) attendu avant la dernière convolution");
  if (up->conv.cout % 4 != 0) return missing("PixelShuffle : canaux de la convolution");
  before->conv.out_slope = slope->slope;
  const int t = static_cast<int>(grid.tensors.size());
  grid.tensors.push_back({.level = 0, .channels = (before->conv.cout + 15) / 16 * 16});
  grid.tensors.push_back({.level = kGmfssFullLevel, .channels = (up->conv.cout / 4 + 15) / 16 * 16});
  grid.tensors.push_back({.level = kGmfssFullLevel, .channels = (last->conv.cout + 7) / 8 * 8});
  grid.steps.push_back({.conv = std::move(before->conv), .from = kL2, .to = t});
  grid.steps.push_back({.conv = std::move(up->conv), .from = t, .to = t + 1, .shuffle = true});
  grid.steps.push_back({.conv = std::move(last->conv), .from = t + 1, .to = t + 2});
  return {};
}

std::pair<int, int> level_of(const GmfssGrid& grid, int id) {
  const GmfssGridTensor& t = grid.tensors[static_cast<std::size_t>(id)];
  return {t.level, t.channels};
}

// The size the convolution writes, from the one it reads.
int written_level(const GmfssGridStep& step, int from) {
  if (step.conv.transposed || step.shuffle) return from == 0 ? kGmfssFullLevel : from - 1;
  return step.conv.stride == 2 ? from + 1 : from;
}

// What a convolution reads and writes: tensors of the network, already written, the output distinct from the
// reads; nothing: correct.
const char* read_problem(const GmfssGrid& grid, const std::vector<bool>& written, const GmfssGridStep& step) {
  const auto count = static_cast<int>(grid.tensors.size());
  if (step.from < 0 || step.from >= count || step.to < kGmfssGridInputs || step.to >= count ||
      step.skip >= count || step.to == step.from || step.to == step.skip)
    return "tenseurs";
  if (!written[static_cast<std::size_t>(step.from)] ||
      (step.skip >= 0 && !written[static_cast<std::size_t>(step.skip)]))
    return "lit un tenseur pas encore écrit";
  return nullptr;
}

// Channels, sizes, residual and weights of a convolution; nothing: correct.
const char* shape_problem(const GmfssGrid& grid, const GmfssGridStep& step) {
  const auto [in_level, in_channels] = level_of(grid, step.from);
  const auto [out_level, out_channels] = level_of(grid, step.to);
  const GmfssGridConv& conv = step.conv;
  const bool phases = step.shuffle || conv.transposed;
  if ((conv.cin + 15) / 16 * 16 != in_channels ||
      (in_level == kGmfssFullLevel && (conv.stride != 1 || phases)))
    return "canaux d'entrée";
  if (written_level(step, in_level) != out_level) return "taille de sortie";
  const int cout = step.shuffle ? conv.cout / 4 : conv.cout;
  if ((step.shuffle && conv.cout % 4 != 0) || cout > out_channels || out_channels > (cout + 15) / 16 * 16)
    return "canaux de sortie";
  if (step.skip >= 0 && level_of(grid, step.skip) != level_of(grid, step.to)) return "résiduel";
  if (phases && (step.skip >= 0 || conv.out_slope != 1.0F))
    return "une sortie par phases n'a ni résiduel ni activation";
  const std::size_t taps = conv.transposed ? 16U : 9U;
  if (conv.weights.size() !=
          static_cast<std::size_t>(conv.cout) * static_cast<std::size_t>(conv.cin) * taps ||
      conv.bias.size() != static_cast<std::size_t>(conv.cout))
    return "poids";
  return nullptr;
}

}  // namespace

std::expected<GmfssGrid, Refusal> gmfss_grid(std::span<const std::byte> fusion) {
  auto parsed = ir::read_onnx(fusion);
  if (!parsed) return std::unexpected(Refusal{RefusalCode::ModelUnreadable, parsed.error().detail});
  Model model(*parsed);
  GmfssGrid grid;
  for (int id = 0; id < kNamedCount; ++id) grid.tensors.push_back(named_tensor(id));
  for (const Block& block : kBlocks) {
    if (auto ok = add_block(model, block, grid); !ok) return std::unexpected(std::move(ok.error()));
  }
  if (auto ok = add_tail(model, grid); !ok) return std::unexpected(std::move(ok.error()));
  if (auto ok = gmfss_grid_check(grid); !ok) return std::unexpected(std::move(ok.error()));
  return grid;
}

std::expected<void, Refusal> gmfss_grid_check(const GmfssGrid& grid) {
  std::vector<bool> written(grid.tensors.size(), false);
  for (std::size_t i = 0; i < written.size() && i < static_cast<std::size_t>(kGmfssGridInputs); ++i)
    written[i] = true;
  for (std::size_t s = 0; s < grid.steps.size(); ++s) {
    const GmfssGridStep& step = grid.steps[s];
    const char* why = read_problem(grid, written, step);
    if (why == nullptr) why = shape_problem(grid, step);
    if (why != nullptr) return missing(std::format("convolution {} : {}", s, why));
    written[static_cast<std::size_t>(step.to)] = true;
  }
  if (grid.steps.empty() || grid.tensors.back().level != kGmfssFullLevel ||
      grid.steps.back().to != static_cast<int>(grid.tensors.size()) - 1)
    return missing("la dernière convolution n'écrit pas la sortie");
  return {};
}

std::vector<int> gmfss_grid_pieces(const GmfssGrid& grid) {
  const auto shuffle = std::ranges::find_if(grid.steps, [](const GmfssGridStep& s) { return s.shuffle; });
  const std::ptrdiff_t queue = std::distance(grid.steps.begin(), shuffle) - 1;
  if (shuffle == grid.steps.end() || queue < 0) return {};
  std::vector<int> pieces;
  for (std::size_t i = 0; i < grid.steps.size(); ++i) {
    const int level = grid.tensors[static_cast<std::size_t>(grid.steps[i].to)].level;
    if (static_cast<std::ptrdiff_t>(i) >= queue)
      pieces.push_back(kGmfssQueuePiece);
    else if (level >= 0 && level < kGmfssQueuePiece)
      pieces.push_back(level);
    else
      return {};
  }
  return pieces;
}

}  // namespace kirari::onnx
