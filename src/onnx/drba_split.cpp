#include "onnx/drba_split.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string_view>
#include <utility>

#include "core/file_sync.h"
#include "core/utf8_path.h"
#include "onnx/derived_files.h"
#include "onnx/model_source.h"
#include "onnx/onnx_outputs.h"
#include "onnx/onnx_scan.h"
#include "onnx/onnx_split.h"
#include "onnx/sha256.h"
#include "onnx/split_index.h"

namespace kirari::onnx {
namespace {

using split::block_name;
using split::Index;
using split::text_is;

std::unexpected<Refusal> unknown(std::string detail) {
  return std::unexpected(Refusal{RefusalCode::FieldMissing,
                                 "DistilDRBA: structure not recognized for the split: " + std::move(detail)});
}

constexpr double kEnd = static_cast<double>(std::numeric_limits<std::int64_t>::max());

// The tensors output by the encoders (f0, f1, f2) and the names the glue gives them.
const std::array<std::string, 3> kEncodeOut{"/encode/cnn3/ConvTranspose_output_0",
                                            "/encode/cnn3_1/ConvTranspose_output_0",
                                            "/encode/cnn3_2/ConvTranspose_output_0"};
const std::array<std::string, 3> kEncodeIn{"/Resize_output_0/cast16", "/Resize_1_output_0/cast16",
                                           "/Resize_2_output_0/cast16"};

std::string out0(std::string_view node) {
  return std::format("{}_output_0", node);
}
std::string cast16(std::string_view node) {
  return std::format("{}_output_0/cast16", node);
}
std::string cast32(std::string_view tensor) {
  return std::format("{}/cast32", tensor);
}

bool same(const std::vector<double>& got, const std::vector<double>& want) {
  if (got.size() != want.size()) return false;
  for (std::size_t i = 0; i < got.size(); ++i) {
    if (std::abs(got[i] - want[i]) > 1e-6 * std::max(1.0, std::abs(want[i]))) return false;
  }
  return true;
}

}  // namespace

DrbaExpectedWiring drba_expected_wiring(int tail) {
  DrbaExpectedWiring wiring;
  const double t = static_cast<double>(tail);
  const auto node = [&](std::string name, std::string op, std::vector<std::string> inputs) {
    DrbaExpectedNode n{.name = std::move(name), .op = std::move(op), .inputs = std::move(inputs)};
    wiring.nodes.push_back(std::move(n));
  };
  const auto constant = [&](std::string name, std::size_t input, std::vector<double> values) {
    wiring.constants.push_back({.node = std::move(name), .input = input, .values = std::move(values)});
  };
  const auto slice = [&](const std::string& name, std::string data, double begin, double end) {
    node(name, "Slice", {std::move(data)});
    constant(name, 1, {begin});
    constant(name, 2, {end});
  };
  const auto resize = [&](int n, std::string input, double scale) {
    const std::string name = n == 0 ? "/Resize" : std::format("/Resize_{}", n);
    node(name, "Resize", {std::move(input), "", ""});
    constant(name, 2, {1.0, 1.0, scale, scale});
  };

  // The planes of pair01 and pair12, the time at the corner and the chosen side.
  slice("/Slice", "pair01", 0, 3);
  slice("/Slice_1", "pair01", 3, 6);
  slice("/Slice_2", "pair12", 3, 6);
  slice("/Slice_3", "pair01", 6, 7);
  slice("/Slice_4", out0("/Slice_3"), 0, 1);
  slice("/Slice_5", out0("/Slice_4"), 0, 1);
  node("/Mul", "Mul", {out0("/Slice_5"), ""});
  constant("/Mul", 1, {2.0});
  node("/Sub", "Sub", {"", out0("/Mul")});
  constant("/Sub", 0, {1.0});
  node("/Mul_1", "Mul", {out0("/Sub"), ""});
  constant("/Mul_1", 1, {4096.0});
  node("/Clip", "Clip", {out0("/Mul_1"), "", ""});
  constant("/Clip", 1, {0.0});
  constant("/Clip", 2, {1.0});
  node("/Sub_1", "Sub", {"", out0("/Clip")});
  constant("/Sub_1", 0, {1.0});
  node("/Mul_2", "Mul", {out0("/Clip"), out0("/Slice")});
  node("/Mul_3", "Mul", {out0("/Sub_1"), out0("/Slice_2")});
  node("/Add", "Add", {out0("/Mul_2"), out0("/Mul_3")});
  node("/Mul_4", "Mul", {out0("/Clip"), kEncodeOut[0]});
  node("/Mul_5", "Mul", {out0("/Sub_1"), kEncodeOut[2]});
  node("/Add_1", "Add", {out0("/Mul_4"), out0("/Mul_5")});

  // The encoder: three copies on the images reduced by t.
  const std::array<std::string, 3> images{out0("/Slice"), out0("/Slice_1"), out0("/Slice_2")};
  const std::array<std::string, 3> suffix{"", "_1", "_2"};
  for (std::size_t i = 0; i < 3; ++i) {
    resize(static_cast<int>(i), cast32(images[i]), 1.0 / t);
    node(std::format("/encode/cnn0{}/Conv", suffix[i]), "Conv", {kEncodeIn[i]});
    node(std::format("/encode/cnn3{}/ConvTranspose", suffix[i]), "ConvTranspose", {});
  }

  // Block 0: the images at 1/(4 t), the encodings at a quarter, the time at 1/(4 t).
  resize(3, cast32(kEncodeOut[0]), 0.25);
  resize(4, cast32(kEncodeOut[1]), 0.25);
  resize(5, cast32(kEncodeOut[2]), 0.25);
  resize(6, cast32(images[0]), 1.0 / (4 * t));
  resize(7, cast32(images[1]), 1.0 / (4 * t));
  resize(8, cast32(images[2]), 1.0 / (4 * t));
  slice("/Slice_6", out0("/Slice_3"), 0, kEnd);
  constant("/Slice_6", 4, {4 * t});
  slice("/Slice_7", out0("/Slice_6"), 0, kEnd);
  constant("/Slice_7", 4, {4 * t});
  node("/Mul_6", "Mul", {out0("/Slice_7"), ""});
  constant("/Mul_6", 1, {2.0});
  node("/Concat", "Concat",
       {cast16("/Resize_6"), cast16("/Resize_7"), cast16("/Resize_8"), cast16("/Resize_3"),
        cast16("/Resize_4"), cast16("/Resize_5"), out0("/Mul_6")});

  // The three blocks: slices of the output into flow, mask and attributes.
  for (int b = 0; b < 3; ++b) {
    const std::string p = block_name(b, "");
    const std::string shuffle = p + "lastconv/lastconv.1/DepthToSpace";
    node(p + "conv0/conv0.0/conv0.0.0/Conv", "Conv", {b == 0 ? out0("/Concat") : out0(p + "Concat")});
    node(p + "lastconv/lastconv.0/ConvTranspose", "ConvTranspose", {});
    node(shuffle, "DepthToSpace", {out0(p + "lastconv/lastconv.0/ConvTranspose")});
    slice(p + "Slice", out0(shuffle), 0, 4);
    slice(p + "Slice_1", out0(shuffle), 4, 5);
    if (b < 2) slice(p + "Slice_2", out0(shuffle), 5, kEnd);  // the last block has no attributes to pass on
  }
  // Flow, mask and attributes of block 0 doubled toward block 1, those of block 1 toward block 2.
  resize(9, cast32(out0("/block0/Slice")), 2.0);
  resize(10, cast32(out0("/block0/Slice_1")), 2.0);
  resize(11, cast32(out0("/block0/Slice_2")), 2.0);
  node("/Mul_7", "Mul", {cast16("/Resize_9"), ""});
  constant("/Mul_7", 1, {2.0});
  resize(20, cast32(out0("/block1/Slice")), 2.0);
  resize(21, cast32(out0("/block1/Slice_1")), 2.0);
  resize(22, cast32(out0("/block1/Slice_2")), 2.0);
  node("/Mul_33", "Mul", {cast16("/Resize_20"), ""});
  constant("/Mul_33", 1, {2.0});

  // Block 1: images at 1/(2 t), encodings at half, time at 1/(2 t), warps at 1/(2 t).
  resize(12, cast32(kEncodeOut[1]), 0.5);
  resize(13, cast32(out0("/Add_1")), 0.5);
  resize(14, cast32(images[1]), 1.0 / (2 * t));
  resize(15, cast32(out0("/Add")), 1.0 / (2 * t));
  resize(16, cast32(images[0]), 1.0 / (2 * t));
  resize(17, cast32(images[2]), 1.0 / (2 * t));
  resize(18, cast32(kEncodeOut[0]), 0.5);
  resize(19, cast32(kEncodeOut[2]), 0.5);
  slice("/Slice_8", out0("/Slice_3"), 0, kEnd);
  constant("/Slice_8", 4, {2 * t});
  slice("/Slice_9", out0("/Slice_8"), 0, kEnd);
  constant("/Slice_9", 4, {2 * t});
  node("/Mul_8", "Mul", {out0("/Slice_9"), ""});
  constant("/Mul_8", 1, {2.0});
  slice("/Slice_10", out0("/Mul_7"), 0, 2);
  slice("/Slice_13", out0("/Mul_7"), 2, 4);
  node("/GridSample", "GridSample", {out0("/Resize_12"), cast32(out0("/Cast_8"))});
  node("/GridSample_1", "GridSample", {out0("/Resize_14"), cast32(out0("/Cast_11"))});
  node("/GridSample_2", "GridSample", {out0("/Resize_13"), cast32(out0("/Cast_20"))});
  node("/GridSample_3", "GridSample", {out0("/Resize_15"), cast32(out0("/Cast_23"))});
  node("/block1/Concat", "Concat",
       {cast16("/Resize_16"), cast16("/Resize_14"), cast16("/Resize_17"), cast16("/Resize_18"),
        cast16("/Resize_12"), cast16("/Resize_19"), cast16("/GridSample_1"), cast16("/GridSample_3"),
        cast16("/GridSample"), cast16("/GridSample_2"), out0("/Mul_8"), cast16("/Resize_10"),
        cast16("/Resize_11"), out0("/Mul_7")});

  // Block 2: images at 1/t (the encoder's), whole encodings, time at 1/t.
  resize(23, cast32(out0("/Add")), 1.0 / t);
  slice("/Slice_16", out0("/Slice_3"), 0, kEnd);
  constant("/Slice_16", 4, {t});
  slice("/Slice_17", out0("/Slice_16"), 0, kEnd);
  constant("/Slice_17", 4, {t});
  node("/Mul_34", "Mul", {out0("/Slice_17"), ""});
  constant("/Mul_34", 1, {2.0});
  slice("/Slice_18", out0("/Mul_33"), 0, 2);
  slice("/Slice_21", out0("/Mul_33"), 2, 4);
  node("/GridSample_4", "GridSample", {cast32(kEncodeOut[1]), cast32(out0("/Cast_32"))});
  node("/GridSample_5", "GridSample", {out0("/Resize_1"), cast32(out0("/Cast_35"))});
  node("/GridSample_6", "GridSample", {cast32(out0("/Add_1")), cast32(out0("/Cast_44"))});
  node("/GridSample_7", "GridSample", {out0("/Resize_23"), cast32(out0("/Cast_47"))});
  node("/block2/Concat", "Concat",
       {kEncodeIn[0], kEncodeIn[1], kEncodeIn[2], kEncodeOut[0], kEncodeOut[1], kEncodeOut[2],
        cast16("/GridSample_5"), cast16("/GridSample_7"), cast16("/GridSample_4"), cast16("/GridSample_6"),
        out0("/Mul_34"), cast16("/Resize_21"), cast16("/Resize_22"), out0("/Mul_33")});

  // End: block 2's output upscaled ×t, the mask, two full-resolution warps and the blend.
  resize(24, cast32(out0("/block2/Slice")), t);
  resize(25, cast32(out0("/block2/Slice_1")), t);
  node("/Mul_59", "Mul", {cast16("/Resize_24"), ""});
  constant("/Mul_59", 1, {t});
  slice("/Slice_24", out0("/Mul_59"), 0, 2);
  slice("/Slice_27", out0("/Mul_59"), 2, 4);
  node("/Sigmoid", "Sigmoid", {cast16("/Resize_25")});
  node("/GridSample_8", "GridSample", {cast32(out0("/Slice_1")), cast32(out0("/Cast_56"))});
  node("/GridSample_9", "GridSample", {cast32(out0("/Add")), cast32(out0("/Cast_65"))});
  node("/Mul_68", "Mul", {cast16("/GridSample_8"), out0("/Sigmoid")});
  node("/Sub_46", "Sub", {"", out0("/Sigmoid")});
  constant("/Sub_46", 0, {1.0});
  node("/Mul_77", "Mul", {cast16("/GridSample_9"), out0("/Sub_46")});
  node("/Add_22", "Add", {out0("/Mul_68"), out0("/Mul_77")});
  return wiring;
}

std::expected<std::vector<std::byte>, Refusal> with_drba_motion_outputs(std::span<const std::byte> model) {
  // Both tensors are taken by their name: the wiring of the end of the graph must be the one the fused path
  // requires, otherwise the "flow" would not be one.
  if (auto wired = analyze_drba(model); !wired) return std::unexpected(std::move(wired.error()));
  auto summary = scan_onnx(model);
  if (!summary) return std::unexpected(std::move(summary.error()));
  // The outputs have the type of the graph's computations, that of its inputs: FP16 for the converted export.
  const std::int32_t type =
      summary->inputs.empty() ? static_cast<std::int32_t>(OnnxType::Float16) : summary->inputs[0].elem_type;
  const std::vector<OnnxOutput> outputs{{.name = std::string(kDrbaFlowTensor), .elem_type = type},
                                        {.name = std::string(kDrbaMaskTensor), .elem_type = type}};
  return with_outputs(model, outputs);
}

namespace {

// Does input i of got match want? Equal, or else, where the graph converted to FP16 went back up to FP32
// through "<tensor>/cast32", the tensor itself when a Cast to FP32 already produces it: this is DistilDRBA
// republished with its grids computed in FP32, which the fused kernel already follows.
bool input_matches(const Index& index, const OnnxFullNode& node, std::size_t i, const std::string& want) {
  if (i >= node.inputs.size()) return false;
  const std::string& got = node.inputs[i];
  if (got == want) return true;
  constexpr std::string_view kCast32 = "/cast32";
  if (!want.ends_with(kCast32) || got != std::string_view(want).substr(0, want.size() - kCast32.size()))
    return false;
  const OnnxFullNode* producer = index.producer(got);
  if (producer == nullptr || producer->op_type != "Cast") return false;
  const OnnxAttribute* to = producer->attribute("to");
  return to != nullptr && to->integer == static_cast<std::int64_t>(OnnxType::Float);
}

constexpr std::string_view kPrefix = "/encode/cnn";

// The encoder's three chains ("/encode/cnn<k>/…", "/encode/cnn<k>_1/…", "/encode/cnn<k>_2/…") are cut on the
// first one and built in a batch of 3: their weights must be the same, by name or by content. The first
// copy's node serves as the reference for each node of the same rank in the other two.
std::optional<std::string> encoder_weights_problem(std::span<const std::byte> model, const OnnxGraph& graph) {
  // The name without the "_1" or "_2" that follows the layer's digit: "/encode/cnn0_1/Conv" →
  // "/encode/cnn0/Conv".
  const auto base_name = [](const std::string& name) -> std::string {
    const std::size_t digit = kPrefix.size() + 1;
    if (name.size() > digit + 1 && (name.compare(digit, 2, "_1") == 0 || name.compare(digit, 2, "_2") == 0))
      return name.substr(0, digit) + name.substr(digit + 2);
    return name;
  };
  std::map<std::string, const OnnxFullNode*, std::less<>> first;
  std::set<std::string, std::less<>> weights;
  for (const OnnxFullNode& node : graph.nodes) {
    if (!node.name.starts_with(kPrefix) || (node.op_type != "Conv" && node.op_type != "ConvTranspose"))
      continue;
    if (base_name(node.name) == node.name) first.emplace(node.name, &node);
    for (std::size_t i = 1; i < node.inputs.size(); ++i) weights.insert(node.inputs[i]);
  }
  auto digests = initializer_digests(model, weights);
  if (!digests) return "encoder weights unreadable";
  const auto same_weight = [&](const std::string& a, const std::string& b) {
    if (a == b) return true;
    const auto da = digests->find(a);
    const auto db = digests->find(b);
    return da != digests->end() && db != digests->end() && da->second == db->second;
  };
  for (const OnnxFullNode& node : graph.nodes) {
    if (!node.name.starts_with(kPrefix) || (node.op_type != "Conv" && node.op_type != "ConvTranspose"))
      continue;
    const std::string base = base_name(node.name);
    if (base == node.name) continue;
    const auto reference = first.find(base);
    if (reference == first.end() || reference->second->inputs.size() != node.inputs.size())
      return node.name + ": no node of the same rank in the first chain";
    for (std::size_t i = 1; i < node.inputs.size(); ++i) {
      if (!same_weight(reference->second->inputs[i], node.inputs[i]))
        return node.name + ": weights different from those of " + base;
    }
  }
  return std::nullopt;
}

// The attributes and the number of the operators the kernels redo: nothing more than what the wiring saw.
// Nothing when they conform; otherwise what does not.
std::optional<std::string> operator_problem(const OnnxGraph& graph) {
  std::size_t resizes = 0;
  std::size_t grids = 0;
  std::size_t shuffles = 0;
  for (const OnnxFullNode& node : graph.nodes) {
    if (node.op_type == "Resize") {
      ++resizes;
      if (node.inputs.size() != 3 || !node.inputs[1].empty() || !text_is(node, "mode", "linear") ||
          !text_is(node, "coordinate_transformation_mode", "half_pixel") || !node.resize_without_antialias())
        return node.name + ": Resize not linear/half-pixel at a constant scale";
    } else if (node.op_type == "GridSample") {
      ++grids;
      const OnnxAttribute* align = node.attribute("align_corners");
      if (align == nullptr || !align->integer || *align->integer != 1 ||
          !text_is(node, "padding_mode", "border") || !text_is(node, "mode", "bilinear"))
        return node.name + ": GridSample outside aligned corners, repeated edges, bilinear";
    } else if (node.op_type == "DepthToSpace") {
      ++shuffles;
      const OnnxAttribute* size = node.attribute("blocksize");
      if (size == nullptr || !size->integer || *size->integer != 2 || !text_is(node, "mode", "CRD"))
        return node.name + ": DepthToSpace outside CRD of block 2";
    }
  }
  if (resizes != 26 || grids != 10 || shuffles != 3) return "operator count";
  return std::nullopt;
}

}  // namespace

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
std::expected<DrbaSplit, Refusal> analyze_drba(std::span<const std::byte> model) {
  auto summary = scan_onnx(model);
  if (!summary) return std::unexpected(std::move(summary.error()));
  if (summary->inputs.size() != 2 || summary->inputs[0].name != "pair01" ||
      summary->inputs[1].name != "pair12") {
    return std::unexpected(Refusal{RefusalCode::InputMismatch,
                                   "DistilDRBA: inputs \"pair01\" and \"pair12\" expected for the split"});
  }
  for (const OnnxInput& input : summary->inputs) {
    if (input.dims.size() != 4 || input.dims[1] != kernels::kDrbaFusedInputPlanes ||
        input.elem_type != static_cast<std::int32_t>(OnnxType::Float16))
      return std::unexpected(Refusal{RefusalCode::InputMismatch,
                                     "DistilDRBA: inputs 1 × 7 × H × W in FP16 expected for the split"});
  }
  auto graph = read_onnx_graph(model);
  if (!graph) return std::unexpected(std::move(graph.error()));
  if (graph->has_external_data || graph->has_sparse_initializers || graph->has_subgraphs)
    return std::unexpected(Refusal{RefusalCode::FormatUnsupported,
                                   "DistilDRBA: external weights, sparse initializers or nested graphs"});
  const Index index(*graph);
  DrbaSplit split;
  split.elem_type = summary->inputs[0].elem_type;

  // The scales: that of the encoder's input Resize gives t.
  const OnnxFullNode* first_resize = index.named("/Resize");
  if (first_resize == nullptr || first_resize->inputs.size() != 3) return unknown("encoder input Resize");
  const std::vector<double>& first_scale = index.constant(first_resize->inputs[2]);
  if (first_scale.size() != 4 || first_scale[2] <= 0.0) return unknown("encoder input scale");
  split.plan.tail = static_cast<int>(std::lround(1.0 / first_scale[2]));
  if (!kernels::drba_fused_plan_valid(split.plan))
    return unknown(std::format("reduction t = {}", split.plan.tail));

  // All the glue's nodes, with their inputs and their constants.
  const DrbaExpectedWiring wiring = drba_expected_wiring(split.plan.tail);
  for (const DrbaExpectedNode& want : wiring.nodes) {
    const OnnxFullNode* got = index.named(want.name);
    if (got == nullptr || got->op_type != want.op)
      return unknown(want.name + ": node missing or of another type");
    for (std::size_t i = 0; i < want.inputs.size(); ++i) {
      if (!want.inputs[i].empty() && !input_matches(index, *got, i, want.inputs[i]))
        return unknown(std::format("{}: input {} different", want.name, i));
    }
  }
  if (const auto problem = encoder_weights_problem(model, *graph)) return unknown(*problem);
  for (const DrbaExpectedConstant& want : wiring.constants) {
    const OnnxFullNode* got = index.named(want.node);
    if (got == nullptr || want.input >= got->inputs.size() ||
        !same(index.constant(got->inputs[want.input]), want.values))
      return unknown(std::format("{}: input constant {} different", want.node, want.input));
  }

  if (const auto problem = operator_problem(*graph)) return unknown(*problem);

  // The encoder: the reduced image into the first convolution, the encoding out of the ConvTranspose.
  const OnnxFullNode* encoder_in = index.named("/encode/cnn0/Conv");
  const OnnxFullNode* encoder_out = index.named("/encode/cnn3/ConvTranspose");
  if (encoder_in == nullptr || encoder_out == nullptr || encoder_in->inputs.empty() ||
      encoder_out->outputs.size() != 1)
    return unknown("encoder");
  split.encode_input = encoder_in->inputs[0];
  split.encode_output = encoder_out->outputs[0];

  // The blocks.
  for (int b = 0; b < kernels::kDrbaFusedBlocks; ++b) {
    const auto i = static_cast<std::size_t>(b);
    const OnnxFullNode* first = index.named(block_name(b, "conv0/conv0.0/conv0.0.0/Conv"));
    const OnnxFullNode* last = index.named(block_name(b, "lastconv/lastconv.0/ConvTranspose"));
    if (first == nullptr || last == nullptr || first->inputs.empty() || last->outputs.size() != 1)
      return unknown(std::format("block {}", b));
    const OnnxFullNode* concat = index.producer(first->inputs[0]);
    const std::size_t arity = b == 0 ? 7U : 14U;
    if (concat == nullptr || concat->op_type != "Concat" || concat->inputs.size() != arity)
      return unknown(std::format("block {}: input Concat", b));
    split.block_input[i] = first->inputs[0];
    split.block_output[i] = last->outputs[0];
  }
  if (index.named(block_name(3, "conv0/conv0.0/conv0.0.0/Conv")) != nullptr)
    return unknown("more than three blocks");
  return split;
}

std::string drba_piece_name(int index) {
  return index == 0 ? "encode" : std::format("bloc{}", index - 1);
}

std::expected<std::vector<DrbaPiece>, Refusal> split_drba(std::span<const std::byte> model,
                                                          const DrbaSplit& split, int height, int width) {
  if (!kernels::drba_fused_size_valid(split.plan, height, width)) {
    return std::unexpected(
        Refusal{RefusalCode::ShapeInvalid,
                std::format("fused DistilDRBA: size {}x{} that the split does not take", width, height)});
  }
  const int t = split.plan.tail;
  std::vector<DrbaPiece> pieces;
  {
    // The batch of three images: the encoder's weights are shared, the convolution does not depend on the
    // batch.
    const SplitTensor in{
        .name = split.encode_input, .elem_type = split.elem_type, .dims = {3, 3, height / t, width / t}};
    const SplitTensor out{.name = split.encode_output, .elem_type = split.elem_type};
    auto cut = extract_subgraph(model, std::span(&in, 1), std::span(&out, 1), drba_piece_name(0));
    if (!cut) return std::unexpected(std::move(cut.error()));
    pieces.push_back({.name = drba_piece_name(0), .model = std::move(*cut)});
  }
  for (int b = 0; b < kernels::kDrbaFusedBlocks; ++b) {
    const auto i = static_cast<std::size_t>(b);
    const kernels::DrbaFusedDims x = kernels::drba_fused_x(split.plan, b, height, width);
    const SplitTensor in{.name = split.block_input[i],
                         .elem_type = split.elem_type,
                         .dims = {1, x.channels, x.height, x.width}};
    const SplitTensor out{.name = split.block_output[i], .elem_type = split.elem_type};
    auto cut = extract_subgraph(model, std::span(&in, 1), std::span(&out, 1), drba_piece_name(b + 1));
    if (!cut) return std::unexpected(std::move(cut.error()));
    pieces.push_back({.name = drba_piece_name(b + 1), .model = std::move(*cut)});
  }
  return pieces;
}

std::string format_drba_manifest(const DrbaFusedManifest& manifest) {
  std::string text = "kirari-drba-fused 1\n";
  text += std::format("size {} {}\n", manifest.height, manifest.width);
  text += std::format("tail {}\n", manifest.plan.tail);
  for (const std::string& piece : manifest.pieces) text += std::format("piece {}\n", piece);
  text += format_sizes(manifest.sizes);
  text += format_digests(manifest.digests);
  return text;
}

namespace {

// What a read manifest must still check: complete, accepted by the kernels, its pieces and its sizes in
// number. Nothing: it is fine.
std::optional<std::string> manifest_problem(const DrbaFusedManifest& manifest, bool complete) {
  if (!complete) return "header, size or reduction missing";
  if (!kernels::drba_fused_size_valid(manifest.plan, manifest.height, manifest.width))
    return "split or size that the kernels do not take";
  if (manifest.pieces.size() != static_cast<std::size_t>(kernels::kDrbaFusedBlocks) + 1)
    return "number of pieces other than 4";
  return piece_count_problem(manifest);
}

}  // namespace

std::expected<DrbaFusedManifest, Refusal> parse_drba_manifest(std::string_view text) {
  const auto bad = [](std::string detail) {
    return std::unexpected(
        Refusal{RefusalCode::FieldOutOfRange, "fused DistilDRBA: manifest: " + std::move(detail)});
  };
  DrbaFusedManifest manifest;
  bool header = false;
  bool has_size = false;
  bool has_tail = false;
  while (const auto line = next_manifest_line(text)) {
    const std::string_view key = line->key;
    std::string_view rest = line->rest;
    const auto number = [&rest] { return next_number(rest); };
    if (key == "kirari-drba-fused") {
      if (rest != "1") return bad("version " + std::string(rest));
      header = true;
    } else if (key == "size") {
      const auto h = number();
      const auto w = h ? number() : std::nullopt;
      if (!h || !w) return bad("unreadable size");
      manifest.height = *h;
      manifest.width = *w;
      has_size = true;
    } else if (key == "tail") {
      const auto t = number();
      if (!t) return bad("unreadable reduction");
      manifest.plan.tail = *t;
      has_tail = true;
    } else if (const auto piece = read_piece_line(key, rest, manifest); !piece) {
      return bad(piece.error());
    } else if (!*piece) {
      return bad("field \"" + std::string(key) + "\" unknown");
    }
  }
  if (const auto problem = manifest_problem(manifest, header && has_size && has_tail)) return bad(*problem);
  return manifest;
}

std::expected<DrbaFusedManifest, Refusal> load_drba_manifest(const std::filesystem::path& path) {
  return load_manifest(path, "fused DistilDRBA", parse_drba_manifest);
}

bool is_drba_fused_manifest(const std::filesystem::path& path) {
  return path.extension() == kDrbaFusedExtension;
}

std::string drba_fused_family(const std::filesystem::path& drba_onnx) {
  return std::format("{}-{}-", piece_stem(drba_onnx), kDrbaFusedDerivation);
}

std::expected<std::filesystem::path, Refusal> derive_drba_fused(const std::filesystem::path& drba_onnx,
                                                                const std::filesystem::path& dir, int height,
                                                                int width) {
  auto sha = sha256_file_known(drba_onnx);
  if (!sha) return std::unexpected(std::move(sha.error()));
  const std::string stem =
      std::format("{}{}x{}-{}", drba_fused_family(drba_onnx), height, width, sha->substr(0, 16));
  std::filesystem::path manifest_path =
      dir / core::path_from_utf8(std::format("{}{}", stem, kDrbaFusedExtension));
  const auto lock = derivation_lock(dir);
  if (!lock) return std::unexpected(lock.error());
  // Already derived: the manifest is written last, its presence says the pieces are there.
  if (const auto text = read_manifest(manifest_path)) {
    if (const auto parsed = parse_drba_manifest(*text); parsed && parsed->height == height &&
                                                        parsed->width == width && !parsed->sizes.empty() &&
                                                        pieces_intact(dir, *parsed))
      return manifest_path;
  }
  auto bytes = read_onnx_bytes(drba_onnx);
  if (!bytes) return std::unexpected(std::move(bytes.error()));
  auto split = analyze_drba(*bytes);
  if (!split) return std::unexpected(std::move(split.error()));
  auto pieces = split_drba(*bytes, *split, height, width);
  if (!pieces) return std::unexpected(std::move(pieces.error()));
  DrbaFusedManifest manifest{.height = height, .width = width, .plan = split->plan};
  for (const DrbaPiece& piece : *pieces) {
    if (auto kept = keep_piece(dir, std::format("{}-{}.onnx", stem, piece.name), piece.model, manifest);
        !kept)
      return std::unexpected(std::move(kept.error()));
  }
  if (auto written = write_manifest(manifest_path, format_drba_manifest(manifest)); !written)
    return std::unexpected(std::move(written.error()));
  return manifest_path;
}

}  // namespace kirari::onnx
