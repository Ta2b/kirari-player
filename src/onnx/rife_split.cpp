#include "onnx/rife_split.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <map>
#include <optional>
#include <set>
#include <string_view>
#include <utility>
#include <vector>

#include "core/file_sync.h"
#include "core/utf8_path.h"
#include "onnx/derived_files.h"
#include "onnx/model_source.h"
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
                                 "RIFE: structure not recognized for the split: " + std::move(detail)});
}

bool same(const std::vector<double>& got, std::initializer_list<double> want) {
  if (got.size() != want.size()) return false;
  std::size_t i = 0;
  for (const double w : want) {
    if (std::abs(got[i++] - w) > 1e-6) return false;
  }
  return true;
}

// A half-pixel linear Resize of scale (1, 1, s, s): s, or 0 if it is not one.
double resize_scale(const Index& index, const OnnxFullNode& node) {
  if (node.op_type != "Resize" || node.inputs.size() != 3 || !node.inputs[1].empty() ||
      !text_is(node, "mode", "linear") || !text_is(node, "coordinate_transformation_mode", "half_pixel") ||
      !node.resize_without_antialias())
    return 0.0;
  const std::vector<double>& scales = index.constant(node.inputs[2]);
  if (scales.size() != 4 || scales[0] != 1.0 || scales[1] != 1.0 || scales[2] != scales[3]) return 0.0;
  return scales[2];
}

// 2, 4, 8, 16 or 32 for a factor 1/d or d; 0 otherwise.
int power_of_two_factor(double value) {
  for (const int d : {2, 4, 8, 16, 32}) {
    if (std::abs(value - d) < 1e-6 || std::abs(value * d - 1.0) < 1e-6) return d;
  }
  return 0;
}

// What the loop over the blocks records to check the glue: the Concat that precedes each block, the flow each
// block adds (fd_k: its "flow" output, multiplied by d if the block reduces) and the GridSamples.
struct Glue {
  std::vector<const OnnxFullNode*> concat;  // the input Concat of each block
  std::vector<std::string> flow;            // fd_k
  std::vector<const OnnxFullNode*> grids;   // the graph's GridSamples
};

// Length of the prefix fd_0 … fd_{n-1} that tensor depends on, or -1 if the flows reached do not form a
// prefix (a skipped flow: the accumulation is not the kernels').
int accumulated_flows(const Index& index, const Glue& glue, const std::string& tensor) {
  const auto seen = index.ancestors(tensor);
  int count = 0;
  while (count < static_cast<int>(glue.flow.size()) &&
         seen.contains(glue.flow[static_cast<std::size_t>(count)]))
    ++count;
  for (std::size_t k = static_cast<std::size_t>(count); k < glue.flow.size(); ++k) {
    if (seen.contains(glue.flow[k])) return -1;
  }
  return count;
}

// The glue the kernels redo, checked on the data flow. The names are not enough: another RIFE from vs-mlrt
// keeps the same module names with another glue (unwarped encodings, unaccumulated flow, another blend), and
// the split would give wrong images without any error. Empty when everything is in order; otherwise what is
// missing.
std::string glue_problem(const Index& index, const OnnxGraph& graph, const RifeSplit& split, const Glue& glue,
                         const OnnxFullNode& mask) {
  const int blocks = split.plan.blocks;
  // One GridSample per block k: it reads the network's input, and its grid depends on the accumulated flow
  // fd_0 … fd_k.
  std::vector<const OnnxFullNode*> warp(static_cast<std::size_t>(blocks), nullptr);
  for (const OnnxFullNode* grid : glue.grids) {
    if (grid->inputs.size() != 2 || grid->outputs.size() != 1)
      return grid->name + ": GridSample with two inputs";
    if (!index.ancestors(grid->inputs[0]).contains("input"))
      return grid->name + ": GridSample that does not read the input frame";
    const int reached = accumulated_flows(index, glue, grid->inputs[1]);
    if (reached < 1 || warp[static_cast<std::size_t>(reached - 1)] != nullptr)
      return grid->name + ": grid that does not accumulate the flow of blocks 0 to k";
    warp[static_cast<std::size_t>(reached - 1)] = grid;
  }
  for (int b = 0; b < blocks; ++b) {
    if (warp[static_cast<std::size_t>(b)] == nullptr) return std::format("no GridSample for block {}", b);
  }
  const OnnxFullNode& first = *glue.concat[0];
  if (!index.ancestors(first.inputs[1]).contains(split.encode_output))
    return "Concat of block 0: input 1 does not come from the encoder";
  for (int b = 1; b < blocks; ++b) {
    const OnnxFullNode& concat = *glue.concat[static_cast<std::size_t>(b)];
    const std::string& warped = warp[static_cast<std::size_t>(b - 1)]->outputs[0];
    // Images and encodings warped by the previous block's flow.
    for (std::size_t i = 0; i < 2U; ++i) {
      if (!index.ancestors(concat.inputs[i]).contains(warped))
        return std::format("Concat of block {}: input {} is not warped by block {}", b, i, b - 1);
    }
    if (accumulated_flows(index, glue, concat.inputs.back()) != b)
      return std::format("Concat of block {}: the flow is not the sum of the flows of blocks 0 to {}", b,
                         b - 1);
  }
  // Output: the image blended by the mask, with the images warped by the final flow.
  if (graph.outputs.size() != 1 || index.producer(graph.outputs[0]) == nullptr)
    return "a single output produced by one node expected";
  const auto seen = index.ancestors(graph.outputs[0]);
  if (!seen.contains(mask.outputs[0]) ||
      !seen.contains(warp[static_cast<std::size_t>(blocks - 1)]->outputs[0]) || !seen.contains("input"))
    return "the output does not blend, through the mask, the frames warped by the final flow";
  return {};
}

// The graph's Resizes, GridSamples and DepthToSpaces: their attributes are those the kernels redo, their
// number is checked further on. The GridSamples are stored in `glue`.
struct OperatorCounts {
  std::size_t resizes = 0;
  std::size_t grids = 0;
  std::size_t shuffles = 0;
};

std::expected<OperatorCounts, Refusal> count_operators(const Index& index, const OnnxGraph& graph,
                                                       Glue& glue) {
  OperatorCounts counts;
  for (const OnnxFullNode& node : graph.nodes) {
    if (node.op_type == "Resize") {
      ++counts.resizes;
      if (resize_scale(index, node) == 0.0)
        return unknown(node.name + ": Resize not linear/half-pixel at a constant scale");
    } else if (node.op_type == "GridSample") {
      ++counts.grids;
      glue.grids.push_back(&node);
      const OnnxAttribute* align = node.attribute("align_corners");
      if (align == nullptr || !align->integer || *align->integer != 1 ||
          !text_is(node, "padding_mode", "border") || !text_is(node, "mode", "bilinear"))
        return unknown(node.name + ": GridSample outside aligned corners, repeated edges, bilinear");
    } else if (node.op_type == "DepthToSpace") {
      ++counts.shuffles;
      const OnnxAttribute* size = node.attribute("blocksize");
      if (size == nullptr || !size->integer || *size->integer != 2 || !text_is(node, "mode", "CRD"))
        return unknown(node.name + ": DepthToSpace outside CRD of block 2");
    }
  }
  return counts;
}

// A block's output cut into flow (4), mask (1) and attributes (8).
bool known_sizes(const Index& index, const OnnxFullNode* sizes) {
  if (sizes == nullptr || sizes->inputs.size() != 2) return false;
  return sizes->outputs.size() == 3 && same(index.constant(sizes->inputs[1]), {4, 1, 8});
}

// The input Concat of block b ≥ 1, in the kernels' layout: warped images, warped encodings, instant, mask,
// attributes, flow (6 inputs).
bool known_glue(const Index& index, const OnnxFullNode& concat, int b) {
  const OnnxFullNode* previous = index.named(block_name(b - 1, "Split"), "Split");
  const std::vector<std::string>& in = concat.inputs;
  return previous != nullptr && in.size() == 6 && previous->outputs.size() == 3 &&
         in[2] == "/Split_output_1" && in[3] == block_name(b - 1, "Split_output_1") &&
         in[4] == block_name(b - 1, "Split_output_2");
}

// The accumulated flow arrives at the block multiplied by 1/d, or as is for d = 1.
bool known_flow(const Index& index, const OnnxFullNode* flow, int d) {
  if (flow == nullptr) return false;
  if (d == 1) return flow->op_type != "Mul";
  return flow->op_type == "Mul" && flow->inputs.size() == 2 &&
         same(index.constant(flow->inputs[1]), {1.0 / static_cast<double>(d)});
}

}  // namespace

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
std::expected<RifeSplit, Refusal> analyze_rife(std::span<const std::byte> model) {
  auto summary = scan_onnx(model);
  if (!summary) return std::unexpected(std::move(summary.error()));
  if (summary->inputs.size() != 1 || summary->inputs[0].name != "input" ||
      summary->inputs[0].dims.size() != 4 || summary->inputs[0].dims[1] != kernels::kFusedInputPlanes ||
      summary->inputs[0].elem_type != static_cast<std::int32_t>(OnnxType::Float16)) {
    return std::unexpected(Refusal{RefusalCode::InputMismatch,
                                   "RIFE: input \"input\" 1 × 11 × H × W in FP16 expected for the split"});
  }
  auto graph = read_onnx_graph(model);
  if (!graph) return std::unexpected(std::move(graph.error()));
  if (graph->has_external_data || graph->has_sparse_initializers || graph->has_subgraphs)
    return std::unexpected(Refusal{RefusalCode::FormatUnsupported,
                                   "RIFE: external weights, sparse initializers or nested graphs"});
  const Index index(*graph);
  RifeSplit split;
  split.elem_type = summary->inputs[0].elem_type;

  // The attributes of all the Resizes and GridSamples: what the kernels redo.
  Glue glue;
  const auto counts = count_operators(index, *graph, glue);
  if (!counts) return std::unexpected(counts.error());
  const auto [resizes, grids, shuffles] = *counts;

  // The encoder.
  const OnnxFullNode* head_split = index.named("/Split", "Split");
  const OnnxFullNode* head_reshape = index.named("/Reshape", "Reshape");
  const OnnxFullNode* encoder = index.named("/encode/cnn3/ConvTranspose", "ConvTranspose");
  if (head_split == nullptr || head_reshape == nullptr || encoder == nullptr ||
      head_split->inputs.size() != 2 || head_split->inputs[0] != "input" ||
      !same(index.constant(head_split->inputs[1]), {6, 1, 2, 2}) || head_reshape->inputs.empty() ||
      head_reshape->inputs[0] != "/Split_output_0" || head_reshape->outputs.size() != 1 ||
      encoder->outputs.size() != 1) {
    return unknown("input split or encoder");
  }
  split.encode_input = head_reshape->outputs[0];
  split.encode_output = encoder->outputs[0];

  // The blocks: as many as "lastconv" ConvTransposes.
  int blocks = 0;
  while (blocks < kernels::kFusedMaxBlocks + 1 &&
         index.named(block_name(blocks, "lastconv/lastconv.0/ConvTranspose"), "ConvTranspose") != nullptr)
    ++blocks;
  if (blocks < 2 || blocks > kernels::kFusedMaxBlocks) return unknown(std::format("{} blocks", blocks));
  split.plan.blocks = blocks;
  glue.concat.assign(static_cast<std::size_t>(blocks), nullptr);
  glue.flow.resize(static_cast<std::size_t>(blocks));
  for (int b = 0; b < blocks; ++b) {
    const auto i = static_cast<std::size_t>(b);
    const OnnxFullNode* last =
        index.named(block_name(b, "lastconv/lastconv.0/ConvTranspose"), "ConvTranspose");
    const OnnxFullNode* first = index.named(block_name(b, "conv0/conv0.0/conv0.0.0/Conv"), "Conv");
    const OnnxFullNode* shuffle =
        index.named(block_name(b, "lastconv/lastconv.1/DepthToSpace"), "DepthToSpace");
    const OnnxFullNode* sizes = index.named(block_name(b, "Split"), "Split");
    if (last == nullptr || first == nullptr || shuffle == nullptr || !known_sizes(index, sizes) ||
        last->outputs.size() != 1 || first->inputs.size() < 2 || shuffle->inputs.empty() ||
        shuffle->inputs[0] != last->outputs[0] || shuffle->outputs.size() != 1)
      return unknown(std::format("block {}", b));
    split.block_input[i] = first->inputs[0];
    split.block_output[i] = last->outputs[0];

    // Input reduction: a Resize of scale 1/d just before the first convolution, or nothing (d = 1).
    int d = 1;
    const OnnxFullNode* source = index.source(first->inputs[0]);
    if (source == nullptr) return unknown(std::format("block {}: input without a producer", b));
    if (source->op_type == "Resize") {
      d = power_of_two_factor(1.0 / resize_scale(index, *source));
      if (d == 0 || source->name != block_name(b, "Resize"))
        return unknown(std::format("block {}: input Resize", b));
      source = index.source(source->inputs[0]);
    }
    split.plan.reduce[i] = d;

    // Output upscale: a Resize of scale d between the DepthToSpace and the Split, or nothing (d = 1).
    const OnnxFullNode* grown = index.named(block_name(b, "Resize_1"), "Resize");
    glue.flow[i] = block_name(b, "Split_output_0");  // d = 1: the flow comes out of the Split as is
    if (d == 1) {
      if (grown != nullptr || index.uncast(sizes->inputs[0]) != shuffle->outputs[0])
        return unknown(std::format("block {}: output", b));
    } else {
      if (grown == nullptr || index.uncast(grown->inputs[0]) != shuffle->outputs[0] ||
          grown->outputs.size() != 1 || index.uncast(sizes->inputs[0]) != grown->outputs[0] ||
          power_of_two_factor(resize_scale(index, *grown)) != d || resize_scale(index, *grown) < 1.0)
        return unknown(std::format("block {}: output Resize", b));
      // The block's flow is multiplied by d.
      const OnnxFullNode* scale = index.named(block_name(b, "Mul"), "Mul");
      if (scale == nullptr || scale->inputs.size() != 2 ||
          scale->inputs[0] != block_name(b, "Split_output_0") ||
          !same(index.constant(scale->inputs[1]), {static_cast<double>(d)}))
        return unknown(std::format("block {}: flow Mul", b));
      if (scale->outputs.size() != 1) return unknown(std::format("block {}: flow Mul", b));
      glue.flow[i] = scale->outputs[0];  // d > 1: the flow multiplied by d
    }

    // What precedes the input: the glue's Concat, whose channel order sets the layout of X_k.
    if (source == nullptr || source->op_type != "Concat")
      return unknown(std::format("block {}: input Concat", b));
    glue.concat[i] = source;
    if (b == 0) {
      if (source->inputs.size() != 3 || source->inputs[0] != "/Split_output_0" ||
          source->inputs[2] != "/Split_output_1")
        return unknown("Concat of block 0");
    } else {
      if (!known_glue(index, *source, b)) return unknown(std::format("Concat of block {}", b));
      if (!known_flow(index, index.source(source->inputs.back()), d))
        return unknown(std::format("block {}: flow multiplied by 1/d", b));
    }
  }
  if (!kernels::rife_fused_plan_valid(split.plan)) return unknown("reduction plan");
  // One GridSample and one DepthToSpace per block, one Resize at the input and one at the output of each
  // block that reduces.
  const auto n = static_cast<std::size_t>(blocks);
  std::size_t expected = 0;
  for (int b = 0; b < blocks; ++b) expected += split.plan.reduce[static_cast<std::size_t>(b)] > 1 ? 2U : 0U;
  if (grids != n || shuffles != n || resizes != expected) return unknown("operator count");
  const OnnxFullNode* mask = index.named("/Sigmoid", "Sigmoid");
  if (mask == nullptr || mask->inputs.size() != 1 || mask->outputs.size() != 1 ||
      mask->inputs[0] != block_name(blocks - 1, "Split_output_1"))
    return unknown("sigmoid mask of the last block");
  if (const std::string problem = glue_problem(index, *graph, split, glue, *mask); !problem.empty())
    return unknown("kernel glue: " + problem);
  return split;
}

std::string rife_piece_name(int index) {
  return index == 0 ? "encode" : std::format("bloc{}", index - 1);
}

std::expected<std::vector<RifePiece>, Refusal> split_rife(std::span<const std::byte> model,
                                                          const RifeSplit& split, int height, int width) {
  if (!kernels::rife_fused_size_valid(split.plan, height, width)) {
    return std::unexpected(
        Refusal{RefusalCode::ShapeInvalid,
                std::format("fused RIFE: size {}x{} that the split does not take", width, height)});
  }
  std::vector<RifePiece> pieces;
  {
    const SplitTensor in{
        .name = split.encode_input, .elem_type = split.elem_type, .dims = {1, 3, height, width}};
    const SplitTensor out{.name = split.encode_output, .elem_type = split.elem_type};
    auto cut = extract_subgraph(model, std::span(&in, 1), std::span(&out, 1), rife_piece_name(0));
    if (!cut) return std::unexpected(std::move(cut.error()));
    pieces.push_back({.name = rife_piece_name(0), .model = std::move(*cut)});
  }
  for (int b = 0; b < split.plan.blocks; ++b) {
    const auto i = static_cast<std::size_t>(b);
    const kernels::FusedDims x = kernels::rife_fused_x(split.plan, b, height, width);
    const SplitTensor in{.name = split.block_input[i],
                         .elem_type = split.elem_type,
                         .dims = {1, x.channels, x.height, x.width}};
    const SplitTensor out{.name = split.block_output[i], .elem_type = split.elem_type};
    auto cut = extract_subgraph(model, std::span(&in, 1), std::span(&out, 1), rife_piece_name(b + 1));
    if (!cut) return std::unexpected(std::move(cut.error()));
    pieces.push_back({.name = rife_piece_name(b + 1), .model = std::move(*cut)});
  }
  return pieces;
}

std::string_view output_name(RifeFusedOutput output) {
  switch (output) {
    case RifeFusedOutput::Image:
      return "image";
    case RifeFusedOutput::Motion:
      return "motion";
    case RifeFusedOutput::ImageCubic:
      return "image-cubic";
  }
  return "image";
}

std::string format_manifest(const RifeFusedManifest& manifest) {
  std::string text = "kirari-rife-fused 1\n";
  text += std::format("output {}\n", output_name(manifest.output));
  text += std::format("size {} {}\n", manifest.height, manifest.width);
  text += "reduce";
  for (int b = 0; b < manifest.plan.blocks; ++b)
    text += std::format(" {}", manifest.plan.reduce[static_cast<std::size_t>(b)]);
  text += '\n';
  for (const std::string& piece : manifest.pieces) text += std::format("piece {}\n", piece);
  text += format_sizes(manifest.sizes);
  text += format_digests(manifest.digests);
  return text;
}

namespace {

std::optional<RifeFusedOutput> output_from_name(std::string_view name) {
  for (const RifeFusedOutput output :
       {RifeFusedOutput::Image, RifeFusedOutput::Motion, RifeFusedOutput::ImageCubic}) {
    if (output_name(output) == name) return output;
  }
  return std::nullopt;
}

// What a read manifest must still check: complete, accepted by the kernels, its pieces and its sizes in
// number. Nothing: it is fine.
std::optional<std::string> manifest_problem(const RifeFusedManifest& manifest, bool complete) {
  if (!complete) return "header, output or size missing";
  if (!kernels::rife_fused_size_valid(manifest.plan, manifest.height, manifest.width))
    return "split or size that the kernels do not take";
  if (manifest.pieces.size() != static_cast<std::size_t>(manifest.plan.blocks) + 1)
    return "number of pieces other than 1 + blocks";
  return piece_count_problem(manifest);
}

}  // namespace

std::expected<RifeFusedManifest, Refusal> parse_manifest(std::string_view text) {
  const auto bad = [](std::string detail) {
    return std::unexpected(
        Refusal{RefusalCode::FieldOutOfRange, "fused RIFE: manifest: " + std::move(detail)});
  };
  RifeFusedManifest manifest;
  bool header = false;
  bool has_output = false;
  bool has_size = false;
  while (const auto line = next_manifest_line(text)) {
    const std::string_view key = line->key;
    std::string_view rest = line->rest;
    const auto number = [&rest] { return next_number(rest); };
    if (key == "kirari-rife-fused") {
      if (rest != "1") return bad("version " + std::string(rest));
      header = true;
    } else if (key == "output") {
      const auto output = output_from_name(rest);
      if (!output) return bad("output \"" + std::string(rest) + "\"");
      manifest.output = *output;
      has_output = true;
    } else if (key == "size") {
      const auto h = number();
      const auto w = h ? number() : std::nullopt;
      if (!h || !w) return bad("unreadable size");
      manifest.height = *h;
      manifest.width = *w;
      has_size = true;
    } else if (key == "reduce") {
      while (!rest.empty()) {
        const auto d = number();
        if (!d || manifest.plan.blocks >= kernels::kFusedMaxBlocks) return bad("unreadable reductions");
        manifest.plan.reduce[static_cast<std::size_t>(manifest.plan.blocks++)] = *d;
      }
    } else if (const auto piece = read_piece_line(key, rest, manifest); !piece) {
      return bad(piece.error());
    } else if (!*piece) {
      return bad("field \"" + std::string(key) + "\" unknown");
    }
  }
  if (const auto problem = manifest_problem(manifest, header && has_output && has_size)) return bad(*problem);
  return manifest;
}

std::expected<RifeFusedManifest, Refusal> load_rife_manifest(const std::filesystem::path& path) {
  return load_manifest(path, "fused RIFE", parse_manifest);
}

bool is_rife_fused_manifest(const std::filesystem::path& path) {
  return path.extension() == kRifeFusedExtension;
}

std::string rife_fused_family(const std::filesystem::path& rife_onnx) {
  return std::format("{}-{}-", piece_stem(rife_onnx), kRifeFusedDerivation);
}

std::expected<std::filesystem::path, Refusal> derive_rife_fused(const std::filesystem::path& rife_onnx,
                                                                const std::filesystem::path& dir, int height,
                                                                int width, RifeFusedOutput output) {
  auto sha = sha256_file_known(rife_onnx);
  if (!sha) return std::unexpected(std::move(sha.error()));
  const std::string stem =
      std::format("{}{}x{}-{}", rife_fused_family(rife_onnx), height, width, sha->substr(0, 16));
  std::filesystem::path manifest_path =
      dir / core::path_from_utf8(std::format("{}-{}{}", stem, output_name(output), kRifeFusedExtension));
  const auto lock = derivation_lock(dir);
  if (!lock) return std::unexpected(lock.error());
  // Already derived: the manifest is written last, its presence says the pieces are there.
  if (const auto text = read_manifest(manifest_path)) {
    if (const auto parsed = parse_manifest(*text); parsed && parsed->height == height &&
                                                   parsed->width == width && !parsed->sizes.empty() &&
                                                   pieces_intact(dir, *parsed))
      return manifest_path;
  }
  auto bytes = read_onnx_bytes(rife_onnx);
  if (!bytes) return std::unexpected(std::move(bytes.error()));
  auto split = analyze_rife(*bytes);
  if (!split) return std::unexpected(std::move(split.error()));
  auto pieces = split_rife(*bytes, *split, height, width);
  if (!pieces) return std::unexpected(std::move(pieces.error()));
  RifeFusedManifest manifest{.output = output, .height = height, .width = width, .plan = split->plan};
  for (const RifePiece& piece : *pieces) {
    if (auto kept = keep_piece(dir, std::format("{}-{}.onnx", stem, piece.name), piece.model, manifest);
        !kept)
      return std::unexpected(std::move(kept.error()));
  }
  if (auto written = write_manifest(manifest_path, format_manifest(manifest)); !written)
    return std::unexpected(std::move(written.error()));
  return manifest_path;
}

}  // namespace kirari::onnx
