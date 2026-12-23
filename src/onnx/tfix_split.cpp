#include "onnx/tfix_split.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <optional>
#include <utility>

#include "core/file_sync.h"
#include "core/sha256.h"
#include "core/utf8_path.h"
#include "kernels/spec/tfix_fused.h"
#include "onnx/derived_files.h"
#include "onnx/model_source.h"
#include "onnx/onnx_scan.h"
#include "onnx/onnx_split.h"
#include "onnx/split_index.h"

namespace kirari::onnx {
namespace {

using split::Index;
using split::text_is;

std::unexpected<Refusal> unknown(std::string detail) {
  return std::unexpected(
      Refusal{RefusalCode::ModelMismatch,
              "TemporalFix: structure not recognized for the split: " + std::move(detail)});
}

std::string block_node(int b, std::string_view tail) {
  return std::format("/aligner/blocks.{}/{}", b, tail);
}

// Is the constant input input of node name equal to values?
bool constant_is(const Index& index, const std::string& name, std::size_t input,
                 std::span<const double> values) {
  const OnnxFullNode* node = index.named(name);
  if (node == nullptr || input >= node->inputs.size()) return false;
  const std::vector<double>& got = index.constant(node->inputs[input]);
  if (got.size() != values.size()) return false;
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (std::abs(got[i] - values[i]) > 1e-9) return false;
  }
  return true;
}

// What the kernels redo and must be as they redo it: half-pixel linear Resize without antialiasing, bilinear
// GridSample with zeros outside, without align_corners; nothing: correct.
std::optional<std::string> operator_problem(const OnnxGraph& graph) {
  int grids = 0;
  for (const OnnxFullNode& node : graph.nodes) {
    if (node.op_type == "Resize") {
      const OnnxAttribute* mode = node.attribute("coordinate_transformation_mode");
      const bool half_pixel = mode == nullptr || (mode->text && *mode->text == "half_pixel");
      if (!text_is(node, "mode", "linear") || !half_pixel || !node.resize_without_antialias())
        return std::format("{}: Resize other than half-pixel linear", node.name);
    } else if (node.op_type == "GridSample") {
      ++grids;
      const OnnxAttribute* align = node.attribute("align_corners");
      const OnnxAttribute* padding = node.attribute("padding_mode");
      const bool zeros = padding == nullptr || (padding->text && *padding->text == "zeros");
      if (!text_is(node, "mode", "bilinear") || !zeros ||
          (align != nullptr && align->integer.value_or(0) != 0))
        return std::format("{}: GridSample other than bilinear with zeros", node.name);
    }
  }
  if (grids != 5) return std::format("{} GridSample instead of 5", grids);
  return std::nullopt;
}

// The blurs before the reductions, whose weights the kernels hard-code: 1 4 6 4 1 / 16 in both directions, on
// each channel; nothing: correct.
std::optional<std::string> blur_problem(const Index& index) {
  constexpr std::array<double, 5> kTaps{1.0 / 16, 4.0 / 16, 6.0 / 16, 4.0 / 16, 1.0 / 16};
  constexpr std::size_t kPlane = kTaps.size() * kTaps.size();
  for (const std::string_view name : {"/aligner/Conv", "/aligner/Conv_1", "/aligner/Conv_2",
                                      "/aligner/Conv_3", "/Conv", "/Conv_1", "/Conv_2", "/Conv_3"}) {
    const OnnxFullNode* conv = index.named(std::string(name), "Conv");
    if (conv == nullptr || conv->inputs.size() < 2) return std::format("{}: blur missing", name);
    const std::vector<double>& weights = index.constant(conv->inputs[1]);
    bool binomial = !weights.empty() && weights.size() % kPlane == 0;
    for (std::size_t i = 0; binomial && i < weights.size(); ++i) {
      const std::size_t at = i % kPlane;
      binomial = std::abs(weights[i] - kTaps[at / kTaps.size()] * kTaps[at % kTaps.size()]) <= 1e-9;
    }
    if (!binomial) return std::format("{}: blur other than the 5 × 5 binomial", name);
  }
  return std::nullopt;
}

// The three flow blocks: their input Concat and their last convolution, noted in split; nothing: correct.
std::optional<std::string> blocks_problem(const Index& index, TfixSplit& split) {
  for (int b = 0; b < kernels::kTfixLevels; ++b) {
    const OnnxFullNode* first = index.named(block_node(b, "conv0/conv0.0/conv0.0.0/Conv"), "Conv");
    const OnnxFullNode* last = index.named(block_node(b, "out_conv/Conv"), "Conv");
    if (first == nullptr || last == nullptr || first->inputs.empty() || last->outputs.size() != 1)
      return std::format("block {}", b);
    const OnnxFullNode* concat = index.producer(first->inputs[0]);
    // X0: five pieces (images, features, time); X1, X2: the 24 channels then the flow.
    const std::size_t arity = b == 0 ? 5U : 2U;
    if (concat == nullptr || concat->op_type != "Concat" || concat->inputs.size() != arity)
      return std::format("block {}: input Concat", b);
    split.block_input.push_back(first->inputs[0]);
    split.block_output.push_back(last->outputs[0]);
  }
  if (index.named(block_node(3, "conv0/conv0.0/conv0.0.0/Conv")) != nullptr) return "more than three blocks";

  return std::nullopt;
}

// The confidence head, the times of the six supports and the blend's constants that the kernels hard-code;
// nothing: correct.
std::optional<std::string> head_problem(const Index& index, const TfixSplit& split) {
  const OnnxFullNode* conf_in = index.named("/conf_head/net/net.0/net.0.0/Conv", "Conv");
  const OnnxFullNode* conf_out = index.named("/conf_head/net/net.2/Conv", "Conv");
  const OnnxFullNode* conf_concat = index.producer(split.conf_input);
  if (conf_in == nullptr || conf_out == nullptr || conf_in->inputs.empty() ||
      conf_in->inputs[0] != split.conf_input || conf_out->outputs.size() != 1 ||
      conf_out->outputs[0] != split.conf_output || conf_concat == nullptr ||
      conf_concat->op_type != "Concat" || conf_concat->inputs.size() != 9)
    return "confidence head";

  // The times of the six supports, and the blend's constants that the kernels hard-code.
  const std::vector<double> times(kernels::kTfixTime.begin(), kernels::kTfixTime.end());
  if (!constant_is(index, "/Expand", 0, times)) return "support times";
  const struct {
    const char* node;
    double value;
  } mix[] = {
      {"/Sub_6", 0.60009765625}, {"/Mul_16", 12.0}, {"/Add_7", 1.0}, {"/Add_8", 0.5}, {"/Mul_19", 4.0}};
  for (const auto& want : mix) {
    if (!constant_is(index, want.node, 1, std::span(&want.value, 1)))
      return std::format("{}: blend constant different", want.node);
  }
  return std::nullopt;
}

}  // namespace

std::string_view role_name(TfixRole role) {
  return role == TfixRole::Encoder ? "encoder" : "window";
}

std::size_t tfix_piece_count(TfixRole role) {
  return role == TfixRole::Encoder ? 1U : 4U;
}

std::expected<TfixSplit, Refusal> analyze_tfix(std::span<const std::byte> model) {
  // The pieces are cut in FP16 (split_tfix): an FP32 export would give inputs of the wrong type.
  auto summary = scan_onnx(model);
  if (!summary) return std::unexpected(std::move(summary.error()));
  if (summary->inputs.empty() || std::ranges::any_of(summary->inputs, [](const OnnxInput& in) {
        return in.elem_type != static_cast<std::int32_t>(OnnxType::Float16);
      })) {
    return std::unexpected(
        Refusal{RefusalCode::InputMismatch, "TemporalFix: FP16 inputs expected for the split"});
  }
  auto graph = read_onnx_graph(model);
  if (!graph) return std::unexpected(std::move(graph.error()));
  if (graph->has_subgraphs)
    return std::unexpected(Refusal{RefusalCode::ModelMismatch, "TemporalFix: nested graphs not split"});
  const Index index(*graph);
  TfixSplit split;

  const OnnxFullNode* encode_in = index.named("/encode/cnn0/Conv", "Conv");
  const OnnxFullNode* encode_out = index.named("/encode/Resize", "Resize");
  if (encode_in == nullptr || encode_out == nullptr || encode_in->inputs.empty() ||
      encode_in->inputs[0] != split.encode_input || encode_out->outputs.size() != 1 ||
      encode_out->outputs[0] != split.encode_output || encode_out->inputs.empty() ||
      encode_out->inputs[0] != split.encode_last)
    return unknown("encoder");

  if (auto problem = blocks_problem(index, split)) return unknown(*problem);
  if (auto problem = head_problem(index, split)) return unknown(*problem);
  if (const auto problem = operator_problem(*graph)) return unknown(*problem);
  if (const auto problem = blur_problem(index)) return unknown(*problem);
  return split;
}

std::expected<std::vector<TfixPiece>, Refusal> split_tfix(std::span<const std::byte> model,
                                                          const TfixSplit& split, TfixRole role, int height,
                                                          int width) {
  if (!kernels::tfix_size_valid(height, width)) {
    return std::unexpected(
        Refusal{RefusalCode::ShapeInvalid,
                std::format("fused TemporalFix: size {}x{} that the split does not take", width, height)});
  }
  const auto cut_of = [](std::string name, const std::string& input, std::vector<std::int64_t> dims,
                         const std::string& output) {
    constexpr auto kHalf = static_cast<std::int32_t>(OnnxType::Float16);
    return SplitPiece{.name = std::move(name),
                      .inputs = {{.name = input, .elem_type = kHalf, .dims = std::move(dims)}},
                      .outputs = {{.name = output, .elem_type = kHalf}}};
  };
  std::vector<SplitPiece> cuts;
  if (role == TfixRole::Encoder) {
    cuts.push_back(
        cut_of("encode", split.encode_input, {1, kernels::kTfixImage, height, width}, split.encode_output));
  } else {
    for (int b = 0; b < kernels::kTfixLevels; ++b) {
      const auto i = static_cast<std::size_t>(b);
      const kernels::TfixDims x = kernels::tfix_block_x(b, height, width);
      cuts.push_back(cut_of(std::format("bloc{}", b), split.block_input[i],
                            {kernels::kTfixSupports, x.channels, x.height, x.width}, split.block_output[i]));
    }
    const kernels::TfixDims half = kernels::tfix_level(2, height, width);
    cuts.push_back(cut_of("conf", split.conf_input,
                          {kernels::kTfixSupports, kernels::kTfixConf, half.height, half.width},
                          split.conf_output));
  }
  return split::cut_pieces<TfixPiece>(model, std::move(cuts));
}

std::string format_tfix_manifest(const TfixFusedManifest& manifest) {
  std::string text = "kirari-tfix-fused 1\n";
  text += std::format("role {}\n", role_name(manifest.role));
  text += std::format("size {} {}\n", manifest.height, manifest.width);
  text += std::format("half {}\n", manifest.half ? 1 : 0);
  for (const std::string& piece : manifest.pieces) text += std::format("piece {}\n", piece);
  text += format_sizes(manifest.sizes);
  text += format_digests(manifest.digests);
  return text;
}

namespace {

struct ManifestSeen {
  bool header = false;
  bool role = false;
  bool size = false;
  bool half = false;
};

// A "key rest" line of the manifest; nothing: read.
std::optional<std::string> read_field(std::string_view key, std::string_view rest,
                                      TfixFusedManifest& manifest, ManifestSeen& seen) {
  if (key == "kirari-tfix-fused") {
    if (rest != "1") return "version " + std::string(rest);
    seen.header = true;
  } else if (key == "role") {
    if (rest != "encoder" && rest != "window") return "role \"" + std::string(rest) + "\"";
    manifest.role = rest == "encoder" ? TfixRole::Encoder : TfixRole::Window;
    seen.role = true;
  } else if (key == "size") {
    if (auto problem = read_size(rest, manifest.height, manifest.width)) return problem;
    seen.size = true;
  } else if (key == "half") {
    if (rest != "0" && rest != "1") return "unreadable half size";
    manifest.half = rest == "1";
    seen.half = true;
  } else if (const auto piece = read_piece_line(key, rest, manifest); !piece) {
    return piece.error();
  } else if (!*piece) {
    return "field \"" + std::string(key) + "\" unknown";
  }
  return std::nullopt;
}

// The whole manifest, once read; nothing: correct.
std::optional<std::string> manifest_problem(const TfixFusedManifest& manifest, const ManifestSeen& seen) {
  if (!seen.header || !seen.role || !seen.size || !seen.half)
    return "header, role, size or half size missing";
  if (!kernels::tfix_size_valid(manifest.height, manifest.width)) return "size that the kernels do not take";
  if (manifest.pieces.size() != tfix_piece_count(manifest.role))
    return "number of pieces other than the role's";
  return piece_count_problem(manifest);
}

}  // namespace

std::expected<TfixFusedManifest, Refusal> parse_tfix_manifest(std::string_view text) {
  const auto bad = [](std::string detail) {
    return std::unexpected(
        Refusal{RefusalCode::FieldOutOfRange, "fused TemporalFix: manifest: " + std::move(detail)});
  };
  TfixFusedManifest manifest;
  ManifestSeen seen;
  while (const auto line = next_manifest_line(text)) {
    if (auto problem = read_field(line->key, line->rest, manifest, seen)) return bad(std::move(*problem));
  }
  if (auto problem = manifest_problem(manifest, seen)) return bad(std::move(*problem));
  return manifest;
}

std::expected<TfixFusedManifest, Refusal> load_tfix_manifest(const std::filesystem::path& path) {
  return load_manifest(path, "fused TemporalFix", parse_tfix_manifest);
}

bool is_tfix_fused_manifest(const std::filesystem::path& path) {
  return path.extension() == kTfixFusedExtension;
}

std::string tfix_fused_family(const std::filesystem::path& onnx, TfixRole role, bool half) {
  return std::format("{}-{}-{}{}-", piece_stem(onnx), kTfixFusedDerivation, role_name(role),
                     half ? "-half" : "");
}

std::expected<std::filesystem::path, Refusal> derive_tfix_fused(const std::filesystem::path& onnx,
                                                                const std::filesystem::path& dir,
                                                                TfixRole role, int height, int width,
                                                                bool half) {
  auto sha = core::sha256_file_known(onnx);
  if (!sha) return std::unexpected(std::move(sha.error()));
  const std::string stem =
      std::format("{}{}x{}-{}", tfix_fused_family(onnx, role, half), height, width, sha->substr(0, 16));
  std::filesystem::path manifest_path =
      dir / core::path_from_utf8(std::format("{}{}", stem, kTfixFusedExtension));
  const auto lock = derivation_lock(dir);
  if (!lock) return std::unexpected(lock.error());
  // Already derived: the manifest is written last, its presence says the pieces are there.
  if (const auto text = read_manifest(manifest_path)) {
    if (const auto parsed = parse_tfix_manifest(*text);
        parsed && parsed->role == role && parsed->height == height && parsed->width == width &&
        parsed->half == half && !parsed->sizes.empty() && pieces_intact(dir, *parsed))
      return manifest_path;
  }
  auto bytes = read_onnx_bytes(onnx);
  if (!bytes) return std::unexpected(std::move(bytes.error()));
  auto split = analyze_tfix(*bytes);
  if (!split) return std::unexpected(std::move(split.error()));
  auto pieces = split_tfix(*bytes, *split, role, height, width);
  if (!pieces) return std::unexpected(std::move(pieces.error()));
  TfixFusedManifest manifest{.role = role, .height = height, .width = width, .half = half};
  for (const TfixPiece& piece : *pieces) {
    if (auto kept = keep_piece(dir, std::format("{}-{}.onnx", stem, piece.name), piece.model, manifest);
        !kept)
      return std::unexpected(std::move(kept.error()));
  }
  if (auto written = write_manifest(manifest_path, format_tfix_manifest(manifest)); !written)
    return std::unexpected(std::move(written.error()));
  return manifest_path;
}

}  // namespace kirari::onnx
