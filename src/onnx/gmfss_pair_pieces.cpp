#include "onnx/gmfss_pair_pieces.h"

#include <array>
#include <format>
#include <initializer_list>
#include <optional>
#include <utility>

#include "core/sha256.h"
#include "core/utf8_path.h"
#include "lower/onnx_model.h"
#include "onnx/derived_files.h"
#include "onnx/gmflow_attention_native.h"
#include "onnx/gmflow_mlp.h"
#include "onnx/gmflow_native.h"
#include "onnx/gmflow_onnx_view.h"
#include "onnx/gmflow_propagation.h"
#include "onnx/gmfss_fused.h"
#include "onnx/gmfss_pair_native.h"
#include "onnx/model_source.h"
#include "onnx/onnx_scan.h"

namespace kirari::onnx {
namespace {

constexpr std::string_view kHeader = "kirari-gmfss-pieces";
constexpr std::array kAll{GmfssPiece::Encode, GmfssPiece::Mask, GmfssPiece::Metric};

struct Seen {
  bool header = false;
  bool size = false;
};

// A "key rest" line of the manifest; nothing: read.
std::optional<std::string> read_field(std::string_view key, std::string_view rest,
                                      GmfssPiecesManifest& manifest, Seen& seen) {
  if (key == kHeader) {
    if (rest != "1") return "version " + std::string(rest);
    seen.header = true;
  } else if (key == "size") {
    if (auto problem = read_size(rest, manifest.height, manifest.width)) return problem;
    seen.size = true;
  } else if (const auto piece = read_piece_line(key, rest, manifest); !piece) {
    return piece.error();
  } else if (!*piece) {
    return "field \"" + std::string(key) + "\" unknown";
  }
  return std::nullopt;
}

SplitTensor half_tensor(std::string name, std::initializer_list<std::int64_t> dims) {
  return {.name = std::move(name), .elem_type = static_cast<std::int32_t>(OnnxType::Float16), .dims = dims};
}

// The pair as our kernels redo it: the readers of the native kernels follow GMFlow's transformer, its
// projections and every convolution node by node.
std::expected<void, Refusal> recognized(std::span<const std::byte> bytes) {
  const auto model = lower::onnx::read_onnx(bytes);
  if (!model) return refuse(RefusalCode::ModelUnreadable, model.error().detail);
  const OnnxView view(*model);
  if (auto ok = gmflow_full_flow(view); !ok) return std::unexpected(std::move(ok.error()));
  if (auto ok = gmflow_attention(view); !ok) return std::unexpected(std::move(ok.error()));
  if (auto ok = gmflow_mlp(view); !ok) return std::unexpected(std::move(ok.error()));
  if (auto ok = gmflow_propagation(view); !ok) return std::unexpected(std::move(ok.error()));
  if (auto ok = gmflow_backbone(view); !ok) return std::unexpected(std::move(ok.error()));
  if (auto ok = gmflow_upsampler(view); !ok) return std::unexpected(std::move(ok.error()));
  if (auto ok = gmfss_pair_nets(view); !ok) return std::unexpected(std::move(ok.error()));
  return {};
}

}  // namespace

std::string_view piece_name(GmfssPiece piece) {
  switch (piece) {
    case GmfssPiece::Encode:
      return "encode";
    case GmfssPiece::Mask:
      return "mask";
    case GmfssPiece::Metric:
      return "metric";
  }
  return "?";
}

SplitPiece gmfss_piece(GmfssPiece piece, int height, int width) {
  const std::int64_t h = height;
  const std::int64_t w = width;
  SplitPiece cut{.name = std::string(piece_name(piece)), .inputs = {}, .outputs = {}};
  switch (piece) {
    case GmfssPiece::Encode:
      cut.inputs = {half_tensor("frames", {1, 6, 2 * h, 2 * w})};
      cut.outputs = {
          half_tensor("feature0_1", {1, 64, h, w}),
          half_tensor("feature1_1", {1, 64, h, w}),
          half_tensor("source0_2", {1, 128, h / 2, w / 2}),
          half_tensor("source1_2", {1, 128, h / 2, w / 2}),
          half_tensor("source0_3", {1, 192, h / 4, w / 4}),
          half_tensor("source1_3", {1, 192, h / 4, w / 4}),
          half_tensor("half0", {1, 3, h, w}),
          half_tensor("half1", {1, 3, h, w}),
          half_tensor("/flownet/backbone/trident_conv/Conv_output_0", {2, 128, h / 4, w / 4}),
          half_tensor("/flownet/backbone/trident_conv/Conv_1_output_0", {2, 128, h / 8, w / 8}),
      };
      break;
    case GmfssPiece::Mask:
      cut.inputs = {half_tensor("/flownet/Concat_65_output_0", {2, 130, h / 4, w / 4})};
      cut.outputs = {half_tensor("/flownet/upsampler/upsampler.2/Conv_output_0", {2, 144, h / 4, w / 4})};
      break;
    case GmfssPiece::Metric:
      cut.inputs = {half_tensor("/metricnet/Concat_30_output_0", {1, 14, h, w})};
      cut.outputs = {half_tensor("/metricnet/Mul_9_output_0", {1, 2, h, w})};
      break;
  }
  return cut;
}

std::string format_gmfss_pieces_manifest(const GmfssPiecesManifest& manifest) {
  std::string text = std::format("{} 1\n", kHeader);
  text += std::format("size {} {}\n", manifest.height, manifest.width);
  for (const std::string& piece : manifest.pieces) text += std::format("piece {}\n", piece);
  text += format_sizes(manifest.sizes);
  text += format_digests(manifest.digests);
  return text;
}

std::expected<GmfssPiecesManifest, Refusal> parse_gmfss_pieces_manifest(std::string_view text) {
  const auto bad = [](std::string detail) {
    return std::unexpected(
        Refusal{RefusalCode::FieldOutOfRange, "GMFSS pair in pieces: manifest: " + std::move(detail)});
  };
  GmfssPiecesManifest manifest;
  Seen seen;
  while (const auto line = next_manifest_line(text)) {
    if (auto problem = read_field(line->key, line->rest, manifest, seen)) return bad(std::move(*problem));
  }
  if (!seen.header || !seen.size) return bad("header or size missing");
  if (!gmfss_fusion_size_valid(manifest.height, manifest.width))
    return bad("size that the kernels do not take");
  if (manifest.pieces.size() != 1 + kGmfssPieces) return bad("the pair and its three pieces expected");
  if (manifest.sizes.size() != manifest.pieces.size() || manifest.digests.size() != manifest.pieces.size())
    return bad("a size and a fingerprint per piece expected");
  return manifest;
}

std::expected<GmfssPiecesManifest, Refusal> load_gmfss_pieces_manifest(const std::filesystem::path& path) {
  return load_manifest(path, "GMFSS pair in pieces", parse_gmfss_pieces_manifest);
}

bool is_gmfss_pieces_manifest(const std::filesystem::path& path) {
  return path.extension() == kGmfssPiecesExtension;
}

std::expected<std::filesystem::path, Refusal> derive_gmfss_pieces(const std::filesystem::path& pair,
                                                                  int height, int width) {
  if (!gmfss_fusion_size_valid(height, width))
    return refuse(
        RefusalCode::ShapeInvalid,
        std::format("GMFSS pair in pieces: fusion of {}x{}, multiples of 32 expected", width, height));
  auto sha = core::sha256_file_known(pair);
  if (!sha) return std::unexpected(std::move(sha.error()));
  const std::filesystem::path dir = pair.parent_path();
  const std::string stem = std::format("{}-{}-{}x{}-{}", piece_stem(pair), kGmfssPiecesDerivation, height,
                                       width, sha->substr(0, 16));
  std::filesystem::path manifest_path = dir / core::path_from_utf8(stem + std::string(kGmfssPiecesExtension));
  const std::string pair_name = core::to_utf8(pair.filename());
  if (auto portable = portable_piece(pair_name); !portable)
    return std::unexpected(std::move(portable.error()));
  const auto lock = derivation_lock(dir);
  if (!lock) return std::unexpected(lock.error());
  // Already derived: the manifest is written last, its presence says the pieces are there.
  if (const auto text = read_manifest(manifest_path)) {
    if (const auto parsed = parse_gmfss_pieces_manifest(*text);
        parsed && parsed->height == height && parsed->width == width && parsed->pieces.front() == pair_name &&
        pieces_intact(dir, *parsed))
      return manifest_path;
  }
  auto bytes = read_onnx_bytes(pair);
  if (!bytes) return std::unexpected(std::move(bytes.error()));
  if (auto ok = recognized(*bytes); !ok) return std::unexpected(std::move(ok.error()));
  std::vector<SplitPiece> cuts;
  cuts.reserve(kGmfssPieces);
  for (const GmfssPiece piece : kAll) cuts.push_back(gmfss_piece(piece, height, width));
  auto models = extract_subgraphs(*bytes, cuts);
  if (!models) return std::unexpected(std::move(models.error()));
  GmfssPiecesManifest manifest{
      .height = height, .width = width, .pieces = {pair_name}, .sizes = {bytes->size()}, .digests = {*sha}};
  for (std::size_t i = 0; i < cuts.size(); ++i) {
    if (auto kept = keep_piece(dir, std::format("{}-{}.onnx", stem, cuts[i].name), (*models)[i], manifest);
        !kept)
      return std::unexpected(std::move(kept.error()));
  }
  if (auto written = write_manifest(manifest_path, format_gmfss_pieces_manifest(manifest)); !written)
    return std::unexpected(std::move(written.error()));
  return manifest_path;
}

}  // namespace kirari::onnx
