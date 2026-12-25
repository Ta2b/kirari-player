#include "onnx/gmfss_pieces.h"

#include <format>
#include <optional>
#include <utility>

#include "core/sha256.h"
#include "core/utf8_path.h"
#include "onnx/derived_files.h"
#include "onnx/gmfss_fused.h"
#include "onnx/model_source.h"
#include "onnx/onnx_scan.h"

namespace kirari::onnx {
namespace {

struct Seen {
  bool header = false;
  bool size = false;
};

// A "key rest" line of the manifest; nothing: read.
std::optional<std::string> read_field(const GmfssCut& cut, std::string_view key, std::string_view rest,
                                      GmfssPiecesManifest& manifest, Seen& seen) {
  if (key == cut.header) {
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

}  // namespace

SplitTensor half_tensor(std::string name, std::initializer_list<std::int64_t> dims) {
  return {.name = std::move(name), .elem_type = static_cast<std::int32_t>(OnnxType::Float16), .dims = dims};
}

bool is_manifest_of(const GmfssCut& cut, const std::filesystem::path& path) {
  return path.extension() == cut.extension;
}

std::string format_gmfss_pieces(const GmfssCut& cut, const GmfssPiecesManifest& manifest) {
  std::string text = std::format("{} 1\n", cut.header);
  text += std::format("size {} {}\n", manifest.height, manifest.width);
  for (const std::string& piece : manifest.pieces) text += std::format("piece {}\n", piece);
  text += format_sizes(manifest.sizes);
  text += format_digests(manifest.digests);
  return text;
}

std::expected<GmfssPiecesManifest, Refusal> parse_gmfss_pieces(const GmfssCut& cut, std::string_view text) {
  const auto bad = [&](std::string_view detail) {
    return refuse(RefusalCode::FieldOutOfRange, std::format("{}: manifest: {}", cut.title, detail));
  };
  GmfssPiecesManifest manifest;
  Seen seen;
  while (const auto line = next_manifest_line(text)) {
    if (const auto problem = read_field(cut, line->key, line->rest, manifest, seen)) return bad(*problem);
  }
  if (!seen.header || !seen.size) return bad("header or size missing");
  if (!gmfss_fusion_size_valid(manifest.height, manifest.width))
    return bad("size that the kernels do not take");
  if (manifest.pieces.size() != 1 + cut.pieces)
    return bad(std::format("the graph and its {} pieces expected", cut.pieces));
  if (manifest.sizes.size() != manifest.pieces.size() || manifest.digests.size() != manifest.pieces.size())
    return bad("a size and a fingerprint per piece expected");
  return manifest;
}

std::expected<GmfssPiecesManifest, Refusal> load_gmfss_pieces(const GmfssCut& cut,
                                                              const std::filesystem::path& path) {
  return load_manifest(path, cut.title, [&](std::string_view text) { return parse_gmfss_pieces(cut, text); });
}

std::expected<std::filesystem::path, Refusal> derive_gmfss_cut(const GmfssCut& cut,
                                                               const std::filesystem::path& graph, int height,
                                                               int width, const GmfssCuts& cuts) {
  if (!gmfss_fusion_size_valid(height, width))
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("{}: fusion of {}x{}, multiples of 32 expected", cut.title, width, height));
  auto sha = core::sha256_file_known(graph);
  if (!sha) return std::unexpected(std::move(sha.error()));
  const std::filesystem::path dir = graph.parent_path();
  const std::string stem =
      std::format("{}-{}-{}x{}-{}", piece_stem(graph), cut.derivation, height, width, sha->substr(0, 16));
  std::filesystem::path manifest_path = dir / core::path_from_utf8(stem + std::string(cut.extension));
  const std::string graph_name = core::to_utf8(graph.filename());
  if (auto portable = portable_piece(graph_name); !portable)
    return std::unexpected(std::move(portable.error()));
  const auto lock = derivation_lock(dir);
  if (!lock) return std::unexpected(lock.error());
  // Already derived: the manifest is written last, its presence says the pieces are there.
  if (const auto text = read_manifest(manifest_path)) {
    if (const auto parsed = parse_gmfss_pieces(cut, *text);
        parsed && parsed->height == height && parsed->width == width &&
        parsed->pieces.front() == graph_name && pieces_intact(dir, *parsed))
      return manifest_path;
  }
  auto bytes = read_onnx_bytes(graph);
  if (!bytes) return std::unexpected(std::move(bytes.error()));
  const auto wanted = cuts(*bytes);
  if (!wanted) return std::unexpected(wanted.error());
  auto models = extract_subgraphs(*bytes, *wanted);
  if (!models) return std::unexpected(std::move(models.error()));
  GmfssPiecesManifest manifest{
      .height = height, .width = width, .pieces = {graph_name}, .sizes = {bytes->size()}, .digests = {*sha}};
  for (std::size_t i = 0; i < wanted->size(); ++i) {
    if (auto kept =
            keep_piece(dir, std::format("{}-{}.onnx", stem, (*wanted)[i].name), (*models)[i], manifest);
        !kept)
      return std::unexpected(std::move(kept.error()));
  }
  if (auto written = write_manifest(manifest_path, format_gmfss_pieces(cut, manifest)); !written)
    return std::unexpected(std::move(written.error()));
  return manifest_path;
}

}  // namespace kirari::onnx
