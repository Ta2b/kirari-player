#include "onnx/gmfss_pair_split.h"

#include <algorithm>
#include <cstdint>
#include <format>
#include <optional>
#include <system_error>
#include <utility>

#include "core/file_sync.h"
#include "core/sha256.h"
#include "core/utf8_path.h"
#include "onnx/derived_files.h"
#include "onnx/gmfss_fused.h"
#include "onnx/onnx_scan.h"

namespace kirari::onnx {
namespace {

constexpr std::string_view kHeader = "kirari-gmfss-pair";

// The reduced motion fits in the fusion, in multiples of 32; 0 × 0: no reduction.
bool motion_valid(const GmfssPairManifest& m) {
  if (m.motion_height == 0 && m.motion_width == 0) return true;
  return m.motion_height >= 32 && m.motion_width >= 32 && m.motion_height % 32 == 0 &&
         m.motion_width % 32 == 0 && m.motion_height <= m.height && m.motion_width <= m.width;
}

struct Seen {
  bool header = false;
  bool size = false;
};

// A "key rest" line of the manifest; nothing: read.
std::optional<std::string> read_field(std::string_view key, std::string_view rest,
                                      GmfssPairManifest& manifest, Seen& seen) {
  if (key == kHeader) {
    if (rest != "2") return "version " + std::string(rest);
    seen.header = true;
  } else if (key == "size") {
    if (auto problem = read_size(rest, manifest.height, manifest.width)) return problem;
    seen.size = true;
  } else if (key == "motion") {
    if (auto problem = read_size(rest, manifest.motion_height, manifest.motion_width)) return problem;
  } else if (const auto piece = read_piece_line(key, rest, manifest); !piece) {
    return piece.error();
  } else if (!*piece) {
    return "field \"" + std::string(key) + "\" unknown";
  }
  return std::nullopt;
}

}  // namespace

std::string format_gmfss_pair_manifest(const GmfssPairManifest& manifest) {
  std::string text = std::format("{} 2\n", kHeader);
  text += std::format("size {} {}\n", manifest.height, manifest.width);
  if (manifest.motion_height > 0)
    text += std::format("motion {} {}\n", manifest.motion_height, manifest.motion_width);
  for (const std::string& piece : manifest.pieces) text += std::format("piece {}\n", piece);
  text += format_sizes(manifest.sizes);
  text += format_digests(manifest.digests);
  return text;
}

std::expected<GmfssPairManifest, Refusal> parse_gmfss_pair_manifest(std::string_view text) {
  const auto bad = [](std::string detail) {
    return std::unexpected(
        Refusal{RefusalCode::FieldOutOfRange, "native GMFSS: pair manifest: " + std::move(detail)});
  };
  GmfssPairManifest manifest;
  Seen seen;
  while (const auto line = next_manifest_line(text)) {
    if (auto problem = read_field(line->key, line->rest, manifest, seen)) return bad(std::move(*problem));
  }
  if (!seen.header || !seen.size) return bad("header or size missing");
  if (!gmfss_fusion_size_valid(manifest.height, manifest.width))
    return bad("size that the kernels do not take");
  if (!motion_valid(manifest)) return bad("motion size that GMFlow does not take");
  if (manifest.pieces.size() != 1) return bad("the weights pair alone expected");
  if (manifest.sizes.size() != 1 || manifest.digests.size() != 1)
    return bad("one size and one fingerprint expected");
  return manifest;
}

std::expected<GmfssPairManifest, Refusal> load_gmfss_pair_manifest(const std::filesystem::path& path) {
  return load_manifest(path, "native GMFSS", parse_gmfss_pair_manifest);
}

bool is_gmfss_pair_manifest(const std::filesystem::path& path) {
  return path.extension() == kGmfssPairExtension;
}

std::expected<std::filesystem::path, Refusal> derive_gmfss_pair(const std::filesystem::path& pair, int height,
                                                                int width, int motion_height,
                                                                int motion_width) {
  if (!gmfss_fusion_size_valid(height, width))
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("native GMFSS: fusion of {}x{}, multiples of 32 expected", width, height));
  if (!motion_valid(
          {.height = height, .width = width, .motion_height = motion_height, .motion_width = motion_width}))
    return refuse(RefusalCode::ShapeInvalid, std::format("native GMFSS: motion of {}x{} outside the fusion",
                                                         motion_width, motion_height));
  auto sha = core::sha256_file_known(pair);
  if (!sha) return std::unexpected(std::move(sha.error()));
  const std::filesystem::path dir = pair.parent_path();
  const std::string stem = piece_stem(pair);
  const std::string motion = motion_height > 0 ? std::format("-m{}x{}", motion_height, motion_width) : "";
  const std::string name =
      std::format("{}-{}-{}x{}{}-{}", stem, kGmfssPairDerivation, height, width, motion, sha->substr(0, 16));
  std::filesystem::path manifest_path = dir / core::path_from_utf8(name + std::string(kGmfssPairExtension));
  const std::string weights_name = core::to_utf8(pair.filename());
  if (auto portable = portable_piece(weights_name); !portable)
    return std::unexpected(std::move(portable.error()));
  const auto lock = derivation_lock(dir);
  if (!lock) return std::unexpected(lock.error());
  if (const auto text = read_manifest(manifest_path)) {
    if (const auto parsed = parse_gmfss_pair_manifest(*text);
        parsed && parsed->height == height && parsed->width == width &&
        parsed->motion_height == motion_height && parsed->motion_width == motion_width &&
        parsed->pieces.front() == weights_name && pieces_intact(dir, *parsed))
      return manifest_path;
  }
  // The files of the "natif1" derivation (it added a "flow" piece) go away, only when a derivation is due:
  // an intact manifest returns above without walking the shared folder at each opening.
  std::error_code error;
  for (std::filesystem::directory_iterator it(dir, error), last; !error && it != last; it.increment(error)) {
    if (core::to_utf8(it->path().filename()).starts_with(stem + "-natif1-")) {
      std::error_code gone;
      std::filesystem::remove(it->path(), gone);
    }
  }
  error.clear();
  const auto weights_size = std::filesystem::file_size(pair, error);
  if (error) return refuse(RefusalCode::ModelUnreadable, "native GMFSS: size of " + weights_name);
  const GmfssPairManifest manifest{.height = height,
                                   .width = width,
                                   .motion_height = motion_height,
                                   .motion_width = motion_width,
                                   .pieces = {weights_name},
                                   .sizes = {weights_size},
                                   .digests = {*sha}};
  if (auto written = write_manifest(manifest_path, format_gmfss_pair_manifest(manifest)); !written)
    return std::unexpected(std::move(written.error()));
  return manifest_path;
}

}  // namespace kirari::onnx
