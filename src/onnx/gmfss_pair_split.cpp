#include "onnx/gmfss_pair_split.h"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <format>
#include <fstream>
#include <iterator>
#include <optional>
#include <system_error>
#include <utility>

#include "core/file_sync.h"
#include "core/utf8_path.h"
#include "onnx/derived_files.h"
#include "onnx/onnx_scan.h"
#include "onnx/sha256.h"

namespace kirari::onnx {
namespace {

constexpr std::string_view kHeader = "kirari-gmfss-pair";

// Les noyaux prennent une fusion dont les deux côtés sont des multiples de 32 (comme gmfss_fused.cpp), et au
// plus 4K.
bool size_valid(int height, int width) {
  return height >= 32 && width >= 32 && height % 32 == 0 && width % 32 == 0 && height <= 2176 &&
         width <= 3840;
}

// Le mouvement réduit tient dans la fusion, en multiples de 32 ; 0 × 0 : pas de réduction.
bool motion_valid(const GmfssPairManifest& m) {
  if (m.motion_height == 0 && m.motion_width == 0) return true;
  return m.motion_height >= 32 && m.motion_width >= 32 && m.motion_height % 32 == 0 &&
         m.motion_width % 32 == 0 && m.motion_height <= m.height && m.motion_width <= m.width;
}

std::optional<std::string> read_size(std::string_view rest, int& height, int& width) {
  const std::size_t gap = rest.find(' ');
  const std::string_view hs = rest.substr(0, gap);
  const std::string_view ws = gap == std::string_view::npos ? std::string_view() : rest.substr(gap + 1);
  const auto h = std::from_chars(hs.data(), hs.data() + hs.size(), height);
  const auto w = std::from_chars(ws.data(), ws.data() + ws.size(), width);
  if (h.ec != std::errc{} || w.ec != std::errc{} || h.ptr != hs.data() + hs.size() ||
      w.ptr != ws.data() + ws.size())
    return "taille illisible";
  return std::nullopt;
}

struct Seen {
  bool header = false;
  bool size = false;
};

// Une ligne « clé reste » du manifeste ; rien : lue.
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
  } else if (key == "piece") {
    if (!is_piece_file_name(rest)) return "morceau « " + std::string(rest) + " »";
    manifest.pieces.emplace_back(rest);
  } else if (key == "sizes") {
    auto sizes = parse_sizes(rest);
    if (!sizes) return "tailles illisibles";
    manifest.sizes = std::move(*sizes);
  } else if (key == "digests") {
    auto digests = parse_digests(rest);
    if (!digests) return "empreintes illisibles";
    manifest.digests = std::move(*digests);
  } else {
    return "champ « " + std::string(key) + " » inconnu";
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
        Refusal{RefusalCode::FieldOutOfRange, "GMFSS natif : manifeste de la paire : " + std::move(detail)});
  };
  GmfssPairManifest manifest;
  Seen seen;
  while (!text.empty()) {
    const std::size_t end = text.find('\n');
    const std::string_view line = text.substr(0, end);
    text = end == std::string_view::npos ? std::string_view() : text.substr(end + 1);
    if (line.empty()) continue;
    const std::size_t space = line.find(' ');
    const std::string_view rest =
        space == std::string_view::npos ? std::string_view() : line.substr(space + 1);
    if (auto problem = read_field(line.substr(0, space), rest, manifest, seen))
      return bad(std::move(*problem));
  }
  if (!seen.header || !seen.size) return bad("en-tête ou taille absents");
  if (!size_valid(manifest.height, manifest.width)) return bad("taille que les noyaux ne prennent pas");
  if (!motion_valid(manifest)) return bad("taille du mouvement que GMFlow ne prend pas");
  if (manifest.pieces.size() != 1) return bad("la paire des poids seule attendue");
  if (manifest.sizes.size() != 1 || manifest.digests.size() != 1)
    return bad("une taille et une empreinte attendues");
  return manifest;
}

bool is_gmfss_pair_manifest(const std::filesystem::path& path) {
  return path.extension() == kGmfssPairExtension;
}

std::expected<std::filesystem::path, Refusal> derive_gmfss_pair(const std::filesystem::path& pair, int height,
                                                                int width, int motion_height,
                                                                int motion_width) {
  if (!size_valid(height, width))
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("GMFSS natif : fusion de {}x{}, des multiples de 32 attendus", width, height));
  if (!motion_valid(
          {.height = height, .width = width, .motion_height = motion_height, .motion_width = motion_width}))
    return refuse(RefusalCode::ShapeInvalid, std::format("GMFSS natif : mouvement de {}x{} hors de la fusion",
                                                         motion_width, motion_height));
  auto sha = sha256_file_known(pair);
  if (!sha) return std::unexpected(std::move(sha.error()));
  const std::filesystem::path dir = pair.parent_path();
  const std::string stem = core::to_utf8(pair.stem());
  const std::string motion = motion_height > 0 ? std::format("-m{}x{}", motion_height, motion_width) : "";
  const std::string name =
      std::format("{}-{}-{}x{}{}-{}", stem, kGmfssPairDerivation, height, width, motion, sha->substr(0, 16));
  std::filesystem::path manifest_path = dir / core::path_from_utf8(name + std::string(kGmfssPairExtension));
  const std::string weights_name = core::to_utf8(pair.filename());
  // La première dérivation ajoutait un « flot » que TensorRT construisait : ses fichiers s'en vont.
  std::error_code error;
  for (std::filesystem::directory_iterator it(dir, error), last; !error && it != last; it.increment(error)) {
    if (core::to_utf8(it->path().filename()).starts_with(stem + "-natif1-")) {
      std::error_code gone;
      std::filesystem::remove(it->path(), gone);
    }
  }
  if (std::ifstream known(manifest_path); known) {
    const std::string text{std::istreambuf_iterator<char>(known), std::istreambuf_iterator<char>()};
    if (const auto parsed = parse_gmfss_pair_manifest(text);
        parsed && parsed->height == height && parsed->width == width &&
        parsed->motion_height == motion_height && parsed->motion_width == motion_width &&
        parsed->pieces.front() == weights_name && pieces_intact(dir, *parsed))
      return manifest_path;
  }
  const auto weights_size = std::filesystem::file_size(pair, error);
  if (error) return refuse(RefusalCode::ModelUnreadable, "GMFSS natif : taille de " + weights_name);
  const GmfssPairManifest manifest{.height = height,
                                   .width = width,
                                   .motion_height = motion_height,
                                   .motion_width = motion_width,
                                   .pieces = {weights_name},
                                   .sizes = {weights_size},
                                   .digests = {*sha}};
  const std::string text = format_gmfss_pair_manifest(manifest);
  const auto* raw = reinterpret_cast<const std::byte*>(text.data());
  if (auto written = core::write_atomic(manifest_path, std::span(raw, text.size())); !written)
    return std::unexpected(std::move(written.error()));
  return manifest_path;
}

}  // namespace kirari::onnx
