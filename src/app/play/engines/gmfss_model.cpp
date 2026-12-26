// The graphs of GMFSS and their derivatives; the contract is in gmfss_model.h.
#include "app/play/engines/gmfss_model.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <format>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "app/play/engines/derived_model.h"
#include "core/parallel.h"
#include "core/utf8_path.h"
#include "onnx/model_source.h"
#include "onnx/onnx_dims.h"
#include "onnx/onnx_scan.h"

namespace kirari::app::play {
namespace {

// The named dimensions of the two graphs for padded planes of padded_width × padded_height (multiples of 64):
// "H", "W", then "H/2" to "W/8".
std::vector<onnx::NamedDim> gmfss_dims(int padded_width, int padded_height) {
  std::vector<onnx::NamedDim> dims{{"H", padded_height}, {"W", padded_width}};
  for (const int scale : {2, 4, 8}) {
    dims.push_back({std::format("H/{}", scale), padded_height / scale});
    dims.push_back({std::format("W/{}", scale), padded_width / scale});
  }
  return dims;
}

constexpr const GmfssFiles& files_of(GmfssVersion version) {
  return kGmfssFiles[static_cast<std::size_t>(version)];
}
static_assert(files_of(GmfssVersion::FortunaUnion).version == GmfssVersion::FortunaUnion &&
              files_of(GmfssVersion::AnimeRun).version == GmfssVersion::AnimeRun &&
              files_of(GmfssVersion::NeuFlow).version == GmfssVersion::NeuFlow);

}  // namespace

std::vector<std::filesystem::path> gmfss_places(std::span<const std::filesystem::path> dirs) {
  std::vector<std::filesystem::path> places;
  const auto add = [&places](const std::filesystem::path& dir) {
    if (!dir.empty() && std::ranges::find(places, dir) == places.end()) places.push_back(dir);
  };
  for (const std::filesystem::path& dir : dirs) {
    add(dir);
    // "~/kirari/models/rife/" like "~/kirari/models/rife": rife's neighbour.
    const std::filesystem::path named = dir.has_filename() ? dir : dir.parent_path();
    if (named.has_relative_path()) add(named.parent_path() / "gmfss");
  }
  return places;
}

std::optional<GmfssModels> gmfss_models_at(const std::filesystem::path& dir, GmfssVersion version) {
  std::error_code error;
  const GmfssFiles& files = files_of(version);
  GmfssModels found{.pair = dir / files.pair, .fusion = dir / files.fusion, .version = version};
  if (!std::filesystem::is_regular_file(found.fusion, error) ||
      !std::filesystem::is_regular_file(found.pair, error))
    return std::nullopt;
  return found;
}

std::expected<void, Refusal> gmfss_pair_current(const std::filesystem::path& pair) {
  auto bytes = onnx::read_onnx_bytes(pair);
  if (!bytes) return std::unexpected(std::move(bytes.error()));
  auto summary = onnx::scan_onnx(*bytes);
  if (!summary) return std::unexpected(std::move(summary.error()));
  for (const std::string_view name : kGmfssPairLevel1) {
    if (std::ranges::find(summary->outputs, name) == summary->outputs.end())
      return refuse(
          RefusalCode::GraphInvalid,  // i18n-ok: internal refusal, written to the log
          std::format("{}: export from before format 2, without the \"{}\" output (export it again with "
                      "tools/gmfss/export_gmfss.py)",
                      core::to_utf8(pair.filename()), name));
  }
  return {};
}

std::expected<GmfssModels, Refusal> find_usable_gmfss(std::span<const std::filesystem::path> dirs,
                                                      GmfssVersion version, std::string& dropped) {
  dropped.clear();
  std::optional<Refusal> first_bad;
  for (const auto& dir : gmfss_places(dirs)) {
    const auto found = gmfss_models_at(dir, version);
    if (!found) continue;
    if (auto current = gmfss_pair_current(found->pair); !current) {
      if (!first_bad) first_bad = std::move(current.error());
      continue;
    }
    if (first_bad) dropped = first_bad->detail;
    return *found;
  }
  if (first_bad) return std::unexpected(std::move(*first_bad));
  return refuse(
      RefusalCode::ModelUnreadable,
      std::format("GMFSS: {} and {} not found (--gmfss-dir, RIFE folders and their neighbours gmfss)",
                  files_of(version).pair, files_of(version).fusion));
}

std::expected<GmfssModels, Refusal> find_any_gmfss(std::span<const std::filesystem::path> dirs,
                                                   GmfssVersion wanted, std::string& dropped) {
  auto asked = find_usable_gmfss(dirs, wanted, dropped);
  if (asked) return asked;
  for (const GmfssFiles& files : kGmfssFiles) {
    if (files.version == wanted || files.version == GmfssVersion::NeuFlow) continue;
    std::string unused;
    if (auto other = find_usable_gmfss(dirs, files.version, unused)) {
      dropped = asked.error().detail;
      return other;
    }
  }
  return asked;
}

std::vector<GmfssVersion> gmfss_versions(std::span<const std::filesystem::path> dirs) {
  std::vector<GmfssVersion> found;
  std::string dropped;
  for (const GmfssFiles& files : kGmfssFiles)
    if (find_usable_gmfss(dirs, files.version, dropped)) found.push_back(files.version);
  return found;
}

std::vector<GmfssVersion> GmfssMenuProbe::read(std::span<const std::filesystem::path> dirs) {
  std::vector<File> files;
  const auto note = [&files](const std::filesystem::path& path) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error)) return;
    const auto size = std::filesystem::file_size(path, error);
    if (error) return;
    const auto modified = std::filesystem::last_write_time(path, error);
    if (!error) files.push_back({.path = path, .size = size, .modified = modified});
  };
  for (const auto& dir : gmfss_places(dirs)) {
    for (const GmfssFiles& version : kGmfssFiles) {
      note(dir / version.pair);
      note(dir / version.fusion);
    }
  }
  if (files != files_) {
    versions_ = gmfss_versions(dirs);
    files_ = std::move(files);
  }
  return versions_;
}

std::expected<GmfssModels, Refusal> static_gmfss(const GmfssModels& models, int padded_width,
                                                 int padded_height, const std::filesystem::path& dir) {
  const std::vector<onnx::NamedDim> dims = gmfss_dims(padded_width, padded_height);
  const auto fix = [&](std::span<const std::byte> model) { return onnx::with_fixed_dims(model, dims); };
  const std::string size = std::format("{}x{}", padded_width, padded_height);
  // Side by side: a processor without SHA instructions takes half a second on their fingerprints.
  const std::array<const std::filesystem::path*, 2> from{&models.fusion, &models.pair};
  std::array<std::expected<std::filesystem::path, Refusal>, 2> derived;
  in_parallel("gmfss-models", from.size(), 2, [&](std::size_t k) {
    derived[k] = derived_model(*from[k], size, dir, fix);
    // One size per played video definition: the old ones go.
    if (derived[k]) purge_sized_derivatives(dir, core::to_utf8(from[k]->stem()) + "-", *derived[k]);
  });
  for (auto& one : derived)
    if (!one) return std::unexpected(std::move(one.error()));
  return GmfssModels{
      .pair = std::move(*derived[1]), .fusion = std::move(*derived[0]), .version = models.version};
}

}  // namespace kirari::app::play
