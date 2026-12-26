// GMFSS (kernels/spec/gmfss.h): the two ONNX graphs of each version (GmfssVersion), exported by
// tools/gmfss/export_gmfss.py (weights from the vsgmfss_fortuna 1.0.0 wheel or, for AnimeRun, from the "new
// union model" of its author, MIT; whole flow) and stored in the --gmfss-dir folder, a RIFE models folder or
// its neighbour "gmfss", then their variants at the fixed sizes for playback's padded
// planes (derived_model.h), built with a fixed shape.
#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "chain/plan/chain_settings.h"
#include "core/types.h"

namespace kirari::app::play {

inline constexpr std::string_view kGmfssPairFile = "gmfss_fortuna_union_pair.onnx";
inline constexpr std::string_view kGmfssFusionFile = "gmfss_fortuna_union_fusion.onnx";
inline constexpr std::string_view kGmfssAnimeRunPairFile = "gmfss_animerun_pair.onnx";
inline constexpr std::string_view kGmfssAnimeRunFusionFile = "gmfss_animerun_fusion.onnx";
inline constexpr std::string_view kGmfssNeuflowPairFile = "gmfss_neuflow_pair.onnx";
inline constexpr std::string_view kGmfssNeuflowFusionFile = "gmfss_neuflow_fusion.onnx";

// The files of each version, in the menu's order.
struct GmfssFiles {
  GmfssVersion version;
  std::string_view pair;
  std::string_view fusion;
};
inline constexpr std::array<GmfssFiles, kGmfssVersionCount> kGmfssFiles{{
    {.version = GmfssVersion::FortunaUnion, .pair = kGmfssPairFile, .fusion = kGmfssFusionFile},
    {.version = GmfssVersion::AnimeRun, .pair = kGmfssAnimeRunPairFile, .fusion = kGmfssAnimeRunFusionFile},
    {.version = GmfssVersion::NeuFlow, .pair = kGmfssNeuflowPairFile, .fusion = kGmfssNeuflowFusionFile},
}};

struct GmfssModels {
  std::filesystem::path pair;
  std::filesystem::path fusion;
  GmfssVersion version = GmfssVersion::FortunaUnion;
};

// Where to look for the graphs: each folder, then its neighbour "gmfss" (~/kirari/models/gmfss next to
// ~/kirari/models/rife, the --out tools/gmfss/export_gmfss.py suggests), without duplicates.
std::vector<std::filesystem::path> gmfss_places(std::span<const std::filesystem::path> dirs);

// The fusion and the pair of a version in one folder, from the files' names; nothing if either is missing.
std::optional<GmfssModels> gmfss_models_at(const std::filesystem::path& dir,
                                           GmfssVersion version = GmfssVersion::FortunaUnion);

// The pair's outputs the stage reads at level 1 (format 2 of export_gmfss.py, metadata "ajp.gmfss.export"):
// an older export (format 1, source{k}_1 with 67 channels) does not have them.
inline constexpr std::array<std::string_view, 4> kGmfssPairLevel1{"feature0_1", "feature1_1", "half0",
                                                                  "half1"};

// Does the pair have the outputs of kGmfssPairLevel1? Refusals: those of onnx::read_onnx_bytes and
// onnx::scan_onnx, GraphInvalid (outdated export: say so and re-export it).
std::expected<void, Refusal> gmfss_pair_current(const std::filesystem::path& pair);

// The first folder whose pair of this version is in format 2 (gmfss_pair_current); an outdated pair gives way
// to the next folder's (dropped says why, empty otherwise). Refusal: the first outdated pair's, or
// ModelUnreadable without graphs.
std::expected<GmfssModels, Refusal> find_usable_gmfss(std::span<const std::filesystem::path> dirs,
                                                      GmfssVersion version, std::string& dropped);

// The same for the version asked for, or else the first one installed that every engine plays, never NeuFlow:
// GmfssModels::version says which.
// Refusal: that of the version asked for.
std::expected<GmfssModels, Refusal> find_any_gmfss(std::span<const std::filesystem::path> dirs,
                                                   GmfssVersion wanted, std::string& dropped);

// The versions to offer in the menu, in its order, found as find_usable_gmfss does; empty: no GMFSS.
std::vector<GmfssVersion> gmfss_versions(std::span<const std::filesystem::path> dirs);

// The menu checks the files' fingerprint again when it opens. Loading the engines still checks the pair it
// chose by reading the ONNX, independently of this menu state.
class GmfssMenuProbe {
 public:
  std::vector<GmfssVersion> read(std::span<const std::filesystem::path> dirs);

 private:
  struct File {
    std::filesystem::path path;
    std::uintmax_t size;
    std::filesystem::file_time_type modified;
    friend bool operator==(const File&, const File&) = default;
  };
  std::vector<File> files_;
  std::vector<GmfssVersion> versions_;
};

// The two graphs at the sizes fixed for these padded planes, derived (if they are missing) in dir; another
// video's sizes go. Refusals: those of onnx::with_fixed_dims and derived_model.
std::expected<GmfssModels, Refusal> static_gmfss(const GmfssModels& models, int padded_width,
                                                 int padded_height, const std::filesystem::path& dir);

}  // namespace kirari::app::play
