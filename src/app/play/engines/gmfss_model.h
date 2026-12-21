// GMFSS Fortuna Union (kernels/spec/gmfss.h): its two ONNX graphs, exported by tools/gmfss/export_gmfss.py
// (weights from the vsgmfss_fortuna 1.0.0 wheel, MIT; whole flow) and stored in the --gmfss-dir folder, a
// RIFE models folder or its neighbour "gmfss", then their variants at the fixed sizes for playback's padded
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

#include "core/types.h"

namespace kirari::app::play {

inline constexpr std::string_view kGmfssPairFile = "gmfss_fortuna_union_pair.onnx";
inline constexpr std::string_view kGmfssFusionFile = "gmfss_fortuna_union_fusion.onnx";

struct GmfssModels {
  std::filesystem::path pair;
  std::filesystem::path fusion;
};

// GMFSS's Auto frame rate cap alone, before the screen's or the setting's limit.
int gmfss_frame_limit(double source_fps);

// Where to look for the graphs: each folder, then its neighbour "gmfss" (~/kirari/models/gmfss next to
// ~/kirari/models/rife, the --out tools/gmfss/export_gmfss.py suggests), without duplicates.
std::vector<std::filesystem::path> gmfss_places(std::span<const std::filesystem::path> dirs);

// The fusion and the pair of one folder, from the files' names; nothing if either is missing.
std::optional<GmfssModels> gmfss_models_at(const std::filesystem::path& dir);

// The pair's outputs the stage reads at level 1 (format 2 of export_gmfss.py, metadata "ajp.gmfss.export"):
// an older export (format 1, source{k}_1 with 67 channels) does not have them.
inline constexpr std::array<std::string_view, 4> kGmfssPairLevel1{"feature0_1", "feature1_1", "half0",
                                                                  "half1"};

// Does the pair have the outputs of kGmfssPairLevel1? Refusals: those of onnx::read_onnx_bytes and
// onnx::read_onnx_graph, GraphInvalid (outdated export: say so and re-export it).
std::expected<void, Refusal> gmfss_pair_current(const std::filesystem::path& pair);

// The first folder whose pair is in format 2 (gmfss_pair_current); an outdated pair gives way to the next
// folder's (dropped says why, empty otherwise). Refusal: the first outdated pair's, or ModelUnreadable
// without graphs.
std::expected<GmfssModels, Refusal> find_usable_gmfss(std::span<const std::filesystem::path> dirs,
                                                      std::string& dropped);

struct GmfssAvailability {
  bool available = false;
};

// Models to offer in the menu, in the same search order as loading the pair.
GmfssAvailability gmfss_availability(std::span<const std::filesystem::path> dirs);

// The menu checks the files' fingerprint again when it opens. Loading the engines still checks the pair it
// chose by reading the ONNX, independently of this menu state.
class GmfssMenuProbe {
 public:
  GmfssAvailability read(std::span<const std::filesystem::path> dirs);

 private:
  struct File {
    std::filesystem::path path;
    std::uintmax_t size;
    std::filesystem::file_time_type modified;
    friend bool operator==(const File&, const File&) = default;
  };
  std::vector<File> files_;
  GmfssAvailability available_;
};

// The two graphs at the sizes fixed for these padded planes, derived (if they are missing) in dir; another
// video's sizes go. Refusals: those of onnx::with_fixed_dims and derived_model.
std::expected<GmfssModels, Refusal> static_gmfss(const GmfssModels& models, int padded_width,
                                                 int padded_height, const std::filesystem::path& dir);

}  // namespace kirari::app::play
