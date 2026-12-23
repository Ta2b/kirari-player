// The real durations of engine preparations, from the request to the engine being ready, whatever the backend
// (CUDA, Vulkan): the preparation bar adjusts to them (build_progress.h). Without them, the bar takes a
// default duration, races then jumps to 100 %, or crawls at 99 % during the loading that follows.
//
// A text file next to the engines (build-times.tsv): model, width, height, backend, seconds; a key's last
// line wins.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace kirari::app::play {

struct BuildKey {
  std::string model;  // the model's file name, without the folder
  int width = 0;
  int height = 0;
  std::string backend;  // "cuda", "vulkan"
};

struct BuildRecord {
  BuildKey key;
  double seconds = 0.0;
  std::string later;  // the fields of a later version (tsv_store.h)
};

// The readable lines of a build-times.tsv text; a faulty line is skipped.
std::vector<BuildRecord> parse_build_history(std::string_view text);
// The file's text: one line per key, the most recent, at most kMaxBuildRecords.
std::string format_build_history(const std::vector<BuildRecord>& records);
inline constexpr std::size_t kMaxBuildRecords = 256;

// The expected duration for this key: the measurement of the same key, otherwise that of the same model and
// the same backend at the closest size, scaled by pixels; nothing without a measurement of this model.
std::optional<double> recorded_build_seconds(const std::vector<BuildRecord>& records, const BuildKey& key);

// Reading and writing the file of the engines folder. Writing is atomic, and refused over a file that is
// there but cannot be read; a failure is only reported in the log (the bar falls back on the default
// duration).
std::vector<BuildRecord> read_build_history(const std::filesystem::path& engines_dir);
void record_build(const std::filesystem::path& engines_dir, const BuildKey& key, double seconds);

// The displayed remaining time, rounded up: to the second under 10 s, so that the countdown ends like that of
// a copy, to 5 s up to 2 min, to the minute beyond; 0 only for an exhausted estimate (the screen then says
// "finalising").
std::int64_t shown_remaining_seconds(double remaining);

}  // namespace kirari::app::play
