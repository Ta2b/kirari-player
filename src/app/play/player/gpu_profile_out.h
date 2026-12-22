// The end-of-playback GPU profile (gpu/gpu_profile.h): in the log, in <stats>.gpu.tsv next to --stats, and in
// the benchmark measurement (--bench-out) already written.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>

#include "app/play/session/frame_stats.h"
#include "app/play/ui/first_run.h"
#include "chain/plan/gpu_tier.h"
#include "gpu/gpu_profile.h"

namespace kirari::app::play {

// "run.tsv" → "run.gpu.tsv".
std::filesystem::path gpu_profile_path(const std::filesystem::path& stats);

void keep_gpu_profile(std::span<const gpu::GpuStageSummary> stages,
                      const std::optional<std::filesystem::path>& stats,
                      const std::optional<std::filesystem::path>& bench_out);

// The chain a benchmark run played, for its measurement.
struct BenchChain {
  Tier level = Tier::Normal;
  std::int64_t period_us = 0;  // the screen's period; 0: unknown
  int work_height = 0;
  std::string rife_model;
  std::string span_variant;
  std::string engine;   // the engine in use ("cuda", "vulkan")
  PlayedStages played;  // what the preparation kept of the chain asked for
};

// Writes the benchmark measurement (--bench-out, auto_bench.h): what playback presented and the played chain.
// A write failure goes to the log.
void write_bench_reading(const std::filesystem::path& file, const GpuFacts& gpu, const FrameStats& seen,
                         const BenchChain& chain);

}  // namespace kirari::app::play
