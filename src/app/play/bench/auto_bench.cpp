// The decision of "Calibrate this machine" and its files; the contract is in auto_bench.h.
#include "app/play/bench/auto_bench.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <format>
#include <fstream>
#include <optional>
#include <sstream>
#include <utility>

#include "app/play/session/frame_stats.h"
#include "chain/plan/auto_config.h"
#include "core/text_file.h"
#include "core/utf8_path.h"

#ifndef TOML_EXCEPTIONS
#define TOML_EXCEPTIONS 0
#endif
#include <toml++/toml.hpp>

namespace kirari::app::play {
namespace {

constexpr std::int64_t kDefaultPeriodUs = 16'667;  // 60 Hz

}  // namespace

// --- Decision ---

std::int64_t lost_frames(const BenchRun& run) {
  return lost_frames(run.missing, run.dropped);
}

double loss_rate(const BenchRun& run) {
  return run.presents > 0 ? static_cast<double>(lost_frames(run)) / static_cast<double>(run.presents) : 1.0;
}

bool holds(const BenchRun& run) {
  if (run.short_of_target || run.presents < kMinPresents) return false;
  const std::int64_t period = run.period_us > 0 ? run.period_us : kDefaultPeriodUs;
  return loss_rate(run) <= kMaxLossRate && run.lag_p95_us <= kMaxLagPeriods * period;
}

std::optional<int> next_work_height(int held, int source_height) {
  constexpr std::array<int, 5> kHeights{480, 540, 720, 900, 1080};
  for (const int height : kHeights) {
    if (height <= held) continue;
    if (source_height > 0 && height > source_height) return std::nullopt;  // never higher than the source
    return height;
  }
  return std::nullopt;
}

std::optional<std::string> next_rife_model(const std::string& held) {
  if (held == kLightRifeModel) return std::string(kQualityRifeModel);
  return std::nullopt;
}

std::optional<Tier> next_level(const std::vector<BenchRun>& runs, Tier estimated) {
  if (runs.empty()) return estimated;
  const auto tried = [&](Tier level) {
    return std::ranges::any_of(runs, [&](const BenchRun& run) { return run.level == level; });
  };
  const BenchRun& last = runs.back();
  const auto at = static_cast<int>(last.level);
  if (holds(last)) {
    if (at + 1 >= kTierCount || tried(static_cast<Tier>(at + 1))) return std::nullopt;
    return static_cast<Tier>(at + 1);
  }
  // A lower level that already holds (tried before): nothing more to look for.
  if (at == 0 || tried(static_cast<Tier>(at - 1))) return std::nullopt;
  return static_cast<Tier>(at - 1);
}

Tier best_level(const std::vector<BenchRun>& runs) {
  Tier best = Tier::Economy;
  for (const BenchRun& run : runs) {
    if (holds(run) && run.level > best) best = run.level;
  }
  return best;
}

// --- bench.toml ---

std::string format_bench(const BenchResult& result) {
  toml::table root;
  root.insert("version", result.engine == "cuda" ? kCudaBenchVersion : kBenchVersion);
  root.insert("gpu", result.gpu);
  root.insert("driver", result.driver);
  root.insert("level", static_cast<std::int64_t>(result.level));
  root.insert("date", result.date);
  if (result.work_height > 0) root.insert("work_height", static_cast<std::int64_t>(result.work_height));
  if (!result.rife_model.empty()) root.insert("rife_model", result.rife_model);
  if (!result.engine.empty()) root.insert("engine", result.engine);
  std::ostringstream out;
  out << root << '\n';
  return out.str();
}

std::expected<BenchResult, Refusal> parse_bench(std::string_view text) {
  toml::parse_result parsed = toml::parse(text);
  if (!parsed)
    return refuse(RefusalCode::ProfileUnreadable,
                  std::format("bench.toml: {}", parsed.error().description()));
  const toml::table& root = parsed.table();
  // A measurement made with other chains (an older version, or a newer one after an update undone) does not
  // decide the tier or the explored height; the card's estimate replaces it until the next "kirari bench".
  const bool on_cuda = root["engine"].value_or(std::string()) == "cuda";
  if (const std::int64_t version = root["version"].value_or(std::int64_t{0});
      version != (on_cuda ? kCudaBenchVersion : kBenchVersion))
    return refuse(RefusalCode::FieldOutOfRange,
                  std::format("bench.toml: version {} of another chain, ignored", version));
  BenchResult result;
  result.gpu = root["gpu"].value_or(std::string());
  result.driver = root["driver"].value_or(std::string());
  result.date = root["date"].value_or(std::string());
  const std::int64_t level = root["level"].value_or(std::int64_t{-1});
  if (result.gpu.empty()) return refuse(RefusalCode::FieldOutOfRange, "bench.toml: gpu missing");
  if (level < 0 || level >= kTierCount)
    return refuse(RefusalCode::FieldOutOfRange, "bench.toml: level outside 0 to 4");
  result.level = static_cast<Tier>(level);
  const std::int64_t height = root["work_height"].value_or(std::int64_t{0});
  if (height < 0 || height > 4320)
    return refuse(RefusalCode::FieldOutOfRange, "bench.toml: work_height out of range");
  result.work_height = static_cast<int>(height);
  result.rife_model = root["rife_model"].value_or(std::string());
  result.engine = root["engine"].value_or(std::string());
  return result;
}

std::expected<BenchResult, Refusal> load_bench(const std::filesystem::path& file) {
  std::ifstream in(file, std::ios::binary);
  if (!in) return refuse(RefusalCode::FileUnreadable, core::to_utf8(file));
  std::ostringstream text;
  text << in.rdbuf();
  return parse_bench(text.str());
}

std::expected<void, Refusal> save_bench(const std::filesystem::path& file, const BenchResult& result) {
  return core::write_text_atomically(file, format_bench(result));
}

// --- Measurements of a run ---

std::string format_reading(const BenchReading& reading) {
  toml::table root;
  root.insert("gpu", reading.gpu);
  root.insert("driver", reading.driver);
  root.insert("level", static_cast<std::int64_t>(reading.run.level));
  root.insert("presents", reading.run.presents);
  root.insert("dropped", reading.run.dropped);
  root.insert("missing", reading.run.missing);
  root.insert("lag_p95_us", reading.run.lag_p95_us);
  root.insert("period_us", reading.run.period_us);
  root.insert("interval_median_us", reading.interval_median_us);
  root.insert("interval_p95_us", reading.interval_p95_us);
  root.insert("interval_p99_us", reading.interval_p99_us);
  root.insert("interval_mean_us", reading.interval_mean_us);
  root.insert("render_median_us", reading.render_median_us);
  root.insert("work_height", static_cast<std::int64_t>(reading.work_height));
  root.insert("rife_model", reading.rife_model);
  root.insert("span_variant", reading.span_variant);
  root.insert("engine", reading.engine);
  root.insert("new_frames", reading.new_frames);
  root.insert("uninterpolated", reading.uninterpolated);
  if (reading.played) {
    root.insert("played", toml::table{{"span", reading.played->span},
                                      {"rife", reading.played->rife},
                                      {"temporal_fix_refused", reading.played->temporal_fix_refused},
                                      {"span_model", reading.played->span_model},
                                      {"rife_model", reading.played->rife_model}});
  }
  if (!reading.gpu_stages.empty()) {
    toml::array stages;
    for (const gpu::GpuStageSummary& s : reading.gpu_stages) {
      stages.push_back(toml::table{{"name", s.name},
                                   {"count", static_cast<std::int64_t>(s.count)},
                                   {"total_ms", s.total_ms},
                                   {"median_ms", s.median_ms},
                                   {"p95_ms", s.p95_ms}});
    }
    root.insert("gpu_stage", std::move(stages));
  }
  std::ostringstream out;
  out << root << '\n';
  return out.str();
}

std::expected<BenchReading, Refusal> parse_reading(std::string_view text) {
  toml::parse_result parsed = toml::parse(text);
  if (!parsed)
    return refuse(RefusalCode::ProfileUnreadable, std::format("trial: {}", parsed.error().description()));
  const toml::table& root = parsed.table();
  BenchReading reading;
  reading.gpu = root["gpu"].value_or(std::string());
  reading.driver = root["driver"].value_or(std::string());
  const std::int64_t level = root["level"].value_or(std::int64_t{-1});
  if (level < 0 || level >= kTierCount)
    return refuse(RefusalCode::FieldOutOfRange, "trial: level outside 0 to 4");
  reading.run.level = static_cast<Tier>(level);
  // Counts and durations are never negative: a negative loss read from a damaged file would make a lossy run
  // hold.
  const auto count = [&](std::string_view key) {
    return std::max<std::int64_t>(root[key].value_or(std::int64_t{0}), 0);
  };
  reading.run.presents = count("presents");
  reading.run.dropped = count("dropped");
  reading.run.missing = count("missing");
  reading.run.lag_p95_us = count("lag_p95_us");
  reading.run.period_us = count("period_us");
  reading.interval_median_us = count("interval_median_us");
  reading.interval_p95_us = count("interval_p95_us");
  reading.interval_p99_us = count("interval_p99_us");
  reading.interval_mean_us = count("interval_mean_us");
  reading.render_median_us = count("render_median_us");
  const std::int64_t work_height = root["work_height"].value_or(std::int64_t{0});
  if (work_height < 0 || work_height > 4320)
    return refuse(RefusalCode::FieldOutOfRange, "trial: work_height out of range");
  reading.work_height = static_cast<int>(work_height);
  reading.rife_model = root["rife_model"].value_or(std::string());
  reading.span_variant = root["span_variant"].value_or(std::string());
  reading.engine = root["engine"].value_or(std::string());
  reading.new_frames = count("new_frames");
  reading.uninterpolated = count("uninterpolated");
  if (const toml::table* played = root["played"].as_table()) {
    reading.played = PlayedStages{.span = (*played)["span"].value_or(false),
                                  .rife = (*played)["rife"].value_or(false),
                                  .temporal_fix_refused = (*played)["temporal_fix_refused"].value_or(false),
                                  .span_model = (*played)["span_model"].value_or(std::string()),
                                  .rife_model = (*played)["rife_model"].value_or(std::string())};
  }
  if (const toml::array* stages = root["gpu_stage"].as_array()) {
    for (const toml::node& node : *stages) {
      const toml::table* s = node.as_table();
      if (s == nullptr) continue;
      reading.gpu_stages.push_back(gpu::GpuStageSummary{
          .name = (*s)["name"].value_or(std::string()),
          .count =
              static_cast<std::size_t>(std::max<std::int64_t>((*s)["count"].value_or(std::int64_t{0}), 0)),
          .total_ms = (*s)["total_ms"].value_or(0.0),
          .median_ms = (*s)["median_ms"].value_or(0.0),
          .p95_ms = (*s)["p95_ms"].value_or(0.0)});
    }
  }
  return reading;
}

std::expected<BenchReading, Refusal> load_reading(const std::filesystem::path& file) {
  std::ifstream in(file, std::ios::binary);
  if (!in) return refuse(RefusalCode::FileUnreadable, core::to_utf8(file));
  std::ostringstream text;
  text << in.rdbuf();
  return parse_reading(text.str());
}

std::expected<void, Refusal> save_reading(const std::filesystem::path& file, const BenchReading& reading) {
  return core::write_text_atomically(file, format_reading(reading));
}

// --- Card, driver and engine ---

std::optional<std::uint32_t> driver_major(std::string_view driver) {
  if (driver.empty() || driver.size() > 10) return std::nullopt;
  std::uint64_t raw = 0;
  for (const char c : driver) {
    if (c < '0' || c > '9') return std::nullopt;
    raw = (raw * 10) + static_cast<std::uint64_t>(c - '0');
  }
  if (raw > 0xffffffffULL) return std::nullopt;
  return static_cast<std::uint32_t>(raw >> 22U);
}

bool measured_here(const BenchResult& measured, const GpuFacts& gpu, bool on_cuda) {
  if (measured.gpu != gpu.name) return false;
  // A level measured under CUDA overflows Vulkan, Vulkan's throttles CUDA.
  return measured.engine.empty() || (measured.engine == "cuda") == on_cuda;
}

Tier effective_tier(const GpuFacts& gpu, const std::optional<BenchResult>& measured, bool on_cuda) {
  if (measured && measured_here(*measured, gpu, on_cuda)) return measured->level;
  return estimate_for_engine(gpu, on_cuda);
}

}  // namespace kirari::app::play
