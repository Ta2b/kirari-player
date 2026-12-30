// What the open chain shows of itself: the contract is in chain_stats.h. Here, in addition: the video memory
// and GPU readings, on a separate thread that sleeps when the OSD does not read them.
#include "app/play/live/chain_stats.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <format>
#include <mutex>
#include <span>
#include <utility>

#include "app/play/i18n/i18n.h"
#include "app/play/player/resource_usage.h"
#include "app/play/ui/chain_labels.h"
#include "core/clock.h"
#include "core/log.h"
#include "core/thread.h"

namespace kirari::app::play {

// --- Text ---

std::string free_status_text(const core::FreeInfo& info) {
  return std::format("{} · {}", i18n::tr("Fast"), free_status_values(info));
}

std::string free_status_values(const core::FreeInfo& info) {
  std::string text = i18n::tr_format("{:.0f} planned fps", info.fps);
  if (info.load_pct >= 0) text += i18n::tr_format(" · GPU limit {} %", info.load_pct);
  if (info.step_us > 0) text += i18n::tr(" · service gap ") + format_ms(info.step_us);
  if (info.pressure > 1.02) {
    std::string pressure = std::format("{:.2f}", info.pressure);
    std::ranges::replace(pressure, '.', i18n::decimal_point());
    text += i18n::tr(" · pressure ×") + pressure;
  }
  if (info.lost > 0) text += i18n::tr_format(" · {} lost", info.lost);
  return text;
}

bool free_status_news(const core::FreeInfo& written, const core::FreeInfo& now) {
  constexpr double kGapStep = 1.25;
  constexpr std::uint32_t kLostStep = 10;    // a few frames lost one by one stay on the same line
  if (now.lost < written.lost) return true;  // counted from zero again: the mode restarted
  if (now.lost - written.lost > std::max(kLostStep, written.lost / 2)) return true;
  if ((written.step_us > 0) != (now.step_us > 0)) return true;
  const auto was = static_cast<double>(written.step_us);
  const auto is = static_cast<double>(now.step_us);
  return is > was * kGapStep || is * kGapStep < was;
}

// --- Counters and frame rates ---

std::vector<OsdLine> ChainStats::rife() const {
  const Factor factor = live_.factor_now();
  if (!interpolates_ || factor.num <= factor.den) return {};  // turned off during playback, or ×1
  const RifeCounts c = live_.counts();
  const bool fast = live_.free_active();
  std::vector<OsdLine> lines{
      {.fields = {{i18n::tr("Factor"), fast ? std::string(i18n::tr("free")) : factor_text(factor)},
                  {i18n::tr("Pairs"), std::to_string(c.pairs)},
                  {i18n::tr("Interpolated"), std::to_string(c.interpolated)},
                  {i18n::tr("Held drawings"), std::to_string(c.held)},
                  {i18n::tr("Cuts"), std::to_string(c.cuts)},
                  {i18n::tr("Late"), std::to_string(c.late)}},
       .detail = true}};
  if (fast)
    lines.push_back(
        {.fields = {{i18n::tr("Fast"), free_status_values(live_.free_info(host_now_us()))}}, .detail = true});
  return lines;
}

double ChainStats::output_fps() const {
  if (source_fps_ <= 0.0) return 0.0;
  if (live_.free_active()) return 0.0;  // no frame rate: the gap between frames is that of the service time
  const Factor factor = live_.factor_now();  // nothing, 0 or 1: no interpolation
  return interpolates_ && factor.den > 0 && factor.num > factor.den ? source_fps_ * factor.num / factor.den
                                                                    : source_fps_;
}

std::int64_t ChainStats::source_period_us() const {
  return source_fps_ > 0.0 ? static_cast<std::int64_t>(std::llround(1e6 / source_fps_)) : 0;
}

std::int64_t ChainStats::output_period_us() const {
  if (live_.free_active()) {
    const std::int64_t step = live_.free_info(host_now_us()).step_us;
    // On a fixed-rate screen, a gap between two frames is a whole number of vsyncs: up to the vsync above the
    // step, it is not a missed frame.
    const std::int64_t vsync = live_.vsync_period_us();
    return vsync > 0 && step > 0 ? (step + vsync - 1) / vsync * vsync : step;
  }
  const double rate = output_fps();
  return rate > 0.0 ? static_cast<std::int64_t>(std::llround(1e6 / rate)) : 0;
}

// --- Memory and GPU readings ---

namespace {

// A card warning (thermal or power throttling, low clocks) that changes: one line in the log, not one per
// reading. The report thus shows when the card throttled.
void log_gpu_warning(const std::string& warning, std::span<const OsdLine> lines) {
  static std::mutex mutex;
  static std::string last;  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables) : under mutex
  const std::scoped_lock lock(mutex);
  if (warning == last) return;
  last = warning;
  if (warning.empty()) return;
  std::string state;
  for (const OsdLine& line : lines) state += (state.empty() ? "" : " · ") + plain_text(line);
  log_channel("app")->warn("GPU: {} ({})", warning, state);
}

}  // namespace

std::vector<OsdLine> ChainStats::read_gpu(bool memory_known) const {
  GpuTelemetry* const telemetry = telemetry_ != nullptr ? telemetry_->get() : nullptr;
  if (telemetry == nullptr) return {};
  const std::optional<GpuSample> sample = telemetry->sample(host_now_us());
  if (!sample) return {};
  std::vector<OsdLine> lines = telemetry_lines(*sample, !memory_known);
  const std::string warning = telemetry_warning(*sample);
  log_gpu_warning(warning, lines);
  note_gpu_range(*sample);
  if (!warning.empty()) lines.push_back({.fields = {{{}, warning}}, .detail = true});
  return lines;
}

bool ChainStats::note_memory(const gpu::KernelOps::DeviceMemory& memory) const {
  constexpr std::uint64_t kMargin = std::uint64_t{256} << 20;
  const bool full = memory.total > 0 && (memory.used >= memory.total || memory.total - memory.used < kMargin);
  if (full && !memory_full_told_.exchange(true))
    log_channel("app")->warn(
        "video memory full ({} / {} MiB): the driver may spill into "  // i18n-ok
        "system memory, the chain slows down",                         // i18n-ok
        memory.used >> 20U, memory.total >> 20U);
  return full;
}

void ChainStats::check_memory() const {
  if (const auto memory = kernels_.device_memory()) note_memory(*memory);
}

std::optional<std::string> ChainStats::read_memory() const {
  const auto memory = kernels_.device_memory();
  if (!memory) return std::nullopt;
  std::string text = video_memory_text(memory->used, memory->total);
  if (note_memory(*memory)) text += i18n::tr(" · full: the driver may spill into system memory");
  return text;
}

void ChainStats::start_sampler() {
  std::call_once(sampler_started_, [this] {
    auto started =
        start_thread("stats", ThreadReport([](const Refusal& refusal) {
                       log_channel("app")->warn("GPU readout stopped: {}", refusal.detail);  // i18n-ok
                     }),
                     [this](const std::stop_token& stop, const ThreadReport& /*report*/) {
                       using std::chrono::milliseconds;
                       while (!stop.stop_requested()) {
                         auto memory = read_memory();
                         auto gpu = read_gpu(memory.has_value());
                         {
                           const std::scoped_lock lock(sampled_mutex_);
                           memory_text_ = std::move(memory);
                           gpu_lines_ = std::move(gpu);
                         }
                         // The hidden OSD reads nothing any more: the reading sleeps until it reappears.
                         if (!demand_.wait(stop, milliseconds(500), milliseconds(1000))) break;
                       }
                     });
    // Without a thread, the readings stay empty: the OSD then shows neither memory nor GPU load.
    if (started) sampler_ = std::move(*started);
  });
}

void ChainStats::publish_memory() {
  set_device_memory_reader([this]() -> std::optional<std::pair<std::uint64_t, std::uint64_t>> {
    const auto memory = kernels_.device_memory();
    if (!memory) return std::nullopt;
    return std::pair{memory->used, memory->total};
  });
}

void ChainStats::stop() {
  if (std::exchange(stopped_, true)) return;
  set_device_memory_reader(nullptr);        // the log no longer reads the kernels, destroyed afterwards
  std::call_once(sampler_started_, [] {});  // an OSD call after stop() does not restart the thread
  if (sampler_.joinable()) {
    sampler_.request_stop();
    sampler_.join();
  }
  // At each chain closing, what the process and the card still hold.
  ProcessResources now = process_resources();
  if (const auto memory = kernels_.device_memory()) {
    now.video_bytes = memory->used;
    now.video_total_bytes = memory->total;
  }
  log_channel("app")->info("resources when the chain closes: {}", describe(now));  // i18n-ok: log
}

std::optional<std::string> ChainStats::memory() {
  demand_.asked();
  start_sampler();
  const std::scoped_lock lock(sampled_mutex_);
  return memory_text_;
}

std::vector<OsdLine> ChainStats::gpu() {
  demand_.asked();
  start_sampler();
  const std::scoped_lock lock(sampled_mutex_);
  return gpu_lines_;
}

}  // namespace kirari::app::play
