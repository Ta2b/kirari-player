// The steady high clock of a Radeon (card_clock.h), through the amdgpu interface of the kernel
// (drm/amdgpu_drm.h): AMDGPU_CTX_OP_SET_STABLE_PSTATE and the clock sensors, on a context of our own that
// submits nothing.
#include "app/play/player/card_clock.h"

#if defined(__linux__) && __has_include(<drm/amdgpu_drm.h>)
#include <drm/amdgpu_drm.h>
#if defined(AMDGPU_CTX_OP_SET_STABLE_PSTATE)
#define KIRARI_HAVE_CARD_CLOCK 1
#endif
#endif

#ifdef KIRARI_HAVE_CARD_CLOCK
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <string>
#include <sys/ioctl.h>
#include <system_error>
#include <unistd.h>
#include <utility>

#include "app/play/player/gpu_telemetry.h"
#include "app/play/system/background_thread.h"
#include "core/clock.h"
#include "core/clock_hold.h"
#include "core/dir_entries.h"
#include "core/log.h"
#endif

namespace kirari::app::play {

#ifdef KIRARI_HAVE_CARD_CLOCK

namespace {

constexpr std::chrono::milliseconds kReadEvery{100};
// AMDGPU_INFO_SENSOR_PEAK_PSTATE_GFX_SCLK, absent from older headers; an older kernel refuses it.
constexpr std::uint32_t kPeakClock = 0xa;

// ioctl, taken again when a signal interrupts it. 0, or errno.
int call(int fd, unsigned long request, void* argument) {
  int result = 0;
  do {
    result = ioctl(fd, request, argument);
  } while (result == -1 && (errno == EINTR || errno == EAGAIN));
  return result == -1 ? errno : 0;
}

// The render node of a card, from its sysfs folder; empty if not found.
std::filesystem::path render_node(const std::filesystem::path& card) {
  std::error_code error;
  for (const auto& entry : core::dir_entries(card / "drm", error)) {
    const std::filesystem::path name = entry.path().filename();
    if (name.native().starts_with("renderD")) return std::filesystem::path("/dev/dri") / name;
  }
  return {};
}

}  // namespace

struct CardClock::Impl {
  int fd = -1;
  std::uint32_t context = 0;
  std::filesystem::path card;
  unsigned held_mhz = 0;

  ~Impl() {
    if (fd >= 0) close(fd);  // the kernel closes the context with it, and gives the automatic clock back
  }

  // In MHz; 0: not given.
  unsigned sensor(std::uint32_t which) const {
    std::uint32_t mhz = 0;
    drm_amdgpu_info request{};
    request.return_pointer = reinterpret_cast<std::uintptr_t>(&mhz);
    request.return_size = sizeof(mhz);
    request.query = AMDGPU_INFO_SENSOR;
    request.sensor_info.type = which;
    return call(fd, DRM_IOCTL_AMDGPU_INFO, &request) == 0 ? mhz : 0;
  }

  int state(std::uint32_t wanted) const {
    drm_amdgpu_ctx request{};
    request.in.op = AMDGPU_CTX_OP_SET_STABLE_PSTATE;
    request.in.ctx_id = context;
    request.in.flags = wanted;
    return call(fd, DRM_IOCTL_AMDGPU_CTX, &request);
  }

  bool automatic() const {
    return sysfs_text(card / "power_dpm_force_performance_level").starts_with("auto");
  }
};

std::unique_ptr<CardClock> CardClock::open(const GpuDevice& device, bool integrated) {
  if (!card_clock_here(device.vendor(), integrated)) return nullptr;
  const auto refused = [](std::string_view why) {
    log_channel("app")->info("card clock: left to the card ({})", why);
    return nullptr;
  };
  auto impl = std::make_unique<Impl>();
  impl->card = amd_card_folder(device.pci_device);
  if (impl->card.empty()) return refused("not found in sysfs");
  const std::filesystem::path node = render_node(impl->card);
  if (node.empty()) return refused("no render node");
  impl->fd = ::open(node.c_str(), O_RDWR | O_CLOEXEC);
  if (impl->fd < 0) return refused("render node not opened");
  drm_amdgpu_ctx request{};
  request.in.op = AMDGPU_CTX_OP_ALLOC_CTX;
  request.in.priority = AMDGPU_CTX_PRIORITY_NORMAL;
  if (call(impl->fd, DRM_IOCTL_AMDGPU_CTX, &request) != 0) return refused("not an amdgpu context");
  impl->context = request.out.alloc.ctx_id;
  impl->held_mhz = impl->sensor(kPeakClock);
  if (impl->held_mhz == 0) return refused("no steady clock given");
  log_channel("app")->info("card clock: {} MHz held when interpolation runs short of it", impl->held_mhz);
  return std::unique_ptr<CardClock>(new CardClock(std::move(impl)));
}

CardClock::CardClock(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)),
      thread_(background_thread("card clock", [this](const std::stop_token& stop) { watch(stop); })) {}

CardClock::~CardClock() {
  thread_.request_stop();
  if (thread_.joinable()) thread_.join();
}

void CardClock::watch(const std::stop_token& stop) {
  const auto log = log_channel("app");
  // LAB
  const char* lab = std::getenv("KIRARI_AB_CLOCK_LET_GO_MS");
  core::ClockHold rule(lab != nullptr ? std::atoll(lab) * 1000 : 0);
  std::int64_t seen = moving_frames_.load(std::memory_order_relaxed);
  std::int64_t held_since_us = 0;
  std::int64_t held_us = 0;
  int holds = 0;
  bool held = false;
  while (!stop.stop_requested()) {
    std::this_thread::sleep_for(kReadEvery);
    const std::int64_t frames = moving_frames_.load(std::memory_order_relaxed);
    const std::int64_t now = host_now_us();
    core::ClockReading reading{.moving = std::exchange(seen, frames) != frames,
                               .short_of = short_of_.load(std::memory_order_relaxed),
                               .held_mhz = impl_->held_mhz};
    // The sensor only when it decides: reading it wakes the card's controller.
    reading.clock_mhz = !held && reading.moving && reading.short_of
                            ? impl_->sensor(AMDGPU_INFO_SENSOR_GFX_SCLK)
                            : reading.held_mhz;
    const bool wanted = rule.read(now, reading);
    if (wanted == held) continue;
    if (wanted && !impl_->automatic()) {
      log->info("card clock: left as set outside the player");
      return;
    }
    const int error = impl_->state(wanted ? AMDGPU_CTX_STABLE_PSTATE_PEAK : AMDGPU_CTX_STABLE_PSTATE_NONE);
    if (error != 0) {
      log->warn("card clock: refused by the driver ({})", std::generic_category().message(error));
      break;
    }
    held = wanted;
    if (held) {
      ++holds;
      held_since_us = now;
      log->debug("card clock: {} MHz, held at {}", reading.clock_mhz, impl_->held_mhz);
    } else {
      held_us += now - held_since_us;
      log->debug("card clock: automatic again, asked in {:.1f} ms",
                 static_cast<double>(host_now_us() - now) / 1000.0);
    }
  }
  if (held) {
    held_us += host_now_us() - held_since_us;
    impl_->state(AMDGPU_CTX_STABLE_PSTATE_NONE);
  }
  if (holds > 0) log->info("card clock: held {} times, {:.1f} s", holds, static_cast<double>(held_us) / 1e6);
}

#else

struct CardClock::Impl {};
std::unique_ptr<CardClock> CardClock::open(const GpuDevice& /*device*/, bool /*integrated*/) {
  return nullptr;
}
CardClock::~CardClock() = default;

#endif

}  // namespace kirari::app::play
