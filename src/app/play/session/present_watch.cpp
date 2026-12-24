// The presentation guard; the contract is in present_watch.h.
#include "app/play/session/present_watch.h"

#include <charconv>
#include <format>
#include <fstream>
#include <sstream>
#include <system_error>
#include <thread>
#include <utility>

#include "app/play/i18n/i18n.h"
#include "app/play/player/relaunch_target.h"
#include "app/play/player/sleep_watch.h"
#include "core/file_sync.h"
#include "core/log.h"
#include "core/thread.h"
#include "core/utf8_path.h"
#include "core/wall_clock.h"

namespace kirari::app::play {
namespace {

constexpr std::chrono::milliseconds kPresentWatchTick{250};

}  // namespace

std::string present_stall_key(std::string_view device, std::uint32_t driver_version) {
  return std::format("{} · {:08x}", device, driver_version);
}

namespace {

constexpr std::string_view kFirstStall = "first\t";

std::string_view first_line(std::string_view text) {
  std::string_view line = text.substr(0, text.find('\n'));
  if (line.ends_with('\r')) line.remove_suffix(1);
  return line;
}

}  // namespace

std::string present_stall_record(std::string_view before, std::string_view key, std::int64_t now_s) {
  const std::string_view line = first_line(before);
  if (line == key) return std::format("{}\n", key);  // already confirmed
  if (line.starts_with(kFirstStall)) {
    const std::string_view rest = line.substr(kFirstStall.size());
    const std::size_t tab = rest.rfind('\t');
    std::int64_t first_s = 0;
    if (tab != std::string_view::npos && rest.substr(0, tab) == key) {
      const std::string_view when = rest.substr(tab + 1);
      const auto parsed = std::from_chars(when.data(), when.data() + when.size(), first_s);
      if (parsed.ec == std::errc{} && parsed.ptr == when.data() + when.size() && first_s <= now_s &&
          now_s - first_s <= kPresentStallConfirmS)
        return std::format("{}\n", key);
    }
  }
  return std::format("{}{}\t{}\n", kFirstStall, key, now_s);
}

std::string confirmed_present_stall(std::string_view text) {
  const std::string_view line = first_line(text);
  return line.starts_with(kFirstStall) ? std::string() : std::string(line);
}

std::string present_stall_text(const std::filesystem::path& file) {
  std::ifstream in(file, std::ios::binary);
  if (!in) return {};
  std::ostringstream text;
  text << in.rdbuf();
  return text.str();
}

std::string read_present_stall(const std::filesystem::path& file) {
  return confirmed_present_stall(present_stall_text(file));
}

PresentWatch::PresentWatch(std::filesystem::path file, std::string key, bool tell,
                           std::chrono::milliseconds limit)
    : file_(std::move(file)),
      key_(std::move(key)),
      tell_(tell),
      limit_(limit),
      clock_(&sleep_unaware_now_us) {
  start();
}

PresentWatch::PresentWatch(Clock clock, OnStall on_stall, std::chrono::milliseconds limit)
    : limit_(limit), clock_(clock), on_stall_(std::move(on_stall)) {
  start();
}

void PresentWatch::start() {
  // Without a thread (refused by the system): presentation runs without a guard.
  auto started = start_thread("presentation guard", ThreadReport([](const Refusal&) {}),
                              [this](const std::stop_token& stop, const ThreadReport&) { run(stop); });
  if (started) thread_ = std::move(*started);
}

PresentWatch::~PresentWatch() = default;  // std::jthread requests the stop and waits for the thread

PresentWatch::Scope::Scope(PresentWatch* watch, const char* stage) : watch_(watch) {
  if (watch_ == nullptr) {
    unguarded_.emplace();
    return;
  }
  watch_->stage_.store(stage, std::memory_order_relaxed);
  watch_->since_us_.store(watch_->clock_(), std::memory_order_release);
}

PresentWatch::Scope::~Scope() {
  if (watch_ != nullptr) watch_->since_us_.store(0, std::memory_order_release);
}

void PresentWatch::run(const std::stop_token& stop) {
  std::unique_lock lock(mutex_);
  while (!wake_.wait_for(lock, stop, kPresentWatchTick, [&] { return stop.stop_requested(); })) {
    const std::int64_t since = since_us_.load(std::memory_order_acquire);
    if (since == 0) continue;
    const std::int64_t waited = clock_() - since;
    if (waited < limit_.count()) continue;
    if (!on_stall_) stalled(stage_.load(std::memory_order_relaxed), waited);
    on_stall_(stage_.load(std::memory_order_relaxed), waited);
    since_us_.store(0, std::memory_order_release);  // said once per guarded call
  }
}

void PresentWatch::stalled(const char* stage, std::int64_t for_us) {
  const auto log = log_channel("app");
  // A TDR or a wake-up holds the call as a lost GPU does: the player relaunches on its video, as after a
  // loss, rather than closing in the middle of the episode.
  const bool relaunching = ask_stall_relaunch();
  const bool feedback = !file_.empty();
  bool confirmed = false;
  if (feedback) {
    const std::string record = present_stall_record(present_stall_text(file_), key_, core::unix_now_s());
    confirmed = !confirmed_present_stall(record).empty();
    if (auto written = core::write_text_atomically(file_, record); !written)
      log->warn("presentation: {} not written ({})", core::to_utf8(file_.filename()), written.error().detail);
  }
  log->error("presentation: the driver has not returned for {} s ({}, {}); {}", for_us / 1'000'000,
             stage != nullptr ? stage : "?", key_,
             !feedback ? std::string("without presentation feedback already")
             : confirmed
                 ? std::format("a second freeze: the next launch will present without presentation feedback "
                               "on this card and driver ({})",
                               core::to_utf8(file_.filename()))
                 : std::format("a first freeze, noted: a second one will turn presentation feedback off "
                               "here ({})",
                               core::to_utf8(file_.filename())));
  // Written before the box: nobody may close it, and the exit that follows skips close_log.
  constexpr std::chrono::seconds kFlushLimit{2};
  (void)flush_log(kFlushLimit);
  // The box before exiting: the player exits when it is closed, or after kStuckBoxWait without anyone to
  // close it; otherwise teardown would wait for the guard, hence for a click.
  if (tell_ && !relaunching)
    tell_before_exit(
        !feedback   ? i18n::tr("Kirari stopped responding inside the graphics driver and will close. "
                                 "Start it again.")
        : confirmed ? i18n::tr("Kirari stopped responding inside the graphics driver and will close. "
                               "Start it again: it will present frames without presentation "
                               "feedback on this driver.")
                    : i18n::tr("Kirari stopped responding inside the graphics driver and will close. "
                               "Start it again: if it freezes there once more, it will present "
                               "frames without presentation feedback on this driver."));
  exit_stuck("presentation frozen in the driver");
}

}  // namespace kirari::app::play
