// Reading the screen contract (interface in display_contract.h): the limiter's peak and curve according to
// their source, the log line, and the SDL event filter that makes the contract be read again.
#include "app/play/screen/display_contract.h"

#include <algorithm>
#include <format>
#include <string_view>
#include <utility>

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_properties.h>
#include <SDL3/SDL_video.h>

#include "app/play/screen/host_facts.h"

namespace kirari::app::play {
namespace {

#if defined(_WIN32)
constexpr bool kWindows = true;
constexpr std::string_view kSystemName = "Windows";
#else
constexpr bool kWindows = false;
constexpr std::string_view kSystemName = "KDE";
#endif

// SDL's filter sees each queued event, whatever the thread: it only sets the flag.
bool on_event(void* context, SDL_Event* event) {
  // The window's HDR, its screen, or any change of a screen (plugged, removed, mode).
  const bool display = event->type >= SDL_EVENT_DISPLAY_FIRST && event->type <= SDL_EVENT_DISPLAY_LAST;
  if (event->type == SDL_EVENT_WINDOW_HDR_STATE_CHANGED || event->type == SDL_EVENT_WINDOW_DISPLAY_CHANGED ||
      display) {
    auto* flags = static_cast<ContractWatch::Flags*>(context);
    flags->hdr->store(true, std::memory_order_relaxed);
    flags->peak->store(true, std::memory_order_relaxed);
  }
  return true;
}

}  // namespace

namespace {

render::DisplayContract::PeakSource peak_source_of(ContentPeak::Source source) {
  using Peak = render::DisplayContract::PeakSource;
  switch (source) {
    case ContentPeak::Source::Compositor:
      return Peak::Compositor;
    case ContentPeak::Source::Headroom:
      return Peak::Headroom;
    case ContentPeak::Source::Edid:
      return Peak::Edid;
    case ContentPeak::Source::Default:
      break;
  }
  return Peak::Default;
}

// The limiter's curve: from the peak to the full field the screen reports, otherwise the QD-OLED table.
void fill_abl(render::DisplayContract& out, const DisplayFacts& facts,
              const std::optional<ContentPeak>& system_peak) {
  using Abl = render::DisplayContract::AblSource;
  std::optional<double> full;
  if (system_peak && system_peak->full_frame_nits) {
    full = system_peak->full_frame_nits;
    out.abl_source = Abl::System;
  } else if (facts.full_frame_nits) {
    full = facts.full_frame_nits;
    out.abl_source = Abl::DisplayId;
  } else if (facts.frame_average_nits) {
    full = facts.frame_average_nits;
    out.abl_source = Abl::Edid;
  }
  out.abl = full ? render::abl_to_full_frame(out.panel_peak_nits, *full)
                 : render::default_abl(out.panel_peak_nits, out.oled);
  for (double& nits : out.abl) nits = std::min(nits, out.panel_peak_nits);
}

}  // namespace

render::DisplayContract contract_of(const DisplayFacts& facts, const std::optional<KwinOutput>& kwin,
                                    double headroom, double sdr_white_nits,
                                    const std::optional<ContentPeak>& system_peak) {
  render::DisplayContract out;
  out.oled = facts.oled;
  out.reference_nits = kwin && kwin->reference ? *kwin->reference : render::kContentReferenceNits;
  out.from_compositor = kwin && kwin->reference;
  // The peak: the one set in KDE (or Windows's), otherwise SDL's headroom × the reference, otherwise the
  // EDID.
  if (kwin && kwin->peak_override) {
    out.panel_peak_nits = *kwin->peak_override;
    out.peak_source = render::DisplayContract::PeakSource::Compositor;
  } else if (system_peak && system_peak->nits > 0.0) {
    out.panel_peak_nits = system_peak->nits;
    out.peak_source = peak_source_of(system_peak->source);
  } else if (headroom > 1.0) {
    out.panel_peak_nits = headroom * (sdr_white_nits > 0.0 ? sdr_white_nits : out.reference_nits);
    out.peak_source = render::DisplayContract::PeakSource::Headroom;
  } else if (facts.peak_nits) {
    out.panel_peak_nits = *facts.peak_nits;
    out.peak_source = render::DisplayContract::PeakSource::Edid;
  }
  fill_abl(out, facts, system_peak);
  out.primaries = facts.primaries;
  out.min_nits = facts.min_nits.value_or(0.0);
  return out;
}

std::string describe(const render::DisplayContract& c) {
  // The source of each value: a default contract does not read like a measured HDR screen.
  using Source = render::DisplayContract::PeakSource;
  const std::string_view peak = c.peak_source == Source::Compositor ? kSystemName
                                : c.peak_source == Source::Headroom ? "SDL headroom"
                                : c.peak_source == Source::Edid     ? "EDID"
                                                                    : "default";
  using Abl = render::DisplayContract::AblSource;
  const std::string_view abl = c.abl_source == Abl::System      ? "Windows full field"
                               : c.abl_source == Abl::DisplayId ? "DisplayID full field"
                               : c.abl_source == Abl::Edid      ? "EDID MaxFALL"
                                                                : "default QD-OLED table";
  std::string text = std::format(
      "reference {:.0f} nits ({}, k {:.3f}), peak {:.0f} nits ({}, {:.0f} from content), MaxFALL {:.0f} ({}, "
      "{:.0f} from content), black {:.4f}{}",
      c.reference_nits, c.from_compositor ? "KDE" : "default", c.k(), c.panel_peak_nits, peak,
      c.content_peak_nits(), c.abl.back(), abl, c.content_frame_average_nits(), c.min_nits,
      c.oled ? ", OLED" : "");
  if (c.primaries) {
    const render::Chromaticities& p = *c.primaries;
    text += std::format(", primaries R {:.3f}/{:.3f} G {:.3f}/{:.3f} B {:.3f}/{:.3f}", p.rx, p.ry, p.gx, p.gy,
                        p.bx, p.by);
  }
  return text;
}

ContractWatch::ContractWatch(SDL_Window* window, std::optional<DisplayFacts> facts,
                             std::shared_ptr<spdlog::logger> log)
    : window_(window), facts_(std::move(facts)), log_(std::move(log)), kwin_stamp_(kwin_config_stamp()) {
  (void)SDL_AddEventWatch(&on_event, &flags_);
}

ContractWatch::~ContractWatch() {
  SDL_RemoveEventWatch(&on_event, &flags_);
}

render::DisplayContract ContractWatch::read() const {
  const DisplayFacts facts = facts_.value_or(DisplayFacts{});
  float headroom = 1.0F;
  float white = 0.0F;
  if (window_ != nullptr) {
    const SDL_PropertiesID props = SDL_GetWindowProperties(window_);
    headroom = SDL_GetFloatProperty(props, SDL_PROP_WINDOW_HDR_HEADROOM_FLOAT, 1.0F);
    white = SDL_GetFloatProperty(props, SDL_PROP_WINDOW_SDR_WHITE_LEVEL_FLOAT, 0.0F);
  }
  const std::string edid = kwin_edid_key(facts.manufacturer, facts.product);
  const std::optional<KwinOutput> kwin = read_kwin_output(facts.connector, edid);
  // Under Windows, the grade's peak (DXGI), read again by the probe; under Linux, KWin's (read_kwin_output),
  // or the EDID's under a compositor that only publishes PQ's range.
  const std::optional<ContentPeak> peak =
      kWindows ? system_peak_
      : kwin   ? std::nullopt
               : pq_ceiling_peak(headroom, static_cast<double>(white) * kNitsPerSdlWhite, facts.peak_nits);
  return contract_of(facts, kwin, kSlidingHeadroom ? headroom_step(headroom) : headroom,
                     sdr_white_nits_of(white, kWindows), peak);
}

void ContractWatch::set_system_peak(std::optional<ContentPeak> peak) {
  if (!kWindows || peak == system_peak_) return;
  system_peak_ = peak;
  hdr_changed_.store(true, std::memory_order_relaxed);
}

std::optional<render::DisplayContract> ContractWatch::tick() {
  const std::optional<std::int64_t> stamp = kwin_config_stamp();
  const bool rewritten = stamp != kwin_stamp_;
  kwin_stamp_ = stamp;
  if (rewritten) peak_changed_.store(true, std::memory_order_relaxed);
  if (!hdr_changed_.exchange(false, std::memory_order_relaxed) && !rewritten) return std::nullopt;
  render::DisplayContract contract = read();
  if (contract_ && *contract_ == contract) return std::nullopt;
  log_->info("screen contract: {}", describe(contract));
  contract_ = contract;
  return contract_;
}

}  // namespace kirari::app::play
