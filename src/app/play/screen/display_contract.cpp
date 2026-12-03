// Lecture du contrat d'écran (interface dans display_contract.h) : le pic et la courbe du limiteur selon
// leur source, la ligne du journal, et le filtre d'événements de SDL qui fait relire le contrat.
#include "app/play/screen/display_contract.h"

#include <algorithm>
#include <format>
#include <string_view>
#include <utility>

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_properties.h>
#include <SDL3/SDL_video.h>

namespace kirari::app::play {
namespace {

#if defined(_WIN32)
constexpr bool kWindows = true;
constexpr std::string_view kSystemName = "Windows";
#else
constexpr bool kWindows = false;
constexpr std::string_view kSystemName = "KDE";
#endif

// Le filtre de SDL voit chaque événement en file, quel que soit le fil : il ne fait que poser le drapeau.
bool on_event(void* context, SDL_Event* event) {
  // Le HDR de la fenêtre, son écran, ou tout changement d'un écran (branché, retiré, mode).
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

// La courbe du limiteur (C11-04) : du pic au plein champ que l'écran dit, sinon la table QD-OLED.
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
  // La crête : celle réglée dans KDE (ou celle de Windows), sinon la marge de SDL × la référence, sinon
  // l'EDID.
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
  // La source de chaque valeur (A10-19) : un contrat par défaut ne se lit pas comme un écran HDR mesuré.
  using Source = render::DisplayContract::PeakSource;
  const std::string_view peak = c.peak_source == Source::Compositor ? kSystemName
                                : c.peak_source == Source::Headroom ? "marge de SDL"
                                : c.peak_source == Source::Edid     ? "EDID"
                                                                    : "par défaut";
  using Abl = render::DisplayContract::AblSource;
  const std::string_view abl = c.abl_source == Abl::System      ? "plein champ de Windows"
                               : c.abl_source == Abl::DisplayId ? "plein champ de DisplayID"
                               : c.abl_source == Abl::Edid      ? "MaxFALL de l'EDID"
                                                                : "table QD-OLED par défaut";
  std::string text = std::format(
      "référence {:.0f} nits ({}, k {:.3f}), pic {:.0f} nits ({}, {:.0f} du contenu), MaxFALL {:.0f} ({}, "
      "{:.0f} du contenu), noir {:.4f}{}",
      c.reference_nits, c.from_compositor ? "KDE" : "par défaut", c.k(), c.panel_peak_nits, peak,
      c.content_peak_nits(), c.abl.back(), abl, c.content_frame_average_nits(), c.min_nits,
      c.oled ? ", OLED" : "");
  if (c.primaries) {
    const render::Chromaticities& p = *c.primaries;
    text += std::format(", primaires R {:.3f}/{:.3f} G {:.3f}/{:.3f} B {:.3f}/{:.3f}", p.rx, p.ry, p.gx, p.gy,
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
  // B11-10 : sous Windows, le pic du grade (DXGI), relu par la sonde (C11-06) ; sous Linux, celui de KWin
  // (read_kwin_output).
  return contract_of(facts, read_kwin_output(facts.connector, edid), headroom,
                     sdr_white_nits_of(white, kWindows), kWindows ? system_peak_ : std::nullopt);
}

double system_white(SDL_Window* window) {
  if (!kWindows || window == nullptr) return 1.0;
  const float white =
      SDL_GetFloatProperty(SDL_GetWindowProperties(window), SDL_PROP_WINDOW_SDR_WHITE_LEVEL_FLOAT, 0.0F);
  const double nits = sdr_white_nits_of(white, kWindows);
  return nits > 0.0 ? nits / render::kContentReferenceNits : 1.0;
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
  log_->info("contrat d'écran : {}", describe(contract));
  contract_ = contract;
  return contract_;
}

}  // namespace kirari::app::play
