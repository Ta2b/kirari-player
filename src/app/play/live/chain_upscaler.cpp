// Anime4K in place of SPAN, at the start of the chain (prepare_chain_once, chain_setup.cpp): its choice, its
// shaders on the screen and the menu's list of models.
#include <optional>
#include <utility>
#include <vector>

#include "app/play/live/chain_setup.h"
#include "app/play/player/model_lookup.h"
#include "chain/plan/anime4k_choice.h"
#include "chain/plan/model_choice.h"
#include "core/log.h"

namespace kirari::app::play {
namespace {

// The menu's list of ONNX models when SPAN is not loaded (upscaling disabled, turned off for the source, or
// Anime4K in its place): the menu offers what the machine has, not what the chain opened. A --model that
// names Anime4K is not a file to look for. No ONNX model: the list only offers Anime4K.
std::optional<ModelChoice> span_menu_list(const Player& p, const PlaySettings& settings) {
  PlayOptions listing = p.options;
  listing.model.reset();
  std::erase(listing.given, "--model");
  auto chosen = choose_model(listing, p.paths.home, settings, p.paths.models);
  if (!chosen) return std::nullopt;
  return std::move(*chosen);
}

}  // namespace

// SPAN or Anime4K, when upscaling runs (span_runs; c.work already set): Anime4K chosen, the menu's list and
// its shaders read on the screen, for playback as for the export; refused, the chain stays without upscaling
// (the work frame, enlarged by the window's filter). True: SPAN is to be loaded.
bool take_upscaler(Player& p, ChainEngines& c, const PlaySettings& settings) {
  const int height = p.video.height;
  const bool upscales = span_runs(settings, height);
  if (settings.upscale && !upscales)
    log_channel("app")->info("restaurer les traits coupé : source {}p gardée telle quelle, sans SPAN",
                             height);
  c.anime4k = anime4k_choice(settings.model, upscales, height, c.work.height);
  const bool span = upscales && !anime4k_size(settings.model);
  if (!span) c.span_list = span_menu_list(p, settings);
  if (auto shaders = p.screen.set_anime4k(c.anime4k); !shaders) {
    log_channel("app")->warn("Anime4K refusé ({}) : image de travail sans agrandissement",
                             shaders.error().detail);
    // Like a refused SPAN, a notice on screen and "Retry" in the panel, not a log line alone (the frame stays
    // at the work size).
    c.stage_notes.push_back({.stage = ChainStage::Upscale,
                             .change = StageChange::Dropped,
                             .refusal = std::move(shaders.error())});
    c.anime4k.reset();
  }
  return span;
}

}  // namespace kirari::app::play
