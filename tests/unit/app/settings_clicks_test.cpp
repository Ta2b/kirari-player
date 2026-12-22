// The menu's chain settings, whatever the order of the clicks: every state the clicks can reach is visited,
// playing, waiting, applied or discarded, and in each one a choice is either applied at once or announced
// under "Apply", never both nor neither.
#include <algorithm>
#include <deque>
#include <format>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "app/play/settings/settings.h"
#include "app/play/ui/menu/settings_pages.h"
#include "app/play/ui/menu/settings_panel.h"
#include "chain/plan/auto_config.h"
#include "chain/plan/chain_shape.h"
#include "core/auto_limits.h"

namespace kirari::app::play {
namespace {

// A 1080p episode on a 144 Hz display of 1440 lines, on a card of the Quality level.
SettingsChoices episode() {
  SettingsChoices choices;
  choices.source_width = 1920;
  choices.source_height = 1080;
  choices.source_fps = 24000.0 / 1001.0;
  choices.display_hz = 144.0;
  choices.display_height = 1440;
  choices.display_width = 2560;
  choices.machine_tier = static_cast<int>(Tier::Quality);
  return choices;
}

// The chain a video opens with these settings.
OpenedChain opened_for(const PlaySettings& s) {
  OpenedChain opened{.display_hz = 144.0,
                     .source_fps = 24000.0 / 1001.0,
                     .output_height = 1440,
                     .span = s.upscale,
                     .rife_loaded = s.rife_factor >= 2};
  if (opened.rife_loaded) opened.loaded = loaded_by(s);
  opened.shape = chain_shape(s, opened);
  return opened;
}

struct State {
  PlaySettings running;  // what plays, and what play.toml keeps
  PlaySettings draft;    // what the menu shows
  OpenedChain opened;
  std::string clicks;  // the shortest way here
};

std::string key_of(const ChainSettings& s) {
  return std::format("{}{}{}{}{}|{}|{}/{}{}|{}|{}|{}{}{}{}|", static_cast<int>(s.preset), s.auto_sharper,
                     s.auto_smoother, s.upscale, s.work_height, s.model, s.rife_factor, s.rife_factor_den,
                     s.rife_auto, static_cast<int>(s.motion_engine), s.rife_model, s.keep_poses,
                     s.smooth_drawings, s.cubic_warp, s.auto_cap);
}

std::string key_of(const State& at) {
  std::string key =
      key_of(at.running) + key_of(at.draft) +
      std::format("{}{}{}", at.opened.shape.ring, at.opened.shape.warp_after_span, at.opened.span);
  if (at.opened.loaded) {
    PlaySettings loaded;
    loaded.motion_engine = at.opened.loaded->motion_engine;
    loaded.rife_model = at.opened.loaded->rife_model;
    loaded.smooth_drawings = at.opened.loaded->smooth_drawings;
    loaded.cubic_warp = at.opened.loaded->cubic_warp;
    key += key_of(loaded);
  }
  return key;
}

struct Click {
  std::string_view name;
  std::function<void(PlaySettings&)> edit;
};

// A level of the Interpolation list: chosen while it is off, it turns the Auto on.
Click level(std::string_view name, MotionEngine engine, std::string_view rife_model) {
  return {.name = name, .edit = [engine, rife_model](PlaySettings& d) {
            d.motion_engine = engine;
            if (engine == MotionEngine::Rife) d.rife_model = rife_model;
            if (d.rife_factor >= 2) return;
            d.rife_auto = true;
            d.rife_factor = core::kAutoMaxStep;
            d.rife_factor_den = 1;
          }};
}

std::vector<Click> levels() {
  return {level("RIFE 4.22 lite", MotionEngine::Rife, kRife422LiteFile),
          level("RIFE 4.25", MotionEngine::Rife, kRife425File),
          level("DistilDRBA", MotionEngine::DistilDrba, {}),
          level("GMFSS", MotionEngine::Gmfss, {}),
          {.name = "Off", .edit = [](PlaySettings& d) {
             d.rife_auto = false;
             d.rife_factor = 0;
             d.rife_factor_den = 1;
           }}};
}

// What the menu promises in a state: live is what goes through at once, cost what the banner says.
std::optional<std::string> broken(const State& at) {
  const bool loaded = at.opened.rife_loaded;
  const PlaySettings live = live_part(at.running, at.draft, loaded, &at.opened);
  const ChangeCost cost = change_between(live, at.draft, loaded, &at.opened).cost;
  const bool waits = cost > ChangeCost::Live;
  if (waits && live == at.draft) return "\"Apply\" has nothing left to apply";
  if (!waits && live != at.draft) return "a choice is neither applied nor announced";
  // What goes through at once plays as it is in the open chain: play.toml keeps what is on screen, and
  // "Discard changes" comes back to it.
  if (change_between(at.running, live, loaded, &at.opened).cost > ChangeCost::Live)
    return "a choice that reloads went through without \"Apply\"";
  if (change_between(live, live, loaded, &at.opened).cost > ChangeCost::Live)
    return "the settings applied are not what the open chain plays";
  if (live_part(live, at.draft, loaded, &at.opened) != live) return "applying twice changes the settings";
  // Outside Custom, the next video builds its chain again from the preset and the Auto stages: play.toml
  // keeps those of the chain that plays.
  if (live.preset != Preset::Custom && with_preset_chain(live, episode()) != live)
    return "the next episode plays another chain than this one";
  return std::nullopt;
}

struct Visit {
  std::size_t states = 0;
  std::vector<std::string> failures;
};

// Every state the clicks reach from start, "Apply" and "Discard changes" included, by the shortest way.
Visit visit_all(const PlaySettings& start, const std::vector<Click>& clicks) {
  Visit out;
  std::map<std::string, bool, std::less<>> seen;
  std::deque<State> waiting;
  const auto reach = [&](State next) {
    if (seen.emplace(key_of(next), true).second) waiting.push_back(std::move(next));
  };
  reach({.running = start, .draft = start, .opened = opened_for(start), .clicks = {}});
  while (!waiting.empty()) {
    State at = std::move(waiting.front());
    waiting.pop_front();
    ++out.states;
    if (const auto why = broken(at)) out.failures.push_back(std::format("{}: {}", at.clicks, *why));
    at.running = live_part(at.running, at.draft, at.opened.rife_loaded, &at.opened);
    for (const Click& click : clicks) {
      State next = at;
      click.edit(next.draft);
      next.draft.preset = preset_after_edit(at.draft, next.draft);
      next.clicks += std::format(" > {}", click.name);
      reach(std::move(next));
    }
    if (at.running == at.draft) continue;
    reach({.running = at.draft,
           .draft = at.draft,
           .opened = opened_for(at.draft),
           .clicks = at.clicks + " > Apply"});
    reach({.running = at.running,
           .draft = at.running,
           .opened = at.opened,
           .clicks = at.clicks + " > Discard changes"});
  }
  return out;
}

void check_all(const Visit& visit, std::size_t at_least) {
  CHECK(visit.states >= at_least);
  for (std::size_t i = 0; i < std::min<std::size_t>(visit.failures.size(), 5); ++i)
    UNSCOPED_INFO(visit.failures[i]);
  CHECK(visit.failures.empty());
}

}  // namespace

TEST_CASE("Interpolation: whatever the clicks, a choice is applied or announced", "[app][settings]") {
  // One option of RIFE alone at a time: they follow the same rule, and all of them at once only multiplies
  // the states.
  std::vector<Click> clicks = levels();
  SECTION("Held drawings") {
    clicks.push_back({.name = "Keep poses", .edit = [](PlaySettings& d) {
                        d.keep_poses = true;
                        d.smooth_drawings = false;
                      }});
    clicks.push_back({.name = "Smooth", .edit = [](PlaySettings& d) {
                        d.keep_poses = false;
                        d.smooth_drawings = true;
                      }});
  }
  SECTION("Sharper in-between frames") {
    clicks.push_back(
        {.name = "Sharper in-between frames", .edit = [](PlaySettings& d) { d.cubic_warp = !d.cubic_warp; }});
  }
  // "Apply" opens the video with every engine: one start is enough.
  const PlaySettings start = with_preset_chain(PlaySettings{}, episode());
  REQUIRE(start.rife_factor >= 2);
  REQUIRE(start.preset == Preset::Auto);
  check_all(visit_all(start, clicks), 1000);
}

TEST_CASE("Presets and Auto stages: whatever the clicks, they follow the chain that plays",
          "[app][settings]") {
  const auto rebuilt = [](std::string_view name, std::function<void(PlaySettings&)> edit) {
    return Click{.name = name, .edit = [edit = std::move(edit)](PlaySettings& d) {
                   edit(d);
                   d = with_preset_chain(std::move(d), episode());
                 }};
  };
  const auto preset = [&](std::string_view name, Preset chosen) {
    return rebuilt(name, [chosen](PlaySettings& d) { d.preset = chosen; });
  };
  // The two boxes are only drawn under Auto.
  const auto stage = [&](std::string_view name, bool ChainSettings::* box) {
    return rebuilt(name, [box](PlaySettings& d) {
      if (d.preset == Preset::Auto) d.*box = !(d.*box);
    });
  };
  const std::vector<Click> interpolation = levels();
  const std::vector<Click> clicks{
      preset("Auto", Preset::Auto),
      preset("Economy", Preset::Economy),
      preset("Fast", Preset::Fast),
      stage("Auto: sharper picture", &ChainSettings::auto_sharper),
      stage("Auto: smoother motion", &ChainSettings::auto_smoother),
      {.name = "Upscaling", .edit = [](PlaySettings& d) { d.upscale = !d.upscale; }},
      interpolation[0],
      interpolation[4],
  };
  const PlaySettings start = with_preset_chain(PlaySettings{}, episode());
  REQUIRE(start.preset == Preset::Auto);
  check_all(visit_all(start, clicks), 100);
}

TEST_CASE("Interpolation: a level chosen while it is off waits for its engine, or plays the loaded one",
          "[app][settings]") {
  const std::vector<Click> clicks = levels();
  PlaySettings playing = with_preset_chain(PlaySettings{}, episode());
  playing.preset = Preset::Custom;
  playing.rife_model = kRife425File;
  const OpenedChain opened = opened_for(playing);
  PlaySettings off = playing;
  clicks[0].edit(off);  // RIFE 4.22 lite, then Off
  clicks[4].edit(off);
  off = live_part(playing, off, true, &opened);
  REQUIRE(off.rife_factor == 0);
  REQUIRE(off.rife_model == kRife422LiteFile);
  // RIFE 4.22 lite again: 4.25 is the loaded one, so nothing plays before "Apply".
  PlaySettings other = off;
  clicks[0].edit(other);
  const PlaySettings waiting = live_part(off, other, true, &opened);
  CHECK(waiting == off);
  CHECK(change_between(waiting, other, true, &opened).cost == ChangeCost::Reopen);
  // RIFE 4.25: the loaded engine plays at once, and play.toml keeps it.
  PlaySettings same = off;
  clicks[1].edit(same);
  CHECK(live_part(off, same, true, &opened) == same);
  CHECK(change_between(same, same, true, &opened).cost == ChangeCost::None);
}

}  // namespace kirari::app::play
