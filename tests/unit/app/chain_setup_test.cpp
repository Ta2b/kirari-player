#include "app/play/live/chain_setup.h"

#include <filesystem>
#include <string>
#include <string_view>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "app/play/live/chain.h"
#include "app/play/player/problem_report.h"
#include "app/play/ui/chain_notices.h"
#include "app/play/ui/engine_screen.h"
#include "app/play/ui/visible_error.h"
#include "chain/plan/source_fit.h"
#include "doubles.h"
#include "stage_rig.h"

namespace kirari::app::play {
namespace {

PlaySettings fast_settings() {
  PlaySettings s;
  s.rife_factor = 2;
  s.rife_auto = true;
  return s;
}

}  // namespace

TEST_CASE("Fast: the warp and the ring follow the display, not the requested factor", "[app][chain]") {
  PlaySettings s = fast_settings();
  CHECK(top_factor(s, 165.0, 23.976) == 6);
  CHECK(ring_depth(s, factor_of(s), 165.0, 23.976) == 8U);
  // On 60 Hz, ×2 at most: the ring of 4 is enough, not 8; unknown screen: 8.
  CHECK(ring_depth(s, factor_of(s), 60.0, 23.976) == 4U);
  CHECK(ring_depth(s, factor_of(s), 90.0, 23.976) == 6U);
  CHECK(ring_depth(s, factor_of(s), 0.0, 23.976) == 8U);
  CHECK(ring_depth(s, Factor{}, 165.0, 23.976) == 4U);  // without interpolation loaded
  // Beyond 240 Hz, as far ahead in time, within the bound of main's inbox.
  CHECK(ring_depth(s, factor_of(s), 240.0, 23.976) == 8U);
  CHECK(ring_depth(s, factor_of(s), 360.0, 23.976) == 12U);
  CHECK(ring_depth(s, factor_of(s), 720.0, 23.976) == kMaxRingSlots);
  PlaySettings gmfss = s;  // GMFSS: ten frames ahead
  gmfss.motion_engine = MotionEngine::Gmfss;
  CHECK(ring_depth(gmfss, factor_of(gmfss), 60.0, 23.976) == kGmfssRingSlots);
  CHECK(ring_depth(gmfss, Factor{}, 60.0, 23.976) == 4U);
}

TEST_CASE("a fixed ×4.5 takes the ring beyond ×4", "[app][chain]") {
  PlaySettings s;
  s.rife_auto = false;
  CHECK(ring_depth(s, Factor{.num = 4, .den = 1}, 60.0, 23.976) == 6U);
  CHECK(ring_depth(s, Factor{.num = 9, .den = 2}, 60.0, 23.976) == 8U);
  CHECK(ring_depth(s, Factor{.num = 5, .den = 2}, 60.0, 23.976) == 4U);
}

TEST_CASE("GMFSS alone takes the working size without a RIFE engine", "[app][chain][gmfss]") {
  ChainEngines chain;
  chain.gmfss_use = GmfssUse::Only;
  PlaySettings settings;
  settings.motion_engine = MotionEngine::Gmfss;
  settings.work_height = 720;
  const auto stage = chain.upscale(settings, nullptr, nullptr, 1920, 1080, {});
  CHECK(stage.rife_motion == nullptr);
  CHECK(stage.gmfss.use == GmfssUse::Only);
  CHECK(stage.work_width == 1280);
  CHECK(stage.work_height == 720);
  settings.rife_factor = 10;
  CHECK(chain.motion_label(settings).find("Auto") != std::string::npos);
  settings.rife_auto = false;
  CHECK(chain.motion_label(settings).find("×10") != std::string::npos);
  settings.rife_factor = 0;  // turned off during playback: the engine stays loaded
  CHECK(chain.motion_label(settings).empty());
}

TEST_CASE("GMFSS's label names no reduced motion: it is estimated at the work size", "[app][chain][gmfss]") {
  ChainEngines chain;
  chain.gmfss_use = GmfssUse::Only;
  chain.work = {.width = 1920, .height = 1080};
  const std::string label = chain.motion_label(PlaySettings{});
  CHECK(label.starts_with("GMFSS Fortuna Union"));
  chain.gmfss_version = GmfssVersion::AnimeRun;
  CHECK(chain.motion_label(PlaySettings{}).starts_with("GMFSS AnimeRun"));
  CHECK(label.find("motion estimated at") == std::string::npos);
}

TEST_CASE("the chain's header names the reduction filter that plays, not the opening's", "[app][chain]") {
  ChainEngines chain;
  chain.source_size = "3840x2160";
  chain.work = {.width = 1920, .height = 1080};
  chain.reduced = true;
  PlaySettings settings;
  for (const Downscale filter : {Downscale::Area, Downscale::Spline36}) {
    settings.downscale = filter;
    CHECK(chain.span_label(settings).contains(std::format("3840x2160 → {} 1920x1080", label(filter))));
  }
  CHECK(chain.osd_lines(settings).upscaling.back() ==
        OsdLine{.fields = {{"Size", std::format("3840x2160 → {} 1920x1080", label(settings.downscale))}},
                .detail = true});
  chain.reduced = false;
  CHECK_FALSE(chain.span_label(settings).contains(label(settings.downscale)));
  // The statistics say the same, by parts.
  const ChainLines lines = chain.osd_lines(settings);
  CHECK(lines.upscaling == std::vector<OsdLine>{{.fields = {{"Upscaling", "none"}}}});
  CHECK(lines.interpolation.empty());
}

TEST_CASE("the first frame reads the Debanding box and the reduction filter", "[app][chain]") {
  LiveSettings live;
  PlaySettings settings;
  settings.deband = true;
  settings.downscale = Downscale::Spline36;
  set_live_picture(live, settings);
  CHECK(live.deband_source());
  CHECK(live.reduction() == reduction_of(Downscale::Spline36));
}

TEST_CASE("the option --vk-autotune under CUDA is announced as without effect", "[app][chain]") {
  CHECK(idle_autotune_notice(true, "cuda").str().contains("measures nothing under CUDA"));
  CHECK(idle_autotune_notice(true, "vulkan").empty());
  CHECK(idle_autotune_notice(false, "cuda").empty());
}

TEST_CASE("One more notice hides none of those that wait, and is said once", "[app][chain]") {
  const auto text = [](const char* said) { return i18n::Translated::data(said); };
  const i18n::Translated none;
  CHECK(joined_notices(none, none).empty());
  CHECK(joined_notices(none, text("Interpolation off")).str() == "Interpolation off");
  CHECK(joined_notices(text("Player updated"), none).str() == "Player updated");
  const i18n::Translated both = joined_notices(text("Player updated"), text("Interpolation off"));
  CHECK(both.str() == "Player updated · Interpolation off");
  // Another round of the same preparation, or the same opening started again.
  CHECK(joined_notices(both, text("Interpolation off")).str() == both.str());
  CHECK(joined_notices(text("Player updated"), both).str() == both.str());
}

TEST_CASE("direct CUDA RIFE has its label", "[app][chain][rife]") {
  ChainEngines chain;
  chain.rife_model = "rife425.onnx";
  chain.rife_motion = std::make_unique<test::FakeEngine>("rife", std::vector<std::string>{"input"},
                                                         std::vector<std::string>{"flow", "mask"});
  chain.rife_fused = true;
  const std::string fused_label = chain.motion_label(PlaySettings{});

  chain.rife_cuda_direct = true;
  CHECK(chain.motion_label(PlaySettings{}).find("CUDA") != std::string::npos);
  CHECK(chain.motion_label(PlaySettings{}) != fused_label);
}

TEST_CASE("Interpolation: only at anime frame rates", "[app][chain]") {
  for (const double fps : {23.976, 24.0, 25.0, 29.97, 30.0, 23.975, 29.971}) CHECK(anime_rate(fps));
  // The averages of an episode that mixes 23.976 and 29.97.
  for (const double fps : {24.2, 24.5, 25.17, 26.5, 29.0}) CHECK(anime_rate(fps));
  for (const double fps : {12.0, 15.0, 20.0, 23.8, 30.2, 47.952, 48.0, 50.0, 59.94, 60.0, 120.0})
    CHECK_FALSE(anime_rate(fps));
  CHECK(anime_rate(0.0));  // unknown frame rate: nothing changes
  PlaySettings s = fast_settings();
  CHECK(motion_off_for_rate(s, 59.94));
  CHECK_FALSE(motion_off_for_rate(s, 23.976));
  s.rife_factor = 0;
  CHECK_FALSE(motion_off_for_rate(s, 59.94));  // nothing asked, nothing cut
}

TEST_CASE("Fast: never less than 1, no interpolation without a factor", "[app][chain]") {
  PlaySettings s = fast_settings();
  CHECK(top_factor(s, 24.0, 23.976) == 1);
  s.rife_factor = 0;
  CHECK(top_factor(s, 165.0, 23.976) == 1);
}

namespace {

// A chain opened for s: 1080p output, 23.976 fps, 165 Hz screen, SPAN and RIFE loaded.
OpenedChain opened_for(const PlaySettings& s, int output_height = 1080) {
  OpenedChain o{.display_hz = 165.0,
                .source_fps = 23.976,
                .output_height = output_height,
                .span = true,
                .rife_loaded = true};
  o.shape = chain_shape(s, o);
  return o;
}

PlaySettings manual(int factor) {
  PlaySettings s;
  s.upscale = true;
  s.rife_factor = factor;
  s.rife_auto = false;
  return s;
}

}  // namespace

TEST_CASE("A08-03: ×2 open, ×4 requires another ring and another warp order", "[app][chain]") {
  const PlaySettings x2 = manual(2);
  const OpenedChain opened = opened_for(x2);
  CHECK(opened.shape == ChainShape{.ring = 4, .warp_after_span = false});
  CHECK(fits(opened, x2));

  const PlaySettings x4 = manual(4);
  CHECK_FALSE(fits(opened, x4));
  const Change change = change_between(x2, x4, true, &opened);
  CHECK(change.cost == ChangeCost::Reopen);
  CHECK(change.reason.find("frame ring") != std::string::npos);
  CHECK(change.reason.find("after SPAN") != std::string::npos);
  // Without a chain to compare with (home screen), the factor stays a direct setting.
  CHECK(change_between(x2, x4, true).cost == ChangeCost::Live);
  // And the direct part keeps the current factor until "Apply".
  CHECK(live_part(x2, x4, true, &opened).rife_factor == 2);
  CHECK(live_part(x2, x4, true).rife_factor == 4);
}

TEST_CASE("A08-03: manual ×2 open, Auto at 165 Hz reopens", "[app][chain]") {
  const PlaySettings x2 = manual(2);
  const OpenedChain opened = opened_for(x2);
  PlaySettings fast = x2;
  fast.rife_auto = true;
  // Auto at 165 Hz goes up to ×6: the warp goes after SPAN, like ×3 by hand, and the ring of 8.
  CHECK(chain_shape(fast, opened) == ChainShape{.ring = 8, .warp_after_span = true});
  CHECK(change_between(x2, fast, true, &opened).cost == ChangeCost::Reopen);
  const PlaySettings live = live_part(x2, fast, true, &opened);
  CHECK_FALSE(live.rife_auto);
  // The panel's draft keeps the waiting choice when another setting moves elsewhere.
  PlaySettings louder = x2;
  louder.volume = 0.5F;
  const PlaySettings draft = follow_running(fast, x2, louder);
  CHECK(draft.rife_auto);
  CHECK(draft.volume == 0.5F);
}

TEST_CASE("F36-01: the preset waits with a multiplier the open chain does not hold", "[app][chain]") {
  PlaySettings x2 = manual(2);
  x2.preset = Preset::Auto;
  const OpenedChain opened = opened_for(x2);
  PlaySettings x8 = x2;
  x8.rife_factor = 8;
  x8.preset = Preset::Custom;
  REQUIRE(change_between(x2, x8, true, &opened).cost == ChangeCost::Reopen);
  CHECK(live_part(x2, x8, true, &opened) == x2);
}

TEST_CASE("A08-03: what fits in the open chain stays direct", "[app][chain]") {
  // Opened at ×4: ring of 6, warp after SPAN. ×3 fits there; ×2 asks for the warp before SPAN (quality).
  const PlaySettings x4 = manual(4);
  const OpenedChain opened = opened_for(x4);
  CHECK(opened.shape == ChainShape{.ring = 6, .warp_after_span = true});
  CHECK(change_between(x4, manual(3), true, &opened).cost == ChangeCost::Live);
  const Change down = change_between(x4, manual(2), true, &opened);
  CHECK(down.cost == ChangeCost::Reopen);
  CHECK(down.reason.find("before SPAN") != std::string::npos);
  // Cutting interpolation never reopens.
  CHECK(change_between(x4, manual(0), true, &opened).cost == ChangeCost::Live);
  // Output above 1080p: the warp is after SPAN at any factor, ×2 → ×3 only asks for the ring.
  const OpenedChain uhd = opened_for(manual(4), 2160);
  CHECK(change_between(manual(4), manual(2), true, &uhd).cost == ChangeCost::Live);
  // Without SPAN, the warp order does not matter.
  OpenedChain bare = opened_for(manual(4));
  bare.span = false;
  bare.shape = chain_shape(manual(4), bare);
  CHECK(change_between(manual(4), manual(2), true, &bare).cost == ChangeCost::Live);
}

TEST_CASE("a chain opened without an interpolation engine takes the live settings", "[app][chain]") {
  // Interpolation asked for, no engine loaded: a source at 59.94 fps, or an engine that did not open.
  PlaySettings fast = manual(2);
  fast.rife_auto = true;
  const PlaySettings asked = GENERATE_COPY(fast, manual(3), manual(8));
  INFO("factor " << asked.rife_factor << (asked.rife_auto ? ", Auto" : ""));
  OpenedChain opened{
      .display_hz = 144.0, .source_fps = 59.94, .output_height = 960, .span = true, .rife_loaded = false};
  opened.shape = {.ring = 4, .warp_after_span = false};
  CHECK(fits(opened, asked));
  CHECK(change_between(asked, asked, false, &opened).cost == ChangeCost::None);
  PlaySettings louder = asked;
  louder.volume = 0.5F;
  CHECK(change_between(asked, louder, false, &opened).cost == ChangeCost::Live);
  // Asking for interpolation when it was off still loads an engine.
  CHECK(change_between(manual(0), asked, false, &opened).cost == ChangeCost::Reopen);
}

TEST_CASE("B22-03: in Auto, the warp order follows neither the load nor the ceiling", "[app][chain]") {
  // The cap (60 or the screen) changes the highest frame rate, not the warp order, which follows the screen.
  PlaySettings capped = manual(4);
  capped.rife_auto = true;
  capped.auto_cap = 60;
  const OpenedChain opened = opened_for(capped);
  PlaySettings free = capped;
  free.auto_cap = 0;
  CHECK(chain_shape(free, opened).warp_after_span == opened.shape.warp_after_span);
  // A factor chosen by hand keeps the ×3 rule (SPAN's cost per frame created).
  CHECK(order_factor(manual(4), 165.0, 23.976) == 4);
  CHECK(chain_shape(manual(4), opened_for(manual(4), 1080)).warp_after_span);
}

TEST_CASE("C32-01: in Auto, the warp order follows the display's highest factor, as by hand",
          "[app][chain]") {
  // Fast at 165 Hz (×6 possible), 1080-line output: after SPAN, like ×3 chosen by hand; before, seven SPAN
  // passes per source instead of one.
  PlaySettings fast = fast_settings();
  CHECK(order_factor(fast, 165.0, 23.976) == 6);
  CHECK(chain_shape(fast, opened_for(fast, 1080)).warp_after_span);
  CHECK(chain_shape(fast, opened_for(fast, 2160)).warp_after_span);
  PlaySettings by_hand = manual(3);
  CHECK(chain_shape(fast, opened_for(fast, 1080)).warp_after_span ==
        chain_shape(by_hand, opened_for(by_hand, 1080)).warp_after_span);
  // 60 Hz screen: ×2 at most, before SPAN below 1080 lines (two SPAN passes at most per source).
  OpenedChain sixty = opened_for(fast, 1080);
  sixty.display_hz = 60.0;
  CHECK(order_factor(fast, 60.0, 23.976) == 2);
  CHECK_FALSE(chain_shape(fast, sixty).warp_after_span);
  // Unknown screen: only the height decides.
  CHECK(order_factor(fast, 0.0, 23.976) == 1);
}

TEST_CASE("B22-01: interpolation turned off then on again, the loaded engine is compared with the choice",
          "[app][settings]") {
  PlaySettings run = manual(3);
  OpenedChain opened = opened_for(run);
  opened.loaded = loaded_by(run);
  // Off, then DistilDRBA and the After order: nothing to reload, the setting goes through and is saved.
  PlaySettings off = run;
  off.rife_factor = 0;
  off.motion_engine = MotionEngine::DistilDrba;
  off.span_order = SpanOrder::After;
  const PlaySettings live = live_part(run, off, /*rife_loaded=*/true, &opened);
  CHECK(live.motion_engine == MotionEngine::DistilDrba);
  CHECK(change_between(run, off, true, &opened).cost == ChangeCost::Live);
  // Interpolation comes back: RIFE FP16 is still the one running, the reopening is announced.
  PlaySettings on = off;
  on.rife_factor = 3;
  const Change back = change_between(live, on, true, &opened);
  CHECK(back.cost == ChangeCost::Reopen);
  CHECK(back.reason.find("interpolation engine") != std::string::npos);
  // The same engine as at opening: live.
  PlaySettings same = run;
  same.rife_factor = 0;
  PlaySettings same_on = run;
  CHECK(change_between(same, same_on, true, &opened).cost == ChangeCost::Live);
  // Without a chain to compare with, the comparison is with the current setting (previous behaviour).
  CHECK(change_between(live, on, true).cost == ChangeCost::Live);
}

TEST_CASE("A03-21: a refused fused engine is shown on screen with its reason, nothing otherwise",
          "[app][chain]") {
  OpenedChain opened = opened_for(manual(2));
  CHECK(fused_refusal_notice(opened).empty());
  opened.rife_fused_refused = RefusalCode::BuilderFailed;
  const std::string rife = fused_refusal_notice(opened).str();
  CHECK(rife.contains("RIFE"));
  CHECK(rife.contains(visible_error(Refusal{RefusalCode::BuilderFailed, ""})));
  // DistilDRBA loaded: its fallback is the one stated.
  opened.drba = true;
  opened.drba_fused_refused = RefusalCode::CacheIo;
  const std::string drba = fused_refusal_notice(opened).str();
  CHECK(drba.contains("DistilDRBA"));
  CHECK(drba.contains(visible_error(Refusal{RefusalCode::CacheIo, ""})));
  CHECK_FALSE(visible_error(Refusal{RefusalCode::CacheIo, ""}).empty());
}

TEST_CASE("C45-01: a kept reduced precision is shown on screen, quantified or not measured", "[app][chain]") {
  CHECK(reduced_precision_notice("SPAN", gpu::PrecisionNotice{}).empty());
  const gpu::PrecisionNotice measured{
      .layers = 4, .loss_measured = true, .loss_db = 80.9F, .gain_measured = true, .gain_percent = 50.0F};
  const std::string full = reduced_precision_notice("SPAN", measured).str();
  CHECK(full.contains("SPAN"));
  CHECK(full.contains("4"));
  CHECK(full.contains("80"));
  CHECK(full.contains("+50"));
  const std::string blind = reduced_precision_notice("SPAN", gpu::PrecisionNotice{.layers = 2}).str();
  CHECK_FALSE(blind.contains("dB"));
  CHECK_FALSE(blind.empty());
  CHECK(blind != full);
  // A gain from the preset table is said to be the reference card's.
  gpu::PrecisionNotice table = measured;
  table.gain_from_table = true;
  const std::string from_table = reduced_precision_notice("RIFE", table).str();
  CHECK(from_table.contains("+50"));
  CHECK(from_table.contains("reference card"));
  // A float32 network computed in float16 is announced, alone or with reduced layers.
  const std::string half =
      reduced_precision_notice("ArtCNN", gpu::PrecisionNotice{.half_storage = true}).str();
  CHECK(half.contains("ArtCNN"));
  CHECK(half.contains("FP16"));
  CHECK(half.contains("not measured"));
  gpu::PrecisionNotice both = measured;
  both.half_storage = true;
  const std::string with_layers = reduced_precision_notice("ArtCNN", both).str();
  CHECK(with_layers.contains("FP16"));
  CHECK(with_layers.contains("+50"));
}

TEST_CASE("B08-01: Ctrl+I turns interpolation back on as the session had it, failing that in Auto",
          "[app][chain]") {
  // On: Ctrl+I cuts it, the denominator and the Auto stay.
  CHECK(toggled_interpolation({5, 2, false}, std::nullopt) == MotionRate{0, 2, false});
  CHECK(toggled_interpolation({10, 1, true}, std::nullopt) == MotionRate{0, 1, true});
  // Cut by Ctrl+I or Ctrl+0: what the session kept comes back, ×5/2 and the Auto included.
  CHECK(toggled_interpolation({0, 2, false}, MotionRate{5, 2, false}) == MotionRate{5, 2, false});
  CHECK(toggled_interpolation({0, 1, false}, MotionRate{2, 1, false}) == MotionRate{2, 1, false});
  CHECK(toggled_interpolation({0, 1, true}, MotionRate{10, 1, true}) == MotionRate{10, 1, true});
  // Nothing kept, or kept off (the menu's "Off", a preset without interpolation): as the menu turns it on. A
  // fixed ×3 took the frame pacing out of the menu.
  const MotionRate automatic{kAutoFactor, 1, true};
  CHECK(toggled_interpolation({0, 1, false}, std::nullopt) == automatic);
  CHECK(toggled_interpolation({0, 1, false}, MotionRate{0, 1, false}) == automatic);
}

TEST_CASE("Session: what Ctrl+I changed goes back to play.toml as it was, the Auto included",
          "[app][chain]") {
  PlaySettings off;  // the menu's "Off"
  off.rife_factor = 0;
  off.rife_auto = false;
  PlaySettings playing = off;
  set_motion_rate(playing, toggled_interpolation(motion_rate(playing), std::nullopt));
  REQUIRE(playing.rife_auto);
  const PlaySettings filed = with_kept_choices(KeptChoices{.rife = motion_rate(off)}, playing);
  CHECK(motion_rate(filed) == motion_rate(off));
}

TEST_CASE("Session: what a shortcut turned off stays so for the next episodes, not in play.toml",
          "[app][chain]") {
  const PlaySettings filed;
  REQUIRE(filed.grade);
  REQUIRE(filed.rife_factor >= 2);
  PlaySettings off = filed;  // Ctrl+0
  off.grade = false;
  off.rife_factor = 0;
  KeptChoices first;
  keep_shortcut(first, filed, off, true, true);
  // A 60 fps source between two episodes, where the preset plays without interpolation.
  PlaySettings fitted = filed;
  fitted.rife_factor = 0;
  KeptChoices second;
  const PlaySettings between = with_shortcuts(second, first.shortcuts, fitted);
  CHECK(between.rife_factor == 0);
  CHECK(with_kept_choices(second, between) == fitted);
  KeptChoices third;
  const PlaySettings next = with_shortcuts(third, second.shortcuts, filed);
  CHECK(next == off);
  CHECK(with_kept_choices(third, next) == filed);

  SECTION("Ctrl+I again: the episode after follows play.toml") {
    PlaySettings back = next;
    set_motion_rate(back, toggled_interpolation(motion_rate(next), third.rife));
    keep_shortcut(third, next, back, false, true);
    CHECK(motion_rate(back) == motion_rate(filed));
    CHECK(third.shortcuts == ShortcutChoices{.grade = false, .motion = std::nullopt});
  }
  SECTION("the menu chooses for good") {
    PlaySettings chosen = next;
    chosen.rife_factor = 2;
    follow_menu(third, next, chosen);
    CHECK(third.shortcuts == ShortcutChoices{.grade = false, .motion = std::nullopt});
    CHECK(motion_rate(with_kept_choices(third, chosen)) == motion_rate(chosen));
  }
}

TEST_CASE("Session: an interpolation turned on by Ctrl+I is on for the next episode too", "[app][chain]") {
  PlaySettings filed;
  filed.rife_factor = 0;
  filed.rife_auto = false;
  PlaySettings playing = filed;
  set_motion_rate(playing, toggled_interpolation(motion_rate(filed), std::nullopt));
  KeptChoices kept;
  keep_shortcut(kept, filed, playing, false, true);
  KeptChoices next;
  CHECK(with_shortcuts(next, kept.shortcuts, filed) == playing);
  CHECK(with_kept_choices(next, playing) == filed);
}

TEST_CASE("B39-02: the playback facts go at the top of the report, video, display, output, chain",
          "[app][chain]") {
  const auto facts = playback_facts({.file = "ep01.mkv",
                                     .codec = "hevc",
                                     .width = 1920,
                                     .height = 1080,
                                     .frame_rate = 23.976,
                                     .transfer = "PQ",
                                     .screen = "pic 1000 nits",
                                     .hdr_output = true,
                                     .chain = "SPAN ×2 · RIFE ×2"});
  REQUIRE(facts.size() == 4);
  CHECK(facts[0].first == "Video");
  CHECK(facts[0].second.contains("hevc"));
  CHECK(facts[0].second.contains("1920x1080"));
  CHECK(facts[0].second.contains("23.976"));
  CHECK(facts[0].second.contains("source PQ"));
  CHECK(facts[1].second == "pic 1000 nits");
  CHECK(facts[2].second == "HDR10");
  CHECK(facts[3].second == "SPAN ×2 · RIFE ×2");
  // Unknown frame rate: stated, not "0 fps".
  CHECK(playback_facts({.file = "a.mkv"})[0].second.contains("unknown cadence"));
}

// F60-04: a setting applied live is in the report sent after it, not the opening's value.
TEST_CASE("The report follows a setting applied live", "[app][chain]") {
  clear_report_facts();
  const auto fact = [](std::string_view name) {
    for (const auto& [key, value] : report_facts())
      if (key == name) return value;
    return std::string();
  };
  PlaySettings opened;
  note_running_facts(opened, "SPAN ×2 · RIFE ×2");
  CHECK_FALSE(fact("Changed settings").contains("subtitle_size"));
  PlaySettings live = opened;
  live.subtitle_scale = 1.5F;  // a live setting play.toml keeps
  live.hdr_native = true;
  note_running_facts(live, "SPAN ×2 · RIFE ×3");
  CHECK(fact("Changed settings").contains("subtitle_size"));
  CHECK(fact("Output") == "HDR10");
  CHECK(fact("Chain played") == "SPAN ×2 · RIFE ×3");
  clear_report_facts();
}

// "graded" while the grade is off sent a report of dull colours after the wrong cause.
TEST_CASE("The report says graded only when the grade plays", "[app][chain]") {
  clear_report_facts();
  const auto output = [] {
    for (const auto& [key, value] : report_facts())
      if (key == "Output") return value;
    return std::string();
  };
  PlaySettings settings;
  REQUIRE(settings.grade);
  note_running_facts(settings, "SPAN ×2");
  CHECK(output() == "SDR (graded picture)");
  note_running_facts(settings, "SPAN ×2", true);  // an HDR source is not graded
  CHECK(output() == "SDR (no anime grade)");
  settings.grade = false;
  note_running_facts(settings, "SPAN ×2");
  CHECK(output() == "SDR (no anime grade)");
  // The same at the opening of a video.
  const auto opened = [&](Transfer transfer) {
    note_playback_facts(media::TrackInfo{}, ColorInfo{.transfer = transfer}, "screen", settings, "SPAN ×2",
                        "ep01.mkv");
    return output();
  };
  CHECK(opened(Transfer::Bt1886) == "SDR (no anime grade)");
  settings.grade = true;
  CHECK(opened(Transfer::Bt1886) == "SDR (graded picture)");
  CHECK(opened(Transfer::Pq) == "SDR (no anime grade)");
  clear_report_facts();
}

// F60-02: no engine opens: the cause is in the report, not only on the screen.
TEST_CASE("An engine that does not open leaves its cause in the report", "[app][chain]") {
  clear_report_facts();
  note_unopened_engines(Refusal{RefusalCode::LibraryUnavailable,
                                "no backend for this device:\n  kirari_backend_cuda.so: missing"});
  bool engine = false;
  bool refused = false;
  for (const auto& [key, value] : report_facts()) {
    engine = engine || (key == "Engine" && value == "none");
    refused = refused || (key == "Refused engines" && value.contains("missing"));
  }
  CHECK(engine);
  CHECK(refused);
  clear_report_facts();
}

// The wiring of the trial options to the stage. "Off changes nothing", "on does what it says".
TEST_CASE("ChainEngines::upscale wires the Catmull-Rom warp and the trial options", "[app][chain]") {
  const auto motion = [] {
    return std::make_unique<test::FakeEngine>("rife", std::vector<std::string>{"a"},
                                              std::vector<std::string>{"b"});
  };
  PlaySettings s;
  ChainEngines with_motion;
  with_motion.rife_motion = motion();
  with_motion.smooth_drawings = true;
  ChainEngines without_motion;

  s.cubic_warp = false;
  CHECK(with_motion.upscale(s, nullptr, nullptr, 1920, 1080, {}).warp == kernels::RifeWarp::Bilinear);
  s.cubic_warp = true;
  CHECK(with_motion.upscale(s, nullptr, nullptr, 1920, 1080, {}).warp == kernels::RifeWarp::CatmullRom);
  // Without motion RIFE, the option has nothing to set: the warp stays bilinear.
  CHECK(without_motion.upscale(s, nullptr, nullptr, 1920, 1080, {}).warp == kernels::RifeWarp::Bilinear);

  const UpscaleSetup setup = with_motion.upscale(s, nullptr, nullptr, 1920, 1080, {});
  CHECK(setup.smooth_drawings);
  CHECK_FALSE(setup.late_fate);  // without a playback clock
  without_motion.smooth_drawings = true;
  CHECK_FALSE(without_motion.held_extras().smooth_drawings);
  ChainEngines gmfss;
  gmfss.smooth_drawings = true;
  gmfss.gmfss_use = GmfssUse::Only;
  CHECK(gmfss.held_extras().smooth_drawings);
  const UpscaleSetup plain = without_motion.upscale(s, nullptr, nullptr, 1920, 1080, {});
  CHECK_FALSE(plain.smooth_drawings);
  CHECK_FALSE(plain.skip_held);
  CHECK_FALSE(plain.span_reuse.check);
  CHECK_FALSE(plain.span_reuse.tiles);  // F59-01: no tile taken over in playback, its loss is not measured
}

// In playback, the clock is present, which is what the stage receives; at export, without it, these decisions
// switch off.
TEST_CASE("ChainEngines::upscale in playback: past instants, held frames and SPAN ahead", "[app][chain]") {
  const test::FakeClock clock;
  PlaySettings s;
  ChainEngines c;
  c.skip_held = true;
  const UpscaleSetup playing = c.upscale(s, nullptr, &clock, 1920, 1080, {});
  CHECK(playing.late_fate);  // an instant already past is neither computed nor written
  CHECK(playing.skip_held);
  CHECK(playing.span_early);  // the default in playback, without an option
  const UpscaleSetup exporting = c.upscale(s, nullptr, nullptr, 1920, 1080, {});
  CHECK_FALSE(exporting.late_fate);
  CHECK_FALSE(exporting.skip_held);
  CHECK_FALSE(exporting.span_early);
}

TEST_CASE("ChainEngines::upscale: warp after SPAN above 1080 lines, overall motion with RIFE",
          "[app][chain]") {
  PlaySettings s;
  ChainEngines plain;
  // In Auto, a 1080p output (540p ×2) keeps the warp before SPAN; 4K moves it after.
  CHECK_FALSE(plain.upscale(s, nullptr, nullptr, 960, 540, {}).warp_after_span);
  CHECK(plain.upscale(s, nullptr, nullptr, 1920, 1080, {}).warp_after_span);
  s.span_order = SpanOrder::Before;
  CHECK_FALSE(plain.upscale(s, nullptr, nullptr, 1920, 1080, {}).warp_after_span);

  // Global motion, without a setting: set as soon as a motion warp exists.
  s = PlaySettings{};
  CHECK_FALSE(plain.upscale(s, nullptr, nullptr, 1920, 1080, {}).pan_lock);  // no warp to align
  ChainEngines motion;
  motion.rife_motion = std::make_unique<test::FakeEngine>("rife", std::vector<std::string>{"a"},
                                                          std::vector<std::string>{"b"});
  CHECK(motion.upscale(s, nullptr, nullptr, 1920, 1080, {}).pan_lock);
}

// A single lane, GMFSS included; the tile check passes.
TEST_CASE("Trial options: one lane by default, the tile control passed to the stage", "[app][chain]") {
  PlayOptions o;
  ChainEngines c;
  take_trials(c, o);
  CHECK(c.one_lane);
  CHECK(c.upscale(PlaySettings{}, nullptr, nullptr, 1920, 1080, {}).one_lane);
  // RIFE and DistilDRBA load where they play: on the single lane, not in an area of their own.
  CHECK(played_lane(gpu::Lane::Interpolate, c.one_lane) == gpu::Lane::Upscale);
  CHECK(played_lane(gpu::Lane::Interpolate, false) == gpu::Lane::Interpolate);
  CHECK_FALSE(c.span_tiles_check);
  o.span_tiles_check = true;
  take_trials(c, o);
  CHECK(c.one_lane);
  CHECK(c.span_tiles_check);
  const UpscaleSetup checked = c.upscale(PlaySettings{}, nullptr, nullptr, 1920, 1080, {});
  CHECK(checked.span_reuse.check);
  CHECK(checked.span_reuse.tiles);  // the measurement tool turns them on
}

}  // namespace kirari::app::play
