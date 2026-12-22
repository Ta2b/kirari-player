#include "chain/plan/auto_config.h"

#include <format>
#include <string>
#include <utility>

#include <catch2/catch_test_macros.hpp>

#include "app/play/player/options.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/chain_labels.h"
#include "app/play/ui/menu/card_advice.h"
#include "chain/plan/model_choice.h"

using namespace kirari;
using namespace kirari::app::play;

namespace {

const core::SourceInfo k1080p24{.width = 1920, .height = 1080, .fps = 23.976};

PlaySettings with(Preset preset) {
  PlaySettings s;
  s.preset = preset;
  return s;
}

PlaySettings applied(Preset preset, Tier tier, int display_height, double hz,
                     const core::SourceInfo& source = k1080p24) {
  const PlaySettings s = with(preset);
  return with_chain(s, apply_preset(s, Machine{tier, display_height, hz}, source));
}

}  // namespace

TEST_CASE("Custom touches nothing", "[auto_config]") {
  PlaySettings s = with(Preset::Custom);
  s.work_height = 900;
  s.rife_factor = 5;
  s.motion_engine = MotionEngine::Apple;
  CHECK(apply_preset(s, Machine{Tier::Ultra, 2160, 165.0}, k1080p24) == s);
  // Auto by default: a first double click on a video, without the assistant, does not take the heavy chain.
  CHECK(PlaySettings{}.preset == Preset::Auto);
}

TEST_CASE("Auto follows the machine's tier", "[auto_config]") {
  const PlaySettings ultra = applied(Preset::Auto, Tier::Ultra, 2160, 165.0);
  CHECK(ultra.motion_engine == MotionEngine::Rife);  // DistilDRBA waits for its gate; GMFSS Union is manual
  CHECK(ultra.upscale);
  CHECK(ultra.rife_auto);
  const PlaySettings fast = applied(Preset::Auto, Tier::Quality, 1440, 144.0);
  CHECK(fast.motion_engine == MotionEngine::Rife);
  CHECK(fast.rife_model == "rife_v4.25.onnx");  // Quality and Ultra: RIFE 4.25
  CHECK(fast.work_height == 1080);              // and the 1080p source kept
  const PlaySettings normal = applied(Preset::Auto, Tier::Normal, 1440, 144.0);
  CHECK(normal.motion_engine == MotionEngine::Rife);
  CHECK(normal.rife_model == "rife_v4.22_lite.onnx");
  const PlaySettings light = applied(Preset::Auto, Tier::Fast, 1080, 60.0);
  CHECK(light.rife_model == "rife_v4.22_lite.onnx");
}

// Without matrix units, SPAN does not keep up with playback (118.9 ms per frame at 720p on an RX 6500): Auto
// takes ArtCNN C4F16 in its place, at the same height, and keeps RIFE; named presets and a calibration keep
// SPAN.
TEST_CASE("Auto without matrix units: ArtCNN Light instead of SPAN, RIFE stays", "[auto_config]") {
  for (const Tier tier : {Tier::Fast, Tier::Normal, Tier::Quality, Tier::Ultra}) {
    CAPTURE(static_cast<int>(tier));
    const Machine plain{.tier = tier, .display_height = 1080, .display_hz = 60.0, .matrices = false};
    const PlaySettings s = with(Preset::Auto);
    const PlaySettings out = with_chain(s, apply_preset(s, plain, k1080p24));
    CHECK(out.upscale);
    CHECK(out.model == kLightestSpanModel);
    CHECK(out.work_height == applied(Preset::Auto, tier, 1080, 60.0).work_height);
    CHECK(out.motion_engine == MotionEngine::Rife);
    CHECK(out.rife_auto);
    CHECK(out.rife_model == std::string(level_rife_model(tier)));
    CHECK(with_chain(out, apply_preset(out, plain, k1080p24)) == out);  // idempotent
    // A named preset is a choice: it keeps SPAN.
    CHECK(apply_preset(with(Preset::Normal), plain, k1080p24).model != kLightestSpanModel);
  }
  // Economy stays the source as is.
  const Machine economy{.tier = Tier::Economy, .display_height = 1080, .display_hz = 60.0, .matrices = false};
  CHECK(apply_preset(with(Preset::Auto), economy, k1080p24).upscale == (kLightSpanInAuto || kAnime4kInAuto));
  // A calibration measured the chain on the card: it keeps the last word.
  const Machine calibrated{.tier = Tier::Normal,
                           .display_height = 1080,
                           .display_hz = 60.0,
                           .calibrated = CalibratedChain{.span = true, .rife = true, .height = 540},
                           .matrices = false};
  const ChainSettings measured = apply_preset(with(Preset::Auto), calibrated, k1080p24);
  CHECK(measured.upscale);
  CHECK(measured.model.empty());  // the measured SPAN
  CHECK(measured.work_height == 540);
  // The tooltip advises what Auto sets.
  CHECK(model_advice(CardAdvice{.tier = Tier::Normal, .slow_networks = true}) ==
        model_label(std::string(kLightestSpanModel)));
  CHECK(work_height_advice(CardAdvice{.tier = Tier::Normal, .display_height = 1080, .slow_networks = true}) ==
        work_height_advice(CardAdvice{.tier = Tier::Normal, .display_height = 1080}));
}

// The working resolution tooltip advised 720p in Normal on a 1080p screen, where Auto sets 540p.
TEST_CASE("the tooltip advises the resolution Auto sets on this display", "[auto_config][advice]") {
  for (const int display : {0, 1080, 1440, 2160}) {
    for (const Tier tier : {Tier::Fast, Tier::Normal}) {
      CAPTURE(display, static_cast<int>(tier));
      CHECK(work_height_advice(CardAdvice{.tier = tier, .display_height = display}) ==
            std::format("{}p", applied(Preset::Auto, tier, display, 60.0).work_height));
    }
  }
}

TEST_CASE("the working resolution follows the display and the tier", "[auto_config]") {
  CHECK(applied(Preset::Auto, Tier::Normal, 1080, 60.0).work_height == 540);  // 540p -> 1080p
  CHECK(applied(Preset::Auto, Tier::Normal, 1440, 60.0).work_height == 720);  // 720p -> 1440p
  CHECK(applied(Preset::Auto, Tier::Fast, 2160, 60.0).work_height == 540);    // the light card stays at 540p
  CHECK(applied(Preset::Auto, Tier::Normal, 0, 0.0).work_height == 540);      // unknown screen: 1080p
  // Never more than the source.
  const core::SourceInfo sd{.width = 640, .height = 480, .fps = 23.976};
  CHECK(applied(Preset::Auto, Tier::Ultra, 2160, 60.0, sd).work_height == 480);
}

TEST_CASE("the working resolution follows the frame within the display, rounded down (A37-06)",
          "[auto_config]") {
  // 16:10 laptop screen: a 16:9 video only fills 1080 of its lines, 540p is enough.
  Machine laptop{Tier::Normal, 1200, 60.0};
  laptop.display_width = 1920;
  CHECK(apply_preset(with(Preset::Auto), laptop, k1080p24).work_height == 540);
  // Without the width, the screen height: 600 rounds down, like the calibration.
  CHECK(applied(Preset::Auto, Tier::Normal, 1200, 60.0).work_height == 540);
  // Ultra-wide 3440 × 1440: the 16:9 image takes the full height.
  Machine wide{Tier::Normal, 1440, 60.0};
  wide.display_width = 3440;
  CHECK(apply_preset(with(Preset::Auto), wide, k1080p24).work_height == 720);
  // A 4:3 source on a 16:9 screen keeps the full height.
  Machine screen{Tier::Normal, 1440, 60.0};
  screen.display_width = 2560;
  const core::SourceInfo dvd{.width = 1440, .height = 1080, .fps = 23.976};
  CHECK(apply_preset(with(Preset::Auto), screen, dvd).work_height == 720);
  // 4:3 screen 1920 × 1440: the 16:9 image only takes 1080 of its lines, hence 540p, not 1440 / 2 = 720p.
  Machine square{Tier::Normal, 1440, 60.0};
  square.display_width = 1920;
  CHECK(apply_preset(with(Preset::Auto), square, k1080p24).work_height == 540);
}

TEST_CASE("Quality and Ultra keep the 1080p source on any display, with SPAN b8f64 (A49-01, A49-02)",
          "[auto_config]") {
  for (const Tier tier : {Tier::Quality, Tier::Ultra}) {
    for (const int display : {1080, 1440, 2160, 0}) {
      const PlaySettings s = applied(Preset::Auto, tier, display, 144.0);
      CHECK(s.work_height == 1080);
      CHECK(chain_work_size(s, 1920, 1080) == WorkSize{1920, 1080});  // nothing is reduced before SPAN
      CHECK(s.model == kQualitySpanModel);
      CHECK(s.model.find("b8f64") != std::string::npos);
      CHECK(s.span_precision == PrecisionTier::Balanced);  // the stable player stays in FP16
    }
  }
  // Named presets follow the same chain as the tier.
  CHECK(applied(Preset::Quality, Tier::Fast, 1080, 60.0).work_height == 1080);
  CHECK(applied(Preset::Ultra, Tier::Fast, 1080, 60.0).model == kQualitySpanModel);
  // A 4K source is brought down to 1080p (SPAN renders the 4K); a 720p one stays at 720p.
  const core::SourceInfo uhd{.width = 3840, .height = 2160, .fps = 23.976};
  CHECK(applied(Preset::Auto, Tier::Ultra, 2160, 60.0, uhd).work_height == 1080);
  const core::SourceInfo hd{.width = 1280, .height = 720, .fps = 23.976};
  CHECK(applied(Preset::Auto, Tier::Quality, 2160, 60.0, hd).work_height == 720);
  CHECK(applied(Preset::Auto, Tier::Quality, 1440, 144.0).work_height == 1080);
  // Fast and Normal keep the default SPAN (b5f48): the calibration, which measures, can go up.
  CHECK(applied(Preset::Auto, Tier::Normal, 1440, 144.0).model.empty());
  CHECK(applied(Preset::Auto, Tier::Fast, 1080, 60.0).model.empty());
}

TEST_CASE("calibrated Auto plays what the calibration measured (A49-03, A38-02, A07-11)", "[auto_config]") {
  const CalibratedChain measured{.span = true,
                                 .rife = true,
                                 .height = 1080,
                                 .span_model = std::string(kQualitySpanModel),
                                 .rife_model = "rife_v4.25.onnx"};
  const Machine machine{
      .tier = Tier::Ultra, .display_height = 1440, .display_hz = 144.0, .calibrated = measured};
  const ChainSettings s = apply_preset(with(Preset::Auto), machine, k1080p24);
  CHECK(s.upscale);
  CHECK(s.work_height == 1080);  // calibrating no longer lowers the height below the estimated Auto
  CHECK(s.model == kQualitySpanModel);
  CHECK(s.span_precision == PrecisionTier::Balanced);
  CHECK(s.rife_model == "rife_v4.25.onnx");  // nor imposes RIFE 4.22 lite
  CHECK(s.rife_auto);
  CHECK(apply_preset(s, machine, k1080p24) == s);  // idempotent
  // The measurement bounds the height, and so does the source.
  Machine low = machine;
  low.calibrated->height = 540;
  CHECK(apply_preset(with(Preset::Auto), low, k1080p24).work_height == 540);
  const core::SourceInfo sd{.width = 640, .height = 480, .fps = 23.976};
  CHECK(apply_preset(with(Preset::Auto), machine, sd).work_height == 480);
  // A calibration without RIFE cuts interpolation; without SPAN, upscaling.
  Machine no_rife = machine;
  no_rife.calibrated->rife = false;
  const ChainSettings still = apply_preset(with(Preset::Auto), no_rife, k1080p24);
  CHECK_FALSE(still.rife_auto);
  CHECK(still.rife_factor == 0);
  Machine no_span = machine;
  no_span.calibrated->span = false;
  CHECK_FALSE(apply_preset(with(Preset::Auto), no_span, k1080p24).upscale);
  // Without SPAN, the source is not reduced: the calibration measured it at its size.
  const ChainSettings rife_only = apply_preset(with(Preset::Auto), no_span, k1080p24);
  CHECK(chain_work_size(rife_only, 1920, 1080) == WorkSize{1920, 1080});
  Machine weak = no_span;
  weak.tier = Tier::Economy;
  CHECK(chain_work_size(apply_preset(with(Preset::Auto), weak, k1080p24), 1920, 1080) ==
        WorkSize{1920, 1080});
  weak.calibrated->rife = false;  // nothing holds
  CHECK(chain_work_size(apply_preset(with(Preset::Auto), weak, k1080p24), 1920, 1080) ==
        WorkSize{1920, 1080});
  // A card estimated as Economy that the calibration saw holding SPAN follows the measurement.
  Machine economy = machine;
  economy.tier = Tier::Economy;
  CHECK(apply_preset(with(Preset::Auto), economy, k1080p24).upscale);
  // The calibration only applies to Auto: a named preset keeps its chain.
  CHECK(apply_preset(with(Preset::Normal), low, k1080p24).work_height == 720);
}

TEST_CASE("the Normal level aims at half the display", "[auto_config]") {
  CHECK(applied(Preset::Auto, Tier::Normal, 1440, 144.0).work_height == 720);
  // Presets do not promote the old quantized packages.
  CHECK(applied(Preset::Auto, Tier::Normal, 1440, 144.0).span_precision == PrecisionTier::Balanced);
  CHECK(applied(Preset::Fast, Tier::Normal, 1440, 144.0).span_precision == PrecisionTier::Balanced);
}

TEST_CASE("Fast works one step below Normal, and every tier follows the display (Q1)", "[auto_config]") {
  // 1080p screen: Normal at 540p (half), Fast one step below (kWorkOffset).
  CHECK(applied(Preset::Auto, Tier::Normal, 1080, 60.0).work_height == 540);
  CHECK(applied(Preset::Auto, Tier::Fast, 1080, 60.0).work_height == 480);
  // 165 Hz on 23.976 fps asks for ×6, for every tier that interpolates: the Instant mode follows the screen.
  CHECK(applied(Preset::Auto, Tier::Fast, 1080, 165.0).rife_factor == 6);
  CHECK(applied(Preset::Auto, Tier::Normal, 1080, 165.0).rife_factor == 6);
  CHECK(applied(Preset::Auto, Tier::Ultra, 1080, 165.0).rife_factor == 6);
}

TEST_CASE("the multiplier follows the display, a fast source is not interpolated", "[auto_config]") {
  const PlaySettings s = applied(Preset::Auto, Tier::Quality, 2160, 165.0);  // 165 / 23,976 = 6
  CHECK(s.rife_auto);
  CHECK(s.rife_factor == 6);
  const core::SourceInfo fps60{.width = 1920, .height = 1080, .fps = 60.0};
  const PlaySettings rate = applied(Preset::Auto, Tier::Quality, 2160, 60.0, fps60);
  CHECK(rate.rife_factor == 0);
  CHECK_FALSE(rate.rife_auto);
  // 59.94 Hz on a 30 fps source gives ×2 (59.94 / 30 = 1.998, rounded with a tolerance).
  const core::SourceInfo fps30{.width = 1920, .height = 1080, .fps = 30.0};
  CHECK(applied(Preset::Auto, Tier::Quality, 2160, 59.94, fps30).rife_factor == 2);
}

// Real player under Xvfb (60 Hz): a 5 fps source asked for ×12, validate() refused the settings and the
// player quit. Same thing from 264 Hz up (a 280, 360 or 500 Hz screen) for 23.976 fps, or at 165 Hz for a
// source at 15 fps or less. Such a slow source is no longer interpolated at all (F09-03).
TEST_CASE("Auto's multiplier never exceeds ×10, whatever the display and the source", "[auto_config]") {
  const core::SourceInfo fps5{.width = 640, .height = 360, .fps = 5.0};
  const core::SourceInfo fps15{.width = 1280, .height = 720, .fps = 15.0};
  const core::SourceInfo odd{.width = 1920, .height = 1080, .fps = 0.5};  // a frame rate read wrong (VFR)
  for (const auto& [hz, source] : {std::pair{60.0, fps5}, std::pair{165.0, fps15}, std::pair{360.0, k1080p24},
                                   std::pair{500.0, k1080p24}, std::pair{165.0, odd}}) {
    INFO(std::format("{} Hz, {} i/s", hz, source.fps));
    const PlaySettings s = applied(Preset::Auto, Tier::Normal, 1080, hz, source);
    const bool anime = source.fps == k1080p24.fps;
    CHECK(s.rife_factor == (anime ? limits::kRifeFactor.hi : 0));
    CHECK(s.rife_auto == anime);
    CHECK(validate(s).has_value());
  }
}

TEST_CASE("Economy neither reduces, upscales nor interpolates", "[auto_config]") {
  const PlaySettings s = applied(Preset::Economy, Tier::Ultra, 2160, 165.0);
  CHECK_FALSE(s.upscale);
  CHECK(s.work_height == 0);  // a 4K source stays in 4K
  CHECK(work_size(3840, 2160, s.work_height) == WorkSize{3840, 2160});
  CHECK(s.rife_factor == 0);
  CHECK_FALSE(s.rife_auto);
}

TEST_CASE("a preset sets the reduction, the poses and the whole multiplier", "[auto_config]") {
  PlaySettings s = with(Preset::Normal);
  s.downscale = Downscale::Bilinear;
  s.keep_poses = false;
  s.rife_factor_den = 2;
  s.span_order = SpanOrder::After;
  s.restore_lines = false;
  const ChainSettings out = apply_preset(s, Machine{Tier::Normal, 1080, 60.0}, k1080p24);
  CHECK(out.downscale == Downscale::Hermite);
  CHECK(out.keep_poses);
  CHECK(out.rife_factor_den == 1);
  CHECK(out.span_order == SpanOrder::Auto);
  CHECK(out.restore_lines);
}

TEST_CASE("a card estimated Economy that the calibration saw hold SPAN plays like Fast", "[auto_config]") {
  const Machine machine{.tier = Tier::Economy,
                        .display_height = 1080,
                        .display_hz = 60.0,
                        .calibrated = CalibratedChain{.span = true, .rife = true, .height = 540}};
  const ChainSettings s = apply_preset(with(Preset::Auto), machine, k1080p24);
  CHECK(s.upscale);
  CHECK(s.rife_auto);
  CHECK(s.rife_factor >= 2);  // Economy would not interpolate
}

TEST_CASE("a preset fixes the tier whatever the machine", "[auto_config]") {
  CHECK(*chain_level(Preset::Fast, Tier::Ultra) == Tier::Fast);
  CHECK(*chain_level(Preset::Quality, Tier::Economy) == Tier::Quality);
  CHECK(*chain_level(Preset::Auto, Tier::Normal) == Tier::Normal);
  CHECK_FALSE(chain_level(Preset::Custom, Tier::Normal));
}

TEST_CASE("applying is idempotent and does not touch the rest", "[auto_config]") {
  PlaySettings base = with(Preset::Auto);
  base.volume = 0.3F;
  base.true_hdr_peak = 800;
  base.language_presets = {{"jpn", "eng"}};
  const Machine machine{Tier::Quality, 1440, 144.0};
  const PlaySettings once = with_chain(base, apply_preset(base, machine, k1080p24));
  CHECK(with_chain(once, apply_preset(once, machine, k1080p24)) == once);
  CHECK(once.volume == 0.3F);
  CHECK(once.true_hdr_peak == 800);
  CHECK(once.language_presets == base.language_presets);
}

TEST_CASE("preset names", "[auto_config]") {
  for (int i = 0; i < kPresetCount; ++i) {
    const auto preset = static_cast<Preset>(i);
    CHECK(preset_from_key(key(preset)) == preset);
  }
  CHECK_FALSE(preset_from_key("turbo"));
  CHECK(label(Preset::Custom) == "Custom");
}

TEST_CASE("play.toml keeps the preset", "[auto_config][settings]") {
  PlaySettings s = with(Preset::Quality);
  const auto read = parse_settings(format_settings(s));
  REQUIRE(read);
  CHECK(read->preset == Preset::Quality);
  CHECK(format_settings(s).find("priority") == std::string::npos);
  // The priority (Smoothness, Balance, Picture), absent from the menu, is removed: an old play.toml that
  // carries it reads back, its value ignored, even an unknown one.
  for (const char* old : {"fluidity", "image", "turbo"}) {
    const auto back = parse_settings(
        std::string("version = 2\n[video]\npreset = \"quality\"\n[auto]\npriority = \"") + old + "\"\n");
    REQUIRE(back);
    CHECK(back->preset == Preset::Quality);
    CHECK(with_chain(*back, apply_preset(*back, Machine{Tier::Normal, 1440, 144.0}, k1080p24)) ==
          applied(Preset::Quality, Tier::Normal, 1440, 144.0));
  }
  // Without the key: the default, Auto.
  const auto old = parse_settings("version = 2\n");
  REQUIRE(old);
  CHECK(old->preset == Preset::Auto);
  CHECK_FALSE(parse_settings("version = 2\n[video]\npreset = \"turbo\"\n"));
}

TEST_CASE("interpolation is in Auto by default and after the benchmark", "[auto_config]") {
  CHECK(PlaySettings{}.rife_auto);
  const PlaySettings measured = applied(Preset::Auto, Tier::Quality, 1440, 144.0);
  CHECK(measured.rife_auto);
  CHECK_FALSE(applied(Preset::Auto, Tier::Economy, 1080, 60.0).rife_auto);  // Economy: nothing to interpolate
}

TEST_CASE("a chain setting made by hand shows, not a playback setting", "[auto_config]") {
  const kirari::app::play::PlaySettings base;
  kirari::app::play::PlaySettings moved = base;
  CHECK_FALSE(kirari::app::play::preset_chain_differs(base, moved));
  moved.volume = 0.5F;
  CHECK_FALSE(kirari::app::play::preset_chain_differs(base, moved));
  moved.work_height = base.work_height == 540 ? 720 : 540;
  CHECK(kirari::app::play::preset_chain_differs(base, moved));
  moved = base;
  moved.keep_poses = !base.keep_poses;
  CHECK(kirari::app::play::preset_chain_differs(base, moved));
  // The chain's advanced settings count too: the tooltip promises Custom.
  for (const auto change :
       {+[](kirari::app::play::PlaySettings& s) { s.rife_fused = !s.rife_fused; },
        +[](kirari::app::play::PlaySettings& s) { s.drba_fused = !s.drba_fused; },
        +[](kirari::app::play::PlaySettings& s) { s.smooth_drawings = !s.smooth_drawings; },
        +[](kirari::app::play::PlaySettings& s) { s.cubic_warp = !s.cubic_warp; },
        +[](kirari::app::play::PlaySettings& s) { s.strong_middle = !s.strong_middle; },
        +[](kirari::app::play::PlaySettings& s) { s.motion_720p = !s.motion_720p; },
        +[](kirari::app::play::PlaySettings& s) { s.rife_model = s.rife_model + "x"; },
        +[](kirari::app::play::PlaySettings& s) {
          s.span_precision =
              s.span_precision == PrecisionTier::Quality ? PrecisionTier::Balanced : PrecisionTier::Quality;
        },
        +[](kirari::app::play::PlaySettings& s) {
          s.motion_engine = s.motion_engine == MotionEngine::Gmfss ? MotionEngine::Rife : MotionEngine::Gmfss;
        },
        +[](kirari::app::play::PlaySettings& s) { s.model = s.model + "x"; },
        +[](kirari::app::play::PlaySettings& s) {
          s.downscale = s.downscale == Downscale::Area ? Downscale::Hermite : Downscale::Area;
        },
        +[](kirari::app::play::PlaySettings& s) {
          s.span_order = s.span_order == SpanOrder::After ? SpanOrder::Before : SpanOrder::After;
        },
        +[](kirari::app::play::PlaySettings& s) { s.upscale = !s.upscale; },
        +[](kirari::app::play::PlaySettings& s) { s.rife_auto = !s.rife_auto; },
        +[](kirari::app::play::PlaySettings& s) { s.rife_factor = s.rife_factor + 1; },
        +[](kirari::app::play::PlaySettings& s) { s.rife_factor_den = s.rife_factor_den + 1; },
        +[](kirari::app::play::PlaySettings& s) { s.restore_lines = !s.restore_lines; }}) {
    moved = base;
    change(moved);
    CHECK(kirari::app::play::preset_chain_differs(base, moved));
  }
}

TEST_CASE("auto: what the exploration found raises the level's chain, only in Auto",
          "[auto_config][exploration]") {
  using namespace kirari::app::play;
  const core::SourceInfo source{.width = 1920, .height = 1080, .fps = 24.0};
  Machine machine{.tier = Tier::Normal, .display_height = 1080, .display_hz = 165.0};
  PlaySettings settings;
  settings.preset = Preset::Auto;
  const ChainSettings plain = apply_preset(settings, machine, source);
  machine.explored_work_height = 900;
  machine.explored_rife_model = "rife_v4.25.onnx";
  const ChainSettings explored = apply_preset(settings, machine, source);
  CHECK(explored.work_height == 900);
  CHECK(explored.work_height > plain.work_height);
  CHECK(explored.rife_model == "rife_v4.25.onnx");
  // The source does not go higher than itself.
  const core::SourceInfo small{.width = 1280, .height = 720, .fps = 24.0};
  CHECK(apply_preset(settings, machine, small).work_height <= 720);
  // A preset chosen by hand is not touched by exploration.
  settings.preset = Preset::Normal;
  CHECK(apply_preset(settings, machine, source).work_height == plain.work_height);
}

TEST_CASE("DistilDRBA waits for its quality gate", "[auto_config]") {
  static_assert(!kDistilDrbaInAuto);
  for (const Tier tier : {Tier::Fast, Tier::Normal, Tier::Quality, Tier::Ultra})
    CHECK(applied(Preset::Auto, tier, 1440, 144.0).motion_engine == MotionEngine::Rife);
}

TEST_CASE("another display reopens the chain of a preset (P3.21)", "[auto_config]") {
  CHECK(display_moves_chain(Preset::Auto, {.opened_height = 1080, .now_height = 2160}));
  CHECK_FALSE(display_moves_chain(Preset::Auto, {.opened_height = 1440, .now_height = 1440}));
  CHECK_FALSE(display_moves_chain(Preset::Custom, {.opened_height = 1080, .now_height = 2160}));
  CHECK_FALSE(display_moves_chain(Preset::Auto, {.opened_height = 0, .now_height = 2160}));
}

TEST_CASE("another display only reopens if the working height changes (C1-03)", "[auto_config]") {
  // Quality keeps the source up to 1080p: no screen changes its chain.
  CHECK_FALSE(display_moves_chain(Preset::Quality, {.opened_height = 1080, .now_height = 2160}));
  // A 720p source bounds the working height: going from 1440p to 2160p changes nothing there.
  CHECK_FALSE(
      display_moves_chain(Preset::Ultra, {.opened_height = 1440, .now_height = 2160, .source_height = 720}));
  // Two screens whose half falls on the same step: the same chain.
  for (const Tier tier : {Tier::Fast, Tier::Normal, Tier::Quality, Tier::Ultra}) {
    const bool differs = level_work_height(tier, 1440) != level_work_height(tier, 1600);
    CHECK(display_moves_chain(Preset::Auto, {.opened_height = 1440, .now_height = 1600, .level = tier}) ==
          differs);
  }
}

TEST_CASE("a display of another refresh rate reopens the chain when interpolation turns on (A37-07, Q1)",
          "[auto_config]") {
  // Two 1440p screens, 60 Hz then 165 Hz, 24 fps source: ×2 then ×6, Auto follows without reopening.
  CHECK_FALSE(display_moves_chain(
      Preset::Auto,
      {.opened_height = 1440, .opened_hz = 60.0, .source_fps = 23.976, .now_height = 1440, .now_hz = 165.0}));
  // 144 and 165 Hz both ask for ×6: nothing to reopen.
  CHECK_FALSE(display_moves_chain(Preset::Auto, {.opened_height = 1440,
                                                 .opened_hz = 144.0,
                                                 .source_fps = 23.976,
                                                 .now_height = 1440,
                                                 .now_hz = 165.0}));
  // 30 fps source opened on a 50 Hz TV (×1, no interpolation), then a 144 Hz screen: ×4.
  CHECK(display_moves_chain(
      Preset::Normal,
      {.opened_height = 1080, .opened_hz = 50.0, .source_fps = 30.0, .now_height = 1080, .now_hz = 144.0}));
  CHECK_FALSE(display_moves_chain(
      Preset::Custom,
      {.opened_height = 1080, .opened_hz = 50.0, .source_fps = 30.0, .now_height = 1080, .now_hz = 144.0}));
}

TEST_CASE("calibrated Auto takes the measured height", "[auto_config]") {
  const Machine machine{.tier = Tier::Ultra,
                        .display_height = 1440,
                        .display_hz = 144.0,
                        .calibrated = CalibratedChain{.span = true, .rife = true, .height = 1080}};
  CHECK(apply_preset(with(Preset::Auto), machine, k1080p24).work_height == 1080);
  const Machine small{.tier = Tier::Fast,
                      .display_height = 1080,
                      .display_hz = 60.0,
                      .calibrated = CalibratedChain{.span = true, .rife = true, .height = 360}};
  CHECK(apply_preset(with(Preset::Auto), small, k1080p24).work_height == 360);
}

TEST_CASE("C07-02: a 60 fps source does not keep the height measured at 24 fps", "[auto_config]") {
  const core::SourceInfo k1080p60{.width = 1920, .height = 1080, .fps = 59.94};
  const Machine fast{.tier = Tier::Quality,
                     .display_height = 1440,
                     .display_hz = 144.0,
                     .calibrated = CalibratedChain{.span = true,
                                                   .rife = true,
                                                   .height = 1080,
                                                   .span_model = std::string(kQualitySpanModel),
                                                   .rife_model = std::string(kQualityRifeModel)}};
  const ChainSettings out = apply_preset(with(Preset::Auto), fast, k1080p60);
  CHECK(out.upscale);
  CHECK(out.work_height == 720);  // 1080² × 24 × 1.25: 763 lines at most, the measured step below
  // Same rule without a calibration: Quality keeps the source at 24 fps, not at 60.
  const ChainSettings quality =
      apply_preset(with(Preset::Quality), Machine{Tier::Quality, 1440, 144.0}, k1080p60);
  CHECK(quality.work_height == 720);
  CHECK(apply_preset(with(Preset::Quality), Machine{Tier::Quality, 1440, 144.0}, k1080p24).work_height ==
        1080);
  // 30 fps (29.97): 25% more pixels per second, the measured height stays.
  const core::SourceInfo k1080p30{.width = 1920, .height = 1080, .fps = 29.97};
  CHECK(apply_preset(with(Preset::Auto), fast, k1080p30).work_height == 1080);
  // Unknown frame rate: nothing changes.
  const core::SourceInfo unknown{.width = 1920, .height = 1080, .fps = 0.0};
  CHECK(apply_preset(with(Preset::Auto), fast, unknown).work_height == 1080);
}

TEST_CASE("the FPS limit does not switch a preset to Custom", "[auto_config]") {
  const PlaySettings base = with(Preset::Auto);
  PlaySettings capped = base;
  capped.auto_cap = 60;
  CHECK_FALSE(kirari::app::play::preset_chain_differs(base, capped));
}

TEST_CASE("a calibration that did not keep SPAN never plays an unmeasured SPAN", "[auto_config]") {
  // Estimated Economy, calibrated with RIFE alone; the user now wants SPAN alone: the estimate, bounded.
  PlaySettings sharper = with(Preset::Auto);
  sharper.auto_smoother = false;
  const Machine igpu{.tier = Tier::Economy,
                     .display_height = 1080,
                     .display_hz = 60.0,
                     .calibrated = CalibratedChain{.span = false, .rife = true, .height = 0}};
  const ChainSettings out = apply_preset(sharper, igpu, k1080p24);
  CHECK_FALSE(out.upscale);
  CHECK(out.work_height == 0);
}

TEST_CASE("a display of the same height but another width reopens when the image height changes",
          "[auto_config]") {
  // A pivoted 1440 × 2560 display, then 2560 × 1440: the 16:9 image takes 810 then 1440 lines.
  const DisplayMove portrait{.opened_height = 2560,
                             .now_height = 1440,
                             .level = Tier::Normal,
                             .source_height = 1080,
                             .opened_width = 1440,
                             .now_width = 2560,
                             .source_width = 1920};
  CHECK(display_moves_chain(Preset::Auto, portrait));
  DisplayMove same = portrait;
  same.opened_height = 1440;
  same.opened_width = 2560;
  CHECK_FALSE(display_moves_chain(Preset::Auto, same));
}

TEST_CASE("a 60 fps source without interpolation keeps the SPAN-only height", "[auto_config]") {
  // 59.94 and 50 fps are not interpolated (source_fit.h): SPAN alone has the frame, not the level's chain at
  // 24 fps. The b8f64 takes 8.3 ms at 1080p under CUDA on the reference card: 1080p fits in 16.7 ms.
  const core::SourceInfo k1080p60{.width = 1920, .height = 1080, .fps = 59.94};
  const core::SourceInfo k1080p50{.width = 1920, .height = 1080, .fps = 50.0};
  Machine cuda{Tier::Quality, 1440, 144.0};
  cuda.on_cuda = true;
  CHECK(apply_preset(with(Preset::Quality), cuda, k1080p60).work_height == 1080);
  CHECK(apply_preset(with(Preset::Auto), cuda, k1080p50).work_height == 1080);
  // A card ranked on its own Vulkan throughput (AMD, Intel, the Vulkan rows: cuda_ranked false), under Vulkan
  // (15.4 ms at 1080p on the reference): the same level only holds 720p at 60 fps, 900p at 50 fps.
  const Machine vulkan{Tier::Quality, 1440, 144.0};
  CHECK(apply_preset(with(Preset::Quality), vulkan, k1080p60).work_height == 720);
  CHECK(apply_preset(with(Preset::Quality), vulkan, k1080p50).work_height == 900);
  // Ultra (1.2 times the reference) holds 1080p at 60 fps under Vulkan too.
  CHECK(apply_preset(with(Preset::Ultra), Machine{Tier::Ultra, 1440, 144.0}, k1080p60).work_height == 1080);
  // Never below the bound of the whole chain at 24 fps, never above the level's height.
  Machine normal{Tier::Normal, 1440, 144.0};
  normal.on_cuda = true;
  CHECK(apply_preset(with(Preset::Auto), normal, k1080p60).work_height == 720);
  // An anime frame rate keeps the level's budget.
  CHECK(apply_preset(with(Preset::Quality), vulkan, k1080p24).work_height == 1080);
}

TEST_CASE("calibrated Auto without SPAN keeps the source", "[auto_config]") {
  const Machine rife_only{.tier = Tier::Normal,
                          .display_height = 1080,
                          .display_hz = 60.0,
                          .calibrated = CalibratedChain{.span = false, .rife = true, .height = 0}};
  const ChainSettings out = apply_preset(with(Preset::Auto), rife_only, k1080p24);
  CHECK_FALSE(out.upscale);
  CHECK(out.rife_auto);
}

TEST_CASE("a preset restores the features, as the calibration measures them (B07-08)", "[auto_config]") {
  PlaySettings s = with(Preset::Normal);
  s.restore_lines = false;
  const ChainSettings out = apply_preset(s, Machine{Tier::Normal, 1080, 60.0}, k1080p24);
  CHECK(out.restore_lines);
  CHECK(span_runs(out, 1080));
  ChainSettings moved = out;
  moved.restore_lines = false;
  CHECK(preset_chain_differs(out, moved));
}

TEST_CASE("Auto keeps the level's model, in FP16, and a calibration's model", "[auto_config]") {
  for (const Tier tier : {Tier::Fast, Tier::Normal}) {
    const Machine machine{.tier = tier, .display_height = 1080, .display_hz = 60.0};
    const ChainSettings s = apply_preset(with(Preset::Auto), machine, k1080p24);
    CHECK(s.model.empty());
    CHECK(s.span_precision == PrecisionTier::Balanced);
  }
  CHECK(level_span_model(Tier::Normal).empty());
  // A calibration made with the default model (empty) keeps it; a named model stays.
  CalibratedChain measured{.span = true, .rife = false, .height = 720};
  Machine machine{.tier = Tier::Normal, .display_height = 1080, .display_hz = 60.0, .calibrated = measured};
  CHECK(apply_preset(with(Preset::Auto), machine, k1080p24).model.empty());
  machine.calibrated->span_model = "other.onnx";
  CHECK(apply_preset(with(Preset::Auto), machine, k1080p24).model == "other.onnx");
}

TEST_CASE("the natural line: AnimeJaNai as trained instead of Sharp1, same size", "[auto_config]") {
  PlaySettings s = with(Preset::Auto);
  s.natural_lines = true;
  const PlaySettings normal = with_chain(s, apply_preset(s, Machine{Tier::Normal, 2160, 60.0}, k1080p24));
  CHECK(normal.model == kSpanCatalogue[1]);  // Performance, not its default Sharp1 variant
  const PlaySettings quality = with_chain(s, apply_preset(s, Machine{Tier::Quality, 2160, 60.0}, k1080p24));
  CHECK(quality.model == kSpanCatalogue[0]);  // Balanced
  CHECK(quality.work_height == applied(Preset::Auto, Tier::Quality, 2160, 60.0).work_height);
  CHECK(applied(Preset::Auto, Tier::Quality, 2160, 60.0).model == kQualitySpanModel);  // Sharp1 by default
  // Calibrated Auto: the measured Sharp1 also gives way to its natural variant, at the same height.
  const Machine calibrated{
      .tier = Tier::Quality,
      .display_height = 2160,
      .display_hz = 60.0,
      .calibrated = CalibratedChain{
          .span = true, .rife = false, .height = 1080, .span_model = std::string(kQualitySpanModel)}};
  const ChainSettings natural = apply_preset(s, calibrated, k1080p24);
  CHECK(natural.model == kSpanCatalogue[0]);
  CHECK(natural.work_height == apply_preset(with(Preset::Auto), calibrated, k1080p24).work_height);
  CHECK(apply_preset(with(Preset::Auto), calibrated, k1080p24).model == kQualitySpanModel);
}

TEST_CASE("Auto keeps a stage the user unticked off, measured or not", "[auto_config]") {
  // "Smoother motion" unticked, no calibration yet (cancelled, on battery): the estimate without RIFE.
  const Machine machine{.tier = Tier::Quality, .display_height = 1440, .display_hz = 144.0};
  PlaySettings no_rife = with(Preset::Auto);
  no_rife.auto_smoother = false;
  const ChainSettings smooth_off = apply_preset(no_rife, machine, k1080p24);
  CHECK_FALSE(smooth_off.rife_auto);
  CHECK(smooth_off.rife_factor == 0);
  CHECK(smooth_off.upscale);
  // "Sharper picture" unticked: the source at its own size, RIFE kept.
  PlaySettings no_span = with(Preset::Auto);
  no_span.auto_sharper = false;
  const ChainSettings sharp_off = apply_preset(no_span, machine, k1080p24);
  CHECK_FALSE(sharp_off.upscale);
  CHECK(sharp_off.work_height == 0);
  CHECK(sharp_off.rife_auto);
  // Even under a calibration that measured both (an older one, before the tastes changed).
  Machine calibrated = machine;
  calibrated.calibrated = CalibratedChain{.span = true, .rife = true, .height = 720};
  CHECK_FALSE(apply_preset(no_rife, calibrated, k1080p24).rife_auto);
  CHECK(apply_preset(with(Preset::Auto), calibrated, k1080p24).rife_auto);
  // Ticked again under a calibration that measured without the stage: the estimate until Auto measures, never
  // above the SPAN height the calibration held (540p here, where the estimate plays 1080p).
  CHECK(apply_preset(with(Preset::Auto), machine, k1080p24).work_height > 540);
  Machine sharp_measured = machine;
  sharp_measured.calibrated =
      CalibratedChain{.span = true, .rife = false, .height = 540, .tried_span = true, .tried_rife = false};
  CHECK_FALSE(apply_preset(no_rife, sharp_measured, k1080p24).rife_auto);
  CHECK(apply_preset(no_rife, sharp_measured, k1080p24).work_height == 540);
  const ChainSettings ticked_again = apply_preset(with(Preset::Auto), sharp_measured, k1080p24);
  CHECK(ticked_again.rife_auto);
  CHECK(ticked_again.upscale);
  CHECK(ticked_again.work_height <= 540);
  // A calibration that wanted RIFE and did not hold it still measured it: followed, without RIFE, and
  // stability turned on since keeps following it (its bounds can only be too high; the calibration is
  // offered again).
  Machine rife_refused = machine;
  rife_refused.calibrated = CalibratedChain{.span = true, .rife = false, .height = 720};
  CHECK_FALSE(apply_preset(with(Preset::Auto), rife_refused, k1080p24).rife_auto);
  PlaySettings steady = with(Preset::Auto);
  steady.temporal_fix = TemporalFix::Normal;
  CHECK_FALSE(apply_preset(steady, rife_refused, k1080p24).rife_auto);
  CHECK(apply_preset(steady, rife_refused, k1080p24).work_height <= 720);
  // SPAN re-ticked under a RIFE-alone calibration whose SPAN was only tried with RIFE: RIFE unticked, SPAN
  // alone was never measured, so the estimate plays SPAN rather than nothing.
  Machine rife_alone = machine;
  rife_alone.calibrated = CalibratedChain{.span = false, .rife = true, .height = 0};
  PlaySettings sharp_only = with(Preset::Auto);
  sharp_only.auto_smoother = false;
  const ChainSettings spanned = apply_preset(sharp_only, rife_alone, k1080p24);
  CHECK(spanned.upscale);
  CHECK(spanned.work_height > 0);
  CHECK_FALSE(spanned.rife_auto);
  CHECK_FALSE(apply_preset(with(Preset::Auto), rife_alone, k1080p24).upscale);  // both wanted: followed
  // A SPAN-alone calibration where SPAN held at no height: RIFE ticked again plays the estimate's RIFE, but
  // SPAN stays off, it was measured and nothing held.
  Machine span_nowhere = machine;
  span_nowhere.calibrated =
      CalibratedChain{.span = false, .rife = false, .height = 0, .tried_span = true, .tried_rife = false};
  const ChainSettings rife_back = apply_preset(with(Preset::Auto), span_nowhere, k1080p24);
  CHECK_FALSE(rife_back.upscale);
  CHECK(rife_back.work_height == 0);
  CHECK(rife_back.rife_auto);
  // A calibration that measured both and where nothing held is followed: the video at its own size and rate.
  Machine nothing_held = machine;
  nothing_held.calibrated =
      CalibratedChain{.span = false, .rife = false, .height = 0, .tried_span = true, .tried_rife = true};
  const ChainSettings plain = apply_preset(with(Preset::Auto), nothing_held, k1080p24);
  CHECK_FALSE(plain.upscale);
  CHECK_FALSE(plain.rife_auto);
  CHECK(plain.rife_factor == 0);
  // A named preset is the user's choice: the Auto tastes do not cut it.
  PlaySettings quality = no_rife;
  quality.preset = Preset::Quality;
  CHECK(apply_preset(quality, machine, k1080p24).rife_auto);
}
