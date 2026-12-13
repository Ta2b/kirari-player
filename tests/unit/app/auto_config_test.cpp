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

TEST_CASE("Personnalisé ne touche à rien", "[auto_config]") {
  PlaySettings s = with(Preset::Custom);
  s.work_height = 900;
  s.rife_factor = 5;
  s.motion_engine = MotionEngine::Apple;
  CHECK(apply_preset(s, Machine{Tier::Ultra, 2160, 165.0}, k1080p24) == s);
  // Auto par défaut : un premier double-clic sur une vidéo, sans assistant, ne prend pas la chaîne lourde.
  CHECK(PlaySettings{}.preset == Preset::Auto);
}

TEST_CASE("Auto suit la tranche de la machine", "[auto_config]") {
  const PlaySettings ultra = applied(Preset::Auto, Tier::Ultra, 2160, 165.0);
  CHECK(ultra.motion_engine == MotionEngine::Rife);  // DistilDRBA attend sa porte ; GMFSS Union est manuel
  CHECK(ultra.upscale);
  CHECK(ultra.rife_auto);
  const PlaySettings fast = applied(Preset::Auto, Tier::Quality, 1440, 144.0);
  CHECK(fast.motion_engine == MotionEngine::Rife);
  CHECK(fast.rife_model == "rife_v4.25.onnx");  // Qualité et Ultra : RIFE 4.25
  CHECK(fast.work_height == 1080);              // et la source 1080p gardée (A49-02)
  const PlaySettings normal = applied(Preset::Auto, Tier::Normal, 1440, 144.0);
  CHECK(normal.motion_engine == MotionEngine::Rife);
  CHECK(normal.rife_model == "rife_v4.22_lite.onnx");
  const PlaySettings light = applied(Preset::Auto, Tier::Fast, 1080, 60.0);
  CHECK(light.rife_model == "rife_v4.22_lite.onnx");
}

// Sans unités matricielles, SPAN ne tient pas la lecture (118,9 ms par image en 720p sur une RX 6500) :
// l'Auto prend ArtCNN C4F16 à sa place, à la même hauteur, et garde RIFE ; les préréglages nommés et une
// calibration gardent SPAN.
TEST_CASE("Auto sans unités matricielles : ArtCNN Light à la place de SPAN, RIFE reste", "[auto_config]") {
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
    CHECK(with_chain(out, apply_preset(out, plain, k1080p24)) == out);  // idempotente
    // Un préréglage nommé est un choix : il garde SPAN.
    CHECK(apply_preset(with(Preset::Normal), plain, k1080p24).model != kLightestSpanModel);
  }
  // Économe reste la source telle quelle.
  const Machine economy{.tier = Tier::Economy, .display_height = 1080, .display_hz = 60.0, .matrices = false};
  CHECK(apply_preset(with(Preset::Auto), economy, k1080p24).upscale == (kLightSpanInAuto || kAnime4kInAuto));
  // Une calibration a mesuré la chaîne sur la carte : elle garde le dernier mot.
  const Machine calibrated{.tier = Tier::Normal,
                           .display_height = 1080,
                           .display_hz = 60.0,
                           .calibrated = CalibratedChain{.span = true, .rife = true, .height = 540},
                           .matrices = false};
  const ChainSettings measured = apply_preset(with(Preset::Auto), calibrated, k1080p24);
  CHECK(measured.upscale);
  CHECK(measured.model.empty());  // le SPAN mesuré
  CHECK(measured.work_height == 540);
  // L'infobulle conseille ce que l'Auto règle.
  CHECK(model_advice(CardAdvice{.tier = Tier::Normal, .slow_networks = true}) ==
        model_label(std::string(kLightestSpanModel)));
  CHECK(work_height_advice(CardAdvice{.tier = Tier::Normal, .display_height = 1080, .slow_networks = true}) ==
        work_height_advice(CardAdvice{.tier = Tier::Normal, .display_height = 1080}));
}

// L'infobulle de la résolution de travail conseillait 720p en Normal sur un écran 1080p, où l'Auto règle
// 540p.
TEST_CASE("l'infobulle conseille la résolution que l'Auto règle sur cet écran", "[auto_config][advice]") {
  for (const int display : {0, 1080, 1440, 2160}) {
    for (const Tier tier : {Tier::Fast, Tier::Normal}) {
      CAPTURE(display, static_cast<int>(tier));
      CHECK(work_height_advice(CardAdvice{.tier = tier, .display_height = display}) ==
            std::format("{}p", applied(Preset::Auto, tier, display, 60.0).work_height));
    }
  }
}

TEST_CASE("la résolution de travail suit l'écran et la tranche", "[auto_config]") {
  CHECK(applied(Preset::Auto, Tier::Normal, 1080, 60.0).work_height == 540);  // 540p -> 1080p
  CHECK(applied(Preset::Auto, Tier::Normal, 1440, 60.0).work_height == 720);  // 720p -> 1440p
  CHECK(applied(Preset::Auto, Tier::Fast, 2160, 60.0).work_height == 540);    // la carte légère reste à 540p
  CHECK(applied(Preset::Auto, Tier::Normal, 0, 0.0).work_height == 540);      // écran inconnu : 1080p
  // Jamais plus que la source.
  const core::SourceInfo sd{.width = 640, .height = 480, .fps = 23.976};
  CHECK(applied(Preset::Auto, Tier::Ultra, 2160, 60.0, sd).work_height == 480);
}

TEST_CASE("la résolution de travail suit l'image dans l'écran, arrondie vers le bas (A37-06)",
          "[auto_config]") {
  // Écran 16:10 de portable : une vidéo 16:9 n'en occupe que 1080 lignes, 540p suffit.
  Machine laptop{Tier::Normal, 1200, 60.0};
  laptop.display_width = 1920;
  CHECK(apply_preset(with(Preset::Auto), laptop, k1080p24).work_height == 540);
  // Sans la largeur, la hauteur de l'écran : 600 s'arrondit vers le bas, comme la calibration.
  CHECK(applied(Preset::Auto, Tier::Normal, 1200, 60.0).work_height == 540);
  // Ultra-large 3440 × 1440 : l'image 16:9 prend toute la hauteur.
  Machine wide{Tier::Normal, 1440, 60.0};
  wide.display_width = 3440;
  CHECK(apply_preset(with(Preset::Auto), wide, k1080p24).work_height == 720);
  // Une source 4:3 sur un écran 16:9 garde toute la hauteur.
  Machine screen{Tier::Normal, 1440, 60.0};
  screen.display_width = 2560;
  const core::SourceInfo dvd{.width = 1440, .height = 1080, .fps = 23.976};
  CHECK(apply_preset(with(Preset::Auto), screen, dvd).work_height == 720);
  // Écran 4:3 1920 × 1440 : l'image 16:9 n'en prend que 1080 lignes, donc 540p, et non 1440 / 2 = 720p.
  Machine square{Tier::Normal, 1440, 60.0};
  square.display_width = 1920;
  CHECK(apply_preset(with(Preset::Auto), square, k1080p24).work_height == 540);
}

TEST_CASE("Qualité et Ultra gardent la source 1080p sur tout écran, avec le SPAN b8f64 (A49-01, A49-02)",
          "[auto_config]") {
  for (const Tier tier : {Tier::Quality, Tier::Ultra}) {
    for (const int display : {1080, 1440, 2160, 0}) {
      const PlaySettings s = applied(Preset::Auto, tier, display, 144.0);
      CHECK(s.work_height == 1080);
      CHECK(chain_work_size(s, 1920, 1080) == WorkSize{1920, 1080});  // rien n'est réduit avant SPAN
      CHECK(s.model == kQualitySpanModel);
      CHECK(s.model.find("b8f64") != std::string::npos);
      CHECK(s.span_precision == PrecisionTier::Balanced);  // le lecteur stable reste en FP16
    }
  }
  // Les préréglages nommés suivent la même chaîne que le niveau.
  CHECK(applied(Preset::Quality, Tier::Fast, 1080, 60.0).work_height == 1080);
  CHECK(applied(Preset::Ultra, Tier::Fast, 1080, 60.0).model == kQualitySpanModel);
  // Une source 4K est ramenée à 1080p (SPAN rend la 4K) ; une 720p reste en 720p.
  const core::SourceInfo uhd{.width = 3840, .height = 2160, .fps = 23.976};
  CHECK(applied(Preset::Auto, Tier::Ultra, 2160, 60.0, uhd).work_height == 1080);
  const core::SourceInfo hd{.width = 1280, .height = 720, .fps = 23.976};
  CHECK(applied(Preset::Auto, Tier::Quality, 2160, 60.0, hd).work_height == 720);
  CHECK(applied(Preset::Auto, Tier::Quality, 1440, 144.0).work_height == 1080);
  // Léger et Normal gardent le SPAN par défaut (b5f48) : la calibration, qui mesure, peut monter.
  CHECK(applied(Preset::Auto, Tier::Normal, 1440, 144.0).model.empty());
  CHECK(applied(Preset::Auto, Tier::Fast, 1080, 60.0).model.empty());
}

TEST_CASE("l'Auto calibré joue ce que la calibration a mesuré (A49-03, A38-02, A07-11)", "[auto_config]") {
  const CalibratedChain measured{.span = true,
                                 .rife = true,
                                 .height = 1080,
                                 .span_model = std::string(kQualitySpanModel),
                                 .rife_model = "rife_v4.25.onnx"};
  const Machine machine{
      .tier = Tier::Ultra, .display_height = 1440, .display_hz = 144.0, .calibrated = measured};
  const ChainSettings s = apply_preset(with(Preset::Auto), machine, k1080p24);
  CHECK(s.upscale);
  CHECK(s.work_height == 1080);  // calibrer ne fait plus baisser la hauteur sous l'Auto estimé
  CHECK(s.model == kQualitySpanModel);
  CHECK(s.span_precision == PrecisionTier::Balanced);
  CHECK(s.rife_model == "rife_v4.25.onnx");  // ni RIFE 4.22 lite imposé
  CHECK(s.rife_auto);
  CHECK(apply_preset(s, machine, k1080p24) == s);  // idempotente
  // La mesure borne la hauteur, la source aussi.
  Machine low = machine;
  low.calibrated->height = 540;
  CHECK(apply_preset(with(Preset::Auto), low, k1080p24).work_height == 540);
  const core::SourceInfo sd{.width = 640, .height = 480, .fps = 23.976};
  CHECK(apply_preset(with(Preset::Auto), machine, sd).work_height == 480);
  // Une calibration sans RIFE coupe l'interpolation ; sans SPAN, l'agrandissement.
  Machine no_rife = machine;
  no_rife.calibrated->rife = false;
  const ChainSettings still = apply_preset(with(Preset::Auto), no_rife, k1080p24);
  CHECK_FALSE(still.rife_auto);
  CHECK(still.rife_factor == 0);
  Machine no_span = machine;
  no_span.calibrated->span = false;
  CHECK_FALSE(apply_preset(with(Preset::Auto), no_span, k1080p24).upscale);
  // Sans SPAN, la source n'est pas réduite : la calibration l'a mesurée à sa taille (B07-01).
  const ChainSettings rife_only = apply_preset(with(Preset::Auto), no_span, k1080p24);
  CHECK(chain_work_size(rife_only, 1920, 1080) == WorkSize{1920, 1080});
  Machine weak = no_span;
  weak.tier = Tier::Economy;
  CHECK(chain_work_size(apply_preset(with(Preset::Auto), weak, k1080p24), 1920, 1080) ==
        WorkSize{1920, 1080});
  weak.calibrated->rife = false;  // rien ne tient
  CHECK(chain_work_size(apply_preset(with(Preset::Auto), weak, k1080p24), 1920, 1080) ==
        WorkSize{1920, 1080});
  // Une carte estimée Économe que la calibration a vue tenir SPAN suit la mesure.
  Machine economy = machine;
  economy.tier = Tier::Economy;
  CHECK(apply_preset(with(Preset::Auto), economy, k1080p24).upscale);
  // La calibration ne vaut que pour Auto : un préréglage nommé garde sa chaîne.
  CHECK(apply_preset(with(Preset::Normal), low, k1080p24).work_height == 720);
}

TEST_CASE("le niveau Normal vise la moitié de l'écran", "[auto_config]") {
  CHECK(applied(Preset::Auto, Tier::Normal, 1440, 144.0).work_height == 720);
  // Les préréglages ne promeuvent pas les anciens paquets quantifiés.
  CHECK(applied(Preset::Auto, Tier::Normal, 1440, 144.0).span_precision == PrecisionTier::Balanced);
  CHECK(applied(Preset::Fast, Tier::Normal, 1440, 144.0).span_precision == PrecisionTier::Balanced);
}

TEST_CASE("Rapide travaille un palier sous Normal, et toute tranche suit l'écran (Q1)", "[auto_config]") {
  // Écran 1080p : Normal à 540p (la moitié), Rapide un palier dessous (kWorkOffset).
  CHECK(applied(Preset::Auto, Tier::Normal, 1080, 60.0).work_height == 540);
  CHECK(applied(Preset::Auto, Tier::Fast, 1080, 60.0).work_height == 480);
  // 165 Hz sur 23,976 i/s demande ×6, pour toute tranche qui interpole : le mode Instantané suit l'écran.
  CHECK(applied(Preset::Auto, Tier::Fast, 1080, 165.0).rife_factor == 6);
  CHECK(applied(Preset::Auto, Tier::Normal, 1080, 165.0).rife_factor == 6);
  CHECK(applied(Preset::Auto, Tier::Ultra, 1080, 165.0).rife_factor == 6);
}

TEST_CASE("le multiplicateur suit l'écran, une source rapide n'est pas interpolée", "[auto_config]") {
  const PlaySettings s = applied(Preset::Auto, Tier::Quality, 2160, 165.0);  // 165 / 23,976 = 6
  CHECK(s.rife_auto);
  CHECK(s.rife_factor == 6);
  const core::SourceInfo fps60{.width = 1920, .height = 1080, .fps = 60.0};
  const PlaySettings rate = applied(Preset::Auto, Tier::Quality, 2160, 60.0, fps60);
  CHECK(rate.rife_factor == 0);
  CHECK_FALSE(rate.rife_auto);
  // P3.14 : 59,94 Hz sur une source à 30 i/s fait ×2 (59,94 / 30 = 1,998, arrondi avec tolérance).
  const core::SourceInfo fps30{.width = 1920, .height = 1080, .fps = 30.0};
  CHECK(applied(Preset::Auto, Tier::Quality, 2160, 59.94, fps30).rife_factor == 2);
}

// Lecteur réel sous Xvfb (60 Hz) : une source à 5 i/s demandait ×12, validate()
// refusait les réglages et le lecteur quittait. Même chose dès 264 Hz (un écran de 280, 360 ou 500 Hz) pour
// 23,976 i/s, ou à 165 Hz pour une source à 15 i/s et moins.
TEST_CASE("le multiplicateur de l'Auto ne dépasse jamais ×10, quels que soient l'écran et la source",
          "[auto_config]") {
  const core::SourceInfo fps5{.width = 640, .height = 360, .fps = 5.0};
  const core::SourceInfo fps15{.width = 1280, .height = 720, .fps = 15.0};
  const core::SourceInfo odd{.width = 1920, .height = 1080, .fps = 0.5};  // une cadence lue de travers (VFR)
  for (const auto& [hz, source] : {std::pair{60.0, fps5}, std::pair{165.0, fps15}, std::pair{360.0, k1080p24},
                                   std::pair{500.0, k1080p24}, std::pair{165.0, odd}}) {
    INFO(std::format("{} Hz, {} i/s", hz, source.fps));
    const PlaySettings s = applied(Preset::Auto, Tier::Normal, 1080, hz, source);
    CHECK(s.rife_factor == limits::kRifeFactor.hi);
    CHECK(s.rife_auto);
    CHECK(validate(s).has_value());
  }
}

TEST_CASE("Économe ne réduit ni n'agrandit ni n'interpole", "[auto_config]") {
  const PlaySettings s = applied(Preset::Economy, Tier::Ultra, 2160, 165.0);
  CHECK_FALSE(s.upscale);
  CHECK(s.work_height == 0);  // P3.20 : une source 4K reste en 4K
  CHECK(work_size(3840, 2160, s.work_height) == WorkSize{3840, 2160});
  CHECK(s.rife_factor == 0);
  CHECK_FALSE(s.rife_auto);
}

TEST_CASE("un préréglage pose la réduction, les poses et le multiplicateur entier", "[auto_config]") {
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

TEST_CASE("une carte estimée Économe que la calibration a vue tenir SPAN joue comme Rapide",
          "[auto_config]") {
  const Machine machine{.tier = Tier::Economy,
                        .display_height = 1080,
                        .display_hz = 60.0,
                        .calibrated = CalibratedChain{.span = true, .rife = true, .height = 540}};
  const ChainSettings s = apply_preset(with(Preset::Auto), machine, k1080p24);
  CHECK(s.upscale);
  CHECK(s.rife_auto);
  CHECK(s.rife_factor >= 2);  // Économe n'interpolerait pas
}

TEST_CASE("un préréglage fixe la tranche quelle que soit la machine", "[auto_config]") {
  CHECK(*chain_level(Preset::Fast, Tier::Ultra) == Tier::Fast);
  CHECK(*chain_level(Preset::Quality, Tier::Economy) == Tier::Quality);
  CHECK(*chain_level(Preset::Auto, Tier::Normal) == Tier::Normal);
  CHECK_FALSE(chain_level(Preset::Custom, Tier::Normal));
}

TEST_CASE("l'application est idempotente et ne touche pas au reste", "[auto_config]") {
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

TEST_CASE("noms des préréglages", "[auto_config]") {
  for (int i = 0; i < kPresetCount; ++i) {
    const auto preset = static_cast<Preset>(i);
    CHECK(preset_from_key(key(preset)) == preset);
  }
  CHECK_FALSE(preset_from_key("turbo"));
  CHECK(label(Preset::Custom) == "Custom");
}

TEST_CASE("play.toml garde le préréglage", "[auto_config][settings]") {
  PlaySettings s = with(Preset::Quality);
  const auto read = parse_settings(format_settings(s));
  REQUIRE(read);
  CHECK(read->preset == Preset::Quality);
  CHECK(format_settings(s).find("priority") == std::string::npos);
  // La priorité (Fluidité, Équilibre, Image), absente du menu, est retirée : un ancien play.toml qui la
  // porte se relit, sa valeur ignorée, même inconnue.
  for (const char* old : {"fluidity", "image", "turbo"}) {
    const auto back = parse_settings(
        std::string("version = 2\n[video]\npreset = \"quality\"\n[auto]\npriority = \"") + old + "\"\n");
    REQUIRE(back);
    CHECK(back->preset == Preset::Quality);
    CHECK(with_chain(*back, apply_preset(*back, Machine{Tier::Normal, 1440, 144.0}, k1080p24)) ==
          applied(Preset::Quality, Tier::Normal, 1440, 144.0));
  }
  // Sans la clé : le défaut, Auto.
  const auto old = parse_settings("version = 2\n");
  REQUIRE(old);
  CHECK(old->preset == Preset::Auto);
  CHECK_FALSE(parse_settings("version = 2\n[video]\npreset = \"turbo\"\n"));
}

TEST_CASE("l'interpolation est en Auto par défaut et après le benchmark", "[auto_config]") {
  CHECK(PlaySettings{}.rife_auto);
  const PlaySettings measured = applied(Preset::Auto, Tier::Quality, 1440, 144.0);
  CHECK(measured.rife_auto);
  CHECK_FALSE(applied(Preset::Auto, Tier::Economy, 1080, 60.0).rife_auto);  // Économe : rien à interpoler
}

TEST_CASE("un réglage de chaîne fait à la main se voit, pas un réglage de lecture", "[auto_config]") {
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
  // Les réglages avancés de la chaîne comptent aussi : l'infobulle promet Personnalisé (C23-06).
  for (const auto change :
       {+[](kirari::app::play::PlaySettings& s) { s.rife_fused = !s.rife_fused; },
        +[](kirari::app::play::PlaySettings& s) { s.drba_fused = !s.drba_fused; },
        +[](kirari::app::play::PlaySettings& s) { s.smooth_drawings = !s.smooth_drawings; },
        +[](kirari::app::play::PlaySettings& s) { s.cubic_warp = !s.cubic_warp; },
        +[](kirari::app::play::PlaySettings& s) { s.pair_scale = !s.pair_scale; },
        +[](kirari::app::play::PlaySettings& s) { s.strong_middle = !s.strong_middle; },
        +[](kirari::app::play::PlaySettings& s) { s.auto_cap = s.auto_cap == 60 ? 120 : 60; },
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

TEST_CASE("auto : ce que l'exploration a trouvé relève la chaîne du niveau, seulement en Auto",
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
  // La source ne monte pas plus haut qu'elle-même.
  const core::SourceInfo small{.width = 1280, .height = 720, .fps = 24.0};
  CHECK(apply_preset(settings, machine, small).work_height <= 720);
  // Un préréglage choisi à la main n'est pas touché par l'exploration.
  settings.preset = Preset::Normal;
  CHECK(apply_preset(settings, machine, source).work_height == plain.work_height);
}

TEST_CASE("DistilDRBA attend sa porte de qualité", "[auto_config]") {
  static_assert(!kDistilDrbaInAuto);
  for (const Tier tier : {Tier::Fast, Tier::Normal, Tier::Quality, Tier::Ultra})
    CHECK(applied(Preset::Auto, tier, 1440, 144.0).motion_engine == MotionEngine::Rife);
}

TEST_CASE("un autre écran rouvre la chaîne d'un préréglage (P3.21)", "[auto_config]") {
  CHECK(display_moves_chain(Preset::Auto, {.opened_height = 1080, .now_height = 2160}));
  CHECK_FALSE(display_moves_chain(Preset::Auto, {.opened_height = 1440, .now_height = 1440}));
  CHECK_FALSE(display_moves_chain(Preset::Custom, {.opened_height = 1080, .now_height = 2160}));
  CHECK_FALSE(display_moves_chain(Preset::Auto, {.opened_height = 0, .now_height = 2160}));
}

TEST_CASE("un autre écran ne rouvre que si la hauteur de travail change (C1-03)", "[auto_config]") {
  // Qualité garde la source jusqu'à 1080p : aucun écran ne change sa chaîne.
  CHECK_FALSE(display_moves_chain(Preset::Quality, {.opened_height = 1080, .now_height = 2160}));
  // Une source 720p borne la hauteur de travail : passer de 1440p à 2160p n'y change rien.
  CHECK_FALSE(
      display_moves_chain(Preset::Ultra, {.opened_height = 1440, .now_height = 2160, .source_height = 720}));
  // Deux écrans dont la moitié tombe sur le même palier : la même chaîne.
  for (const Tier tier : {Tier::Fast, Tier::Normal, Tier::Quality, Tier::Ultra}) {
    const bool differs = level_work_height(tier, 1440) != level_work_height(tier, 1600);
    CHECK(display_moves_chain(Preset::Auto, {.opened_height = 1440, .now_height = 1600, .level = tier}) ==
          differs);
  }
}

TEST_CASE("un écran d'une autre fréquence rouvre la chaîne quand l'interpolation s'allume (A37-07, Q1)",
          "[auto_config]") {
  // Deux écrans 1440p, 60 Hz puis 165 Hz, source 24 i/s : ×2 puis ×6, l'Auto suit sans rouvrir (Q1).
  CHECK_FALSE(display_moves_chain(
      Preset::Auto,
      {.opened_height = 1440, .opened_hz = 60.0, .source_fps = 23.976, .now_height = 1440, .now_hz = 165.0}));
  // 144 et 165 Hz demandent tous deux ×6 : rien à rouvrir.
  CHECK_FALSE(display_moves_chain(Preset::Auto, {.opened_height = 1440,
                                                 .opened_hz = 144.0,
                                                 .source_fps = 23.976,
                                                 .now_height = 1440,
                                                 .now_hz = 165.0}));
  // Source 30 i/s ouverte sur une télé à 50 Hz (×1, pas d'interpolation), puis écran 144 Hz : ×4.
  CHECK(display_moves_chain(
      Preset::Normal,
      {.opened_height = 1080, .opened_hz = 50.0, .source_fps = 30.0, .now_height = 1080, .now_hz = 144.0}));
  CHECK_FALSE(display_moves_chain(
      Preset::Custom,
      {.opened_height = 1080, .opened_hz = 50.0, .source_fps = 30.0, .now_height = 1080, .now_hz = 144.0}));
}

TEST_CASE("l'Auto calibré prend la hauteur mesurée", "[auto_config]") {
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

TEST_CASE("C07-02 : une source à 60 i/s ne garde pas la hauteur mesurée à 24 i/s", "[auto_config]") {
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
  CHECK(out.work_height == 720);  // 1080² × 24 × 1,25 : 763 lignes au plus, le palier mesuré en dessous
  // Même règle sans calibration : Qualité garde la source à 24 i/s, pas à 60.
  const ChainSettings quality =
      apply_preset(with(Preset::Quality), Machine{Tier::Quality, 1440, 144.0}, k1080p60);
  CHECK(quality.work_height == 720);
  CHECK(apply_preset(with(Preset::Quality), Machine{Tier::Quality, 1440, 144.0}, k1080p24).work_height ==
        1080);
  // 30 i/s (29,97) : 25 % de pixels par seconde en plus, la hauteur mesurée reste.
  const core::SourceInfo k1080p30{.width = 1920, .height = 1080, .fps = 29.97};
  CHECK(apply_preset(with(Preset::Auto), fast, k1080p30).work_height == 1080);
  // Cadence inconnue : rien ne change.
  const core::SourceInfo unknown{.width = 1920, .height = 1080, .fps = 0.0};
  CHECK(apply_preset(with(Preset::Auto), fast, unknown).work_height == 1080);
}

TEST_CASE("l'Auto calibré sans SPAN garde la source", "[auto_config]") {
  const Machine rife_only{.tier = Tier::Normal,
                          .display_height = 1080,
                          .display_hz = 60.0,
                          .calibrated = CalibratedChain{.span = false, .rife = true, .height = 0}};
  const ChainSettings out = apply_preset(with(Preset::Auto), rife_only, k1080p24);
  CHECK_FALSE(out.upscale);
  CHECK(out.rife_auto);
}

TEST_CASE("un préréglage restaure les traits, comme la calibration les mesure (B07-08)", "[auto_config]") {
  PlaySettings s = with(Preset::Normal);
  s.restore_lines = false;
  const ChainSettings out = apply_preset(s, Machine{Tier::Normal, 1080, 60.0}, k1080p24);
  CHECK(out.restore_lines);
  CHECK(span_runs(out, 1080));
  ChainSettings moved = out;
  moved.restore_lines = false;
  CHECK(preset_chain_differs(out, moved));
}

TEST_CASE("Auto garde le modèle du niveau, en FP16, et le modèle d'une calibration", "[auto_config]") {
  for (const Tier tier : {Tier::Fast, Tier::Normal}) {
    const Machine machine{.tier = tier, .display_height = 1080, .display_hz = 60.0};
    const ChainSettings s = apply_preset(with(Preset::Auto), machine, k1080p24);
    CHECK(s.model.empty());
    CHECK(s.span_precision == PrecisionTier::Balanced);
  }
  CHECK(level_span_model(Tier::Normal).empty());
  // Une calibration faite avec le modèle par défaut (vide) le garde ; un modèle nommé reste.
  CalibratedChain measured{.span = true, .rife = false, .height = 720};
  Machine machine{.tier = Tier::Normal, .display_height = 1080, .display_hz = 60.0, .calibrated = measured};
  CHECK(apply_preset(with(Preset::Auto), machine, k1080p24).model.empty());
  machine.calibrated->span_model = "autre.onnx";
  CHECK(apply_preset(with(Preset::Auto), machine, k1080p24).model == "autre.onnx");
}

TEST_CASE("le tracé naturel : AnimeJaNai tel qu'entraîné à la place de Sharp1, même taille",
          "[auto_config]") {
  PlaySettings s = with(Preset::Auto);
  s.natural_lines = true;
  const PlaySettings normal = with_chain(s, apply_preset(s, Machine{Tier::Normal, 2160, 60.0}, k1080p24));
  CHECK(normal.model == kSpanCatalogue[1]);  // Performance, pas sa variante Sharp1 par défaut
  const PlaySettings quality = with_chain(s, apply_preset(s, Machine{Tier::Quality, 2160, 60.0}, k1080p24));
  CHECK(quality.model == kSpanCatalogue[0]);  // Balanced
  CHECK(quality.work_height == applied(Preset::Auto, Tier::Quality, 2160, 60.0).work_height);
  CHECK(applied(Preset::Auto, Tier::Quality, 2160, 60.0).model == kQualitySpanModel);  // Sharp1 par défaut
  // Auto calibré : la Sharp1 mesurée cède aussi la place à sa variante naturelle, à la même hauteur.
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
