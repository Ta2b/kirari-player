#include "app/play/player/options.h"

#include <array>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "app/play/player/trial_options.h"
#include "app/play/session/frame_stats.h"
#include "app/play/ui/chain_labels.h"
#include "chain/plan/factor.h"
#include "doubles.h"
#include "french_ui.h"

namespace kirari::app::play {
namespace {

// Avec --debug : les options d'essai y sont acceptées (P2.35).
std::expected<PlayOptions, Refusal> parse(std::vector<std::string_view> args) {
  args.insert(args.begin(), "--debug");
  return parse_play_options(args);
}

TEST_CASE("kirari --register et --unregister : sans fichier, l'un ou l'autre", "[app][options]") {
  const auto registering = parse({"--register"});
  REQUIRE(registering);
  CHECK(registering->registration == Registration::Register);
  CHECK(registering->file.empty());
  const auto unregistering = parse({"--unregister", "--unregister"});
  REQUIRE(unregistering);
  CHECK(unregistering->registration == Registration::Unregister);
  CHECK(parse({"épisode.mkv"})->registration == Registration::None);
  for (const auto& args : {std::vector<std::string_view>{"--register", "--unregister"},
                           std::vector<std::string_view>{"--register", "épisode.mkv"}}) {
    const auto refused = parse(args);
    REQUIRE_FALSE(refused);
    CHECK(refused.error().code == RefusalCode::OptionUnknown);
  }
}

TEST_CASE("Budget GMFSS : coûts distincts en millisecondes, seulement en essai", "[app][options]") {
  REQUIRE_FALSE(parse({"épisode.mkv"})->gmfss_budget);
  CHECK(parse({"épisode.mkv"})->gmfss_feature_reuse);
  CHECK_FALSE(parse({"épisode.mkv", "--no-gmfss-feature-reuse"})->gmfss_feature_reuse);
  const auto budget = parse({"épisode.mkv", "--gmfss-budget", "22.25,32.5"});
  REQUIRE(budget);
  REQUIRE(budget->gmfss_budget);
  CHECK(budget->gmfss_budget->pair_us == 22'250);
  CHECK(budget->gmfss_budget->key_us == 32'500);
  CHECK_FALSE(parse_play_options(std::array<std::string_view, 2>{"épisode.mkv", "--gmfss-budget=22,32"}));
  for (std::string_view invalid : {"--gmfss-budget=0,10", "--gmfss-budget=20", "--gmfss-budget=nan,30",
                                   "--gmfss-budget=25,inf", "--gmfss-budget=25,30,40"})
    CHECK_FALSE(parse({"épisode.mkv", invalid}));
}

TEST_CASE("kirari play : fichier et options", "[app][options]") {
  const auto options = parse({"--model", "/m/span.onnx", "épisode.mkv", "--window=960x540", "--seconds=4.5",
                              "--fullscreen-after=2", "--start=90", "--stats=/tmp/s.tsv"});
  REQUIRE(options);
  CHECK(options->file == "épisode.mkv");
  CHECK(options->model == std::filesystem::path("/m/span.onnx"));
  CHECK(options->window_width == 960);
  CHECK(options->window_height == 540);
  CHECK(options->stop_after_us == 4'500'000);
  CHECK(options->fullscreen_after_us == 2'000'000);
  CHECK(options->start_us == 90'000'000);
  CHECK(options->stats == std::filesystem::path("/tmp/s.tsv"));
  CHECK(options->upscale);
  CHECK_FALSE(options->fullscreen);
  CHECK_FALSE(options->sdr);
  const auto sdr = parse({"épisode.mkv", "--sdr"});
  REQUIRE(sdr);
  CHECK(sdr->sdr);
  CHECK_FALSE(options->ring_rgb10a2);  // RGBA16 tant que la porte de banding n'est pas mesurée (A49-04)
  const auto ten = parse({"épisode.mkv", "--ring-rgb10a2"});
  REQUIRE(ten);
  CHECK(ten->ring_rgb10a2);
  CHECK_FALSE(parse({"épisode.mkv", "--no-ring-rgb10a2"})->ring_rgb10a2);
  // Rapide à pas constant, retiré (remplacé par la cadence Stable) : l'option reste lue, sans effet.
  CHECK(parse({"épisode.mkv", "--fast-steady"})->retired_flags == std::vector<std::string>{"--fast-steady"});
  // --skip-held, devenu le défaut le 2 décembre 2026 : lu sans effet ; --no-skip-held l'éteint.
  CHECK(parse({"épisode.mkv", "--skip-held"})->retired_flags == std::vector<std::string>{"--skip-held"});
  // --grain-split, remplacé par le réglage Grain (le grain AV1 toujours retiré au décodage) : lu sans effet.
  CHECK(parse({"épisode.mkv", "--grain-split"})->retired_flags == std::vector<std::string>{"--grain-split"});
  CHECK(parse({"épisode.mkv"})->skip_held);
  CHECK_FALSE(parse({"épisode.mkv", "--debug", "--no-skip-held"})->skip_held);
  CHECK_FALSE(options->smooth_drawings);
  const auto smooth = parse({"épisode.mkv", "--smooth-drawings"});
  REQUIRE(smooth);
  CHECK(smooth->smooth_drawings);
  CHECK_FALSE(options->rife_calm_model);
  const auto calm = parse({"épisode.mkv", "--rife-calm-model=rife_v4.22_lite.onnx"});
  REQUIRE(calm);
  CHECK(calm->rife_calm_model == std::filesystem::path("rife_v4.22_lite.onnx"));
  CHECK_FALSE(options->gmfss_dir);
  const auto gmfss = parse({"épisode.mkv", "--gmfss-dir=gmfss-out"});
  REQUIRE(gmfss);
  CHECK(gmfss->gmfss_dir == std::filesystem::path("gmfss-out"));
  CHECK(options->ring_watcher);
  const auto watcher = parse({"épisode.mkv", "--ring-watcher"});
  REQUIRE(watcher);
  CHECK(watcher->ring_watcher);
  CHECK_FALSE(parse({"épisode.mkv", "--no-ring-watcher"})->ring_watcher);
  CHECK(options->precise_wait);
  const auto precise = parse({"épisode.mkv", "--precise-wait"});
  REQUIRE(precise);
  CHECK(precise->precise_wait);
  CHECK_FALSE(parse({"épisode.mkv", "--no-precise-wait"})->precise_wait);
  CHECK(options->audio_pll);
  const auto pll = parse({"épisode.mkv", "--audio-pll"});
  REQUIRE(pll);
  CHECK(pll->audio_pll);
  CHECK_FALSE(parse({"épisode.mkv", "--no-audio-pll"})->audio_pll);
  CHECK(options->vsync_index);
  const auto index = parse({"épisode.mkv", "--vsync-index"});
  REQUIRE(index);
  CHECK(index->vsync_index);
  CHECK_FALSE(parse({"épisode.mkv", "--no-vsync-index"})->vsync_index);
  CHECK(options->probe_nvdec);
  const auto nvdec = parse({"épisode.mkv", "--probe-nvdec"});
  REQUIRE(nvdec);
  CHECK(nvdec->probe_nvdec);
  CHECK_FALSE(parse({"épisode.mkv", "--no-probe-nvdec"})->probe_nvdec);
  CHECK(parse({"épisode.mkv", "--no-probe-flow"}));  // ancienne commande acceptée
  // Les options retirées (ADR 0017) : lues sans --debug, sans effet, gardées pour le journal.
  const auto retired = parse_play_options(std::vector<std::string_view>{
      "épisode.mkv", "--probe-nvdec", "--span-tiles", "--rife-native", "--pair-triage"});
  REQUIRE(retired);
  CHECK(retired->retired_flags ==
        std::vector<std::string>{"--probe-nvdec", "--span-tiles", "--rife-native", "--pair-triage"});
  CHECK(retired->probe_nvdec);
  CHECK(retired->span_tiles);
  CHECK(retired->rife_native);
  CHECK(parse({"épisode.mkv"})->retired_flags.empty());
  CHECK(options->shot_cuts);  // défaut
  const auto cuts = parse({"épisode.mkv", "--no-shot-cuts"});
  REQUIRE(cuts);
  CHECK_FALSE(cuts->shot_cuts);
  CHECK(parse({"épisode.mkv", "--shot-cuts"})->shot_cuts);
  CHECK(options->anime_shots);  // défaut ; --no-anime-shots le coupe seul (audit F3)
  CHECK_FALSE(parse({"épisode.mkv", "--no-anime-shots"})->anime_shots);
  CHECK(options->effect_highlights);  // les lueurs vues dans l'image, par défaut
  CHECK(parse({"épisode.mkv", "--scene-map"}));
  CHECK(parse({"épisode.mkv", "--effect-highlights"})->effect_highlights);
  CHECK_FALSE(parse({"épisode.mkv", "--no-effect-highlights"})->effect_highlights);
  CHECK(parse({"épisode.mkv", "--no-scene-map"}));
  CHECK(parse({"épisode.mkv", "--nvof-roundtrip"}));
  CHECK(parse({"épisode.mkv", "--nvof-layer-guard"}));
  CHECK(parse({"épisode.mkv", "--guided-glows"}));
  CHECK_FALSE(options->effect_mask_view);  // défaut : l'image, pas le masque
  CHECK(parse({"épisode.mkv", "--effect-mask-view"})->effect_mask_view);
  CHECK_FALSE(options->pause_at_us);  // défaut : pas de pause
  CHECK(parse({"épisode.mkv", "--pause-at=980.5"})->pause_at_us == 980'500'000);
  CHECK(options->present == PresentWanted::Wait);
  CHECK(parse({"épisode.mkv", "--no-present"})->present == PresentWanted::Open);
  const auto present = parse({"épisode.mkv", "--present=timing"});
  REQUIRE(present);
  CHECK(present->present == PresentWanted::Timing);
  CHECK_FALSE(parse({"épisode.mkv", "--present=vite"}).has_value());
  CHECK_FALSE(options->kde_sdr_nits);
  const auto metadata = parse({"épisode.mkv", "--hdr-metadata"});
  REQUIRE(metadata);
  CHECK(metadata->kde_sdr_nits == kDefaultKdeSdrNits);
  CHECK(metadata->kde_sdr_auto);  // sans valeur : la luminosité SDR lue dans KDE
#if defined(__linux__) || defined(_WIN32)
  CHECK(options->kde_sdr_auto);  // défaut sous Linux (KDE) et Windows : métadonnées et compression du grade
#else
  CHECK_FALSE(options->kde_sdr_auto);
#endif
  const auto kwin = parse({"épisode.mkv", "--no-hdr-metadata"});
  REQUIRE(kwin);
  CHECK_FALSE(kwin->kde_sdr_auto);
  CHECK_FALSE(kwin->kde_sdr_nits);
  const auto brighter = parse({"épisode.mkv", "--hdr-metadata=250"});
  REQUIRE(brighter);
  CHECK(brighter->kde_sdr_nits == 250.0);
  CHECK_FALSE(brighter->kde_sdr_auto);
  CHECK_FALSE(parse({"épisode.mkv", "--hdr-metadata=20"}));
  CHECK_FALSE(parse({"épisode.mkv", "--hdr-metadata=beaucoup"}));
  CHECK_FALSE(options->one_lane);
  const auto one = parse({"épisode.mkv", "--one-lane"});
  REQUIRE(one);
  CHECK(one->one_lane);
  CHECK_FALSE(options->lanes);
  const auto lanes = parse({"épisode.mkv", "--lanes"});
  REQUIRE(lanes);
  CHECK(lanes->lanes);
  CHECK_FALSE(options->profile_dispatches);
  const auto profiled = parse({"épisode.mkv", "--profile-dispatches"});
  REQUIRE(profiled);
  CHECK(profiled->profile_dispatches);
  // Les essais du warp par textures et du L2 persistant, retirés : lus sans effet (ADR 0017).
  CHECK(parse({"épisode.mkv", "--filtered-warp", "--l2-keep", "--warp-l2"})->retired_flags.size() == 3);
  CHECK_FALSE(options->packed_warp);
  const auto packed = parse({"épisode.mkv", "--debug", "--packed-warp"});
  REQUIRE(packed);
  CHECK(packed->packed_warp);
  CHECK_FALSE(parse({"épisode.mkv", "--debug", "--tiled-warp"}));
  // Les blocs du RIFE fusionné en HWC8 : allumés par défaut, --no-rife-hwc8 les remet en plans.
  CHECK(options->rife_hwc8);
  const auto planar = parse({"épisode.mkv", "--no-rife-hwc8"});
  REQUIRE(planar);
  CHECK_FALSE(planar->rife_hwc8);
  // Le RIFE natif : allumé par défaut, --no-rife-native rend la chaîne à TensorRT, --rife-native reste lu.
  CHECK(options->rife_native);
  const auto trt = parse({"épisode.mkv", "--no-rife-native"});
  REQUIRE(trt);
  CHECK_FALSE(trt->rife_native);
  const auto native = parse({"épisode.mkv", "--rife-native"});
  REQUIRE(native);
  CHECK(native->rife_native);
}

TEST_CASE("kirari play : refus nommés", "[app][options]") {
  CHECK(parse({})->file.empty());  // l'écran d'accueil
  CHECK(parse({"a.mkv", "--vitesse=2"}).error().code == RefusalCode::OptionUnknown);
  CHECK(parse({"a.mkv", "b.mkv"}).error().code == RefusalCode::OptionUnknown);
  CHECK(parse({"a.mkv", "--window=10x10"}).error().code == RefusalCode::FieldOutOfRange);
  CHECK(parse({"a.mkv", "--window=1280"}).error().code == RefusalCode::FieldOutOfRange);
  CHECK(parse({"a.mkv", "--seconds=-1"}).error().code == RefusalCode::FieldOutOfRange);
  CHECK(parse({"a.mkv", "--vrr-margin=nan"}).error().code == RefusalCode::FieldOutOfRange);
  CHECK(parse({"a.mkv", "--model"}).error().code == RefusalCode::FieldMissing);
  CHECK(parse({"--", "--fichier.mkv"})->file == "--fichier.mkv");
  CHECK(parse({"--help"})->help);
  CHECK(parse({"--version"})->version);
}

TEST_CASE("kirari play : taille de travail, 720 lignes par défaut comme le profil actuel", "[app][options]") {
  CHECK(parse({"a.mkv"})->work_height == 720);
  CHECK(parse({"a.mkv", "--work-height=0"})->work_height == 0);
  CHECK(parse({"a.mkv", "--work-height=540"})->work_height == 540);
  CHECK(parse({"a.mkv", "--work-height=-1"}).error().code == RefusalCode::FieldOutOfRange);
  CHECK(parse({"a.mkv", "--work-height=haut"}).error().code == RefusalCode::FieldOutOfRange);
  CHECK(work_size(1920, 1080, 720) == WorkSize{1280, 720});
  CHECK(work_size(1280, 720, 720) == WorkSize{1280, 720});  // déjà à la taille : rien
  CHECK(work_size(854, 480, 720) == WorkSize{854, 480});    // plus petite : jamais agrandie
  // « Restaurer les traits » coupé (P3.19) : une 1080p au-dessus de 720 n'est ni réduite ni agrandie.
  CHECK(span_runs(true, true, 1080, 720));
  CHECK_FALSE(span_runs(true, false, 1080, 720));
  CHECK(span_runs(true, false, 480, 720));
  CHECK_FALSE(span_runs(false, true, 480, 720));
  CHECK(work_size(1920, 1080, 0) == WorkSize{1920, 1080});  // 0 : jamais réduite
  CHECK(work_size(1920, 800, 720) == WorkSize{1728, 720});  // 2,40:1
  CHECK(work_size(1440, 1080, 720) == WorkSize{960, 720});  // 4:3
  CHECK(work_size(1918, 1080, 720).width % 2 == 0);         // largeur paire
}

TEST_CASE("la taille de travail de la chaîne se calcule une seule fois (A08-15)", "[app][options]") {
  // « Restaurer les traits » coupé, source 1080p, travail 720 : SPAN ne tourne pas et la source est gardée.
  // L'anneau et l'étage reprenaient work_size sans cette exception et réduisaient à 720p.
  CHECK(chain_work_size(true, false, 1920, 1080, 720) == WorkSize{1920, 1080});
  CHECK(chain_work_size(true, true, 1920, 1080, 720) == WorkSize{1280, 720});  // avec : réduite, puis SPAN
  CHECK(chain_work_size(true, false, 854, 480, 720) == WorkSize{854, 480});    // SPAN tourne, rien à réduire
  CHECK(chain_work_size(false, false, 1920, 1080, 720) ==
        WorkSize{1280, 720});  // sans SPAN : réduction voulue
  CHECK(chain_work_size(true, false, 1920, 1080, 0) == WorkSize{1920, 1080});
  PlaySettings s;
  s.work_height = 720;
  s.restore_lines = false;
  CHECK_FALSE(span_runs(s, 1080));
  CHECK(chain_work_size(s, 1920, 1080) == WorkSize{1920, 1080});
  s.restore_lines = true;
  CHECK(span_runs(s, 1080));
  CHECK(chain_work_size(s, 1920, 1080) == WorkSize{1280, 720});
}

TEST_CASE("SPAN ne double jamais au-delà de la 4K : la source est réduite avant", "[app][options]") {
  // Une 1440p sans réduction demandée : réduite à 1080p, doublée en 2160p (et pas 2880p).
  CHECK(chain_work_size(true, true, 2560, 1440, 0) == WorkSize{1920, 1080});
  CHECK(chain_work_size(true, false, 2560, 1440, 0) == WorkSize{1920, 1080});
  // Une 4K : réduite à 1080p, que SPAN rend en 4K.
  CHECK(chain_work_size(true, true, 3840, 2160, 0) == WorkSize{1920, 1080});
  // Une hauteur de travail choisie plus basse reste la sienne ; plus haute que 1080, elle est ramenée.
  CHECK(chain_work_size(true, true, 2560, 1440, 720) == WorkSize{1280, 720});
  CHECK(chain_work_size(true, true, 2560, 1440, 1440) == WorkSize{1920, 1080});
  // Rien ne change à 1080p et en dessous, ni sans SPAN (pas de doublement, pas de plafond).
  CHECK(chain_work_size(true, true, 1920, 1080, 0) == WorkSize{1920, 1080});
  CHECK(chain_work_size(true, true, 1440, 1080, 0) == WorkSize{1440, 1080});  // 4:3 : 2880x2160
  CHECK(chain_work_size(false, true, 2560, 1440, 0) == WorkSize{2560, 1440});
  // « Restaurer les traits » coupé et la source au-dessus de la hauteur de travail : SPAN ne tourne pas.
  CHECK(chain_work_size(true, false, 2560, 1440, 720) == WorkSize{2560, 1440});
  // Ultra-large : la largeur aussi tient dans la 4K (3840 au plus après SPAN).
  CHECK(chain_work_size(true, true, 2560, 1080, 0) == WorkSize{1920, 810});
  CHECK(chain_work_size(true, true, 3840, 1600, 0) == WorkSize{1920, 800});
  for (const auto& [w, h] : {std::pair{2560, 1440},
                             {3840, 2160},
                             {3440, 1440},
                             {4096, 2160},
                             {2048, 1080},
                             {1998, 1080},
                             {7680, 4320},
                             {2880, 2160}}) {
    const WorkSize work = chain_work_size(true, true, w, h, 0);
    CHECK(work.width * 2 <= kMaxOutputWidth);
    CHECK(work.height * 2 <= kMaxOutputHeight);
    CHECK(work.width % 2 == 0);
  }
}

TEST_CASE("kirari play : RIFE ×3 par défaut, --rife et --rife-model", "[app][options]") {
  CHECK(parse({"a.mkv"})->rife_factor == kDefaultRifeFactor);
  CHECK(parse({"a.mkv", "--rife=4"})->rife_factor == 4);
  CHECK(parse({"a.mkv", "--rife=0"})->rife_factor == 0);
  CHECK(parse({"a.mkv", "--rife-model=/m/rife.onnx"})->rife_model == std::filesystem::path("/m/rife.onnx"));
  CHECK(parse({"a.mkv", "--rife=11"}).error().code == RefusalCode::FieldOutOfRange);
  CHECK(parse({"a.mkv", "--rife=deux"}).error().code == RefusalCode::FieldOutOfRange);
  for (const char* half : {"--rife=1.5", "--rife=1,5"}) {
    const auto opts = parse({"a.mkv", half});
    REQUIRE(opts);
    CHECK(opts->rife_factor == 3);
    CHECK(opts->rife_factor_den == 2);
  }
  CHECK(parse({"a.mkv", "--rife=1.25"}).error().code == RefusalCode::FieldOutOfRange);
  CHECK(factor_text({.num = 3, .den = 2}) == "×1.5");  // en anglais, la langue par défaut
  CHECK(factor_text({.num = 3, .den = 1}) == "×3");
  CHECK(factor_text({.num = 48, .den = 24}) == "×2");          // palier fin de l'Auto
  CHECK(factor_text({.num = 11011, .den = 3200}) == "×3.44");  // palier calé à 165 Hz (A12-02)
  // Le journal reste en français, quelle que soit la langue de l'interface.
  CHECK(factor_log({.num = 3, .den = 2}) == "×1,5");
  CHECK(factor_log({.num = 48, .den = 24}) == "×2");
  CHECK(factor_log({.num = 11011, .den = 3200}) == "×3,44");
  CHECK(default_rife_candidates("/home/x").front() ==
        std::filesystem::path(
            "/home/x/.local/share/AnimeJaNai-HDR-linux/animejanai/rife/rife_v4.22_lite.onnx"));
}

TEST_CASE("kirari play : le pic du grade HDR, refus nommés hors plage", "[app][options]") {
  const auto off = parse({"a.mkv"});
  CHECK(off->true_hdr_peak == 0);  // la crête de l'écran
  const auto on = parse({"a.mkv", "--truehdr-peak=766"});
  REQUIRE(on);
  CHECK(on->true_hdr_peak == 766);
  // RTX HDR et l'émulation TrueHDR sont retirés : leurs options ne sont plus connues.
  CHECK_FALSE(parse({"a.mkv", "--truehdr-contrast=150"}));
  CHECK_FALSE(parse({"a.mkv", "--truehdr-gray=40"}));
  CHECK_FALSE(parse({"a.mkv", "--truehdr"}));
  CHECK_FALSE(parse({"a.mkv", "--truehdr-sdk=/opt/vfx"}));
  CHECK(parse({"a.mkv", "--truehdr-peak=0"})->true_hdr_peak == 0);
  CHECK(parse({"a.mkv", "--truehdr-peak=300"}).error().code == RefusalCode::FieldOutOfRange);
  CHECK(parse({"a.mkv", "--truehdr-peak=4001"}).error().code == RefusalCode::FieldOutOfRange);
  CHECK(parse({"a.mkv", "--truehdr-peak=3000"})->true_hdr_peak == 3000);  // téléviseur de 3000 nits (B37-09)
}

TEST_CASE("kirari play : le peps de --hdr-anime en %, 100 par défaut, refus hors de 0 à 200",
          "[app][options]") {
  const auto plain = parse({"a.mkv"});
  REQUIRE(plain);
  CHECK(plain->anime_contrast == 100);
  CHECK(plain->anime_saturation == 100);
  CHECK(plain->anime_highlights == 100);
  const auto peps =
      parse({"a.mkv", "--anime-contrast=140", "--anime-saturation=125", "--anime-highlights=0"});
  REQUIRE(peps);
  CHECK(peps->anime_contrast == 140);
  CHECK(peps->anime_saturation == 125);
  CHECK(peps->anime_highlights == 0);
  CHECK(parse({"a.mkv", "--anime-contrast=201"}).error().code == RefusalCode::FieldOutOfRange);
  CHECK(parse({"a.mkv", "--anime-saturation=fort"}).error().code == RefusalCode::FieldOutOfRange);
}

TEST_CASE("Modèle : --model doit exister, sinon le premier candidat présent", "[app][options]") {
  const auto dir = std::filesystem::temp_directory_path() / "kirari-app-model-test";
  std::filesystem::create_directories(dir);
  const auto present = dir / "present.onnx";
  std::ofstream(present) << "x";
  const std::array candidates{dir / "absent.onnx", present};

  PlayOptions options;
  CHECK(find_model(options, candidates) == present);
  options.model = dir / "autre.onnx";
  CHECK(find_model(options, candidates).error().code == RefusalCode::ModelUnreadable);
  CHECK(find_model(PlayOptions{}, std::span(candidates).first(1)).error().code ==
        RefusalCode::ModelUnreadable);
  // A18-18 : un nom seul (« --rife-model=rife_v4.25.onnx », ce que passe le banc) se trouve dans le dossier
  // des candidats, d'où que le lecteur soit lancé ; un nom seul absent reste un refus.
  options.rife_model = std::filesystem::path("present.onnx");
  CHECK(find_rife_model(options, candidates) == present);
  options.rife_model = std::filesystem::path("nulle-part.onnx");
  CHECK(find_rife_model(options, candidates).error().code == RefusalCode::ModelUnreadable);
  // Les candidats par défaut sont l'installation d'AnimeJaNai, puis le dépôt mpv.
  const auto defaults = default_model_candidates("/home/x");
  REQUIRE(defaults.size() == 2);
  CHECK(defaults[0] == std::filesystem::path("/home/x/.local/share/AnimeJaNai-HDR-linux/animejanai/onnx") /
                           kDefaultModelFile);
  // B18-06 : les modèles livrés avec le lecteur viennent en premier, SPAN comme RIFE : un fichier de même
  // nom d'une installation faite à la main ne passe plus devant le modèle vérifié du paquet.
  const auto bundled = default_model_candidates("/home/x", "/opt/kirari/models");
  REQUIRE(bundled.size() == 3);
  CHECK(bundled.front() == std::filesystem::path("/opt/kirari/models/onnx") / kDefaultModelFile);
  CHECK(default_rife_candidates("/home/x", "/opt/kirari/models").front() ==
        std::filesystem::path("/opt/kirari/models/rife/rife_v4.22_lite.onnx"));
  // Le contrôle du sélecteur est indépendant du parseur : même un candidat brut impossible à sélectionner
  // dans le menu ne peut pas contourner le FP16 normal.
  const auto package = dir / "paquet.span8";
  std::ofstream(package) << "x";
  const std::array raw_candidates{package};
  CHECK_FALSE(find_model(PlayOptions{}, raw_candidates));
  PlayOptions research;
  research.model = package;
  research.given.emplace_back("--model");
  CHECK_FALSE(find_model(research, raw_candidates));
  research.debug = true;
  CHECK_FALSE(find_model(research, raw_candidates));
  research.bench_out = "essai.json";
  CHECK_FALSE(find_model(research, raw_candidates));
  research.span_fp8_native_blocks = true;
  CHECK(find_model(research, raw_candidates) == package);
  research.given.clear();
  CHECK_FALSE(find_model(research, raw_candidates));
  std::filesystem::remove_all(dir);
}

TEST_CASE("le paquet SPAN direct requiert les quatre options explicites de recherche", "[app][options]") {
  kirari::app::play::FrenchUi french;
  const std::vector<std::string_view> full{"--debug", "--bench-out=essai.json", "--span-fp8-native-blocks",
                                           "--model=paquet.span8", "film.mkv"};
  const auto allowed = parse_play_options(full);
  REQUIRE(allowed);
  CHECK(span_package_research(*allowed));
  for (std::size_t missing = 0; missing < 4; ++missing) {
    std::vector<std::string_view> partial;
    for (std::size_t i = 0; i < full.size(); ++i)
      if (i != missing) partial.push_back(full[i]);
    CHECK_FALSE(parse_play_options(partial));
  }
  CHECK_FALSE(parse({"--model=paquet.span8", "film.mkv"}));
  CHECK_FALSE(parse({"--bench-out=essai.json", "--span-fp8-native-blocks", "--model=span.onnx", "film.mkv"}));
  // L'ONNX explicite ou le SPAN FP16 choisi normalement restent des entrées ordinaires.
  REQUIRE(parse_play_options(std::array<std::string_view, 2>{"--model=span.onnx", "film.mkv"}));
  CHECK_FALSE(span_package_research(PlayOptions{}));
}

TEST_CASE("Mesures : médiane, écart type, format", "[app][stats]") {
  FrameStats stats;
  for (int i = 0; i < 10; ++i) stats.presented(1000, (i + 1) * 41'700, true);
  CHECK(stats.frame_interval.median() == 41'700);
  CHECK(stats.frame_interval.stddev() == 0.0);
  CHECK(stats.new_frames == 10);
  CHECK(format_ms(41'708) == "41.7 ms");  // anglais par défaut (B24-06)
  {
    const FrenchUi french;
    CHECK(format_ms(41'708) == "41,7 ms");
    CHECK(format_fps(23.976) == "24,0");
  }
  CHECK(format_position(3'723'456'000) == "01:02:03.456");
  CHECK(format_position(kNoPts) == "--:--:--.---");
}

}  // namespace
}  // namespace kirari::app::play

namespace kirari::app::play {

// P2.35 : chaque option que l'aide cite, l'analyseur la connaît (seule ou avec une valeur).
TEST_CASE("kirari play : l'aide ne cite aucune option inconnue de l'analyseur", "[app][options]") {
  const std::string usage = play_usage(true);
  std::vector<std::string> unknown;
  for (std::size_t at = usage.find("--"); at != std::string::npos; at = usage.find("--", at + 2)) {
    std::size_t end = at + 2;
    while (end < usage.size() && ((usage[end] >= 'a' && usage[end] <= 'z') ||
                                  (usage[end] >= '0' && usage[end] <= '9') || usage[end] == '-'))
      ++end;
    const std::string name = usage.substr(at, end - at);
    if (name.size() <= 2) continue;
    const auto known = [](const std::expected<PlayOptions, Refusal>& parsed) {
      return parsed || !parsed.error().detail.starts_with("unknown option");
    };
    const std::string valued = name + "=1";
    if (!known(parse_play_options(std::vector<std::string_view>{name, "video.mkv"})) &&
        !known(parse_play_options(std::vector<std::string_view>{valued, "video.mkv"})))
      unknown.push_back(name);
  }
  INFO(std::accumulate(unknown.begin(), unknown.end(), std::string(),
                       [](std::string a, const std::string& b) { return std::move(a) + " " + b; }));
  CHECK(unknown.empty());
  // Sans --debug, une option d'essai est refusée, et l'aide simple ne la cite pas.
  const auto refused = parse_play_options(std::vector<std::string_view>{"video.mkv", "--one-lane"});
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == RefusalCode::OptionUnknown);
  CHECK(play_usage().find("--one-lane") == std::string::npos);
  CHECK_FALSE(parse_play_options(std::vector<std::string_view>{"video.mkv", "--trt-cache-only"}));
  CHECK_FALSE(parse({"video.mkv"})->trt_cache_only);
  CHECK(parse({"video.mkv", "--trt-cache-only"})->trt_cache_only);
  CHECK(play_usage().find("--trt-cache-only") == std::string::npos);
  // Une option retirée est lue même sans --debug, et n'est plus dans l'aide.
  CHECK(parse_play_options(std::vector<std::string_view>{"video.mkv", "--pair-triage"}));
  CHECK(parse({"video.mkv", "--scene-map", "--pair-triage"}));
  CHECK(usage.find("--pair-triage") == std::string::npos);
  // GMFSS natif par défaut : --gmfss-native reste lu sans --debug, l'essai est de l'éteindre.
  CHECK(parse_play_options(std::vector<std::string_view>{"video.mkv"})->gmfss_native);
  CHECK(parse_play_options(std::vector<std::string_view>{"video.mkv", "--gmfss-native"})->gmfss_native);
  CHECK_FALSE(parse({"video.mkv"})->gmflow_fast);
  CHECK(parse({"video.mkv", "--gmflow-fast"})->gmflow_fast);
  CHECK_FALSE(parse({"video.mkv"})->gmfss_direct_splats);
  CHECK(parse({"video.mkv", "--gmfss-direct-splats"})->gmfss_direct_splats);
  CHECK_FALSE(parse_play_options(std::vector<std::string_view>{"video.mkv", "--no-gmfss-native"}));
  CHECK_FALSE(parse({"video.mkv", "--no-gmfss-native"})->gmfss_native);
  // TemporalFix natif par défaut : --no-tfix-native le laisse à TensorRT ; --tfix-native, retirée, ne fait
  // rien.
  CHECK(parse_play_options(std::vector<std::string_view>{"video.mkv"})->tfix_native);
  CHECK(parse_play_options(std::vector<std::string_view>{"video.mkv", "--tfix-native"})->tfix_native);
  CHECK_FALSE(parse({"video.mkv", "--no-tfix-native"})->tfix_native);
  // Les tuiles de SPAN : allumées par défaut, --no-span-tiles les coupe ; --span-tiles, retirée, ne fait
  // rien.
  CHECK(parse({"video.mkv"})->span_tiles);
  CHECK_FALSE(parse({"video.mkv", "--no-span-tiles"})->span_tiles);
  CHECK_FALSE(parse({"video.mkv", "--no-span-tiles", "--span-tiles"})->span_tiles);
}

// Le registre des essais (trial_options.h) : chaque option demande --debug, et l'analyseur la connaît.
TEST_CASE("kirari play : chaque option du registre des essais demande --debug", "[app][options]") {
  const auto known = [](const std::expected<PlayOptions, Refusal>& parsed) {
    return parsed || !parsed.error().detail.starts_with("unknown option");
  };
  for (const TrialOption& trial : kTrialOptions) {
    const std::string name(trial.name);
    const std::string valued = name + "=1";
    INFO(name);
    const auto refused = parse_play_options(std::vector<std::string_view>{"video.mkv", name});
    REQUIRE_FALSE(refused);
    CHECK(refused.error().detail.contains("give --debug too"));
    CHECK((known(parse({"video.mkv", name})) || known(parse({"video.mkv", valued}))));
  }
}

}  // namespace kirari::app::play
