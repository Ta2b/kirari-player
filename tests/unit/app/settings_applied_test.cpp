// Les réglages du menu sont appliqués ou annoncés, jamais perdus (C12 : A22-01, A22-05, A22-09, A22-15).
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/live/chain.h"
#include "app/play/settings/settings.h"
#include "app/play/settings/settings_options.h"

namespace kirari::app::play {

TEST_CASE("Les essais se relisent et se rechargent", "[app][settings]") {
  const PlaySettings started;
  CHECK(started.experimental.sharp1_winograd);
  PlaySettings wanted = started;
  wanted.experimental.sharp1_winograd = false;
  CHECK(change_between(started, wanted, true).cost == ChangeCost::Reopen);
  CHECK(live_part(started, wanted, true).experimental == started.experimental);
  CHECK(follow_running(wanted, started, started, true).experimental == wanted.experimental);
  const auto reparsed = parse_settings(format_settings(wanted));
  REQUIRE(reparsed);
  CHECK(reparsed->experimental == wanted.experimental);
}

TEST_CASE("Un ancien play.toml avec GMFlow rapide se relit, la clé ignorée", "[app][settings]") {
  // GMFlow rapide est devenu le défaut : la case et la clé experimental.gmflow_fast ont été retirées.
  const auto legacy = parse_settings(R"toml(version = 2
[experimental]
gmflow_fast = true
sharp1_winograd = false
)toml");
  REQUIRE(legacy);
  CHECK_FALSE(legacy->experimental.sharp1_winograd);
  CHECK(format_settings(*legacy).find("gmflow_fast") == std::string::npos);
}

TEST_CASE("Un ancien play.toml avec la queue composée de GMFSS se relit, la clé ignorée", "[app][settings]") {
  // Plus rien ne posait la queue composée de GMFSS : la case experimental.gmfss_folded_tail est retirée.
  const auto legacy = parse_settings(R"toml(version = 2
[experimental]
gmfss_folded_tail = false
sharp1_winograd = false
)toml");
  REQUIRE(legacy);
  CHECK_FALSE(legacy->experimental.sharp1_winograd);
  CHECK(format_settings(*legacy).find("gmfss_folded_tail") == std::string::npos);
}

TEST_CASE("Les anciens réglages NVOF ne peuvent plus activer la carte ni les calques", "[app][settings]") {
  const auto legacy = parse_settings(R"toml(
[interpolation]
layers = true
background_plate = true
[experimental]
fused_layers = true
nvof_layer_guard = true
guided_glows = true
map_effects = true
effect_glow = true
)toml");
  REQUIRE(legacy);
  CHECK(legacy->experimental == PlaySettings{}.experimental);
  const auto saved = format_settings(*legacy);
  CHECK(saved.find("background_plate") == std::string::npos);
  CHECK(saved.find("layers") == std::string::npos);
  CHECK(saved.find("nvof_layer_guard") == std::string::npos);
  CHECK(saved.find("map_effects") == std::string::npos);
  CHECK(saved.find("guided_glows") == std::string::npos);
}

// A22-01, A22-15 : chaque réglage que le menu change est appliqué en direct, ou annoncé par « Appliquer »
// (la réouverture) : jamais ni l'un ni l'autre, sinon il se perd à la fermeture du panneau.
TEST_CASE("Réglages du menu : « Restaurer les traits », la carte et les moteurs fusionnés ne se perdent pas",
          "[app][settings]") {
  PlaySettings running;
  running.rife_factor = 0;

  PlaySettings lines = running;
  lines.restore_lines = false;
  CHECK(change_between(running, lines, true).cost == ChangeCost::Reopen);

  // La carte ne se choisit qu'au lancement : « Appliquer » relance le lecteur sur la vidéo, et le dit.
  PlaySettings card = running;
  card.gpu = "Une autre carte";
  CHECK(live_part(running, card, true).gpu == running.gpu);
  const Change restart = change_between(running, card, true);
  CHECK(restart.cost == ChangeCost::Restart);
  CHECK_FALSE(restart.reason.empty());

  // Sans interpolation, rien à recharger : les deux réglages fusionnés passent en direct.
  PlaySettings fused = running;
  fused.rife_fused = false;
  fused.drba_fused = false;
  const PlaySettings applied = live_part(running, fused, true);
  CHECK_FALSE(applied.rife_fused);
  CHECK_FALSE(applied.drba_fused);
  CHECK(change_between(applied, fused, true).cost != ChangeCost::Reopen);

  // Avec RIFE, le changer rouvre la lecture et le dit.
  running.rife_factor = 3;
  PlaySettings whole = running;
  whole.rife_fused = false;
  CHECK(change_between(running, whole, true).cost == ChangeCost::Reopen);
}

// L'estimation du mouvement en 720p change la taille où RIFE mesure le mouvement : « Appliquer » rouvre la
// lecture et le dit (elle n'apparaissait pas, le réglage se perdait).
TEST_CASE("Réglages du menu : le mouvement estimé en 720p rouvre la lecture",
          "[app][settings][motion_720p]") {
  PlaySettings running;
  running.rife_factor = 3;
  running.rife_auto = false;
  PlaySettings wanted = running;
  wanted.motion_720p = !running.motion_720p;
  const Change change = change_between(running, wanted, true);
  CHECK(change.cost == ChangeCost::Reopen);
  CHECK_FALSE(change.reason.empty());
}

TEST_CASE("Réglages du menu : les panoramiques stables rechargent aussi DistilDRBA", "[app][settings]") {
  PlaySettings running;
  running.motion_engine = MotionEngine::DistilDrba;
  running.rife_factor = 3;
  PlaySettings wanted = running;
  wanted.pan_lock = true;
  const PlaySettings live = live_part(running, wanted, true);
  CHECK_FALSE(live.pan_lock);
  CHECK(change_between(live, wanted, true).cost == ChangeCost::Reopen);
  wanted = running;
  wanted.motion_720p = true;
  CHECK(change_between(running, wanted, true).cost == ChangeCost::Reopen);
}

// A22-05 : `--rife` coupe le mode auto pour la lecture ; play.toml garde le mode auto du fichier.
TEST_CASE("Accueil : ×2 fixe choisi à la place de l'Auto ×3, RIFE non chargé, est appliqué",
          "[app][settings]") {
  const PlaySettings running;  // play.toml par défaut : Auto, ×3
  PlaySettings draft = running;
  draft.rife_auto = false;
  draft.rife_factor = 2;
  const PlaySettings live = live_part(running, draft, false);
  CHECK(live.rife_factor == 2);
  CHECK_FALSE(live.rife_auto);
  CHECK(change_between(live, draft, false).cost == ChangeCost::None);  // rien ne reste en attente
  // De rien à ×2 sans moteur : le chargement reste annoncé, le multiplicateur n'est pas posé en direct.
  PlaySettings off = running;
  off.rife_factor = 0;
  PlaySettings on = off;
  on.rife_factor = 2;
  CHECK(live_part(off, on, false).rife_factor == 0);
  CHECK(change_between(off, on, false).cost == ChangeCost::Reopen);
}

TEST_CASE("L'option --rife n'enregistre pas la coupure du mode auto", "[app][settings]") {
  PlaySettings from_file;
  from_file.rife_auto = true;
  from_file.rife_factor = 4;
  PlayOptions options;
  options.rife_factor = 3;
  options.rife_factor_den = 1;
  options.given.push_back("--rife");
  const PlaySettings started = settings_for(from_file, options);
  REQUIRE_FALSE(started.rife_auto);
  const PlaySettings saved = settings_to_save(started, from_file, started, options);
  CHECK(saved.rife_auto);
  CHECK(saved.rife_factor == 4);
}

}  // namespace kirari::app::play

namespace kirari::app::play {
namespace {

// A22-15 : chaque réglage que le menu change ressort de live_part (appliqué, donc enregistré) ou de
// change_between (« Appliquer » le rouvre) ; aucun ne se perd à la fermeture du panneau. Les exceptions sont
// dites : ce que le menu ne change pas lui-même.
TEST_CASE("Chaque réglage du menu est appliqué ou annoncé", "[app][settings]") {
  PlaySettings base;
  base.rife_factor = 3;
  base.rife_auto = false;
  using Mutation = void (*)(PlaySettings&);
  const std::vector<std::pair<std::string_view, Mutation>> changes{
      {"preset", [](PlaySettings& s) { s.preset = Preset::Custom; }},
      {"upscale", [](PlaySettings& s) { s.upscale = false; }},
      {"restore_lines", [](PlaySettings& s) { s.restore_lines = false; }},
      {"model", [](PlaySettings& s) { s.model = "autre.onnx"; }},
      {"work_height", [](PlaySettings& s) { s.work_height = 540; }},
      {"downscale", [](PlaySettings& s) { s.downscale = Downscale::Spline36; }},
      {"rife_model", [](PlaySettings& s) { s.rife_model = "autre.onnx"; }},
      {"motion_engine", [](PlaySettings& s) { s.motion_engine = MotionEngine::DistilDrba; }},
      {"keep_poses", [](PlaySettings& s) { s.keep_poses = !s.keep_poses; }},
      {"smooth_drawings", [](PlaySettings& s) { s.smooth_drawings = !s.smooth_drawings; }},
      {"cubic_warp", [](PlaySettings& s) { s.cubic_warp = !s.cubic_warp; }},
      {"motion_720p", [](PlaySettings& s) { s.motion_720p = !s.motion_720p; }},
      {"pan_lock", [](PlaySettings& s) { s.pan_lock = !s.pan_lock; }},
      {"auto_off", [](PlaySettings& s) { s.auto_off = !s.auto_off; }},
      {"pair_scale", [](PlaySettings& s) { s.pair_scale = !s.pair_scale; }},
      {"strong_middle", [](PlaySettings& s) { s.strong_middle = !s.strong_middle; }},
      {"span_precision", [](PlaySettings& s) { s.span_precision = PrecisionTier::Quality; }},
      {"final_scaler", [](PlaySettings& s) { s.final_scaler = FinalScaler::EwaLanczos; }},
      {"deband", [](PlaySettings& s) { s.deband = !s.deband; }},
      {"sharpness", [](PlaySettings& s) { s.sharpness = 40; }},
      {"grain", [](PlaySettings& s) { s.grain = 40; }},
      {"gpu", [](PlaySettings& s) { s.gpu = "Une carte"; }},
      {"fast_precision", [](PlaySettings& s) { s.fast_precision = !s.fast_precision; }},
      {"language", [](PlaySettings& s) { s.language = "fr"; }},
      {"ui_scale", [](PlaySettings& s) { s.ui_scale = 150; }},
      {"accent", [](PlaySettings& s) { s.accent = AccentColor::Violet; }},
      {"system_hdr", [](PlaySettings& s) { s.system_hdr = !s.system_hdr; }},
      {"reduce_motion", [](PlaySettings& s) { s.reduce_motion = !s.reduce_motion; }},
      {"audio_delay_ms", [](PlaySettings& s) { s.audio_delay_ms = 80; }},
      {"audio_device", [](PlaySettings& s) { s.audio_device = "casque"; }},
      {"display_sync", [](PlaySettings& s) { s.display_sync = !s.display_sync; }},
      {"video_latency_ms", [](PlaySettings& s) { s.video_latency_ms = 30; }},
      {"volume", [](PlaySettings& s) { s.volume = 0.5F; }},
      {"subtitle_scale", [](PlaySettings& s) { s.subtitle_scale = 1.5F; }},
      {"subtitle_delay_ms", [](PlaySettings& s) { s.subtitle_delay_ms = 200; }},
      {"grade", [](PlaySettings& s) { s.grade = !s.grade; }},
      {"look_contrast", [](PlaySettings& s) { s.look_contrast = 20; }},
      {"flash_guard", [](PlaySettings& s) { s.flash_guard = !s.flash_guard; }},
      {"emitters", [](PlaySettings& s) { s.grade_values.emitters = !s.grade_values.emitters; }},
      {"white_level", [](PlaySettings& s) { s.white_level = 85; }},
      {"hdr_mode", [](PlaySettings& s) { s.hdr_mode = HdrMode::Off; }},
      {"stats.fps", [](PlaySettings& s) { s.stats.fps = !s.stats.fps; }},
      {"oled_care", [](PlaySettings& s) { s.oled_care = !s.oled_care; }},
      {"autoplay_next", [](PlaySettings& s) { s.autoplay_next = !s.autoplay_next; }},
      {"seek_previews", [](PlaySettings& s) { s.seek_previews = !s.seek_previews; }},
      {"remaining_time", [](PlaySettings& s) { s.remaining_time = !s.remaining_time; }},
      {"skip_button", [](PlaySettings& s) { s.skip_button = !s.skip_button; }},
      {"auto_skip", [](PlaySettings& s) { s.auto_skip = !s.auto_skip; }},
      {"auto_skip_delay", [](PlaySettings& s) { s.auto_skip_delay_s = 7; }},
      {"screenshot_dir", [](PlaySettings& s) { s.screenshot_dir = "/srv/captures"; }},
      {"online_themes", [](PlaySettings& s) { s.online_themes = !s.online_themes; }},
      {"animethemes", [](PlaySettings& s) { s.animethemes = !s.animethemes; }},
      {"discord", [](PlaySettings& s) { s.discord = !s.discord; }},
      {"anilist_list", [](PlaySettings& s) { s.anilist_list = !s.anilist_list; }},
      {"mal_list", [](PlaySettings& s) { s.mal_list = !s.mal_list; }},
      {"update_mode", [](PlaySettings& s) { s.update_mode = UpdateMode::Never; }},
  };
  for (const auto& [name, change] : changes) {
    CAPTURE(name);
    PlaySettings wanted = base;
    change(wanted);
    REQUIRE(wanted != base);
    const bool applied = live_part(base, wanted, true) != base;
    const ChangeCost cost = change_between(base, wanted, true).cost;
    const bool announced = cost == ChangeCost::Reopen || cost == ChangeCost::Restart;
    CHECK((applied || announced));
  }
  // Sans interpolation, rien à recharger : les réglages fusionnés passent en direct.
  PlaySettings off = base;
  off.rife_factor = 0;
  PlaySettings off_wanted = off;
  off_wanted.drba_fused = false;
  CHECK(live_part(off, off_wanted, false) != off);
}

// Un réglage d'un étage éteint ne recharge rien : il doit passer en direct au lieu d'être perdu (C2-03).
TEST_CASE(
    "Réglages d'un étage éteint : les traits naturels, la taille de la stabilisation, DistilDRBA fusionné",
    "[app][settings]") {
  PlaySettings base;
  base.rife_factor = 3;
  base.rife_auto = false;
  base.temporal_fix = TemporalFix::Off;
  const auto kept = [](const PlaySettings& running, const PlaySettings& wanted) {
    const ChangeCost cost = change_between(running, wanted, true).cost;
    CHECK(cost != ChangeCost::Reopen);
    CHECK(cost != ChangeCost::Restart);
    CHECK(live_part(running, wanted, true) == wanted);
  };
  PlaySettings no_upscale = base;
  no_upscale.upscale = false;
  PlaySettings lines = no_upscale;
  lines.natural_lines = !lines.natural_lines;
  kept(no_upscale, lines);
  PlaySettings full = base;
  full.temporal_fix_full = !full.temporal_fix_full;
  kept(base, full);
  PlaySettings rife = base;
  rife.motion_engine = MotionEngine::Rife;
  PlaySettings drba = rife;
  drba.drba_fused = !drba.drba_fused;
  kept(rife, drba);
}

// « Lisser les dessins tenus » : recharge la chaîne avec RIFE (l'étage lit cinq images en avance), passe en
// direct sans interpolation, l'emporte sur les poses gardées, et --smooth-drawings ne s'enregistre pas.
TEST_CASE("Réglages : « Lisser les dessins tenus » rouvre la lecture, l'option de séance ne s'écrit pas",
          "[app][settings][smooth]") {
  PlaySettings running;
  running.rife_factor = 3;
  running.smooth_drawings = false;
  PlaySettings smooth = running;
  smooth.smooth_drawings = true;
  const Change change = change_between(running, smooth, true);
  CHECK(change.cost == ChangeCost::Reopen);
  CHECK(change.reason.find("held drawings are smoothed") != std::string::npos);
  // La chaîne ouverte a chargé le Smooth : la rouvrir pour le garder ne sert à rien.
  OpenedChain opened;
  opened.rife_loaded = true;
  opened.loaded = loaded_by(smooth);
  opened.shape = chain_shape(smooth, opened);
  CHECK(change_between(smooth, smooth, true, &opened).cost != ChangeCost::Reopen);

  PlaySettings off = running;
  off.rife_factor = 0;
  PlaySettings off_smooth = off;
  off.smooth_drawings = false;
  off_smooth.smooth_drawings = true;
  CHECK(live_part(off, off_smooth, true).smooth_drawings);

  // Les poses gardées cèdent au Smooth, leur réglage reste tel quel.
  CHECK(poses_kept(running));
  CHECK_FALSE(poses_kept(smooth));
  CHECK(smooth.keep_poses);

  for (MotionEngine engine : {MotionEngine::DistilDrba, MotionEngine::Gmfss, MotionEngine::Apple}) {
    smooth.motion_engine = engine;
    CHECK(smooth.smooth_drawings);
    CHECK_FALSE(smooth_drawings_requested(smooth));
    CHECK(poses_kept(smooth));
  }

  PlaySettings from_file;
  from_file.smooth_drawings = false;
  PlayOptions options;
  options.smooth_drawings = true;
  const PlaySettings started = settings_for(from_file, options);
  CHECK(started.smooth_drawings);
  CHECK_FALSE(settings_to_save(started, from_file, started, options).smooth_drawings);
  // Sans l'option, le choix du fichier reste.
  from_file.smooth_drawings = true;
  CHECK(settings_to_save(started, from_file, started, PlayOptions{}).smooth_drawings);
}

TEST_CASE("--no-emitters coupe les éclats pour la lecture, sans écraser le réglage du fichier",
          "[app][settings]") {
  const PlaySettings from_file;  // les éclats sont activés par défaut
  PlayOptions options;
  options.no_emitters = true;
  const PlaySettings started = settings_for(from_file, options);
  CHECK_FALSE(started.grade_values.emitters);
  CHECK(settings_to_save(started, from_file, started, options).grade_values.emitters);
  // Le menu rallume les éclats pendant la lecture : ce choix s'enregistre.
  PlaySettings running = started;
  running.grade_values.emitters = true;
  CHECK(settings_to_save(running, from_file, started, options).grade_values.emitters);
  // Sans l'option, le réglage du menu s'enregistre tel quel.
  PlaySettings off = from_file;
  off.grade_values.emitters = false;
  CHECK_FALSE(settings_to_save(off, from_file, off, PlayOptions{}).grade_values.emitters);
}

TEST_CASE("Écriture refusée : save_settings le dit au lieu de se taire", "[app][settings]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-settings-refused";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  // Le « dossier » du fichier est un fichier : l'écriture ne peut pas aboutir.
  std::ofstream(dir / "pas-un-dossier") << "x";
  const auto written = save_settings(dir / "pas-un-dossier" / "play.toml", PlaySettings{});
  CHECK_FALSE(written);
  std::filesystem::remove_all(dir);
}

TEST_CASE("Un dossier de captures absurde est refusé à l'écriture (A22-09)", "[app][settings]") {
  PlaySettings s;
  s.screenshot_dir = std::string(kMaxFolderBytes + 1, 'x');
  CHECK_FALSE(validate(s));
  s.screenshot_dir = "/tmp/a\nb";
  CHECK_FALSE(validate(s));
  s.screenshot_dir = "/srv/captures";
  CHECK(validate(s));
}

// « Vitesse avant précision » : cochée par défaut et sans la clé ; décochée, elle s'écrit.
TEST_CASE("play.toml : « Vitesse avant précision », absente du fichier", "[app][settings]") {
  CHECK(PlaySettings{}.fast_precision);
  const auto old = parse_settings("version = 2\n[video]\ngpu = \"Une carte\"\n");
  REQUIRE(old);
  CHECK(old->fast_precision);
  PlaySettings strict;
  strict.fast_precision = false;
  const std::string text = format_settings(strict);
  CHECK(text.find("speed_before_precision = false") != std::string::npos);
  const auto reread = parse_settings(text);
  REQUIRE(reread);
  CHECK_FALSE(reread->fast_precision);
}

}  // namespace
}  // namespace kirari::app::play

namespace kirari::app::play {

// ADR 0018 : la queue native de DistilDRBA n'est plus un essai. Un play.toml v2 qui l'éteignait se relit sans
// refus, ses autres essais intacts.
TEST_CASE("play.toml v2 d'avant la sortie de TensorRT : drba_native_tail est ignoré", "[app][settings]") {
  const auto old =
      parse_settings("version = 2\n[experimental]\ndrba_native_tail = false\nsharp1_winograd = false\n");
  REQUIRE(old);
  CHECK_FALSE(old->experimental.sharp1_winograd);
  CHECK(format_settings(*old).find("drba_native_tail") == std::string::npos);
}

// Décision Q8 : l'instant des poses au flot n'est plus un secours. Un play.toml v2 qui l'éteignait se relit
// sans refus, ses autres essais intacts, et la clé ne se réécrit pas.
TEST_CASE("play.toml v2 d'avant la décision Q8 : pose_field est ignoré", "[app][settings]") {
  const auto old =
      parse_settings("version = 2\n[experimental]\npose_field = false\nsharp1_winograd = false\n");
  REQUIRE(old);
  CHECK_FALSE(old->experimental.sharp1_winograd);
  CHECK(format_settings(*old).find("pose_field") == std::string::npos);
}

TEST_CASE("play.toml : le verdict des noyaux CUDA, allumé par défaut, se garde éteint", "[app][settings]") {
  const auto fresh = parse_settings("version = 2\n");
  REQUIRE(fresh);
  CHECK(fresh->kernel_check);
  const auto off = parse_settings("version = 2\n[video]\nkernel_check = false\n");
  REQUIRE(off);
  CHECK_FALSE(off->kernel_check);
  const auto again = parse_settings(format_settings(*off));
  REQUIRE(again);
  CHECK_FALSE(again->kernel_check);
}

TEST_CASE("Sans vidéo ouverte, l'agrandissement et l'interpolation passent sans recharger ni relancer",
          "[app][settings]") {
  PlaySettings running;
  running.upscale = false;
  running.rife_factor = 1;
  running.temporal_fix = TemporalFix::Off;
  PlaySettings wanted = running;
  wanted.upscale = true;
  wanted.rife_factor = 2;
  wanted.temporal_fix = TemporalFix::Light;
  REQUIRE(change_between(running, wanted, false).cost == ChangeCost::Reopen);
  const PlaySettings idle = idle_part(running, wanted);
  CHECK(idle == wanted);
  CHECK(change_between(idle, wanted, false).cost == ChangeCost::None);
  // La carte graphique, elle, ne change qu'au lancement suivant, vidéo ou pas.
  wanted.gpu = "autre carte";
  CHECK(change_between(idle_part(running, wanted), wanted, false).cost == ChangeCost::Restart);
}

}  // namespace kirari::app::play
