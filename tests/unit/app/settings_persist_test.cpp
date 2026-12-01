// play.toml ne perd rien : une écriture refusée se rattrape à la suivante (A22-02), un retour à une
// version plus ancienne garde les valeurs et les clés de la plus récente (A36-01, A22-06).
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "app/play/chain/run/chain.h"
#include "app/play/settings/invalid_copies.h"
#include "app/play/settings/settings.h"

namespace kirari::app::play {
namespace {

std::string read_text(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);  // refermé avant remove : Windows refuse un fichier ouvert
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void write_text(const std::filesystem::path& path, const std::string& text) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << text;
}

TEST_CASE("play.toml : les anciens mélanges ne reviennent pas après un nouveau choix",
          "[app][settings][gmfss][retired_persist]") {
  for (const auto engine : {MotionEngine::Rife, MotionEngine::Gmfss}) {
    CAPTURE(engine);
    const auto path =
        std::filesystem::temp_directory_path() /
        (engine == MotionEngine::Rife ? "kirari-retired-rife-mix.toml" : "kirari-retired-union-mix.toml");
    write_text(path,
               std::format("future_option = 7\n[interpolation]\nengine = \"{}\"\n"
                           "model = \"rife_v4.25.onnx\"\ngmfss_middle = true\ngmfss_motion = 15\n"
                           "gmfss_compose = true\ngmfss_every_instant = false\ngmfss_light = true\n"
                           "gmfss_key_floor = 0\ngmfss_half_flow = false\nfuture_interpolation = true\n",
                           name(engine)));
    auto settings = load_settings(path);
    REQUIRE(settings);
    CHECK(settings->motion_engine == engine);
    settings->motion_engine = MotionEngine::Rife;
    settings->rife_model = kRife422LiteFile;
    REQUIRE(save_settings(path, *settings));
    const auto saved = read_text(path);
    for (const std::string_view key : {"gmfss_middle", "gmfss_motion", "gmfss_compose", "gmfss_every_instant",
                                       "gmfss_light", "gmfss_key_floor"}) {
      CAPTURE(key);
      CHECK_FALSE(saved.contains(key));
    }
    CHECK(saved.contains("future_option = 7"));
    CHECK(saved.contains("future_interpolation = true"));
    CHECK(saved.contains("gmfss_half_flow = false"));
    const auto back = load_settings(path);
    REQUIRE(back);
    CHECK(back->motion_engine == MotionEngine::Rife);
    CHECK(back->rife_model == kRife422LiteFile);
    std::filesystem::remove(path);
  }
}

TEST_CASE("play.toml : une écriture refusée est reportée par la suivante (A22-02)", "[app][settings]") {
  const std::filesystem::path path = std::filesystem::temp_directory_path() / "kirari-play-refused.toml";
  std::filesystem::remove_all(path);
  REQUIRE(save_settings(path, PlaySettings{}));
  const std::string on_disk = read_text(path);
  auto settings = load_settings(path);
  REQUIRE(settings);
  // Un dossier non vide à la place du fichier : le renommage échoue, même pour root (antivirus qui
  // tient le fichier sous Windows).
  std::filesystem::remove(path);
  std::filesystem::create_directories(path / "plein");
  settings->sharpness = 40;
  CHECK_FALSE(save_settings(path, *settings));
  std::filesystem::remove_all(path);
  write_text(path, on_disk);
  // Un autre réglage ensuite : l'écriture réussit, la netteté y est aussi.
  settings->volume = 0.5F;
  REQUIRE(save_settings(path, *settings));
  const auto reread = load_settings(path);
  REQUIRE(reread);
  CHECK(reread->sharpness == 40);
  CHECK(reread->volume == 0.5F);
  std::filesystem::remove(path);
}

TEST_CASE("play.toml : une valeur inconnue d'une version récente reste, et ses clés aussi (A36-01)",
          "[app][settings]") {
  const std::filesystem::path path = std::filesystem::temp_directory_path() / "kirari-play-newer.toml";
  write_text(path,
             "version = 2\nfuture_option = 7\n[image]\nupscale = false\nsharpen_lines = true\n"
             "[interpolation]\nengine = \"rife425_fused\"\n");
  auto loaded = load_settings(path);
  REQUIRE(loaded);
  CHECK(loaded->motion_engine == MotionEngine::Rife);  // le défaut, pour cette version
  CHECK_FALSE(loaded->upscale);
  loaded->volume = 0.5F;  // le premier réglage touché réécrit le fichier
  REQUIRE(save_settings(path, *loaded));
  const std::string text = read_text(path);
  CHECK(text.contains("future_option = 7"));
  CHECK(text.contains("sharpen_lines = true"));
  CHECK(text.contains("engine = 'rife425_fused'"));
  CHECK(text.contains("version = 2"));
  auto reread = load_settings(path);
  REQUIRE(reread);
  CHECK(*reread == *loaded);
  // Changée ici, la valeur de cette version l'emporte.
  reread->motion_engine = MotionEngine::DistilDrba;
  REQUIRE(save_settings(path, *reread));
  const std::string changed = read_text(path);
  CHECK_FALSE(changed.contains("rife425_fused"));
  CHECK(changed.contains("future_option = 7"));
  const auto last = load_settings(path);
  REQUIRE(last);
  CHECK(last->motion_engine == MotionEngine::DistilDrba);
  std::filesystem::remove(path);
}

// B22-02 : un play.toml qui ne se lit pas n'est ni pris pour absent ni remplacé par les défauts de la séance.
// Un play.toml d'avant « Lisser les dessins tenus » se lit, l'option éteinte ; allumée, elle se relit.
TEST_CASE("play.toml : « Lisser les dessins tenus », absent d'un ancien fichier, s'enregistre",
          "[app][settings][smooth]") {
  const std::filesystem::path path = std::filesystem::temp_directory_path() / "kirari-play-smooth.toml";
  REQUIRE(save_settings(path, PlaySettings{}));
  std::string text = read_text(path);
  const std::size_t line = text.find("smooth_drawings = false\n");
  REQUIRE(line != std::string::npos);
  text.erase(line, std::string("smooth_drawings = false\n").size());
  write_text(path, text);
  auto old = load_settings(path);
  REQUIRE(old);
  CHECK_FALSE(old->smooth_drawings);  // absent : le défaut, éteint
  CHECK(old->keep_poses);
  old->smooth_drawings = true;
  REQUIRE(save_settings(path, *old));
  CHECK(read_text(path).find("smooth_drawings = true") != std::string::npos);
  const auto reread = load_settings(path);
  REQUIRE(reread);
  CHECK(reread->smooth_drawings);
  std::filesystem::remove(path);
}

// Un play.toml d'avant le warp de Catmull-Rom se lit, l'option au défaut (allumée) ; éteinte, elle se relit.
TEST_CASE("play.toml : le warp de Catmull-Rom, absent d'un ancien fichier, s'enregistre",
          "[app][settings][cubic]") {
  const std::filesystem::path path = std::filesystem::temp_directory_path() / "kirari-play-cubic.toml";
  REQUIRE(save_settings(path, PlaySettings{}));
  std::string text = read_text(path);
  const std::size_t line = text.find("cubic_warp = true\n");
  REQUIRE(line != std::string::npos);
  text.erase(line, std::string("cubic_warp = true\n").size());
  write_text(path, text);
  auto old = load_settings(path);
  REQUIRE(old);
  CHECK(old->cubic_warp);
  old->cubic_warp = false;
  REQUIRE(save_settings(path, *old));
  const auto reread = load_settings(path);
  REQUIRE(reread);
  CHECK_FALSE(reread->cubic_warp);
  std::filesystem::remove(path);
}

// Un play.toml d'avant l'échelle par paire se lit, l'option éteinte ; allumée, elle se relit.
TEST_CASE("play.toml : l'échelle par paire, absente d'un ancien fichier, s'enregistre",
          "[app][settings][pair_scale]") {
  const std::filesystem::path path = std::filesystem::temp_directory_path() / "kirari-play-pair-scale.toml";
  REQUIRE(save_settings(path, PlaySettings{}));
  std::string text = read_text(path);
  const std::size_t line = text.find("pair_scale = false\n");
  REQUIRE(line != std::string::npos);
  text.erase(line, std::string("pair_scale = false\n").size());
  write_text(path, text);
  auto old = load_settings(path);
  REQUIRE(old);
  CHECK_FALSE(old->pair_scale);
  old->pair_scale = true;
  REQUIRE(save_settings(path, *old));
  const auto reread = load_settings(path);
  REQUIRE(reread);
  CHECK(reread->pair_scale);
  std::filesystem::remove(path);
}

// Un play.toml d'avant « moins de passes RIFE sur les mouvements rapides » se lit, l'option éteinte ;
// allumée, elle se relit.
TEST_CASE("play.toml : moins de passes sur les paires fortes, absent d'un ancien fichier, s'enregistre",
          "[app][settings][strong_middle]") {
  const std::filesystem::path path =
      std::filesystem::temp_directory_path() / "kirari-play-strong-middle.toml";
  REQUIRE(save_settings(path, PlaySettings{}));
  std::string text = read_text(path);
  const std::size_t line = text.find("strong_middle = false\n");
  REQUIRE(line != std::string::npos);
  text.erase(line, std::string("strong_middle = false\n").size());
  write_text(path, text);
  auto old = load_settings(path);
  REQUIRE(old);
  CHECK_FALSE(old->strong_middle);
  old->strong_middle = true;
  REQUIRE(save_settings(path, *old));
  const auto reread = load_settings(path);
  REQUIRE(reread);
  CHECK(reread->strong_middle);
  std::filesystem::remove(path);
}

// Un play.toml d'avant le choix de la cadence de l'Instantané se lit : Stable ; Maximale se relit.
TEST_CASE("play.toml : la cadence de l'Instantané, absente d'un ancien fichier, s'enregistre",
          "[app][settings][pacing]") {
  const std::filesystem::path path = std::filesystem::temp_directory_path() / "kirari-play-pacing.toml";
  REQUIRE(save_settings(path, PlaySettings{}));
  std::string text = read_text(path);
  const std::size_t line = text.find("steady_pacing = true\n");
  REQUIRE(line != std::string::npos);
  text.erase(line, std::string("steady_pacing = true\n").size());
  write_text(path, text);
  auto old = load_settings(path);
  REQUIRE(old);
  CHECK(old->steady_pacing);
  old->steady_pacing = false;
  REQUIRE(save_settings(path, *old));
  const auto reread = load_settings(path);
  REQUIRE(reread);
  CHECK_FALSE(reread->steady_pacing);
  std::filesystem::remove(path);
}

// Un play.toml d'avant le choix de la taille du mouvement se lit : le flot à la taille de travail ; le 720p
// coché se relit.
TEST_CASE("play.toml : mouvement estimé en 720p, absent d'un ancien fichier, s'enregistre",
          "[app][settings][motion_720p]") {
  const std::filesystem::path path = std::filesystem::temp_directory_path() / "kirari-play-motion-720p.toml";
  REQUIRE(save_settings(path, PlaySettings{}));
  std::string text = read_text(path);
  const std::size_t line = text.find("motion_720p = false\n");
  REQUIRE(line != std::string::npos);
  text.erase(line, std::string("motion_720p = false\n").size());
  write_text(path, text);
  auto old = load_settings(path);
  REQUIRE(old);
  CHECK_FALSE(old->motion_720p);
  CHECK_FALSE(rife_motion_reduced(WorkSize{1920, 1080}, old->motion_720p));
  old->motion_720p = true;
  REQUIRE(save_settings(path, *old));
  const auto reread = load_settings(path);
  REQUIRE(reread);
  CHECK(reread->motion_720p);
  CHECK(rife_motion_reduced(WorkSize{1920, 1080}, reread->motion_720p));
  CHECK_FALSE(rife_motion_reduced(WorkSize{1280, 720}, reread->motion_720p));
  std::filesystem::remove(path);
}

TEST_CASE("play.toml illisible : refusé à la lecture, jamais écrasé ensuite (B22-02)", "[app][settings]") {
  const std::filesystem::path dir = std::filesystem::temp_directory_path() / "kirari-play-unreadable";
  std::filesystem::remove_all(dir);
  // Un dossier à la place du fichier : sous Linux il s'ouvre et se lit vide, un « absent » trompeur.
  const std::filesystem::path path = dir / "play.toml";
  std::filesystem::create_directories(path);
  const auto loaded = load_settings(path);
  REQUIRE_FALSE(loaded);
  CHECK(loaded.error().code == RefusalCode::FileUnreadable);
  PlaySettings changed;
  changed.volume = 0.5F;
  CHECK_FALSE(save_settings(path, changed));
  CHECK(std::filesystem::is_directory(path));  // rien n'a été remplacé
  std::filesystem::remove_all(dir);
}

TEST_CASE("C36-01 : play.toml illisible au lancement puis libéré, les changements de la séance s'écrivent",
          "[app][settings]") {
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() / "kirari-play-unreadable-then-free";
  std::filesystem::remove_all(dir);
  const std::filesystem::path path = dir / "play.toml";
  std::filesystem::create_directories(path);  // tenu par un antivirus au lancement
  REQUIRE_FALSE(load_settings(path));
  // Libéré une seconde plus tard : le fichier d'avant, avec ses choix à lui.
  std::filesystem::remove_all(path);
  PlaySettings before_launch;
  before_launch.smooth_motion = !PlaySettings{}.smooth_motion;
  REQUIRE(save_settings(dir / "autre.toml", before_launch));
  std::filesystem::rename(dir / "autre.toml", path);
  // La séance, partie des défauts, change le volume : écrit (avant : « illisible au lancement » sans fin).
  PlaySettings session;
  session.volume = 0.5F;
  REQUIRE(save_settings(path, session));
  const auto reread = load_settings(path);
  REQUIRE(reread);
  CHECK(reread->volume == 0.5F);
  // Ce que la séance n'a pas changé reste celui du fichier.
  CHECK(reread->smooth_motion == before_launch.smooth_motion);
  std::filesystem::remove_all(dir);
}

TEST_CASE("C30-03 : une écriture différée plus ancienne n'écrase pas l'écriture directe qui la suit",
          "[app][settings]") {
  const std::filesystem::path dir = std::filesystem::temp_directory_path() / "kirari-play-order";
  std::filesystem::remove_all(dir);
  const std::filesystem::path path = dir / "play.toml";
  PlaySettings older;
  older.volume = 0.25F;
  const std::uint64_t posted = settings_ticket();  // l'écriture postée au fil, en retard
  PlaySettings newer;
  newer.volume = 0.75F;
  REQUIRE(save_settings(path, newer));          // le thread principal écrit tout de suite
  REQUIRE(save_settings(path, older, posted));  // puis le fil finit : sautée
  const auto reread = load_settings(path);
  REQUIRE(reread);
  CHECK(reread->volume == 0.75F);
  std::filesystem::remove_all(dir);
}

// C22-01 : un verrou passager à la relecture (antivirus) ne ferme pas les écritures jusqu'à la sortie.
TEST_CASE("play.toml : un verrou passager à la relecture n'interdit pas les écritures suivantes (C22-01)",
          "[app][settings]") {
  const std::filesystem::path dir = std::filesystem::temp_directory_path() / "kirari-play-transient";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path path = dir / "play.toml";
  REQUIRE(save_settings(path, PlaySettings{}));
  // Le fichier devient illisible un instant (un dossier à sa place), la relecture échoue...
  std::filesystem::rename(path, dir / "play.toml.bak");
  std::filesystem::create_directories(path);
  REQUIRE_FALSE(load_settings(path));
  // ...le refus tient tant que le fichier est illisible...
  PlaySettings changed;
  changed.volume = 0.5F;
  CHECK_FALSE(save_settings(path, changed));
  // ...puis le fichier redevient lisible : la lecture suivante lève le refus.
  std::filesystem::remove_all(path);
  std::filesystem::rename(dir / "play.toml.bak", path);
  REQUIRE(load_settings(path));
  CHECK(save_settings(path, changed));
  const auto reread = load_settings(path);
  REQUIRE(reread);
  CHECK(reread->volume == 0.5F);
  std::filesystem::remove_all(dir);
}

// C22-01 : sans nouvelle lecture, l'écriture elle-même relit le fichier avant de refuser.
TEST_CASE("play.toml : l'écriture relit un fichier redevenu lisible avant de refuser (C22-01)",
          "[app][settings]") {
  const std::filesystem::path dir = std::filesystem::temp_directory_path() / "kirari-play-transient-save";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path path = dir / "play.toml";
  REQUIRE(save_settings(path, PlaySettings{}));
  std::filesystem::rename(path, dir / "play.toml.bak");
  std::filesystem::create_directories(path);
  REQUIRE_FALSE(load_settings(path));
  std::filesystem::remove_all(path);
  std::filesystem::rename(dir / "play.toml.bak", path);
  PlaySettings changed;
  changed.volume = 0.25F;
  CHECK(save_settings(path, changed));
  std::filesystem::remove_all(dir);
}

// B22-04 : un TOML invalide, édité à la main pendant la lecture, est gardé en copie avant d'être remplacé.
TEST_CASE("play.toml invalide : une copie est gardée avant la réécriture (B22-04)", "[app][settings]") {
  const std::filesystem::path dir = std::filesystem::temp_directory_path() / "kirari-play-invalid-copy";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path path = dir / "play.toml";
  const std::string broken = "version = 1\n[image\nwork_height = 540\n";
  write_text(path, broken);
  PlaySettings changed;
  changed.volume = 0.5F;
  REQUIRE(save_settings(path, changed));
  int copies = 0;
  for (const auto& entry : std::filesystem::directory_iterator(dir)) {
    if (entry.path().filename().string().starts_with("play.toml.invalide-")) {
      ++copies;
      CHECK(read_text(entry.path()) == broken);
    }
  }
  CHECK(copies == 1);
  const auto reread = load_settings(path);
  REQUIRE(reread);
  CHECK(reread->volume == 0.5F);
  std::filesystem::remove_all(dir);
}

// C22-06 : un play.toml invalide dont l'écriture échoue sans cesse ne multiplie pas les copies.
TEST_CASE("play.toml invalide : une copie identique déjà gardée suffit, six au plus (C22-06)",
          "[app][settings]") {
  const std::filesystem::path dir = std::filesystem::temp_directory_path() / "kirari-play-copies";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path path = dir / "play.toml";
  const auto count = [&] {
    int copies = 0;
    for (const auto& entry : std::filesystem::directory_iterator(dir))
      if (entry.path().filename().string().starts_with("play.toml.invalide-")) ++copies;
    return copies;
  };
  PlaySettings changed;
  changed.volume = 0.5F;
  // Le même contenu invalide, trois fois de suite (l'écriture suivante le remet à l'identique) : une copie.
  for (int round = 0; round < 3; ++round) {
    write_text(path, "version = 1\n[image\nwork_height = 540\n");
    REQUIRE(save_settings(path, changed));
  }
  CHECK(count() == 1);
  // Des contenus invalides différents : les plus anciennes copies partent, cinq restent.
  for (int round = 0; round < 6; ++round) {
    write_text(path, std::format("version = 1\n[image\nwork_height = {}\n", 100 + round));
    REQUIRE(save_settings(path, changed));
    std::this_thread::sleep_for(std::chrono::milliseconds(1050));  // l'horodatage est à la seconde
  }
  CHECK(count() == 5);
  std::filesystem::remove_all(dir);
}

// C22-07 : un fichier qui n'est pas un fichier de réglages (plus d'un Mo) est refusé, nommé, jamais écrasé.
TEST_CASE("play.toml : plus d'un Mo est refusé, et le fichier n'est pas écrasé (C22-07)", "[app][settings]") {
  const std::filesystem::path dir = std::filesystem::temp_directory_path() / "kirari-play-huge";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path path = dir / "play.toml";
  write_text(path, "version = 1\n" + std::string(std::size_t{1} << 21, '#') + "\n");
  const auto loaded = load_settings(path);
  REQUIRE_FALSE(loaded);
  CHECK(loaded.error().code == RefusalCode::FileUnreadable);
  PlaySettings changed;
  changed.volume = 0.5F;
  CHECK_FALSE(save_settings(path, changed));
  CHECK(std::filesystem::file_size(path) > (std::uintmax_t{1} << 20));
  std::filesystem::remove_all(dir);
}

// C22-03 : settings.toml se relit comme play.toml ; un dossier à sa place reste refusé.
TEST_CASE("settings.toml : lu par la boucle de réessais, absent = défauts (C22-03)", "[app][settings]") {
  const std::filesystem::path dir = std::filesystem::temp_directory_path() / "kirari-engine-settings";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const auto absent = load_engine_settings(dir / "settings.toml");
  REQUIRE(absent);
  CHECK_FALSE(absent->first_run_done);
  std::filesystem::create_directories(dir / "blocked.toml");
  const auto refused = load_engine_settings(dir / "blocked.toml");
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == RefusalCode::FileUnreadable);
  std::filesystem::remove_all(dir);
}

TEST_CASE("une valeur fautive n'invalide que sa clé", "[settings][lenient]") {
  const std::string text =
      "version = 1\n[image]\nupscale = false\nwork_height = 99999\n[audio]\nvolume = "
      "0.5\n[sync]\nvideo_latency_ms = "
      "\"oups\"\n";
  CHECK_FALSE(parse_settings(text).has_value());  // le mode strict refuse tout le fichier
  std::vector<std::string> dropped;
  const auto lenient = parse_settings_lenient(text, &dropped);
  if (!lenient) UNSCOPED_INFO(lenient.error().detail);
  REQUIRE(lenient.has_value());
  CHECK_FALSE(lenient->upscale);  // les autres clés restent en vigueur
  CHECK(lenient->volume == 0.5F);
  CHECK(lenient->work_height == PlaySettings{}.work_height);  // la clé fautive retombe au défaut
  CHECK(lenient->video_latency_ms == PlaySettings{}.video_latency_ms);
  CHECK(dropped.size() == 2);
  CHECK_FALSE(parse_settings_lenient("[image\nbroken").has_value());  // un TOML illisible reste refusé
}

TEST_CASE("un refus qui ne nomme pas sa clé n'efface pas le reste, grade compris", "[settings][lenient]") {
  // « languages.audio » ne nomme pas audio_1 : avant, tout le fichier était mis de côté.
  const std::string text =
      "version = 1\n[grade]\nenabled = true\nshadows = 0.42\narea_rtx = 0.31\n[languages]\naudio_1 = \"pas "
      "une "
      "langue !\"\n";
  std::vector<std::string> dropped;
  const auto lenient = parse_settings_lenient(text, &dropped);
  if (!lenient) UNSCOPED_INFO(lenient.error().detail);
  REQUIRE(lenient.has_value());
  CHECK(lenient->grade_values.area_rtx == 0.31);
  CHECK(lenient->grade_values.shadows == 0.42);
  CHECK(dropped.size() == 1);
}

// B22-05 et B22-06 : une valeur fautive est écartée seule, et dite ; une langue fautive ne prend pas les
// autres.
TEST_CASE("play.toml : valeurs écartées dites, langues écartées une à une (B22-05, B22-06)",
          "[app][settings]") {
  const std::filesystem::path dir = std::filesystem::temp_directory_path() / "kirari-play-ignored";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path path = dir / "play.toml";
  write_text(path,
             "version = 1\n[image]\nwork_height = 5000\n[hdr]\npeak = 300\n"
             "[languages]\naudio_1 = \"ja_JP\"\naudio_2 = \"fr_FR\"\nsubtitles_1 = \"fre\"\n");
  std::vector<std::string> ignored;
  const auto loaded = load_settings(path, &ignored);
  REQUIRE(loaded);
  CHECK(loaded->work_height == PlaySettings{}.work_height);
  CHECK(loaded->true_hdr_peak == 0);
  REQUIRE(loaded->language_presets.size() >= 2);
  CHECK(loaded->language_presets[0].subtitles == "fre");  // les sous-titres valides restent
  CHECK(loaded->language_presets[0].audio.empty());       // écartée : selon le fichier
  CHECK(loaded->language_presets[1].audio.empty());
  CHECK(ignored.size() == 4);
  const std::string note = ignored_values_note(ignored);
  CHECK(note.find("image.work_height") != std::string::npos);
  CHECK(note.find("languages.audio_2") != std::string::npos);
  CHECK(ignored_values_note({}).empty());
  std::filesystem::remove_all(dir);
}

// A08-04 : un raccourci de séance (Ctrl+G, Ctrl+I, Ctrl+0) n'entre pas dans play.toml, quelle que soit la
// réouverture (épisode suivant, fichier glissé, menu) : ce qu'elle écrit passe par with_kept_choices.
TEST_CASE("play.toml garde le grade et l'interpolation d'avant un raccourci de séance", "[app][settings]") {
  PlaySettings running;  // la chaîne en cours, raccourci Ctrl+0 appliqué
  running.grade = false;
  running.rife_factor = 0;
  const PlaySettings saved = with_kept_choices(KeptChoices{.grade = true, .rife = std::pair{2, 1}}, running);
  CHECK(saved.grade);
  CHECK(saved.rife_factor == 2);
  CHECK(saved.rife_factor_den == 1);
  const PlaySettings untouched = with_kept_choices(KeptChoices{}, running);
  CHECK(untouched == running);
}

TEST_CASE("play.toml : une édition à la main survit à la relecture du fil des mises à jour (B36-02)",
          "[app][settings]") {
  const std::filesystem::path path = std::filesystem::temp_directory_path() / "kirari-play-peek.toml";
  std::filesystem::remove_all(path);
  REQUIRE(save_settings(path, PlaySettings{}));
  auto ours = load_settings(path);  // le lecteur au lancement
  REQUIRE(ours);
  PlaySettings edited = *ours;  // Tatoub règle le volume à la main, lecteur ouvert
  edited.volume = 0.25F;
  write_text(path, format_settings(edited));
  const auto peeked = peek_settings(path);  // le fil des mises à jour, toutes les 30 minutes
  REQUIRE(peeked);
  CHECK(peeked->volume == edited.volume);
  ours->audio_delay_ms = 120;  // puis un changement dans le menu
  REQUIRE(save_settings(path, *ours));
  const auto merged = load_settings(path);
  REQUIRE(merged);
  CHECK(merged->audio_delay_ms == 120);
  CHECK(merged->volume == edited.volume);
  std::filesystem::remove(path);
}

}  // namespace
}  // namespace kirari::app::play

TEST_CASE("C36-10 : seules les trois dernières copies mises de côté restent", "[app][settings]") {
  const std::filesystem::path dir = std::filesystem::temp_directory_path() / "kirari-invalid-copies";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  for (const char* stamp :
       {"20260101-000000", "20260201-000000", "20260301-000000", "20260401-000000", "20260501-000000"})
    std::ofstream(dir / (std::string("play.toml.invalide-") + stamp)) << "x";
  std::ofstream(dir / "settings.toml.invalide-20250101-000000") << "x";  // un autre fichier : à lui
  kirari::app::play::prune_invalid_copies(dir / "play.toml");
  CHECK_FALSE(std::filesystem::exists(dir / "play.toml.invalide-20260101-000000"));
  CHECK_FALSE(std::filesystem::exists(dir / "play.toml.invalide-20260201-000000"));
  CHECK(std::filesystem::exists(dir / "play.toml.invalide-20260301-000000"));
  CHECK(std::filesystem::exists(dir / "play.toml.invalide-20260501-000000"));
  CHECK(std::filesystem::exists(dir / "settings.toml.invalide-20250101-000000"));
  std::filesystem::remove_all(dir);
}

namespace kirari::app::play {
namespace {

std::string text_of(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// Un play.toml d'avant la sortie HDR choisie et « Afficher les FPS » se lit : Auto et éteint ; changés, ils
// se relisent.
TEST_CASE("play.toml : la sortie HDR et les FPS, absents d'un ancien fichier, s'enregistrent",
          "[app][settings][hdr]") {
  const std::filesystem::path path = std::filesystem::temp_directory_path() / "kirari-play-hdr-mode.toml";
  REQUIRE(save_settings(path, PlaySettings{}));
  std::string text = text_of(path);
  const std::size_t at = text.find("output = ", text.find("[hdr]"));  // la sortie HDR, en tête de [hdr]
  REQUIRE(at != std::string::npos);
  text.erase(at, text.find('\n', at) + 1 - at);
  const std::size_t fps = text.find("fps = ");
  REQUIRE(fps != std::string::npos);
  text.erase(fps, text.find('\n', fps) + 1 - fps);
  {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << text;
  }
  auto old = load_settings(path);
  REQUIRE(old);
  CHECK(old->hdr_mode == HdrMode::Auto);
  CHECK_FALSE(old->stats.fps);
  old->hdr_mode = HdrMode::Off;
  old->stats.fps = true;
  REQUIRE(save_settings(path, *old));
  const auto reread = load_settings(path);
  REQUIRE(reread);
  CHECK(reread->hdr_mode == HdrMode::Off);
  CHECK(reread->stats.fps);
  std::filesystem::remove(path);
}

TEST_CASE("play.toml : la taille de l'interface s'enregistre, automatique dans un ancien fichier",
          "[app][settings]") {
  const std::filesystem::path path = std::filesystem::temp_directory_path() / "kirari-play-ui-scale.toml";
  std::filesystem::remove_all(path);
  write_text(path, "[interface]\nlanguage = \"fr\"\n");
  auto old = load_settings(path);
  REQUIRE(old);
  CHECK(old->ui_scale == 0);
  PlaySettings wanted = *old;
  wanted.ui_scale = 150;
  REQUIRE(save_settings(path, wanted));
  auto again = load_settings(path);
  REQUIRE(again);
  CHECK(again->ui_scale == 150);
  PlaySettings wrong;
  wrong.ui_scale = 90;
  CHECK_FALSE(validate(wrong));
  std::filesystem::remove(path);
}

TEST_CASE("play.toml : deux lancements, chacun ne réécrit que les clés qu'il a changées (P2.14)",
          "[app][settings]") {
  const std::filesystem::path path = std::filesystem::temp_directory_path() / "kirari-play-two.toml";
  std::filesystem::remove(path);
  REQUIRE(kirari::app::play::save_settings(path, kirari::app::play::PlaySettings{}));
  auto ours = kirari::app::play::load_settings(path);
  REQUIRE(ours);
  // L'autre lancement réécrit le fichier : le volume change.
  kirari::app::play::PlaySettings theirs = *ours;
  theirs.volume = 0.25F;
  {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << kirari::app::play::format_settings(theirs);
  }
  ours->audio_delay_ms = 120;
  REQUIRE(kirari::app::play::save_settings(path, *ours));
  const auto merged = kirari::app::play::load_settings(path);
  REQUIRE(merged);
  CHECK(merged->audio_delay_ms == 120);
  CHECK(merged->volume == Catch::Approx(0.25F));
  std::filesystem::remove(path);
}

}  // namespace
// Un play.toml d'avant l'instant des poses au flot se lit : activé ; false (le couper) se relit.
TEST_CASE("play.toml : l'instant des poses au flot, absent d'un ancien fichier, est activé",
          "[app][settings][pose_field]") {
  const std::filesystem::path path = std::filesystem::temp_directory_path() / "kirari-play-pose-field.toml";
  REQUIRE(save_settings(path, PlaySettings{}));
  std::string text = read_text(path);
  const std::size_t line = text.find("pose_field = true\n");
  REQUIRE(line != std::string::npos);
  text.erase(line, std::string("pose_field = true\n").size());
  write_text(path, text);
  auto old = load_settings(path);
  REQUIRE(old);
  CHECK(old->experimental.pose_field);
  old->experimental.pose_field = false;
  REQUIRE(save_settings(path, *old));
  const auto reread = load_settings(path);
  REQUIRE(reread);
  CHECK_FALSE(reread->experimental.pose_field);
  std::filesystem::remove(path);
}

}  // namespace kirari::app::play
