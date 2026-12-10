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

#include "../../support/scratch_dir.h"
#include "app/play/live/chain.h"
#include "app/play/settings/invalid_copies.h"
#include "app/play/settings/settings.h"

namespace kirari::app::play {
namespace {

std::string read_text(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);  // refermé avant remove : Windows refuse un fichier ouvert
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// Un play.toml de la version actuelle : sans « version », le fichier serait un ancien, mis de côté au
// chargement.
void write_text(const std::filesystem::path& path, const std::string& text) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << (text.contains("version =") ? text : "version = 2\n" + text);
}

TEST_CASE("play.toml d'avant la version 2 : mis de côté, pas supprimé", "[app][settings]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-play-v1";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path path = dir / "play.toml";
  {
    std::ofstream out(path, std::ios::binary);
    out << "version = 1\n[look]\nsaturation = 130\n";
  }
  auto settings = load_settings(path);
  REQUIRE(settings);
  CHECK_FALSE(std::filesystem::exists(path));
  CHECK(read_text(dir / "play.toml.v1").contains("saturation = 130"));
  std::filesystem::remove_all(dir);
}

TEST_CASE("play.toml : une écriture refusée est reportée par la suivante (A22-02)", "[app][settings]") {
  const std::filesystem::path path = kirari::test::scratch_root() / "kirari-play-refused.toml";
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
  const std::filesystem::path path = kirari::test::scratch_root() / "kirari-play-newer.toml";
  write_text(path,
             "version = 3\nfuture_option = 7\n[upscaling]\nenabled = false\n[image]\nsharpen_lines = true\n"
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
  CHECK(text.contains("version = 3"));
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
TEST_CASE("play.toml illisible : refusé à la lecture, jamais écrasé ensuite (B22-02)", "[app][settings]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-play-unreadable";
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
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-play-unreadable-then-free";
  std::filesystem::remove_all(dir);
  const std::filesystem::path path = dir / "play.toml";
  std::filesystem::create_directories(path);  // tenu par un antivirus au lancement
  REQUIRE_FALSE(load_settings(path));
  // Libéré une seconde plus tard : le fichier d'avant, avec ses choix à lui.
  std::filesystem::remove_all(path);
  PlaySettings before_launch;
  before_launch.oled_care = !PlaySettings{}.oled_care;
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
  CHECK(reread->oled_care == before_launch.oled_care);
  std::filesystem::remove_all(dir);
}

TEST_CASE("C30-03 : une écriture différée plus ancienne n'écrase pas l'écriture directe qui la suit",
          "[app][settings]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-play-order";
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
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-play-transient";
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
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-play-transient-save";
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
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-play-invalid-copy";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path path = dir / "play.toml";
  const std::string broken = "version = 2\n[image\nwork_height = 540\n";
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
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-play-copies";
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
    write_text(path, "version = 2\n[image\nwork_height = 540\n");
    REQUIRE(save_settings(path, changed));
  }
  CHECK(count() == 1);
  // Des contenus invalides différents : les plus anciennes copies partent, cinq restent.
  for (int round = 0; round < 6; ++round) {
    write_text(path, std::format("version = 2\n[image\nwork_height = {}\n", 100 + round));
    REQUIRE(save_settings(path, changed));
    std::this_thread::sleep_for(std::chrono::milliseconds(1050));  // l'horodatage est à la seconde
  }
  CHECK(count() == 5);
  std::filesystem::remove_all(dir);
}

// C22-07 : un fichier qui n'est pas un fichier de réglages (plus d'un Mo) est refusé, nommé, jamais écrasé.
TEST_CASE("play.toml : plus d'un Mo est refusé, et le fichier n'est pas écrasé (C22-07)", "[app][settings]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-play-huge";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path path = dir / "play.toml";
  write_text(path, "version = 2\n" + std::string(std::size_t{1} << 21, '#') + "\n");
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
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-engine-settings";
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
      "version = 2\n[upscaling]\nenabled = false\nwork_height = 99999\n[audio]\nvolume = 0.5\n"
      "display_latency_ms = \"oups\"\n";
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
  CHECK_FALSE(parse_settings_lenient("[video\nbroken").has_value());  // un TOML illisible reste refusé
}

TEST_CASE("les clés du grade d'avant se relisent, ignorées", "[settings]") {
  // colors.lights et colors.bright_areas n'avaient aucun écran. Les éclats, les lueurs locales et la peau des
  // visages sont partis avec la détection des émetteurs (décembre 2026) : un play.toml qui les porte se
  // relit, et ils ne sont plus écrits.
  const auto old = parse_settings(
      "version = 2\n[colors]\nlights = 0.2\nbright_areas = 0.9\nhighlights = 150\ndeep_blacks = 0.4\n"
      "wide_colors = 30\n[hdr]\nlocal_glows = false\nskin_from_faces = true\n[experimental]\neffect_glow = "
      "false\n");
  REQUIRE(old);
  render::GradeSettings want = PlaySettings{}.grade_values;
  want.shadows = 0.4;
  CHECK(old->grade_values == want);
  const std::string saved = format_settings(*old);
  for (const std::string_view key : {"\nlights", "bright_areas", "\nhighlights", "local_glows",
                                     "skin_from_faces", "effect_glow", "wide_colors"})
    CHECK(saved.find(key) == std::string::npos);
}

TEST_CASE("une langue fautive n'écarte que les préférences, grade compris", "[settings][lenient]") {
  const std::string text =
      "version = 2\n[colors]\ngrade = true\ndeep_blacks = 0.42\nlut_contrast = 31\n[languages]\n"
      "own = \"fre\"\nversion = \"custom\"\n"
      "presets = [{ audio = \"pas une langue !\", subtitles = \"eng\" }]\n";
  std::vector<std::string> dropped;
  const auto lenient = parse_settings_lenient(text, &dropped);
  if (!lenient) UNSCOPED_INFO(lenient.error().detail);
  REQUIRE(lenient.has_value());
  CHECK(lenient->look_contrast == 31);
  CHECK(lenient->grade_values.shadows == 0.42);
  CHECK(lenient->own_language == "fre");
  CHECK(dropped.size() == 1);
}

// B22-05 : une valeur fautive est écartée seule, et dite.
TEST_CASE("play.toml : valeurs écartées dites (B22-05)", "[app][settings]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-play-ignored";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path path = dir / "play.toml";
  write_text(path, "version = 2\n[upscaling]\nwork_height = 5000\n[hdr]\npeak = 300\nwhite_level = 80\n");
  std::vector<std::string> ignored;
  const auto loaded = load_settings(path, &ignored);
  REQUIRE(loaded);
  CHECK(loaded->work_height == PlaySettings{}.work_height);
  CHECK(loaded->true_hdr_peak == 0);
  CHECK(loaded->white_level == 80);
  CHECK(ignored.size() == 2);
  const std::string note = ignored_values_note(ignored);
  CHECK(note.find("upscaling.work_height") != std::string::npos);
  CHECK(note.find("hdr.peak") != std::string::npos);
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
  const std::filesystem::path path = kirari::test::scratch_root() / "kirari-play-peek.toml";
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
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-invalid-copies";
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

TEST_CASE("play.toml : la taille de l'interface s'enregistre, automatique sans la clé", "[app][settings]") {
  const std::filesystem::path path = kirari::test::scratch_root() / "kirari-play-ui-scale.toml";
  std::filesystem::remove_all(path);
  write_text(path, "[general]\ninterface_language = \"fr\"\n");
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
  const std::filesystem::path path = kirari::test::scratch_root() / "kirari-play-two.toml";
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
}  // namespace kirari::app::play
