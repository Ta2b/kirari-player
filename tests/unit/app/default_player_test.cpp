#include "app/play/system/default_player.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/player/player.h"
#include "app/play/session/episodes.h"
#include "app/play/settings/data_dirs.h"
#include "french_ui.h"

namespace kirari::app::play {
namespace {

namespace fs = std::filesystem;

std::string line_of(const std::string& text, std::string_view key) {
  const std::size_t at = text.find(std::string("\n") + std::string(key) + "=");
  if (at == std::string::npos) return {};
  const std::size_t start = at + 1 + key.size() + 1;
  return text.substr(start, text.find('\n', start) - start);
}

bool has(const std::vector<RegistryValue>& values, std::string_view key, std::string_view name,
         std::string_view data) {
  return std::ranges::find(values, RegistryValue{std::string(key), std::string(name), std::string(data)}) !=
         values.end();
}

TEST_CASE("Lecteur par défaut : la désinscription retire la fiche de mimeapps.list (C36-09)",
          "[app][default_player]") {
  const std::string before =
      "[Default Applications]\n"
      "video/x-matroska=io.github.ta2b.kirari.desktop;\n"
      "video/mp4=io.github.ta2b.kirari.desktop;vlc.desktop;\n"
      "text/plain=kate.desktop;\n"
      "[Added Associations]\n"
      "video/webm=vlc.desktop;io.github.ta2b.kirari.desktop\n";
  CHECK(without_desktop_id(before, kDesktopId) ==
        "[Default Applications]\n"
        "video/mp4=vlc.desktop;\n"
        "text/plain=kate.desktop;\n"
        "[Added Associations]\n"
        "video/webm=vlc.desktop;\n");
  CHECK(without_desktop_id("text/plain=kate.desktop;\n", kDesktopId) == "text/plain=kate.desktop;\n");
}

TEST_CASE("Lecteur par défaut : le .desktop nomme le lecteur et les types vidéo", "[app][default_player]") {
  kirari::app::play::FrenchUi french;
  const auto entry = desktop_entry("/opt/kirari-linux-x64/kirari");
  REQUIRE(entry);
  CHECK(entry->starts_with("[Desktop Entry]\n"));
  CHECK(line_of(*entry, "Type") == "Application");
  CHECK(line_of(*entry, "Name") == kAppName);
  CHECK(line_of(*entry, "Exec") == "\"/opt/kirari-linux-x64/kirari\" %f");
  CHECK(line_of(*entry, "TryExec") == "/opt/kirari-linux-x64/kirari");
  CHECK(line_of(*entry, "Terminal") == "false");
  const std::string mimes = line_of(*entry, "MimeType");
  for (const std::string_view mime : video_mime_types()) CHECK(mimes.contains(std::string(mime) + ";"));
  CHECK(mimes.contains("video/x-matroska;"));
}

TEST_CASE("Lecteur par défaut : la fiche porte l'identifiant de l'application et l'icône (B19-01)",
          "[app][default_player]") {
  kirari::app::play::FrenchUi french;
  const auto plain = desktop_entry("/opt/kirari-linux-x64/kirari");
  REQUIRE(plain);
  CHECK(line_of(*plain, "StartupWMClass") == "io.github.ta2b.kirari");  // l'app_id de la fenêtre
  CHECK(line_of(*plain, "Icon") == "video-x-generic");  // pas d'icône installée : la générique
  const auto with_icon = desktop_entry("/opt/kirari-linux-x64/kirari", true);
  REQUIRE(with_icon);
  CHECK(line_of(*with_icon, "Icon") == "io.github.ta2b.kirari");
}

TEST_CASE("Lecteur par défaut : Exec échappe le chemin selon la spécification XDG", "[app][default_player]") {
  kirari::app::play::FrenchUi french;
  // Entre guillemets, « " », « ` », « $ » et « \ » prennent une barre oblique inverse et « % » se
  // double ; la règle des chaînes double ensuite chaque barre oblique inverse.
  const auto entry = desktop_entry("/home/t/Mes vidéos/a\"b`c$d\\e%f/kirari");
  REQUIRE(entry);
  CHECK(line_of(*entry, "Exec") == R"("/home/t/Mes vidéos/a\\"b\\`c\\$d\\\\e%%f/kirari" %f)");
  CHECK(line_of(*entry, "TryExec") == R"(/home/t/Mes vidéos/a"b`c$d\\e%f/kirari)");
}

TEST_CASE("Lecteur par défaut : un chemin qu'une ligne ne porte pas est refusé", "[app][default_player]") {
  kirari::app::play::FrenchUi french;
  std::vector<std::string_view> paths{"/opt/a\nb/kirari", "/opt/a\tb/kirari", ""};
#ifndef _WIN32
  // Un chemin POSIX est fait d'octets, pas forcément d'UTF-8 ; sous Windows il est en UTF-16, et
  // fs::path refuse de lire cet octet seul.
  paths.emplace_back("/opt/\xC3/kirari");
#endif
  for (const std::string_view path : paths) {
    const auto entry = desktop_entry(fs::path(std::string(path)));
    REQUIRE_FALSE(entry);
    CHECK(entry.error().code == RefusalCode::FieldOutOfRange);
  }
}

TEST_CASE("Lecteur par défaut : les clés du registre de l'utilisateur sous Windows",
          "[app][default_player]") {
  kirari::app::play::FrenchUi french;
  constexpr std::string_view exe = R"(C:\Program Files\Kirari\kirari.exe)";
  const std::vector<RegistryValue> values = registry_values(exe);
  const std::string command = R"("C:\Program Files\Kirari\kirari.exe" "%1")";
  CHECK(has(values, R"(Software\Classes\Kirari.Video\shell\open\command)", "", command));
  CHECK(has(values, R"(Software\Classes\Kirari.Video\DefaultIcon)", "",
            R"("C:\Program Files\Kirari\kirari.exe",0)"));
  CHECK(has(values, R"(Software\Classes\Applications\kirari.exe\shell\open\command)", "", command));
  CHECK(has(values, R"(Software\Kirari\Capabilities)", "ApplicationName", kAppName));
  CHECK(has(values, R"(Software\RegisteredApplications)", "Kirari", R"(Software\Kirari\Capabilities)"));
  for (const std::string_view extension : video_extensions()) {
    INFO(extension);
    CHECK(has(values, std::string(R"(Software\Kirari\Capabilities\FileAssociations)"), extension,
              "Kirari.Video"));
    CHECK(has(values, std::string(R"(Software\Classes\)") + std::string(extension) + R"(\OpenWithProgids)",
              "Kirari.Video", ""));
    CHECK(has(values, R"(Software\Classes\Applications\kirari.exe\SupportedTypes)", extension, ""));
  }
}

TEST_CASE("Lecteur par défaut : le retrait couvre tout ce que l'inscription écrit", "[app][default_player]") {
  kirari::app::play::FrenchUi french;
  constexpr std::string_view exe = R"(D:\kirari-windows-x64\kirari.exe)";
  const std::vector<std::string> trees = registry_trees(exe);
  const std::vector<RegistryValue> shared = registry_shared_values();
  for (const RegistryValue& value : registry_values(exe)) {
    INFO(value.key << " : " << value.name);
    const bool in_tree = std::ranges::any_of(trees, [&](const std::string& tree) {
      return value.key == tree || value.key.starts_with(tree + "\\");
    });
    const bool shared_value = std::ranges::any_of(
        shared, [&](const RegistryValue& s) { return s.key == value.key && s.name == value.name; });
    CHECK(in_tree != shared_value);  // l'un ou l'autre, jamais les deux
  }
}

#if !defined(_WIN32) && !defined(__APPLE__)
TEST_CASE("Lecteur par défaut : inscrit puis retiré dans le dossier de l'utilisateur",
          "[app][default_player]") {
  kirari::app::play::FrenchUi french;
  const fs::path home = kirari::test::scratch_root() / "kirari-default-player-test";
  std::error_code error;
  fs::remove_all(home, error);
  const PlayerPlace place{.executable = "/opt/kirari-linux-x64/kirari", .home = home};

  const auto registered = register_player(place);
  REQUIRE(registered);
  CHECK(registered->contains("xdg-mime default io.github.ta2b.kirari.desktop"));
  const fs::path file = desktop_file(place);
  CHECK(file == home / ".local/share/applications/io.github.ta2b.kirari.desktop");
  std::ifstream in(file, std::ios::binary);
  const std::string written{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  CHECK(written == desktop_entry(place.executable).value());
  CHECK_FALSE(fs::exists(fs::path(file.string() + ".tmp")));

  CHECK_FALSE(refresh_registration(place));  // à sa place : rien à refaire
  const PlayerPlace moved{.executable = "/home/moi/Jeux/kirari-linux-x64/kirari", .home = home};
  CHECK(refresh_registration(moved));  // le dossier a bougé : la fiche suit (A19-06)
  {
    std::ifstream again_in(file, std::ios::binary);
    const std::string rewritten{std::istreambuf_iterator<char>(again_in), std::istreambuf_iterator<char>()};
    CHECK(rewritten == desktop_entry(moved.executable).value());
  }
  CHECK(register_player(place));  // une seconde inscription remplace la première
  const auto removed = unregister_player(place);
  REQUIRE(removed);
  CHECK_FALSE(fs::exists(file));
  const auto again = unregister_player(place);
  REQUIRE(again);
  CHECK(again->contains("rien à retirer"));
  fs::remove_all(home, error);

  CHECK_FALSE(refresh_registration(place));  // jamais inscrit (ou retiré) : rien n'est écrit
  CHECK_FALSE(fs::exists(file));
  const auto nowhere = register_player(PlayerPlace{.executable = place.executable});
  REQUIRE_FALSE(nowhere);
  CHECK(nowhere.error().code == RefusalCode::FieldMissing);
}

TEST_CASE(
    "Lecteur par défaut : la fiche cachée fait reconnaître la fenêtre d'un lecteur non inscrit (B19-11)",
    "[app][default_player]") {
  kirari::app::play::FrenchUi french;
  const fs::path home = kirari::test::scratch_root() / "kirari-default-player-window-test";
  std::error_code error;
  fs::remove_all(home, error);
  fs::create_directories(home / "archive", error);
  std::ofstream(home / "archive" / "kirari") << "x";
  std::ofstream(home / "archive" / "kirari.png") << "png";  // l'icône que le paquet livre à côté
  const PlayerPlace place{.executable = home / "archive" / "kirari", .home = home};
  const fs::path file = window_desktop_file(place);
  CHECK(file == home / ".local/share/applications/io.github.ta2b.kirari.window.desktop");
  const fs::path icon = home / ".local/share/icons/hicolor/256x256/apps/io.github.ta2b.kirari.png";

  CHECK(make_window_known(place));  // jamais inscrit : la fiche cachée et l'icône se posent
  REQUIRE(fs::exists(file));
  CHECK(fs::exists(icon));
  std::string written;
  {
    std::ifstream in(file, std::ios::binary);
    written.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  }
  CHECK(written == window_entry(place.executable, true).value());
  CHECK(line_of(written, "StartupWMClass") == "io.github.ta2b.kirari");  // l'app_id de la fenêtre
  CHECK(line_of(written, "Icon") == "io.github.ta2b.kirari");
  CHECK(line_of(written, "Name") == kAppName);
  CHECK(line_of(written, "NoDisplay") == "true");  // ni menu ni « Ouvrir avec »
  CHECK_FALSE(written.contains("MimeType="));
  CHECK_FALSE(fs::exists(desktop_file(place)));  // ce n'est pas une inscription
  CHECK_FALSE(make_window_known(place));         // déjà là : rien à refaire

  REQUIRE(register_player(place));  // inscrit : la fiche d'inscription la remplace
  CHECK_FALSE(fs::exists(file));
  CHECK_FALSE(make_window_known(place));
  CHECK_FALSE(fs::exists(file));
  REQUIRE(unregister_player(place));
  CHECK(make_window_known(place));  // de nouveau non inscrit : elle revient
  CHECK(fs::exists(file));
  CHECK(fs::exists(icon));
  // --unregister retire tout, fiche cachée et icône comprises.
  const auto removed = unregister_player(place);
  REQUIRE(removed);
  CHECK_FALSE(fs::exists(file));
  CHECK_FALSE(fs::exists(icon));

  // Une autre installation encore présente garde la fiche (B19-07) ; une disparue la cède.
  fs::create_directories(home / "autre", error);
  std::ofstream(home / "autre" / "kirari") << "x";
  const PlayerPlace other{.executable = home / "autre" / "kirari", .home = home};
  CHECK(make_window_known(place));
  CHECK_FALSE(make_window_known(other));
  fs::remove(home / "archive" / "kirari", error);
  CHECK(make_window_known(other));
  CHECK_FALSE(make_window_known(PlayerPlace{.executable = other.executable}));  // ni maison ni données
  fs::remove_all(home, error);
}

TEST_CASE("Lecteur par défaut : la fiche cachée refuse un chemin qu'une ligne ne porte pas",
          "[app][default_player]") {
  kirari::app::play::FrenchUi french;
  const auto entry = window_entry("/opt/a\nb/kirari");
  REQUIRE_FALSE(entry);
  CHECK(entry.error().code == RefusalCode::FieldOutOfRange);
}

TEST_CASE("Lecteur par défaut : deux installations ne se disputent pas la fiche (B19-07)",
          "[app][default_player]") {
  kirari::app::play::FrenchUi french;
  const fs::path home = kirari::test::scratch_root() / "kirari-default-player-two-test";
  std::error_code error;
  fs::remove_all(home, error);
  fs::create_directories(home / "a", error);
  fs::create_directories(home / "b", error);
  std::ofstream(home / "a" / "kirari") << "x";
  std::ofstream(home / "b" / "kirari") << "x";
  const PlayerPlace first{.executable = home / "a" / "kirari", .home = home};
  const PlayerPlace second{.executable = home / "b" / "kirari", .home = home};
  REQUIRE(register_player(first));
  CHECK_FALSE(refresh_registration(second));  // la première existe encore : la fiche reste à elle
  CHECK(refresh_registration(first) == false);
  fs::remove(home / "a" / "kirari", error);
  CHECK(refresh_registration(second));  // la première a disparu : la fiche suit la seconde
  fs::remove_all(home, error);
}

TEST_CASE("Lecteur par défaut : dans les données de l'utilisateur ($XDG_DATA_HOME)",
          "[app][default_player]") {
  kirari::app::play::FrenchUi french;
  const fs::path root = kirari::test::scratch_root() / "kirari-default-player-data-test";
  std::error_code error;
  fs::remove_all(root, error);
  // SDL_GetPrefPath("", "kirari") : <données>/kirari/, barre finale comprise.
  CHECK(user_data(root / "donnees" / "kirari" / "") == root / "donnees");
  CHECK(user_data(root / "donnees" / "kirari") == root / "donnees");
  CHECK(user_data({}).empty());
  const PlayerPlace place{.executable = "/opt/kirari-linux-x64/kirari",
                          .home = root / "maison",
                          .data = user_data(root / "donnees/kirari/")};
  const fs::path file = desktop_file(place);
  CHECK(file == root / "donnees/applications/io.github.ta2b.kirari.desktop");
  const auto registered = register_player(place);
  REQUIRE(registered);
  CHECK(registered->contains(file.string()));
  CHECK(fs::exists(file));
  CHECK_FALSE(fs::exists(place.home / ".local"));
  REQUIRE(unregister_player(place));
  CHECK_FALSE(fs::exists(file));
  fs::remove_all(root, error);
}
#endif

}  // namespace
}  // namespace kirari::app::play

TEST_CASE("xdg-mime query default : reconnaît le .desktop de Kirari", "[default_player]") {
  kirari::app::play::FrenchUi french;
  using namespace kirari::app::play;
  CHECK(default_handler_is_kirari("io.github.ta2b.kirari.desktop\n"));
  CHECK(default_handler_is_kirari("io.github.ta2b.kirari.desktop"));
  CHECK_FALSE(default_handler_is_kirari("mpv.desktop\n"));
  CHECK_FALSE(default_handler_is_kirari(""));
  // La question ne bloque jamais l'appelant (A19-04) : xdg-mime répond sur un fil à lui.
  const auto asked = std::chrono::steady_clock::now();
  static_cast<void>(is_default_player(PlayerPlace{}));
  // Borne large (B40-08) : un appel bloquant attendrait xdg-mime, bien au-delà ; le lancement d'un fil sur
  // une machine chargée peut, lui, prendre plus de 200 ms.
  CHECK(std::chrono::steady_clock::now() - asked < std::chrono::seconds(1));
  CHECK(user_choice_is_kirari("Kirari.Video"));
  CHECK(user_choice_is_kirari("Applications\\kirari.exe"));  // « Ouvrir avec > Toujours » (B19-02)
  CHECK(user_choice_is_kirari("applications\\Kirari.EXE"));
  CHECK_FALSE(user_choice_is_kirari("Applications\\vlc.exe"));
  CHECK(executable_is_kirari(R"(C:\Users\t\AppData\Local\Programs\Kirari\kirari.exe)"));  // B34-09
  CHECK_FALSE(executable_is_kirari(R"(C:\Program Files\VideoLAN\vlc.exe)"));
  CHECK_FALSE(executable_is_kirari(""));
  CHECK_FALSE(user_choice_is_kirari("VLC.mkv"));
  CHECK_FALSE(user_choice_is_kirari(""));
}

TEST_CASE("Lecteur par défaut : la mise à jour et l'inscription ne lisent pas le même dossier",
          "[app][default_player]") {
  // Le dossier du lecteur garde update.toml (vérification, préparation et application au lancement) ;
  // l'inscription part de son parent. Avant, la vérification écrivait dans le parent.
  const kirari::app::play::PlayerPaths paths{
      .home = "/maison", .data = "/donnees/kirari", .executable = "/opt/kirari/kirari"};
  using namespace kirari::app::play;
  const PlayerPlace place = kirari::app::play::place_of(paths);
  CHECK(place.app_data == std::filesystem::path("/donnees/kirari"));
  CHECK(place.data == std::filesystem::path("/donnees"));
  CHECK(place.executable == std::filesystem::path("/opt/kirari/kirari"));
}

TEST_CASE("Les moteurs et caches d'une version d'avant passent dans le dossier local, les réglages restent",
          "[app]") {
  namespace fs = std::filesystem;
  using kirari::app::play::move_heavy_data;
  const fs::path root = kirari::test::scratch_root() / "kirari-local-data";
  fs::remove_all(root);
  const fs::path roaming = root / "Roaming" / "kirari" / "kirari";
  const fs::path local = root / "Local" / "kirari" / "kirari";
  fs::create_directories(roaming / "engines");
  fs::create_directories(roaming / "backends" / "cuda");
  std::ofstream(roaming / "engines" / "span.plan") << "plan";
  std::ofstream(roaming / "play.toml") << "[playlist]";
  fs::create_directories(local / "backends");  // déjà là : gardé tel quel, l'ancien n'écrase rien
  std::vector<std::string> said;
  CHECK(move_heavy_data(roaming, local, [&](const std::string& line) { said.push_back(line); }) == 1);
  CHECK(fs::is_regular_file(local / "engines" / "span.plan"));
  CHECK_FALSE(fs::exists(roaming / "engines"));
  CHECK(fs::exists(roaming / "backends" / "cuda"));
  CHECK(fs::is_regular_file(roaming / "play.toml"));
  CHECK(said.size() == 1);
  CHECK(move_heavy_data(roaming, roaming) == 0);
#ifndef _WIN32
  CHECK(kirari::app::play::local_data(roaming) == roaming);  // hors Windows, le même dossier
#endif
  fs::remove_all(root);
}

TEST_CASE("Journaux, minidumps et séquence du banc quittent le profil itinérant (B36-08)", "[app]") {
  namespace fs = std::filesystem;
  const fs::path root = kirari::test::scratch_root() / "kirari-local-diagnostics";
  fs::remove_all(root);
  const fs::path roaming = root / "Roaming";
  const fs::path local = root / "Local";
  fs::create_directories(roaming / "crashes");
  std::ofstream(roaming / "crashes" / "kirari-1.dmp") << "dump";
  std::ofstream(roaming / "kirari.log") << "séance";
  std::ofstream(roaming / "kirari.log.1") << "séance d'avant";
  std::ofstream(roaming / "kirari.1.log.2") << "part";
  std::ofstream(roaming / "bench-clip-v4.mkv") << "clip";
  std::ofstream(roaming / "play.toml") << "[playlist]";
  std::ofstream(roaming / "resume.tsv") << "";
  CHECK(kirari::app::play::move_diagnostics(roaming, local) == 5);
  for (const char* name : {"kirari.log", "kirari.log.1", "kirari.1.log.2", "bench-clip-v4.mkv"}) {
    CHECK(fs::is_regular_file(local / name));
    CHECK_FALSE(fs::exists(roaming / name));
  }
  CHECK(fs::is_regular_file(local / "crashes" / "kirari-1.dmp"));
  CHECK(fs::is_regular_file(roaming / "play.toml"));  // les réglages restent
  CHECK(fs::is_regular_file(roaming / "resume.tsv"));
  CHECK(kirari::app::play::move_diagnostics(roaming, roaming) == 0);
  fs::remove_all(root);
}

TEST_CASE("Une migration coupée ne passe jamais pour finie : la copie recommence (A19-01)", "[app]") {
  namespace fs = std::filesystem;
  using kirari::app::play::move_heavy_data;
  const fs::path root = kirari::test::scratch_root() / "kirari-local-cut";
  fs::remove_all(root);
  const fs::path roaming = root / "Roaming";
  const fs::path local = root / "Local";
  fs::create_directories(roaming / "engines");
  std::ofstream(roaming / "engines" / "span.plan") << "plan entier";
  std::ofstream(roaming / "engines" / "rife.plan") << "rife";
  // La copie d'avant, coupée : un seul fichier, tronqué, sous le nom provisoire.
  fs::create_directories(local / "engines.migration");
  std::ofstream(local / "engines.migration" / "span.plan") << "pla";
  CHECK(move_heavy_data(roaming, local) == 1);
  CHECK_FALSE(fs::exists(local / "engines.migration"));
  std::string text;
  {
    std::ifstream span(local / "engines" / "span.plan");  // refermé avant remove_all : Windows refuse sinon
    std::getline(span, text);
  }
  CHECK(text == "plan entier");
  CHECK(fs::is_regular_file(local / "engines" / "rife.plan"));
  fs::remove_all(root);
}

TEST_CASE("Dans le dossier partagé, un updates/ d'un autre programme aux noms de version reste (C19-07)",
          "[app]") {
  namespace fs = std::filesystem;
  const fs::path shared = kirari::test::scratch_root() / "kirari-purge-foreign" / "AppData";
  fs::remove_all(shared.parent_path());
  fs::create_directories(shared / "updates" / "2.1");
  std::ofstream(shared / "updates" / "2.1" / "installer.bin") << "x";
  CHECK(kirari::app::play::purge_misplaced(shared) == 0);
  CHECK(fs::exists(shared / "updates" / "2.1" / "installer.bin"));
  fs::remove_all(shared.parent_path());
}

TEST_CASE("Les fichiers d'une version d'avant partent du dossier partagé, ceux des autres restent (P3.70)",
          "[app]") {
  namespace fs = std::filesystem;
  const fs::path shared = kirari::test::scratch_root() / "kirari-purge" / "AppData";
  fs::remove_all(shared.parent_path());
  fs::create_directories(shared / "plans");
  fs::create_directories(shared / "updates" / "previous");  // ce que l'ancien lecteur y rangeait
  std::ofstream(shared / "update.toml") << "last_check_unix = 12\n";
  std::ofstream(shared / "shaders.cache") << "pl_cache....";
  std::ofstream(shared / "plans" / "a.shots") << "x";
  std::ofstream(shared / "engines-relaunched") << "";
  CHECK(kirari::app::play::purge_misplaced(shared) == 6);
  CHECK(fs::is_empty(shared));
  // Ce que le lecteur ne reconnaît pas reste : un update.toml étranger, un cache d'un autre, un plans/
  // habité.
  fs::create_directories(shared / "plans");
  fs::create_directories(shared / "updates" / "Other");
  std::ofstream(shared / "update.toml") << "channel = 1\n";
  std::ofstream(shared / "shaders.cache") << "other";
  std::ofstream(shared / "plans" / "notes.txt") << "x";
  CHECK(kirari::app::play::purge_misplaced(shared) == 0);
  CHECK(fs::exists(shared / "update.toml"));
  CHECK(fs::exists(shared / "plans" / "notes.txt"));
  CHECK(fs::exists(shared / "updates" / "Other"));
  fs::remove_all(shared.parent_path());
}

TEST_CASE("un fichier encore en téléchargement n'est pas fini (P3.27)", "[episodes]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-growing";
  std::filesystem::create_directories(dir);
  const std::filesystem::path file = dir / "ep01.mkv";
  {
    std::ofstream(file, std::ios::binary) << "1234";
  }
  const kirari::app::play::GrowingFile opened = kirari::app::play::GrowingFile::of(file);
  CHECK_FALSE(opened.grew(file, std::chrono::milliseconds(200)));  // écrit à l'instant, mais n'a pas grandi
  {
    std::ofstream(file, std::ios::binary | std::ios::app) << "5678";
  }
  CHECK(opened.grew(file));
  std::filesystem::remove_all(dir);
}

TEST_CASE("Sous Linux, les caches qui se refont seuls passent dans ~/.cache/kirari, le reste reste (A36-08)",
          "[app]") {
  namespace fs = std::filesystem;
  const fs::path root = kirari::test::scratch_root() / "kirari-cache-data";
  fs::remove_all(root);
  const fs::path home = root / "home";
  const fs::path heavy = home / ".local" / "share" / "kirari" / "kirari";
  const fs::path cache = kirari::app::play::cache_data(home, heavy);
#ifdef __linux__
  CHECK(cache == home / ".cache" / "kirari");
#else
  CHECK(cache == heavy);
#endif
  CHECK(kirari::app::play::cache_data({}, heavy) == heavy);
  // C34-13 : $XDG_CACHE_HOME, s'il est absolu ; un chemin relatif est ignoré, comme le veut la norme.
#ifdef __linux__
  CHECK(kirari::app::play::cache_data(home, heavy, root / "rapide") == root / "rapide" / "kirari");
  CHECK(kirari::app::play::cache_data(home, heavy, "relatif") == home / ".cache" / "kirari");
#else
  CHECK(kirari::app::play::cache_data(home, heavy, root / "rapide") == heavy);
#endif
  for (const char* name : {"engines", "modeles", "plans", "backends", "models", "luts", "downloads"})
    fs::create_directories(heavy / name);
  {
    std::ofstream(heavy / "shaders.cache") << "cache";
  }
  {
    std::ofstream(heavy / "engines" / "span.plan") << "plan";
  }
  const int moved = kirari::app::play::move_cache_data(heavy, cache);
#ifdef __linux__
  CHECK(moved == 4);
  CHECK(fs::is_regular_file(cache / "engines" / "span.plan"));
  CHECK(fs::is_regular_file(cache / "shaders.cache"));
  CHECK(fs::is_directory(cache / "plans"));
  CHECK(fs::is_directory(cache / "modeles"));
  CHECK_FALSE(fs::exists(heavy / "engines"));
#else
  CHECK(moved == 0);
#endif
  // Les paquets, modèles téléchargés, LUT et téléchargements restent avec les données.
  for (const char* name : {"backends", "models", "luts", "downloads"}) CHECK(fs::is_directory(heavy / name));
  CHECK(kirari::app::play::move_cache_data(heavy, cache) == 0);  // une fois
  fs::remove_all(root);
}
