#include "app/play/system/default_player.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <ranges>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/player/launch_data.h"
#include "app/play/player/player.h"
#include "app/play/session/episodes.h"
#include "app/play/settings/data_dirs.h"
#include "app/play/settings/paths.h"
#include "app/play/settings/settings.h"
#include "app/play/system/mime_names.h"
#include "app/play/system/mimeapps.h"
#include "app/play/system/player_registry.h"
#include "core/process.h"
#include "core/settings.h"
#include "core/text.h"
#include "core/text_file.h"
#include "core/utf8_path.h"
#include "e2e_util.h"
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

TEST_CASE("Default player: unregistering removes the entry from mimeapps.list (C36-09)",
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

#ifdef __linux__
TEST_CASE("Registering from a terminal speaks the interface language", "[app][default_player]") {
  // An account of its own, on a system in French: nothing is read or written in the one that runs the tests.
  const fs::path home = e2e::fresh_dir("kirari-terminal-language");
  const std::vector<std::string> unregister{"-i",
                                            "HOME=" + core::to_utf8(home),
                                            "XDG_DATA_HOME=" + core::to_utf8(home / "data"),
                                            "LANG=fr_FR.UTF-8",
                                            KIRARI_PLAYER_EXE,
                                            "--unregister"};
  const auto said = [&] {
    std::string text;
    const auto ended = core::run_process(
        {.program = "/usr/bin/env", .args = unregister, .timeout = std::chrono::seconds(60)},
        [&text](std::string_view line) { text += line; }, std::stop_token{});
    CHECK(ended);
    return text;
  };
  CHECK(said() == "Kirari n'était pas inscrit : rien à retirer.");
  // The language chosen in the menu goes before the system's.
  PlaySettings settings;
  settings.language = "en";
  REQUIRE(save_settings(paths::play_settings(home / "data" / "kirari"), settings));
  CHECK(said() == "Kirari was not registered: nothing to remove.");
}
#endif

TEST_CASE("Default player: mimeapps.list follows XDG_CONFIG_HOME (D55-09)", "[app][default_player]") {
  using kirari::app::play::mimeapps_file;
  using kirari::app::play::PlayerPlace;
  CHECK(mimeapps_file(PlayerPlace{.home = "/home/u", .config = "/cfg"}) ==
        std::filesystem::path("/cfg") / "mimeapps.list");
  CHECK(mimeapps_file(PlayerPlace{.home = "/home/u"}) ==
        std::filesystem::path("/home/u") / ".config" / "mimeapps.list");
  CHECK(mimeapps_file(PlayerPlace{}).empty());
}

TEST_CASE("Default player: the .desktop names the player and the video types", "[app][default_player]") {
  kirari::app::play::FrenchUi french;
  const auto entry = desktop_entry("/opt/kirari-linux-x64/kirari");
  REQUIRE(entry);
  CHECK(entry->starts_with("[Desktop Entry]\n"));
  CHECK(line_of(*entry, "Type") == "Application");
  CHECK(line_of(*entry, "Name") == kAppName);
  CHECK(line_of(*entry, "Exec") == "/opt/kirari-linux-x64/kirari %f");
  CHECK(line_of(*entry, "TryExec") == "/opt/kirari-linux-x64/kirari");
  CHECK(line_of(*entry, "Terminal") == "false");
  const std::string mimes = line_of(*entry, "MimeType");
  for (const std::string_view mime : video_mime_types()) CHECK(mimes.contains(std::string(mime) + ";"));
  CHECK(mimes.contains("video/x-matroska;"));
}

TEST_CASE("Default player: the canonical Matroska type is offered (F33-01)", "[app][default_player]") {
  CHECK(std::ranges::contains(video_mime_types(), std::string_view("video/matroska")));
  CHECK(std::ranges::contains(video_mime_types(), std::string_view("video/x-matroska")));
  const auto entry = desktop_entry("/opt/kirari/kirari");
  REQUIRE(entry);
  const std::string mimes = line_of(*entry, "MimeType");
  CHECK((mimes.starts_with("video/matroska;") || mimes.contains(";video/matroska;")));
}

TEST_CASE("Open a video: the filter finds upper-case extensions too (E37-08)", "[app][default_player]") {
  std::vector<std::string_view> patterns;
  for (const auto part : std::views::split(std::string_view(video_dialog_pattern()), ';'))
    patterns.emplace_back(part.begin(), part.end());
  CHECK(std::ranges::contains(patterns, std::string_view("mkv")));
  CHECK(std::ranges::contains(patterns, std::string_view("MKV")));
  CHECK(std::ranges::contains(patterns, std::string_view("M2TS")));
}

TEST_CASE("Default player: the entry carries the application identifier and the icon (B19-01)",
          "[app][default_player]") {
  kirari::app::play::FrenchUi french;
  const auto plain = desktop_entry("/opt/kirari-linux-x64/kirari");
  REQUIRE(plain);
  CHECK(line_of(*plain, "StartupWMClass") == "io.github.ta2b.kirari");  // the window's app_id
  CHECK(line_of(*plain, "Icon") == "video-x-generic");                  // no installed icon: the generic one
  const auto with_icon = desktop_entry("/opt/kirari-linux-x64/kirari", true);
  REQUIRE(with_icon);
  CHECK(line_of(*with_icon, "Icon") == "io.github.ta2b.kirari");
}

TEST_CASE("Default player: Exec escapes the path according to the XDG specification",
          "[app][default_player]") {
  kirari::app::play::FrenchUi french;
  // Inside quotes, ", `, $ and \ take a backslash and % is doubled; the string rule then doubles each
  // backslash.
  const auto entry = desktop_entry("/home/t/Mes vidéos/a\"b`c$d\\e%f/kirari");
  REQUIRE(entry);
  CHECK(line_of(*entry, "Exec") == R"("/home/t/Mes vidéos/a\\"b\\`c\\$d\\\\e%%f/kirari" %f)");
  CHECK(line_of(*entry, "TryExec") == R"(/home/t/Mes vidéos/a"b`c$d\\e%f/kirari)");
}

TEST_CASE("Default player: only a path that needs it is quoted in Exec", "[app][default_player]") {
  // xdg-utils takes the first word of Exec as it is: a quoted path is an executable it does not find.
  const auto exec = [](const char* path) { return line_of(desktop_entry(fs::path(path)).value(), "Exec"); };
  CHECK(exec("/home/t/Téléchargements/kirari-1.2_x64/kirari") ==
        "/home/t/Téléchargements/kirari-1.2_x64/kirari %f");
  CHECK(exec("/home/t/100%/kirari") == "/home/t/100%%/kirari %f");
  CHECK(exec("/home/t/My games/kirari") == "\"/home/t/My games/kirari\" %f");
  // Every reserved character of the Desktop Entry specification.
  for (const char reserved : std::string_view("\"'\\><~|&;$*?#()`"))
    CHECK(exec((std::string("/opt/a") + reserved + "b/kirari").c_str()).starts_with('"'));
}

TEST_CASE("Default player: mimeapps.list says who opens a type", "[app][default_player]") {
  constexpr std::array<std::string_view, 2> kMatroska{"video/matroska", "video/x-matroska"};
  constexpr std::array<std::string_view, 1> kMp4{"video/mp4"};
  // What Plasma writes once Kirari is chosen: the canonical name only.
  const std::string plasma =
      "[Added Associations]\nvideo/x-matroska=vlc.desktop;\n\n[Default Applications]\n"
      "video/matroska=io.github.ta2b.kirari.desktop;org.kde.haruna.desktop;\nvideo/mp4=vlc.desktop\n";
  CHECK(default_application(plasma, kMatroska) == kDesktopId);
  CHECK(default_application(plasma, kMp4) == "vlc.desktop");
  CHECK(default_application("[Default Applications]\nvideo/x-matroska=mpv.desktop\n", kMatroska) ==
        "mpv.desktop");
  CHECK(default_application("[Added Associations]\nvideo/mp4=vlc.desktop;\n", kMp4).empty());
  CHECK(default_application("", kMp4).empty());
}

TEST_CASE("Default player: mimeapps.list takes the player first and keeps the others",
          "[app][default_player]") {
  constexpr std::array<std::string_view, 2> kTypes{"video/matroska", "video/mp4"};
  CHECK(with_default_id("[Default Applications]\n"
                        "text/plain=kate.desktop;\n"
                        "video/mp4=vlc.desktop;io.github.ta2b.kirari.desktop;\n"
                        "\n"
                        "[Added Associations]\n"
                        "video/mp4=vlc.desktop;\n",
                        kDesktopId, kTypes) ==
        "[Default Applications]\n"
        "text/plain=kate.desktop;\n"
        "video/mp4=io.github.ta2b.kirari.desktop;vlc.desktop;\n"
        "video/matroska=io.github.ta2b.kirari.desktop;\n"
        "\n"
        "[Added Associations]\n"
        "video/mp4=vlc.desktop;\n");
  CHECK(with_default_id("", kDesktopId, kTypes) ==
        "[Default Applications]\n"
        "video/matroska=io.github.ta2b.kirari.desktop;\n"
        "video/mp4=io.github.ta2b.kirari.desktop;\n");
}

TEST_CASE("Default player: mimeapps.list keeps the player under the canonical names only",
          "[app][default_player]") {
  MimeNames names;
  names.types = {"video/matroska", "video/mp4", "video/vnd.avi", "video/webm"};
  names.aliases = {{"video/x-matroska", "video/matroska"},
                   {"video/x-m4v", "video/mp4"},
                   {"video/x-msvideo", "video/vnd.avi"}};
  // What earlier versions wrote, then mpv chosen in Dolphin for MP4: Kirari still opened it.
  const std::string before =
      "[Added Associations]\nvideo/x-m4v=io.github.ta2b.kirari.desktop;\nvideo/mp4=mpv.desktop;\n\n"
      "[Default Applications]\nvideo/mp4=mpv.desktop\nvideo/x-m4v=io.github.ta2b.kirari.desktop\n"
      "video/webm=io.github.ta2b.kirari.desktop\n"
      "video/x-msvideo=io.github.ta2b.kirari.desktop;vlc.desktop;\nvideo/vnd.avi=mpv.desktop\n"
      "video/x-matroska=io.github.ta2b.kirari.desktop;vlc.desktop;\n"
      "[Removed Associations]\nvideo/x-m4v=io.github.ta2b.kirari.desktop;\n";
  const std::string after = under_canonical_names(before, kDesktopId, names);
  CHECK(after ==
        "[Added Associations]\nvideo/mp4=mpv.desktop;\n\n"
        "[Default Applications]\nvideo/mp4=mpv.desktop\n"
        "video/webm=io.github.ta2b.kirari.desktop\n"
        "video/x-msvideo=vlc.desktop;\nvideo/vnd.avi=mpv.desktop\n"
        // No line of its own: Kirari was the default for MKV, and stays it.
        "video/matroska=io.github.ta2b.kirari.desktop;vlc.desktop;\n"
        "[Removed Associations]\nvideo/x-m4v=io.github.ta2b.kirari.desktop;\n");
  CHECK(under_canonical_names(after, kDesktopId, names) == after);
  CHECK(under_canonical_names(before, kDesktopId, MimeNames{}) == before);
}

TEST_CASE("Default player: a system that calls Matroska otherwise keeps its own name",
          "[app][default_player]") {
  // shared-mime-info 2.4 does not know video/matroska: nothing is written under it, where an upgrade would
  // read it before the user's choice.
  const kirari::test::ScratchDir dir("default-player-mime-24");
  fs::create_directories(dir / "mime");
  std::ofstream(dir / "mime" / "types") << "video/mp4\nvideo/x-matroska\n";
  std::ofstream(dir / "mime" / "aliases") << "video/x-m4v video/mp4\n";
  const fs::path data = dir.path();
  const MimeNames names = read_mime_names(std::span(&data, 1));
  CHECK(system_types(video_mime_types(), names) ==
        std::vector<std::string_view>{"video/x-matroska", "video/mp4"});
  // Without shared-mime-info, the player's names as they are.
  CHECK(std::ranges::equal(system_types(video_mime_types(), MimeNames{}), video_mime_types()));
}

TEST_CASE("Default player: a path that a line cannot carry is refused", "[app][default_player]") {
  kirari::app::play::FrenchUi french;
  std::vector<std::string_view> paths{"/opt/a\nb/kirari", "/opt/a\tb/kirari", ""};
#ifndef _WIN32
  // A POSIX path is made of bytes, not necessarily UTF-8; on Windows it is in UTF-16, and fs::path refuses to
  // read that byte alone.
  paths.emplace_back("/opt/\xC3/kirari");
#endif
  for (const std::string_view path : paths) {
    const auto entry = desktop_entry(fs::path(std::string(path)));
    REQUIRE_FALSE(entry);
    CHECK(entry.error().code == RefusalCode::FieldOutOfRange);
  }
}

TEST_CASE("Default player: the user's registry keys under Windows", "[app][default_player]") {
  kirari::app::play::FrenchUi french;
  constexpr std::string_view exe = R"(C:\Program Files\Kirari\kirari.exe)";
  const std::vector<RegistryValue> values = registry_values(exe);
  const std::string command = R"("C:\Program Files\Kirari\kirari.exe" "%1")";
  CHECK(has(values, R"(Software\Classes\Kirari.Video\shell\open\command)", "", command));
  CHECK(has(values, R"(Software\Classes\Kirari.Video\DefaultIcon)", "",
            R"("C:\Program Files\Kirari\kirari.exe",0)"));
  CHECK(has(values, R"(Software\Classes\Applications\kirari.exe\shell\open\command)", "", command));
  CHECK(has(values, R"(Software\Kirari\Capabilities)", "ApplicationName", kAppName));
  // The icon of Settings > Default apps, and a description in the interface's language (D33-11).
  CHECK(has(values, R"(Software\Kirari\Capabilities)", "ApplicationIcon",
            R"("C:\Program Files\Kirari\kirari.exe",0)"));
  CHECK(has(values, R"(Software\Kirari\Capabilities)", "ApplicationDescription",
            "Anime agrandi et interpolé en temps réel"));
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

TEST_CASE("Default player: this file under another spelling is not another copy", "[app][default_player]") {
  namespace fs = std::filesystem;
  const kirari::test::ScratchDir dir("default-player-copies");
  const fs::path executable = dir.path() / "Kirari Player" / "kirari.exe";
  const fs::path other = dir.path() / "dev" / "kirari.exe";
  for (const fs::path& file : {executable, other}) {
    fs::create_directories(file.parent_path());
    std::ofstream(file) << "player";
  }
  const auto command = [](const fs::path& file) { return "\"" + kirari::core::to_utf8(file) + "\" \"%1\""; };
  CHECK(command_executable(command(executable)) == kirari::core::to_utf8(executable));
  CHECK(command_executable(R"(C:\kirari.exe %1)") == R"(C:\kirari.exe)");
  CHECK(command_executable("").empty());

  CHECK(opens_executable(command(executable), executable));
  CHECK_FALSE(names_other_live_executable(command(executable), executable));
  // The same file by another path, as Windows opens it whatever the letter case.
  const fs::path spelled = dir.path() / "dev" / ".." / "Kirari Player" / "kirari.exe";
  CHECK(opens_executable(command(spelled), executable));
  CHECK_FALSE(names_other_live_executable(command(spelled), executable));

  CHECK_FALSE(opens_executable(command(other), executable));
  CHECK(names_other_live_executable(command(other), executable));
  fs::remove(other);
  CHECK_FALSE(names_other_live_executable(command(other), executable));  // gone: this copy takes its place
  CHECK_FALSE(names_other_live_executable("", executable));
}

TEST_CASE("Default player: removal covers everything registration writes", "[app][default_player]") {
  kirari::app::play::FrenchUi french;
  constexpr std::string_view exe = R"(D:\kirari-windows-x64\kirari.exe)";
  const std::vector<std::string> trees = registry_trees(exe);
  const std::vector<RegistryValue> shared = registry_shared_values();
  for (const RegistryValue& value : registry_values(exe)) {
    INFO(value.key << ": " << value.name);
    const bool in_tree = std::ranges::any_of(trees, [&](const std::string& tree) {
      return value.key == tree || value.key.starts_with(tree + "\\");
    });
    const bool shared_value = std::ranges::any_of(
        shared, [&](const RegistryValue& s) { return s.key == value.key && s.name == value.name; });
    CHECK(in_tree != shared_value);  // one or the other, never both
  }
}

#if !defined(_WIN32) && !defined(__APPLE__)
TEST_CASE("Default player: mimeapps.list is written when xdg-mime refuses the entry",
          "[app][default_player]") {
  const kirari::test::ScratchDir dir("default-player-refused");
  const fs::path tool = dir / "xdg-mime";
  const auto answering = [&](int code) {
    std::ofstream(tool) << "#!/bin/sh\nexit " << code << "\n";
    fs::permissions(tool, fs::perms::owner_all);
  };
  const PlayerPlace place{.executable = "/home/t/My games/kirari", .home = dir.path(), .config = dir / "cfg"};
  fs::create_directories(dir / "cfg");
  std::ofstream(mimeapps_file(place)) << "[Default Applications]\nvideo/mp4=vlc.desktop;\n";
  const auto default_of = [&](std::string_view type) {
    std::ifstream in(mimeapps_file(place), std::ios::binary);
    const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    return default_application(text, std::span(&type, 1));
  };
  answering(0);
  CHECK(set_default_with(tool, place));
  CHECK(default_of("video/mp4") == "vlc.desktop");  // xdg-mime took care of it
  answering(2);
  CHECK(set_default_with(tool, place));
  for (const std::string_view type : video_mime_types()) CHECK(default_of(type) == kDesktopId);
}

// A folder of data with the names shared-mime-info 2.5 gives to the videos.
void write_mime_names(const fs::path& data) {
  fs::create_directories(data / "mime");
  std::ofstream(data / "mime" / "types")
      << "application/vnd.ms-asf\nvideo/3gpp\nvideo/matroska\nvideo/mp2t\nvideo/mp4\nvideo/mpeg\nvideo/ogg\n"
         "video/quicktime\nvideo/vnd.avi\nvideo/webm\nvideo/x-flv\nvideo/x-ms-wmv\nvideo/x-ogm+ogg\n"
         "video/x-theora+ogg\n";
  std::ofstream(data / "mime" / "aliases")
      << "video/x-avi video/vnd.avi\nvideo/x-m4v video/mp4\nvideo/x-matroska video/matroska\n"
         "video/x-ms-asf application/vnd.ms-asf\nvideo/x-msvideo video/vnd.avi\n";
}

TEST_CASE("Default player: only the system's canonical names are made default", "[app][default_player]") {
  // KDE reads a line under another name of a type like the type's own line: Kirari left there kept the first
  // place after the user chose another player.
  const kirari::test::ScratchDir dir("default-player-canonical");
  const PlayerPlace place{
      .executable = "/opt/kirari/kirari", .home = dir.path(), .data = dir / "data", .config = dir / "cfg"};
  write_mime_names(place.data);
  fs::create_directories(place.config);
  const fs::path tool = dir / "xdg-mime";
  const fs::path asked = dir / "asked";
  const auto answering = [&](int code) {
    std::ofstream(tool) << "#!/bin/sh\nprintf '%s\\n' \"$@\" > '" << asked.string() << "'\nexit " << code
                        << "\n";
    fs::permissions(tool, fs::perms::owner_all);
  };
  const std::vector<std::string_view> aliases{"video/x-m4v", "video/x-matroska", "video/x-msvideo",
                                              "video/x-ms-asf"};
  answering(0);
  REQUIRE(set_default_with(tool, place));
  const std::string arguments = kirari::core::read_text_file(asked).value();
  const std::vector<std::string_view> names = kirari::core::split(arguments, '\n');
  for (const std::string_view alias : aliases) CHECK_FALSE(std::ranges::contains(names, alias));
  for (const std::string_view type :
       {"video/mp4", "video/matroska", "video/vnd.avi", "application/vnd.ms-asf"})
    CHECK(std::ranges::count(names, type) == 1);

  // The player writes the file itself when xdg-mime refuses. The lines another player left under the other
  // names of these types would share the first place with Kirari.
  answering(2);
  std::ofstream(mimeapps_file(place)) << "[Default Applications]\nvideo/x-m4v=vlc.desktop;\n"
                                         "video/mp4=vlc.desktop;\nvideo/x-avi=vlc.desktop;\n"
                                         "audio/mpeg=vlc.desktop;\n";
  REQUIRE(set_default_with(tool, place));
  const std::string written = kirari::core::read_text_file(mimeapps_file(place)).value();
  for (const std::string_view alias : aliases) CHECK_FALSE(written.contains(std::string(alias) + "="));
  CHECK_FALSE(written.contains("video/x-avi="));
  CHECK(written.contains("audio/mpeg=vlc.desktop;"));
  CHECK(written.contains("video/mp4=io.github.ta2b.kirari.desktop;vlc.desktop;"));
}

TEST_CASE("Default player: the launch settles the names an earlier version wrote", "[app][default_player]") {
  const kirari::test::ScratchDir dir("default-player-settle");
  const PlayerPlace place{.executable = "/opt/kirari/kirari",
                          .home = dir.path(),
                          .config = dir / "cfg",
                          .data_dirs = {dir / "usr"}};
  CHECK_FALSE(settle_default_names(place));  // no mimeapps.list
  write_mime_names(dir / "usr");
  fs::create_directories(place.config);
  std::ofstream(mimeapps_file(place))
      << "[Default Applications]\nvideo/mp4=mpv.desktop\nvideo/x-m4v=io.github.ta2b.kirari.desktop\n";
  CHECK(settle_default_names(place));
  CHECK(kirari::core::read_text_file(mimeapps_file(place)).value() ==
        "[Default Applications]\nvideo/mp4=mpv.desktop\n");
  CHECK_FALSE(settle_default_names(place));  // nothing left to settle: the file is not written again
}

TEST_CASE("Default player: an uninstall asks for the registration again", "[app][default_player]") {
  const kirari::test::ScratchDir dir("default-player-again");
  const PlayerPlace place{.executable = "/opt/kirari-linux-x64/kirari", .home = dir / "home"};
  const fs::path settings = dir / "settings.toml";
  REQUIRE(kirari::core::save_settings(settings, {.first_run_done = true, .open_with_registered = true}));
  REQUIRE(register_player(place));
  // Removed by the user from the menu: the next launch does not put it back.
  REQUIRE(unregister_player(place));
  CHECK_FALSE(register_again(place, settings));
  CHECK_FALSE(player_registered(place));
  // Uninstalled, then installed again.
  REQUIRE(register_player(place));
  REQUIRE(unregister_for_good(place, settings));
  const auto kept = kirari::core::load_settings(settings);
  REQUIRE(kept);
  CHECK(kept->first_run_done);
  CHECK_FALSE(kept->open_with_registered);
  CHECK(register_again(place, settings));
  CHECK(player_registered(place));
  CHECK(kirari::core::load_settings(settings)->open_with_registered);
  CHECK_FALSE(register_again(place, settings));
  // Never set up: the assistant does it.
  REQUIRE(kirari::core::save_settings(settings, {.first_run_done = false}));
  REQUIRE(unregister_player(place));
  CHECK_FALSE(register_again(place, settings));
}

TEST_CASE("Default player: the removal cleans mimeapps.list under XDG_CONFIG_HOME (D33-04)",
          "[app][default_player]") {
  const fs::path home = kirari::test::scratch_root() / "kirari-default-player-config";
  std::error_code error;
  fs::remove_all(home, error);
  const PlayerPlace place{
      .executable = "/opt/kirari-linux-x64/kirari", .home = home, .config = home / ".cfg"};
  REQUIRE(register_player(place));
  fs::create_directories(home / ".cfg", error);
  std::ofstream(home / ".cfg" / "mimeapps.list")
      << "[Default Applications]\nvideo/x-matroska=io.github.ta2b.kirari.desktop\n";
  REQUIRE(unregister_player(place));
  std::ifstream in(home / ".cfg" / "mimeapps.list", std::ios::binary);
  const std::string left{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  CHECK_FALSE(left.contains("io.github.ta2b.kirari.desktop"));
  fs::remove_all(home, error);
}

TEST_CASE("Default player: an inherited APPIMAGE does not replace the player in the entry (E33-01)",
          "[app][default_player]") {
  const fs::path home = kirari::test::scratch_root() / "kirari-default-player-appimage";
  std::error_code error;
  fs::remove_all(home, error);
  fs::create_directories(home, error);
  // A terminal inside another AppImage: the variable names that application's file, which exists, while
  // this executable (the test) does not run from a mounted image.
  const fs::path other = home / "Other.AppImage";
  std::ofstream(other) << "x";
  const char* before = std::getenv("APPIMAGE");  // NOLINT(concurrency-mt-unsafe)
  const std::string kept = before != nullptr ? before : "";
  ::setenv("APPIMAGE", other.c_str(), 1);
  const PlayerPlace place{.executable = "/opt/kirari/kirari", .home = home};
  REQUIRE(register_player(place));
  std::ifstream in(desktop_file(place), std::ios::binary);
  const std::string written{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  CHECK(written == desktop_entry(place.executable).value());
  CHECK_FALSE(written.contains("Other.AppImage"));
  if (before != nullptr)
    ::setenv("APPIMAGE", kept.c_str(), 1);
  else
    ::unsetenv("APPIMAGE");
  fs::remove_all(home, error);
}

TEST_CASE("Default player: removing an entry deleted by hand still cleans mimeapps.list (E33-06)",
          "[app][default_player]") {
  const fs::path home = kirari::test::scratch_root() / "kirari-default-player-gone";
  std::error_code error;
  fs::remove_all(home, error);
  fs::create_directories(home / ".config", error);
  const PlayerPlace place{.executable = "/opt/kirari-linux-x64/kirari", .home = home};
  std::ofstream(home / ".config" / "mimeapps.list")
      << "[Default Applications]\nvideo/x-matroska=io.github.ta2b.kirari.desktop;\n";
  REQUIRE_FALSE(fs::exists(desktop_file(place)));
  REQUIRE(unregister_player(place));
  std::ifstream in(home / ".config" / "mimeapps.list", std::ios::binary);
  const std::string left{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  CHECK_FALSE(left.contains("io.github.ta2b.kirari.desktop"));
  fs::remove_all(home, error);
}

TEST_CASE("Default player: registered then removed in the user's folder", "[app][default_player]") {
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

  CHECK_FALSE(refresh_registration(place));  // in its place: nothing to redo
  const PlayerPlace moved{.executable = "/home/moi/Jeux/kirari-linux-x64/kirari", .home = home};
  CHECK(refresh_registration(moved));  // the folder moved: the entry follows
  {
    std::ifstream again_in(file, std::ios::binary);
    const std::string rewritten{std::istreambuf_iterator<char>(again_in), std::istreambuf_iterator<char>()};
    CHECK(rewritten == desktop_entry(moved.executable).value());
  }
  CHECK(register_player(place));  // a second registration replaces the first
  const auto removed = unregister_player(place);
  REQUIRE(removed);
  CHECK_FALSE(fs::exists(file));
  const auto again = unregister_player(place);
  REQUIRE(again);
  CHECK(again->contains("rien à retirer"));
  fs::remove_all(home, error);

  CHECK_FALSE(refresh_registration(place));  // never registered (or removed): nothing is written
  CHECK_FALSE(fs::exists(file));
  const auto nowhere = register_player(PlayerPlace{.executable = place.executable});
  REQUIRE_FALSE(nowhere);
  CHECK(nowhere.error().code == RefusalCode::FieldMissing);
}

TEST_CASE("Default player: the hidden entry makes the window of an unregistered player recognized (B19-11)",
          "[app][default_player]") {
  kirari::app::play::FrenchUi french;
  const fs::path home = kirari::test::scratch_root() / "kirari-default-player-window-test";
  std::error_code error;
  fs::remove_all(home, error);
  fs::create_directories(home / "archive", error);
  std::ofstream(home / "archive" / "kirari") << "x";
  std::ofstream(home / "archive" / "kirari.png") << "png";  // the icon the package ships next to it
  const PlayerPlace place{.executable = home / "archive" / "kirari", .home = home};
  const fs::path file = window_desktop_file(place);
  CHECK(file == home / ".local/share/applications/io.github.ta2b.kirari.window.desktop");
  const fs::path icon = home / ".local/share/icons/hicolor/256x256/apps/io.github.ta2b.kirari.png";

  CHECK(make_window_known(place));  // never registered: the hidden entry and the icon are put in place
  REQUIRE(fs::exists(file));
  CHECK(fs::exists(icon));
  std::string written;
  {
    std::ifstream in(file, std::ios::binary);
    written.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  }
  CHECK(written == window_entry(place.executable, true).value());
  CHECK(line_of(written, "StartupWMClass") == "io.github.ta2b.kirari");  // the window's app_id
  CHECK(line_of(written, "Icon") == "io.github.ta2b.kirari");
  CHECK(line_of(written, "Name") == kAppName);
  CHECK(line_of(written, "NoDisplay") == "true");  // neither menu nor "Open with"
  CHECK_FALSE(written.contains("MimeType="));
  CHECK_FALSE(fs::exists(desktop_file(place)));  // this is not a registration
  CHECK_FALSE(make_window_known(place));         // already there: nothing to redo

  REQUIRE(register_player(place));  // registered: the registration entry replaces it
  CHECK_FALSE(fs::exists(file));
  CHECK_FALSE(make_window_known(place));
  CHECK_FALSE(fs::exists(file));
  REQUIRE(unregister_player(place));
  CHECK(make_window_known(place));  // no longer registered: it comes back
  CHECK(fs::exists(file));
  CHECK(fs::exists(icon));
  // --unregister removes everything, hidden entry and icon included.
  const auto removed = unregister_player(place);
  REQUIRE(removed);
  CHECK_FALSE(fs::exists(file));
  CHECK_FALSE(fs::exists(icon));

  // Another installation still present keeps the entry; a vanished one gives it up.
  fs::create_directories(home / "autre", error);
  std::ofstream(home / "autre" / "kirari") << "x";
  const PlayerPlace other{.executable = home / "autre" / "kirari", .home = home};
  CHECK(make_window_known(place));
  CHECK_FALSE(make_window_known(other));
  fs::remove(home / "archive" / "kirari", error);
  CHECK(make_window_known(other));
  CHECK_FALSE(make_window_known(PlayerPlace{.executable = other.executable}));  // neither home nor data
  fs::remove_all(home, error);
}

TEST_CASE("Default player: the hidden entry refuses a path that a line cannot carry",
          "[app][default_player]") {
  kirari::app::play::FrenchUi french;
  const auto entry = window_entry("/opt/a\nb/kirari");
  REQUIRE_FALSE(entry);
  CHECK(entry.error().code == RefusalCode::FieldOutOfRange);
}

TEST_CASE("Default player: two installations do not fight over the entry (B19-07)", "[app][default_player]") {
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
  CHECK_FALSE(refresh_registration(second));  // the first still exists: the entry stays with it
  CHECK(refresh_registration(first) == false);
  fs::remove(home / "a" / "kirari", error);
  CHECK(refresh_registration(second));  // the first has vanished: the entry follows the second
  fs::remove_all(home, error);
}

TEST_CASE("Default player: removing one installation leaves the other's registration",
          "[app][default_player]") {
  const kirari::test::ScratchDir dir("default-player-other-copy");
  const fs::path home = dir / "home";
  fs::create_directories(home / ".config");
  for (const char* copy : {"a", "b"}) {
    fs::create_directories(dir / copy);
    std::ofstream(dir / copy / "kirari") << "x";
    std::ofstream(dir / copy / "kirari.png") << "png";
  }
  const PlayerPlace first{.executable = dir / "a" / "kirari", .home = home};
  const PlayerPlace second{.executable = dir / "b" / "kirari", .home = home};
  const fs::path icon = home / ".local/share/icons/hicolor/256x256/apps/io.github.ta2b.kirari.png";
  const std::string defaults = "[Default Applications]\nvideo/x-matroska=io.github.ta2b.kirari.desktop\n";
  REQUIRE(register_player(first));
  std::ofstream(home / ".config" / "mimeapps.list") << defaults;

  REQUIRE(unregister_player(second));
  CHECK(fs::exists(desktop_file(first)));
  CHECK(fs::exists(icon));
  CHECK(kirari::core::read_text_file_if_present(home / ".config" / "mimeapps.list").value() == defaults);

  // The other copy gone, its entry points to nothing: removed.
  fs::remove(first.executable);
  REQUIRE(unregister_player(second));
  CHECK_FALSE(fs::exists(desktop_file(first)));
  CHECK_FALSE(fs::exists(icon));
}

TEST_CASE("Default player: in the user's data ($XDG_DATA_HOME)", "[app][default_player]") {
  kirari::app::play::FrenchUi french;
  const fs::path root = kirari::test::scratch_root() / "kirari-default-player-data-test";
  std::error_code error;
  fs::remove_all(root, error);
  // SDL_GetPrefPath("", "kirari"): <data>/kirari/, trailing slash included.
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

TEST_CASE("xdg-mime query default: recognizes Kirari's .desktop", "[default_player]") {
  kirari::app::play::FrenchUi french;
  using namespace kirari::app::play;
  CHECK(default_handler_is_kirari("io.github.ta2b.kirari.desktop\n"));
  CHECK(default_handler_is_kirari("io.github.ta2b.kirari.desktop"));
  CHECK_FALSE(default_handler_is_kirari("mpv.desktop\n"));
  CHECK_FALSE(default_handler_is_kirari(""));
  // The question never blocks the caller: xdg-mime answers on its own thread.
  const auto asked = std::chrono::steady_clock::now();
  static_cast<void>(is_default_player(PlayerPlace{}));
  // Wide bound: a blocking call would wait for xdg-mime, well beyond; starting a thread on a loaded machine
  // can take more than 200 ms.
  CHECK(std::chrono::steady_clock::now() - asked < std::chrono::seconds(1));
  CHECK(user_choice_is_kirari("Kirari.Video"));
  CHECK(user_choice_is_kirari("Applications\\kirari.exe"));  // "Open with > Always"
  CHECK(user_choice_is_kirari("applications\\Kirari.EXE"));
  CHECK_FALSE(user_choice_is_kirari("Applications\\vlc.exe"));
  CHECK(executable_is_kirari(R"(C:\Users\t\AppData\Local\Programs\Kirari\kirari.exe)"));
  CHECK_FALSE(executable_is_kirari(R"(C:\Program Files\VideoLAN\vlc.exe)"));
  CHECK_FALSE(executable_is_kirari(""));
  CHECK_FALSE(user_choice_is_kirari("VLC.mkv"));
  CHECK_FALSE(user_choice_is_kirari(""));
}

TEST_CASE("Default player: the update and the registration do not read the same folder",
          "[app][default_player]") {
  // The player's folder keeps update.toml (check, preparation and application at launch); registration starts
  // from its parent. Before, the check wrote into the parent.
  const kirari::app::play::PlayerPaths paths{
      .home = "/maison", .data = "/donnees/kirari", .executable = "/opt/kirari/kirari"};
  using namespace kirari::app::play;
  const PlayerPlace place = kirari::app::play::place_of(paths);
  CHECK(place.app_data == std::filesystem::path("/donnees/kirari"));
  CHECK(place.data == std::filesystem::path("/donnees"));
  CHECK(place.executable == std::filesystem::path("/opt/kirari/kirari"));
}

TEST_CASE("The engines and caches of an older version move to the local folder, the settings stay", "[app]") {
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
  fs::create_directories(local / "backends");  // already there: kept as is, the old one overwrites nothing
  std::vector<std::string> said;
  CHECK(move_heavy_data(roaming, local, [&](const std::string& line) { said.push_back(line); }) == 1);
  CHECK(fs::is_regular_file(local / "engines" / "span.plan"));
  CHECK_FALSE(fs::exists(roaming / "engines"));
  CHECK(fs::exists(roaming / "backends" / "cuda"));
  CHECK(fs::is_regular_file(roaming / "play.toml"));
  // The move of engines, then the kept backends left in the roaming profile, said (E35-12).
  REQUIRE(said.size() == 2);
  CHECK(std::ranges::any_of(said,
                            [](const std::string& line) { return line.starts_with("backends left in"); }));
  CHECK(move_heavy_data(roaming, roaming) == 0);
#ifndef _WIN32
  CHECK(kirari::app::play::local_data(roaming) == roaming);  // outside Windows, the same folder
#endif
  fs::remove_all(root);
}

TEST_CASE("Logs, minidumps and the bench sequence leave the roaming profile (B36-08)", "[app]") {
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
  CHECK(fs::is_regular_file(roaming / "play.toml"));  // the settings stay
  CHECK(fs::is_regular_file(roaming / "resume.tsv"));
  CHECK(kirari::app::play::move_diagnostics(roaming, roaming) == 0);
  fs::remove_all(root);
}

TEST_CASE("An interrupted migration never passes for finished: the copy starts again (A19-01)", "[app]") {
  namespace fs = std::filesystem;
  using kirari::app::play::move_heavy_data;
  const fs::path root = kirari::test::scratch_root() / "kirari-local-cut";
  fs::remove_all(root);
  const fs::path roaming = root / "Roaming";
  const fs::path local = root / "Local";
  fs::create_directories(roaming / "engines");
  std::ofstream(roaming / "engines" / "span.plan") << "plan entier";
  std::ofstream(roaming / "engines" / "rife.plan") << "rife";
  // The previous copy, cut short: a single file, truncated, under the temporary name.
  fs::create_directories(local / "engines.migration");
  std::ofstream(local / "engines.migration" / "span.plan") << "pla";
  CHECK(move_heavy_data(roaming, local) == 1);
  CHECK_FALSE(fs::exists(local / "engines.migration"));
  std::string text;
  {
    std::ifstream span(local / "engines" / "span.plan");  // closed before remove_all: Windows refuses
                                                          // otherwise
    std::getline(span, text);
  }
  CHECK(text == "plan entier");
  CHECK(fs::is_regular_file(local / "engines" / "rife.plan"));
  fs::remove_all(root);
}

TEST_CASE("In the shared folder, an updates/ of another program with version names stays (C19-07)", "[app]") {
  namespace fs = std::filesystem;
  const fs::path shared = kirari::test::scratch_root() / "kirari-purge-foreign" / "AppData";
  fs::remove_all(shared.parent_path());
  fs::create_directories(shared / "updates" / "2.1");
  std::ofstream(shared / "updates" / "2.1" / "installer.bin") << "x";
  CHECK(kirari::app::play::purge_misplaced(shared) == 0);
  CHECK(fs::exists(shared / "updates" / "2.1" / "installer.bin"));
  fs::remove_all(shared.parent_path());
}

TEST_CASE("The files of an older version leave the shared folder, those of others stay (P3.70)", "[app]") {
  namespace fs = std::filesystem;
  const fs::path shared = kirari::test::scratch_root() / "kirari-purge" / "AppData";
  fs::remove_all(shared.parent_path());
  fs::create_directories(shared / "plans");
  fs::create_directories(shared / "updates" / "previous");  // what the old player stored there
  std::ofstream(shared / "update.toml") << "last_check_unix = 12\n";
  std::ofstream(shared / "shaders.cache") << "pl_cache....";
  std::ofstream(shared / "plans" / "a.shots") << "x";
  std::ofstream(shared / "engines-relaunched") << "";
  CHECK(kirari::app::play::purge_misplaced(shared) == 6);
  CHECK(fs::is_empty(shared));
  // What the player does not recognise stays: a foreign update.toml, someone else's cache, an inhabited
  // plans/.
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

TEST_CASE("An empty plans/ of another program stays in the shared folder (E57-08)", "[app]") {
  namespace fs = std::filesystem;
  const fs::path shared = kirari::test::scratch_root() / "kirari-purge-plans" / "AppData";
  fs::remove_all(shared.parent_path());
  fs::create_directories(shared / "plans");
  CHECK(kirari::app::play::purge_misplaced(shared) == 0);
  CHECK(fs::is_directory(shared / "plans"));
  fs::remove_all(shared.parent_path());
}

TEST_CASE("a file still downloading is not finished (P3.27)", "[episodes]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-growing";
  std::filesystem::create_directories(dir);
  const std::filesystem::path file = dir / "ep01.mkv";
  {
    std::ofstream(file, std::ios::binary) << "1234";
  }
  const kirari::app::play::GrowingFile opened = kirari::app::play::GrowingFile::of(file);
  CHECK_FALSE(opened.grew(file, std::chrono::milliseconds(200)));  // written just now, but has not grown
  {
    std::ofstream(file, std::ios::binary | std::ios::app) << "5678";
  }
  CHECK(opened.grew(file));
  std::filesystem::remove_all(dir);
}

TEST_CASE("Under Linux, caches that rebuild themselves move to ~/.cache/kirari, the rest stays (A36-08)",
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
  // $XDG_CACHE_HOME, if it is absolute; a relative path is ignored, as the specification requires.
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
  // Packages, downloaded models, LUTs and downloads stay with the data.
  for (const char* name : {"backends", "models", "luts", "downloads"}) CHECK(fs::is_directory(heavy / name));
  CHECK(kirari::app::play::move_cache_data(heavy, cache) == 0);  // once
  fs::remove_all(root);
}
