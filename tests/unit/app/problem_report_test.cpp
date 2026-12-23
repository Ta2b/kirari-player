// "Report a problem": path cleaning, report composition, session mark.
#include "app/play/player/problem_report.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>
#include <string_view>
#include <utility>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/live/chain_setup.h"
#include "app/play/settings/settings.h"
#include "core/log_file.h"

using namespace kirari::app::play;
namespace fs = std::filesystem;

namespace {

fs::path fresh_dir(const char* name) {
  const fs::path dir = kirari::test::scratch_root() / name;
  std::error_code error;
  fs::remove_all(dir, error);
  fs::create_directories(dir, error);
  return dir;
}

void write(const fs::path& file, const std::string& text) {
  std::ofstream(file, std::ios::binary) << text;
}

}  // namespace

TEST_CASE("Report: a path outside the home folder keeps only the file name", "[app][report]") {
  const std::string text =
      "reading /run/media/ta2b/Données SSD/Anime/Série/ep01.mkv\n"
      "next episode: D:\\Torrents\\[Groupe] Série\\ep02.mkv\n"
      "refusal (/mnt/nas/anime/ep03.mkv) code 3\n"
      "reading ~/Vidéos/Série/ep04.mkv\n"
      "share \\\\serveur\\anime\\ep05.mkv\n";
  const std::string out = sanitize_report_paths(text, "/home/ta2b");
  CHECK(out ==
        "reading …/ep01.mkv\n"
        "next episode: …/ep02.mkv\n"
        "refusal (…/ep03.mkv) code 3\n"
        "reading …/ep04.mkv\n"
        "share …/ep05.mkv\n");
}

TEST_CASE("Report: what is not a folder stays readable", "[app][report]") {
  const std::string text = "rate 10 /s, ratio 16/9, https://github.com/Ta2b/x, SPAN/RIFE, a / b\n";
  CHECK(sanitize_report_paths(text, "") == text);
}

TEST_CASE("Report: no user name survives the cleaning", "[app][report]") {
  const std::string out = sanitize_report_paths(
      "opening C:\\Users\\Jean Dupont\\Videos\\a.mkv then /home/ta2b/.local/share/kirari/b.onnx",
      "/home/ta2b");
  CHECK(out.find("Dupont") == std::string::npos);
  CHECK(out.find("ta2b") == std::string::npos);
  CHECK(out.find("a.mkv") != std::string::npos);
}

TEST_CASE("Report: braces, arrows, file:// and a bare home folder do not leave the name", "[app][report]") {
  CHECK(sanitize_report_paths("x {/home/tatoub/Videos/a.mkv}", "").find("tatoub") == std::string::npos);
  CHECK(sanitize_report_paths("→/home/tatoub/x/y.mkv", "").find("tatoub") == std::string::npos);
  CHECK(sanitize_report_paths("folder: /home/tatoub", "").find("tatoub") == std::string::npos);
  CHECK(sanitize_report_paths("file:///home/tatoub/Videos/a.mkv", "").find("tatoub") == std::string::npos);
  CHECK(sanitize_report_paths("a|/home/tatoub/b.mkv", "").find("tatoub") == std::string::npos);
  CHECK(sanitize_report_paths("reading /home/tatoub/Videos/a.mkv", "").find("a.mkv") != std::string::npos);
}

TEST_CASE("Report: facts are kept in order, a same name replaces its value", "[app][report]") {
  clear_report_facts();
  note_report_fact("Card", "RTX 4070");
  note_report_fact("Driver", "580.82");
  note_report_fact("Card", "RTX 4050");
  const auto facts = report_facts();
  REQUIRE(facts.size() == 2);
  CHECK(facts[0] == std::pair<std::string, std::string>{"Card", "RTX 4050"});
  CHECK(facts[1].first == "Driver");
  clear_report_facts();
}

TEST_CASE("Report: facts header, previous session, minidump and bounds", "[app][report]") {
  ReportParts parts;
  parts.facts = {{"kirari", "0.10.3"}, {"System", "Arch Linux"}, {"Preset", "Auto"}};
  parts.previous_log = "startup\nCRASH segfault\n";
  parts.current_log = "new session\n";
  parts.dump_name = "kirari-20261109-120000-42.dmp";
  parts.home = "/home/u";
  const std::string report = compose_report(parts, 10000);
  CHECK(report.starts_with("kirari: 0.10.3\nSystem: Arch Linux\nPreset: Auto\n"));
  CHECK(report.find("kirari-20261109-120000-42.dmp") != std::string::npos);
  const auto before = report.find("previous session");
  const auto crash = report.find("CRASH segfault");
  const auto now = report.find("new session");
  REQUIRE(before != std::string::npos);
  CHECK(before < crash);
  CHECK(crash < report.find("--- current session"));
  CHECK(report.find("--- current session") < now);

  // Without a crash: no header from the previous session.
  parts.previous_log.clear();
  CHECK(compose_report(parts, 10000).find("previous session") == std::string::npos);

  // Bounded: the middle of the logs is dropped, the facts, the opening and the end stay.
  parts.current_log = "first line\n" + std::string(50000, 'x') + "\nlast line\n";
  const std::string small = compose_report(parts, 2000);
  CHECK(small.size() <= 2000);
  CHECK(small.starts_with("kirari: 0.10.3"));
  CHECK(small.find("first line\n") != std::string::npos);
  CHECK(small.find("middle of the log omitted") != std::string::npos);
  CHECK(small.find("xxx") == std::string::npos);  // whole lines only
  CHECK(small.ends_with("last line\n"));

  // A short previous session leaves its room to the current one (D19-09).
  parts.previous_log = std::string(1000, 'p') + "\n";
  parts.current_log.clear();
  for (int line = 0; line < 300; ++line) parts.current_log += std::string(99, 'c') + "\n";
  const std::string shared = compose_report(parts, 20000);
  CHECK(shared.size() <= 20000);
  CHECK(shared.size() > 19000);
  CHECK(shared.find(std::string(1000, 'p')) != std::string::npos);
}

TEST_CASE("Report: the two ends of a log keep whole lines", "[app][report]") {
  const fs::path dir = fresh_dir("kirari-report-ends");
  const std::array<fs::path, 1> log{dir / "kirari.log"};
  write(log[0], "aaaa\nbbbb\ncccc\ndddd\n");
  CHECK(read_ends(log, 10, 10) == "aaaa\nbbbb\ncccc\ndddd\n");
  const std::string cut = read_ends(log, 7, 8);
  CHECK(cut.starts_with("aaaa\n[…"));
  CHECK(cut.ends_with("\ndddd\n"));
  CHECK(cut.find("middle of the log omitted") != std::string::npos);  // the report says so
  CHECK(cut.find("bb") == std::string::npos);
  CHECK(cut.find("cc") == std::string::npos);
  CHECK(read_ends(log, 50, 50).find("omitted") == std::string::npos);
  CHECK(read_ends(std::array<fs::path, 1>{dir / "absent.log"}, 8, 8).empty());
}

TEST_CASE("Report: the two ends of a log are looked for across its parts", "[app][report]") {
  const fs::path dir = fresh_dir("kirari-report-parts");
  const std::array<fs::path, 3> parts{dir / "absent.log", dir / "kirari.1.log", dir / "kirari.log"};
  write(parts[1], "aaaa\nbbbb\n");
  write(parts[2], "cccc\ndddd\n");
  CHECK(read_ends(parts, 10, 10) == "aaaa\nbbbb\ncccc\ndddd\n");
  const std::string cut = read_ends(parts, 5, 13);
  CHECK(cut.starts_with("aaaa\n[…"));
  CHECK(cut.ends_with("]\ncccc\ndddd\n"));
}

// The opening says once the decoder, the presentation, the engines and the verdict: an hour of playback must
// not push it out of the report, neither in this session nor in one that crashed.
TEST_CASE("Report: a long session keeps its opening and its end", "[app][report]") {
  const fs::path dir = fresh_dir("kirari-report-long");
  std::string log = "h264 decoded by Vulkan Video\nkernel verdict: SPAN passes\n";
  for (int line = 0; line < 1000; ++line)
    log += std::format("[app] a line of playback, number {}, {}\n", line, std::string(100, '.'));
  write(dir / "kirari.log", log + "the end of this session\n");
  write(dir / "kirari.log.1", log + "segfault in nvinfer\n");
  set_report_log_file(dir / "kirari.log");
  clear_report_facts();
  end_session();
  begin_session(dir);
  std::string report = current_report("");
  CHECK(report.find("decoded by Vulkan Video") != std::string::npos);
  CHECK(report.find("kernel verdict: SPAN passes") != std::string::npos);
  CHECK(report.ends_with("the end of this session\n"));
  CHECK(report.size() <= std::size_t{52} * 1024);

  CHECK(begin_session(dir));  // the mark stayed: crash
  report = current_report("");
  const std::size_t now = report.find("--- current session ---");
  REQUIRE(now != std::string::npos);
  CHECK(report.find("decoded by Vulkan Video") < now);
  CHECK(report.find("segfault in nvinfer") < now);
  CHECK(report.find("decoded by Vulkan Video", now) != std::string::npos);
  CHECK(report.ends_with("the end of this session\n"));
  CHECK(report.size() <= std::size_t{52} * 1024);
  end_session();
}

#ifndef _WIN32
TEST_CASE("Report: the mark of another live player is neither a crash nor removed (C19-09)",
          "[app][report]") {
  const fs::path dir = fresh_dir("kirari-report-other");
  write(dir / "session.open", "1\n");  // PID 1: always alive
  CHECK_FALSE(begin_session(dir));
  CHECK_FALSE(previous_session_crashed());
  end_session();  // this launch did not set the mark: it does not remove it
  CHECK(fs::exists(dir / "session.open"));
  // The mark of a player that no longer exists (or from before the PID) is indeed a crash.
  write(dir / "session.open", "2147483646\n");
  CHECK(begin_session(dir));
  CHECK(previous_session_crashed());
  end_session();
  CHECK_FALSE(fs::exists(dir / "session.open"));
}

TEST_CASE("Report: a PID taken again by another process is a crash all the same (D19-04)", "[app][report]") {
  const fs::path dir = fresh_dir("kirari-report-reused");
  // PID 1 is alive, but it did not start at the instant the mark says.
  write(dir / "session.open", "1 999999999999\n");
  CHECK(begin_session(dir));
  CHECK(previous_session_crashed());
  end_session();
}
#endif

TEST_CASE("Report: open session, found at the next launch only if it did not close", "[app][report]") {
  const fs::path dir = fresh_dir("kirari-report-session");
  CHECK_FALSE(begin_session(dir));
  CHECK_FALSE(previous_session_crashed());
  CHECK(fs::exists(dir / "session.open"));
  end_session();
  CHECK_FALSE(fs::exists(dir / "session.open"));

  // A session never closed (crash): the next launch sees it.
  CHECK_FALSE(begin_session(dir));
  CHECK(begin_session(dir));
  CHECK(previous_session_crashed());
  end_session();
}

// "Playback stopped": the player closes by itself, the cause is in its log.
TEST_CASE("Report: a session that stopped on an error is attached to the next one's report only",
          "[app][report]") {
  const fs::path dir = fresh_dir("kirari-report-error");
  write(dir / "kirari.log", "fresh session\n");
  write(dir / "kirari.log.1", "[error] DeviceLost: the device was lost\n");
  fs::create_directories(dir / "crashes");
  write(dir / "crashes" / "kirari-1.dmp", "x");
  set_report_log_file(dir / "kirari.log");
  clear_report_facts();
  end_session();
  begin_session(dir);
  end_session(true);
  CHECK_FALSE(begin_session(dir));  // not a crash
  CHECK(previous_session_failed());
  const std::string report = current_report("");
  CHECK(report.find("previous session (stopped on an error)") != std::string::npos);
  CHECK(report.find("the device was lost") != std::string::npos);
  CHECK(report.find("kirari-1.dmp") == std::string::npos);
  end_session();
  CHECK_FALSE(begin_session(dir));
  CHECK_FALSE(previous_session_failed());
  CHECK(current_report("").find("the device was lost") == std::string::npos);
  end_session();
}

TEST_CASE("Report: the full report attaches the previous session when it crashed", "[app][report]") {
  const fs::path dir = fresh_dir("kirari-report-full");
  write(dir / "kirari.log", "fresh session\n");
  write(dir / "kirari.log.1", "reading /run/media/u/d/ep.mkv\nsegfault in nvinfer\n");
  fs::create_directories(dir / "crashes");
  write(dir / "crashes" / "kirari-1.dmp", "x");
  set_report_log_file(dir / "kirari.log");
  clear_report_facts();
  note_report_fact("kirari", "0.10.3");

  end_session();
  begin_session(dir);  // no previous mark: clean
  CHECK(current_report("").find("segfault") == std::string::npos);
  CHECK(current_report("").find("kirari-1.dmp") == std::string::npos);  // clean session: no minidump named

  write(dir / "crashes" / "kirari-1.dmp", "x");  // this session's own
  CHECK(begin_session(dir));                     // the mark stayed: crash
  const std::string report = current_report("");
  CHECK(report.find("kirari-1.dmp") != std::string::npos);
  CHECK(report.find("segfault in nvinfer") != std::string::npos);
  CHECK(report.find("/run/media") == std::string::npos);
  CHECK(report.find("…/ep.mkv") != std::string::npos);
  end_session();
  clear_report_facts();
}

// The crash in the evening, the episode finished after it, the report the next day.
TEST_CASE("Report: a crash is attached as long as its log is kept", "[app][report]") {
  const fs::path dir = fresh_dir("kirari-report-older-crash");
  const fs::path log = dir / "kirari.log";
  const auto launch = [&](const std::string& text) {
    end_session();
    kirari::rotate_session_logs(log, kKeptSessionLogs, 2);
    write(log, text);
    return begin_session(dir);
  };
  set_report_log_file(log);
  clear_report_facts();
  CHECK_FALSE(launch("segfault in nvinfer\n"));
  note_session_step("playing ep.mkv");
  fs::create_directories(dir / "crashes");
  write(dir / "crashes" / "kirari-1.dmp", "x");
  // Killed: its mark stays.
  kirari::rotate_session_logs(log, kKeptSessionLogs, 2);
  write(log, "the launch after\n");
  REQUIRE(begin_session(dir));

  for (int sessions = 2; sessions <= kKeptSessionLogs; ++sessions) {
    CHECK_FALSE(launch("an ordinary session\n"));
    CHECK_FALSE(previous_session_crashed());
    const std::string report = current_report("");
    CHECK(report.contains(std::format("previous session (stopped abruptly, {} sessions ago)", sessions)));
    CHECK(report.contains("segfault in nvinfer"));
    CHECK(report.contains("Last step before the crash: playing ep.mkv"));
    CHECK(report.contains("kirari-1.dmp"));
  }
  CHECK_FALSE(launch("an ordinary session\n"));  // its log has just been dropped
  const std::string report = current_report("");
  CHECK_FALSE(report.contains("segfault"));
  CHECK_FALSE(report.contains("ep.mkv"));
  CHECK_FALSE(report.contains("kirari-1.dmp"));
  CHECK_FALSE(fs::exists(dir / "session.crashed"));

  // The session just before, when it went wrong itself, comes first.
  write(log, "segfault in nvinfer\n");
  kirari::rotate_session_logs(log, kKeptSessionLogs, 2);
  REQUIRE(begin_session(dir));
  write(log, "DeviceLost\n");
  end_session(true);
  kirari::rotate_session_logs(log, kKeptSessionLogs, 2);
  CHECK_FALSE(begin_session(dir));
  CHECK(current_report("").contains("previous session (stopped on an error)"));
  end_session();
}

TEST_CASE("Report: the last step of a session that stopped abruptly survives it, a clean one leaves none",
          "[app][report]") {
  const fs::path dir = fresh_dir("kirari-report-step");
  end_session();
  CHECK_FALSE(begin_session(dir));
  note_session_step("loading engine SPAN (cuda)");
  note_session_step("playing ep.mkv");  // the loading's step is replaced
  // A freeze ended by a kill: neither end_session nor the crash handler runs.
  CHECK(begin_session(dir));
  CHECK(previous_session_step() == "playing ep.mkv");
  CHECK(current_report("").find("Previous session's last step: playing ep.mkv") != std::string::npos);
  end_session();
  CHECK_FALSE(fs::exists(dir / "session.step"));
  CHECK_FALSE(begin_session(dir));
  CHECK(previous_session_step().empty());
  end_session();
}

TEST_CASE("Report: a log moved past its size keeps its context in the report", "[app][report]") {
  const fs::path dir = fresh_dir("kirari-report-part");
  write(dir / "kirari.1.log", "context before the move: engine SPAN refused\n");
  write(dir / "kirari.log", "just after the move\n");
  set_report_log_file(dir / "kirari.log");
  const std::string report = current_report("");
  CHECK(report.find("engine SPAN refused") != std::string::npos);
  CHECK(report.find("engine SPAN refused") < report.find("just after the move"));
}

TEST_CASE("Report: a build refusal is held on one line", "[app][report]") {
  clear_report_facts();
  note_build_failure("OutOfMemory", "not enough video memory");
  const auto facts = report_facts();
  REQUIRE(facts.size() == 1);
  CHECK(facts[0].first == "Engine build");
  CHECK(facts[0].second == "OutOfMemory: not enough video memory");
  note_build_failure("Cancelled", "");
  CHECK(report_facts()[0].second == "Cancelled");
  clear_report_facts();
}

TEST_CASE("Report: after a wanted restart, the session that lost the GPU is attached (B39-01)",
          "[app][report]") {
  const fs::path dir = fresh_dir("kirari-report-relaunched");
  write(dir / "kirari.log", "fresh session\n");
  write(dir / "kirari.log.1", "display's Vulkan device lost (TDR, driver reloaded)\n");
  set_report_log_file(dir / "kirari.log");
  clear_report_facts();
  begin_session(dir);
  end_session();  // the intended restart removes the mark (main.cpp)
  CHECK_FALSE(begin_session(dir));
  CHECK(current_report("").find("lost") == std::string::npos);  // before: nothing of the cause
  note_previous_session_relaunched("gpu-lost");
  const std::string report = current_report("");
  CHECK(report.find("display's Vulkan device lost") != std::string::npos);
  CHECK(report.find("previous session (restarted: gpu-lost)") != std::string::npos);
  note_previous_session_relaunched("");
  end_session();
}

#ifdef __linux__
// The executable's build-id goes with the report, to resolve a raw stack with the release's symbols (the
// shipped binary is stripped). CMakeLists.txt asks the linker for --build-id.
TEST_CASE("Report: the executable's build-id is read, in hexadecimal", "[app][report]") {
  const std::string id = build_id_description();
  REQUIRE(id.size() >= 16);
  CHECK(std::ranges::all_of(id, [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); }));
}
#endif

// A refusal from a previous engine does not stay in the report when the next engine has none.
TEST_CASE("the \"Refused engines\" fact disappears when the next engine refused nothing",
          "[problem_report]") {
  clear_report_facts();
  note_engine_facts("a", "x: refused");
  const auto has_refused = [] {
    const auto facts = report_facts();
    return std::ranges::any_of(facts, [](const auto& fact) { return fact.first == "Refused engines"; });
  };
  CHECK(has_refused());
  note_engine_facts("b", "");
  CHECK_FALSE(has_refused());
  clear_report_facts();
}

// A player opened again after a crash stays on the home screen: the report is sent from there.
TEST_CASE("the report knows the card and the chosen engine before any video", "[problem_report]") {
  clear_report_facts();
  const auto value = [](std::string_view name) {
    const auto facts = report_facts();
    const auto found = std::ranges::find(facts, name, &std::pair<std::string, std::string>::first);
    return found == facts.end() ? std::string("(absent)") : found->second;
  };
  kirari::GpuDevice device;
  note_card_facts({.name = "AMD Radeon 860M"}, device);
  CHECK(value("GPU") == "AMD Radeon 860M");
  CHECK(value("Driver") == "(absent)");
  device.driver_version = "Mesa 26.1";
  note_card_facts({.name = "AMD Radeon 860M"}, device);
  CHECK(value("Driver") == "Mesa 26.1");
  note_chosen_engine("CUDA");
  note_chosen_engine("Vulkan");  // chosen in the menu since
  CHECK(value("Engine") == "Vulkan (chosen, not opened yet)");
  CHECK(issue_page_url("1", "", report_facts()).ends_with("&driver=Mesa%2026.1&engine=Vulkan"));
  note_engine_facts("libkirari_backend_vulkan.so", "");
  note_chosen_engine("CUDA");  // back on the home screen: the one that played
  CHECK(value("Engine") == "libkirari_backend_vulkan.so");
  clear_report_facts();
}

TEST_CASE("the desktop and its session, when they say so", "[problem_report]") {
  CHECK(desktop_description("KDE", "wayland") == "KDE, wayland");
  CHECK(desktop_description("Hyprland", nullptr) == "Hyprland");
  CHECK(desktop_description("", "x11") == "x11");
  CHECK(desktop_description(nullptr, nullptr).empty());
}

// A refused verdict moves the chain to Vulkan, and the chain is prepared again there without a verdict: the
// reason must outlive that opening, and the next videos'.
TEST_CASE("the \"Kernel verdict\" fact stays while CUDA is set aside", "[problem_report]") {
  clear_report_facts();
  const auto has = [](std::string_view name) {
    return std::ranges::any_of(report_facts(), [&](const auto& fact) { return fact.first == name; });
  };
  note_report_fact("Kernel verdict", "refused: SPAN; the chain moved to kirari_backend_vulkan");
  note_build_failure("OutOfMemory", "");
  forget_chain_facts(true);
  CHECK(has("Kernel verdict"));
  CHECK_FALSE(has("Engine build"));
  forget_chain_facts(false);  // CUDA in service: its verdict is judged and said again at each opening
  CHECK_FALSE(has("Kernel verdict"));
}

// An old minidump unrelated to the previous session is not named.
TEST_CASE("the report names the minidump only after a crashed session", "[problem_report]") {
  const fs::path dir = fresh_dir("kirari-report-dump-test");
  write(dir / "kirari.log", "line\n");
  fs::create_directories(dir / "crashes");
  write(dir / "crashes" / "kirari-20240101-000000-1.dmp", "x");
  set_report_log_file(dir / "kirari.log");
  begin_session(dir);
  end_session();
  CHECK_FALSE(begin_session(dir));  // the previous session closed cleanly
  CHECK(current_report("").find("Minidump") == std::string::npos);
  write(dir / "crashes" / "kirari-20240101-000000-1.dmp", "x");  // this session's own
  CHECK(begin_session(dir));                                     // the mark stayed: crash
  CHECK(current_report("").find("kirari-20240101-000000-1.dmp") != std::string::npos);
  // The session before that one wrote it: the one that has just stopped abruptly (closed by the task manager)
  // left none.
  fs::last_write_time(dir / "crashes" / "kirari-20240101-000000-1.dmp",
                      fs::last_write_time(dir / "session.open") - std::chrono::hours(24));
  CHECK(begin_session(dir));
  CHECK(current_report("").find("Minidump") == std::string::npos);
  end_session();
}

// The trial options turned on can be read in the report; everything at the default leaves nothing.
TEST_CASE("changed settings are listed, defaults are not", "[problem_report]") {
  CHECK(settings_changes_text(PlaySettings{}) == "(none)");
  PlaySettings s;
  s.cubic_warp = false;
  const std::string text = settings_changes_text(s);
  CHECK(text.find("sharper_warp") != std::string::npos);
  CHECK(text.find("false") != std::string::npos);
}

// F35-05: a long list (the language presets) stays after its key, on one line.
TEST_CASE("the libraries line gives the version that is loaded, not the build machine's",
          "[problem_report]") {
  const std::string built = "dav1d 1.4.1, freetype2 2.13.2, harfbuzz 8.3.0, fribidi 1.0.13";
  CHECK(with_loaded_version(built, "harfbuzz", "14.1.0") ==
        "dav1d 1.4.1, freetype2 2.13.2, harfbuzz 14.1.0, fribidi 1.0.13");
  CHECK(with_loaded_version("fribidi 1.0.13", "fribidi", "1.0.16") == "fribidi 1.0.16");
  // Not read at run time, or not in the build: as it was.
  CHECK(with_loaded_version(built, "harfbuzz", "") == built);
  CHECK(with_loaded_version(built, "buzz", "1") == built);
}

#if defined(__linux__)
TEST_CASE("the system's FreeType and HarfBuzz are read at run time", "[problem_report]") {
  const LoadedVersions loaded = loaded_versions();
  CHECK(loaded.freetype.starts_with("2."));  // not the libtool number, 26.1.20
  CHECK_FALSE(loaded.harfbuzz.empty());
}
#endif

TEST_CASE("changed settings keep a long list whole, after its key", "[problem_report]") {
  PlaySettings s;
  s.language_version = LanguageVersion::Custom;
  s.language_presets = {{.audio = "jpn", .subtitles = "fre"},
                        {.audio = "jpn", .subtitles = "eng"},
                        {.audio = "fre", .subtitles = ""},
                        {.audio = "eng", .subtitles = "eng"}};
  const std::string text = settings_changes_text(s);
  const std::size_t key = text.find("presets = ");
  REQUIRE(key != std::string::npos);
  const std::string line = text.substr(key, text.find('\n', key) - key);
  CHECK(line.find("jpn") != std::string::npos);
  CHECK(line.rfind("eng") != std::string::npos);
  CHECK(text.find("[languages]") != std::string::npos);
}

// D35-11: the report says a folder or a device is set, never its name.
TEST_CASE("changed settings hide the folder and device names", "[problem_report]") {
  PlaySettings s;
  s.screenshot_dir = "/home/someone/Pictures/caps";
  s.audio_device = "Someone's headphones";
  s.audio_device_delays_ms["Someone's speaker"] = 40;
  const std::string text = settings_changes_text(s);
  CHECK(text.find("screenshot_folder = (set)") != std::string::npos);
  CHECK(text.find("someone") == std::string::npos);
  CHECK(text.find("Someone") == std::string::npos);
}

// The form refuses an issue without its driver, and the report in the clipboard already has it.
TEST_CASE("the issue page opens with what the report knows", "[problem_report]") {
  using Facts = std::vector<std::pair<std::string, std::string>>;
  const std::string nvidia =
      issue_page_url("0.13.1", "NVIDIA GeForce RTX 4070 Ti",
                     Facts{{"System", "Windows 10.0.26100"},
                           {"Driver", "620.85.02"},
                           {"Backend", "cuda on NVIDIA GeForce RTX 4070 Ti · CUDA 13.0"}});
  CHECK(
      nvidia.ends_with("&version=0.13.1&gpu=NVIDIA%20GeForce%20RTX%204070%20Ti&driver=620.85.02&engine=CUDA"
                       "&os=Windows%2011"));
  const std::string mesa = issue_page_url("0.13.1", "AMD Radeon 860M (RADV)",
                                          Facts{{"System", "CachyOS · Linux 6.18.1"},
                                                {"Backend", "vulkan on AMD Radeon 860M (RADV) · Mesa 26.1"}});
  CHECK(mesa.ends_with("&driver=Mesa%2026.1&engine=Vulkan&os=Linux"));
  CHECK(issue_page_url("0.13.1", "", Facts{{"System", "Windows 10.0.19045"}}).ends_with("&os=Windows%2010"));
  // On the home screen, no video has opened an engine: the chosen one.
  CHECK(issue_page_url("0.13.1", "",
                       Facts{{"Driver", "Mesa 26.1"}, {"Engine", "Vulkan (chosen, not opened yet)"}})
            .ends_with("&driver=Mesa%2026.1&engine=Vulkan"));
  // Nothing known: the user fills the fields.
  const std::string home = issue_page_url("0.13.1", "", Facts{});
  CHECK(home.ends_with("template=bug.yml&version=0.13.1"));
}
