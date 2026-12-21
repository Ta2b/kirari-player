// Crash report: on Windows, a minidump WinDbg can read; elsewhere, none.
#include "app/play/player/crash_dump.h"

#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

#ifndef _WIN32
#include <csignal>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"

TEST_CASE("Crash: the current step is kept, bounded (B39-10)", "[app][crash]") {
  kirari::app::play::note_crash_stage("opening ep.mkv");
  CHECK(kirari::app::play::crash_stage() == "opening ep.mkv");
  kirari::app::play::note_crash_stage(std::string(500, 'x'));
  CHECK(kirari::app::play::crash_stage() == std::string(200, 'x'));
  kirari::app::play::note_crash_stage("");
  CHECK(kirari::app::play::crash_stage().empty());
}

// The handler writes the step into kirari.log past the log's escaping: a file name cannot add a line there.
TEST_CASE("Crash: a control character of the step does not reach the log", "[app][crash]") {
  kirari::app::play::note_crash_stage("opening a\n[critical] crash: forged\r.mkv");
  CHECK(kirari::app::play::crash_stage() == "opening a?[critical] crash: forged?.mkv");
  kirari::app::play::note_crash_stage("");
}

TEST_CASE("Minidump: written under Windows, absent elsewhere", "[app][crash]") {
  const std::filesystem::path file = kirari::test::scratch_root() / "kirari-crash-dump-test.dmp";
  std::error_code error;
  std::filesystem::remove(file, error);
#ifdef _WIN32
  REQUIRE(kirari::app::play::write_crash_dump(file));
  CHECK(std::filesystem::file_size(file) > 0);
  std::filesystem::remove(file, error);
#else
  CHECK_FALSE(kirari::app::play::write_crash_dump(file));
  CHECK_FALSE(std::filesystem::exists(file));
#endif
}

#ifndef _WIN32
// A fatal signal leaves its line in kirari.log: the trial process ends with that signal, the system takes
// over (core), and the log next to it says "crash: signal 8".
TEST_CASE("Crash under POSIX: a line in kirari.log, then the signal's normal end", "[app][crash]") {
  const std::filesystem::path root = kirari::test::scratch_root() / "kirari-crash-signal-test";
  std::error_code error;
  std::filesystem::remove_all(root, error);
  std::filesystem::create_directories(root / "crashes", error);
  {
    std::ofstream(root / "kirari.log") << "avant\n";
  }

  const pid_t child = fork();
  REQUIRE(child >= 0);
  if (child == 0) {
    const rlimit no_core{0, 0};
    setrlimit(RLIMIT_CORE, &no_core);
    kirari::app::play::install_crash_dumps(root / "crashes");
    kirari::app::play::note_crash_stage("building the SPAN engine (tensorrt)");
    std::raise(SIGFPE);
    _exit(0);  // never reached: the signal kills the process
  }
  int status = 0;
  REQUIRE(waitpid(child, &status, 0) == child);
  CHECK(WIFSIGNALED(status));
  CHECK(WTERMSIG(status) == SIGFPE);
  std::ifstream log(root / "kirari.log");
  const std::string text((std::istreambuf_iterator<char>(log)), std::istreambuf_iterator<char>());
  CHECK(text.starts_with("avant\n"));
  CHECK(text.find("crash: signal 8 (SIGFPE)") != std::string::npos);
  // The current step, which the log queue would have lost.
  CHECK(text.find("last step: building the SPAN engine (tensorrt)") != std::string::npos);
#ifdef __linux__
  // The stack names modules without their folder.
  const std::filesystem::path self = std::filesystem::read_symlink("/proc/self/exe", error);
  CHECK(text.find(self.parent_path().string() + "/") == std::string::npos);
  CHECK(text.find(self.filename().string() + "(+0x") != std::string::npos);
#endif
  std::filesystem::remove_all(root, error);
}

// A scripted run writes kirari-scripted.log while the user's player keeps kirari.log open: the crash line
// goes to the launch's own log (E19-05, E60-03).
TEST_CASE("Crash under POSIX: the line goes to the launch's own log", "[app][crash]") {
  const std::filesystem::path root = kirari::test::scratch_root() / "kirari-crash-scripted-test";
  std::error_code error;
  std::filesystem::remove_all(root, error);
  std::filesystem::create_directories(root / "crashes", error);
  {
    std::ofstream(root / "kirari.log") << "player\n";
    std::ofstream(root / "kirari-scripted.log") << "scripted\n";
  }
  const pid_t child = fork();
  REQUIRE(child >= 0);
  if (child == 0) {
    const rlimit no_core{0, 0};
    setrlimit(RLIMIT_CORE, &no_core);
    kirari::app::play::install_crash_dumps(root / "crashes", root / "kirari-scripted.log");
    std::raise(SIGFPE);
    _exit(0);
  }
  int status = 0;
  REQUIRE(waitpid(child, &status, 0) == child);
  CHECK(WIFSIGNALED(status));
  const auto read = [&](const char* name) {
    std::ifstream in(root / name);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  };
  CHECK(read("kirari.log") == "player\n");
  CHECK(read("kirari-scripted.log").find("crash: signal 8 (SIGFPE)") != std::string::npos);
  std::filesystem::remove_all(root, error);
}
#endif
