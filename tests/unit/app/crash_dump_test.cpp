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

TEST_CASE("Plantage : l'étape en cours est retenue, bornée (B39-10)", "[app][crash]") {
  kirari::app::play::note_crash_stage("ouverture de ep.mkv");
  CHECK(kirari::app::play::crash_stage() == "ouverture de ep.mkv");
  kirari::app::play::note_crash_stage(std::string(500, 'x'));
  CHECK(kirari::app::play::crash_stage() == std::string(200, 'x'));
  kirari::app::play::note_crash_stage("");
  CHECK(kirari::app::play::crash_stage().empty());
}

TEST_CASE("Minidump : écrit sous Windows, absent ailleurs", "[app][crash]") {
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
// over (core), and the log next to it says "plantage : signal 8".
TEST_CASE("Plantage sous POSIX : une ligne dans kirari.log, puis la fin normale du signal", "[app][crash]") {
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
    kirari::app::play::note_crash_stage("construction du moteur SPAN (tensorrt)");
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
  CHECK(text.find("plantage : signal 8 (SIGFPE)") != std::string::npos);
  // The current step, which the log queue would have lost.
  CHECK(text.find("dernière étape : construction du moteur SPAN (tensorrt)") != std::string::npos);
#ifdef __linux__
  // The stack names modules without their folder.
  const std::filesystem::path self = std::filesystem::read_symlink("/proc/self/exe", error);
  CHECK(text.find(self.parent_path().string() + "/") == std::string::npos);
  CHECK(text.find(self.filename().string() + "(+0x") != std::string::npos);
#endif
  std::filesystem::remove_all(root, error);
}
#endif
