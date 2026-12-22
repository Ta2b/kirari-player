// Process launcher, with the helper executable (helper.cpp) as the child.
#include "core/process.h"

#include <array>
#include <chrono>
#include <csignal>
#include <stop_token>
#include <string>
#include <thread>
#include <vector>

#ifdef __linux__
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <catch2/catch_test_macros.hpp>

#include "support.h"

using namespace kirari::onnx;
using namespace kirari::core;
using kirari::RefusalCode;

using namespace std::chrono_literals;
namespace {

struct Run {
  std::expected<ProcessExit, kirari::Refusal> exit;
  std::vector<std::string> lines;
};

Run run_helper(std::vector<std::string> args, std::chrono::milliseconds timeout = 10s,
               const std::stop_token& stop = {}) {
  Run run{.exit = {}, .lines = {}};
  run.exit = run_process(
      {.program = test::helper_path(), .args = std::move(args), .timeout = timeout},
      [&](std::string_view line) { run.lines.emplace_back(line); }, stop);
  return run;
}

// CommandLineToArgvW splitting (without argv[0]), to check windows_command_line.
std::vector<std::string> windows_split(std::string_view line) {
  std::vector<std::string> args;
  std::string current;
  bool quoted = false;
  bool any = false;
  for (std::size_t i = 0; i < line.size();) {
    const char c = line[i];
    if (c == '\\') {
      std::size_t n = 0;
      for (; i < line.size() && line[i] == '\\'; ++i) ++n;
      if (i < line.size() && line[i] == '"') {
        current.append(n / 2, '\\');
        if (n % 2 == 1) {
          current += '"';
          ++i;
        }
      } else {
        current.append(n, '\\');
      }
      any = true;
      continue;
    }
    if (c == '"') {
      quoted = !quoted;
      any = true;
    } else if ((c == ' ' || c == '\t') && !quoted) {
      if (any) args.push_back(current);
      current.clear();
      any = false;
    } else {
      current += c;
      any = true;
    }
    ++i;
  }
  if (any) args.push_back(current);
  return args;
}

}  // namespace

TEST_CASE("run_process: each line, then the exit code", "[core][process]") {
  const Run run = run_helper({"lines", "3"});
  REQUIRE(run.exit);
  CHECK(run.exit->kind == ExitKind::Exited);
  CHECK(run.exit->code == 0);
  CHECK(run.lines == std::vector<std::string>{"line 1", "line 2", "line 3"});

  const Run failed = run_helper({"exit", "7"});
  REQUIRE(failed.exit);
  CHECK(failed.exit->kind == ExitKind::Exited);
  CHECK(failed.exit->code == 7);
}

TEST_CASE("run_process: stdout and stderr mixed, \\r cuts lines", "[core][process]") {
  const Run streams = run_helper({"streams"});
  REQUIRE(streams.exit);
  CHECK(streams.lines == std::vector<std::string>{"on stderr", "on stdout"});
  const Run progress = run_helper({"progress"});
  REQUIRE(progress.exit);
  CHECK(progress.lines == std::vector<std::string>{"10%", "20%", "30%", "end without newline"});
}

TEST_CASE("run_process: the arguments arrive intact, without a shell", "[core][process]") {
  const std::vector<std::string> args{"one word", "quote \" inside", "é ü 日本", "$HOME", "*", ""};
  std::vector<std::string> with_mode{"args"};
  with_mode.insert(with_mode.end(), args.begin(), args.end());
  const Run run = run_helper(with_mode);
  REQUIRE(run.exit);
  REQUIRE(run.lines.size() == args.size());
  for (std::size_t i = 0; i < args.size(); ++i) CHECK(run.lines[i] == "[" + args[i] + "]");
}

TEST_CASE("run_process: a crash of the child becomes a result", "[core][process]") {
  const Run run = run_helper({"crash"});
  REQUIRE(run.exit);
  CHECK(run.exit->kind == ExitKind::Crashed);
#ifndef _WIN32
  CHECK(run.exit->code == SIGABRT);
#endif
  CHECK(run.lines == std::vector<std::string>{"before crash"});
}

TEST_CASE("run_process: timeout exceeded", "[core][process]") {
  const auto start = std::chrono::steady_clock::now();
  const Run run = run_helper({"hang"}, 300ms);
  REQUIRE(run.exit);
  CHECK(run.exit->kind == ExitKind::TimedOut);
  CHECK(run.exit->elapsed >= 300ms);
  CHECK(std::chrono::steady_clock::now() - start < 10s);
  CHECK(run.lines == std::vector<std::string>{"waiting"});
}

TEST_CASE("run_process: a child that writes without end still meets its timeout (F13-05)",
          "[core][process]") {
  const auto start = std::chrono::steady_clock::now();
  std::size_t lines = 0;
  const auto exit = run_process({.program = test::helper_path(), .args = {"flood"}, .timeout = 200ms},
                                [&](std::string_view) { ++lines; }, {});
  REQUIRE(exit);
  CHECK(exit->kind == ExitKind::TimedOut);
  CHECK(lines > 0);
  CHECK(std::chrono::steady_clock::now() - start < 5s);
}

TEST_CASE("run_process: cancellation while the child runs", "[core][process]") {
  std::stop_source stop;
  std::jthread canceller([&] {
    std::this_thread::sleep_for(200ms);
    stop.request_stop();
  });
  const Run run = run_helper({"hang"}, 30s, stop.get_token());
  REQUIRE(run.exit);
  CHECK(run.exit->kind == ExitKind::Cancelled);
  CHECK(run.exit->elapsed < 10s);
}

TEST_CASE("run_process: refusal of a missing executable or a zero timeout", "[core][process]") {
  const test::TempDir dir;
  const auto missing = run_process({.program = dir / "absent", .args = {}, .timeout = 1s}, {}, {});
  CHECK(test::refusal(missing) == RefusalCode::BuilderFailed);
  const auto no_timeout = run_process({.program = test::helper_path(), .args = {}, .timeout = 0ms}, {}, {});
  CHECK(test::refusal(no_timeout) == RefusalCode::FieldOutOfRange);
}

#ifdef __linux__
TEST_CASE("run_process: cancellation also kills the grandchildren", "[core][process]") {
  std::stop_source stop;
  std::string grandchild;
  const auto exit = run_process(
      {.program = "/bin/sh", .args = {"-c", "sleep 30 & echo $!; wait"}, .timeout = 30s},
      [&](std::string_view line) {
        grandchild = line;
        stop.request_stop();
      },
      stop.get_token());
  REQUIRE(exit);
  CHECK(exit->kind == ExitKind::Cancelled);
  REQUIRE_FALSE(grandchild.empty());
  // Dead, or a zombie waiting for its new parent: in both cases it no longer runs.
  const auto proc = std::filesystem::path("/proc") / grandchild / "stat";
  bool running = true;
  for (int i = 0; i < 100 && running; ++i) {
    const std::string stat = test::read_file(proc);
    const auto state = stat.find(") ");
    running = !stat.empty() && state != std::string::npos && stat[state + 2] != 'Z';
    if (running) std::this_thread::sleep_for(20ms);
  }
  CHECK_FALSE(running);
}

// A player launched without 0, 1 or 2 (service, launcher that closes them): the output pipe would land on 1,
// and the child would lose its output.
TEST_CASE("run_process: the output arrives even when the player has no stdin, stdout or stderr",
          "[core][process]") {
  const pid_t player = ::fork();
  REQUIRE(player >= 0);
  if (player == 0) {
    ::close(STDIN_FILENO);
    ::close(STDOUT_FILENO);
    ::close(STDERR_FILENO);
    bool seen = false;
    const auto exit = run_process({.program = "/bin/sh", .args = {"-c", "echo seen"}, .timeout = 10s},
                                  [&](std::string_view line) { seen = seen || line == "seen"; }, {});
    ::_exit(exit && exit->code == 0 && seen ? 0 : 1);
  }
  int status = 0;
  REQUIRE(::waitpid(player, &status, 0) == player);
  CHECK(WIFEXITED(status));
  CHECK(WEXITSTATUS(status) == 0);
}

// A killed player (crash, kill -9) does not leave a child process running alone.
TEST_CASE("run_process: the child dies with the player", "[core][process]") {
  std::array<int, 2> report{};
  REQUIRE(::pipe(report.data()) == 0);
  const pid_t player = ::fork();
  REQUIRE(player >= 0);
  if (player == 0) {  // the "player": launches the child, says its pid, and waits
    ::close(report[0]);
    (void)run_process({.program = "/bin/sh", .args = {"-c", "echo $$; exec sleep 30"}, .timeout = 30s},
                      [&](std::string_view line) {
                        const std::string text = std::string(line) + "\n";
                        (void)!::write(report[1], text.data(), text.size());
                      },
                      {});
    ::_exit(0);
  }
  ::close(report[1]);
  std::string child;
  char c = 0;
  while (::read(report[0], &c, 1) == 1 && c != '\n') child += c;
  ::close(report[0]);
  REQUIRE_FALSE(child.empty());
  ::kill(player, SIGKILL);
  int status = 0;
  ::waitpid(player, &status, 0);
  const auto proc = std::filesystem::path("/proc") / child / "stat";
  bool running = true;
  for (int i = 0; i < 100 && running; ++i) {
    const std::string stat = test::read_file(proc);
    const auto state = stat.find(") ");
    running = !stat.empty() && state != std::string::npos && stat[state + 2] != 'Z';
    if (running) std::this_thread::sleep_for(20ms);
  }
  CHECK_FALSE(running);
  if (running) ::kill(std::stoi(child), SIGKILL);
}
#endif

TEST_CASE("LineSplitter: chunks, mixed line endings, overlong lines", "[core][process]") {
  std::vector<std::string> lines;
  LineSplitter splitter([&](std::string_view line) { lines.emplace_back(line); }, 4);
  splitter.feed("ab");
  splitter.feed("\r\ncd\n\nabcdef");
  splitter.feed("g");
  splitter.finish();
  CHECK(lines == std::vector<std::string>{"ab", "cd", "abcd", "efg"});
}

TEST_CASE("windows_command_line: CommandLineToArgvW gives each argument back", "[core][process]") {
  const std::vector<std::string> args{
      "simple",   "two words", "", "a\"b", R"(C:\chemin\)", R"(C:\avec espace\)", R"(\\serveur\partage)",
      R"(a\\"b)", "tab\there"};
  std::vector<std::string> argv{"trtexec.exe"};
  argv.insert(argv.end(), args.begin(), args.end());
  const std::string line = windows_command_line(argv);
  std::vector<std::string> parsed = windows_split(line);
  REQUIRE_FALSE(parsed.empty());
  parsed.erase(parsed.begin());
  CHECK(parsed == args);
  CHECK(windows_command_line({"a b", "c"}) == R"("a b" c)");
  CHECK(windows_command_line({R"(x\)", R"(y z\)"}) == R"(x\ "y z\\")");
}
