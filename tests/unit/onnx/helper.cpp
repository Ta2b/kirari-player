// Helper executable for the onnx tests.
//
// Its first argument chooses a behavior for the tests of the process launcher and of the key lock.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "onnx/key_lock.h"

namespace {

namespace fs = std::filesystem;
using std::chrono::milliseconds;

void say(std::string_view line) {
  std::fwrite(line.data(), 1, line.size(), stdout);
  std::fputc('\n', stdout);
  std::fflush(stdout);
}

int hold_lock(const std::vector<std::string>& args) {
  auto lock = kirari::onnx::KeyLock::acquire(args.at(0));
  if (!lock) return 2;
  say("lock taken");
  std::this_thread::sleep_for(milliseconds(std::stoi(args.at(1))));
  return 0;
}

int direct(std::string_view mode, const std::vector<std::string>& args) {
  if (mode == "lines") {
    for (int i = 1; i <= std::stoi(args.at(0)); ++i) say("line " + std::to_string(i));
    return 0;
  }
  if (mode == "exit") {
    say("output " + args.at(0));
    return std::stoi(args.at(0));
  }
  if (mode == "crash") {
    say("before crash");
    std::abort();
  }
  if (mode == "hang") {
    say("waiting");
    std::this_thread::sleep_for(std::chrono::seconds(60));
    return 0;
  }
  if (mode == "streams") {
    std::fputs("on stderr\n", stderr);
    std::fflush(stderr);
    say("on stdout");
    return 0;
  }
  if (mode == "progress") {
    std::fputs("10%\r20%\r30%\r\nend without newline", stdout);
    return 0;
  }
  if (mode == "flood") {  // writes without end, faster than a reader that also watches the clock
    const std::string block(4096, 'x');
    for (;;) std::fputs((block + "\n").c_str(), stdout);
  }
  if (mode == "args") {
    for (const std::string& arg : args) say("[" + arg + "]");
    return 0;
  }
  if (mode == "hold-lock") return hold_lock(args);
  return 64;
}

}  // namespace

int main(int argc, char** argv) {
  const std::vector<std::string> all(argv + 1, argv + argc);
  if (all.empty()) return 64;
  return direct(all.front(), std::vector<std::string>(all.begin() + 1, all.end()));
}
