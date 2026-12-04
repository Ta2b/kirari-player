// Exécutable d'aide des tests de prepare.
//
// Son premier argument choisit un comportement pour les tests du lanceur de processus et du verrou de clé.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "prepare/key_lock.h"

namespace {

namespace fs = std::filesystem;
using std::chrono::milliseconds;

void say(std::string_view line) {
  std::fwrite(line.data(), 1, line.size(), stdout);
  std::fputc('\n', stdout);
  std::fflush(stdout);
}

int hold_lock(const std::vector<std::string>& args) {
  auto lock = kirari::prepare::KeyLock::acquire(args.at(0));
  if (!lock) return 2;
  say("verrou pris");
  std::this_thread::sleep_for(milliseconds(std::stoi(args.at(1))));
  return 0;
}

int direct(std::string_view mode, const std::vector<std::string>& args) {
  if (mode == "lines") {
    for (int i = 1; i <= std::stoi(args.at(0)); ++i) say("ligne " + std::to_string(i));
    return 0;
  }
  if (mode == "exit") {
    say("sortie " + args.at(0));
    return std::stoi(args.at(0));
  }
  if (mode == "crash") {
    say("avant plantage");
    std::abort();
  }
  if (mode == "hang") {
    say("en attente");
    std::this_thread::sleep_for(std::chrono::seconds(60));
    return 0;
  }
  if (mode == "streams") {
    std::fputs("sur stderr\n", stderr);
    std::fflush(stderr);
    say("sur stdout");
    return 0;
  }
  if (mode == "progress") {
    std::fputs("10%\r20%\r30%\r\nfin sans retour", stdout);
    return 0;
  }
  if (mode == "args") {
    for (const std::string& arg : args) say("[" + arg + "]");
    return 0;
  }
  if (mode == "file-size") {
    std::ofstream file(args.at(0), std::ios::binary);
    file << std::string(8192, 'x');
    file.flush();
    return file ? 0 : 1;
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
