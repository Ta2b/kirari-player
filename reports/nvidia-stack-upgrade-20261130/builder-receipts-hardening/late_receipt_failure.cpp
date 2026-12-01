// Test CPU séparé : restriction de taille de fichier confinée au processus enfant.
#include <csignal>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include "prepare/cache.h"
#include "prepare/sha256.h"

namespace fs = std::filesystem;
using namespace kirari::prepare;
using kirari::Refusal;
using kirari::RefusalCode;

bool write_file(const fs::path& path, const std::string& bytes) {
  std::ofstream file(path, std::ios::binary);
  file << bytes;
  file.close();
  return file.good();
}

std::string read_file(const fs::path& path) {
  std::ifstream file(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

int child(const CacheEntry& entry) {
  auto result = produce_once(entry, [](const fs::path& output) -> std::expected<void, Refusal> {
    if (!write_file(output, "N")) std::_Exit(10);
    // Le stage et le plan d'un octet sont déjà écrits. Hachage+rename ne créent rien de plus.
    // Le seul fichier suivant à écrire est le reçu d'environ 90 octets.
    struct rlimit limit{};
    if (::getrlimit(RLIMIT_FSIZE, &limit) != 0) std::_Exit(11);
    limit.rlim_cur = 1;
    if (std::signal(SIGXFSZ, SIG_IGN) == SIG_ERR || ::setrlimit(RLIMIT_FSIZE, &limit) != 0) std::_Exit(12);
    return {};
  });
  if (result) return 13;
  if (result.error().code != RefusalCode::FileUnwritable) return 14;
  if (!fs::is_regular_file(entry.destination) || read_file(entry.destination) != "N") return 15;
  if (fs::exists(entry.digest_file())) return 16;
  return 0;
}

int main(int argc, char** argv) {
  if (argc != 2 || fs::exists(argv[1])) return 2;
  const fs::path folder = argv[1];
  if (!fs::create_directories(folder)) return 3;
  struct rlimit before{};
  if (::getrlimit(RLIMIT_FSIZE, &before) != 0) return 4;
  for (const bool stale : {false, true}) {
    const fs::path case_dir = folder / (stale ? "stale-receipt" : "no-old-receipt");
    if (!fs::create_directory(case_dir)) return 5;
    const CacheEntry entry{.destination = case_dir / "case.engine", .require_digest_presence = true};
    if (stale && (!write_file(entry.destination, "O") ||
                  !write_file(entry.digest_file(), sha256_hex("not-the-old-plan") + "\n")))
      return 6;
    const pid_t pid = ::fork();
    if (pid < 0) return 7;
    if (pid == 0) std::_Exit(child(entry));
    int status = 0;
    if (::waitpid(pid, &status, 0) != pid || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
      std::cerr << "child status=" << status << '\n';
      return 8;
    }
    struct rlimit after{};
    if (::getrlimit(RLIMIT_FSIZE, &after) != 0 || after.rlim_cur != before.rlim_cur ||
        after.rlim_max != before.rlim_max)
      return 9;
    int producer_calls = 0;
    auto result = produce_once(entry, [&](const fs::path&) -> std::expected<void, Refusal> {
      ++producer_calls;
      return std::unexpected(Refusal{RefusalCode::FieldMissing, "cache seul, aucun constructeur"});
    });
    if (result || result.error().code != RefusalCode::FieldMissing || producer_calls != 1 ||
        fs::exists(entry.digest_file()) || read_file(entry.destination) != "N")
      return 17;
    std::cout << case_dir.filename().string()
              << " : refus final FileUnwritable, plan neuf 1 octet, SHA absent, cache seul FieldMissing,"
                 " aucune auto-attestation, limites parent inchangées\n";
  }
  return 0;
}
