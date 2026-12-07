// Dossiers temporaires des tests : chacun sous un nom tiré au hasard, pour que deux tests lancés ensemble
// (ctest -j, deux constructions sur la même machine, deux comptes qui partagent /tmp) ne se marchent pas
// dessus, et effacé avec son contenu. Un nom fixe sous /tmp se partageait entre processus et restait
// après le test (C1-06, C2-18, C3-07, A06-S4 S4-13).
#pragma once

#include <cstdint>
#include <filesystem>
#include <format>
#include <random>
#include <string_view>
#include <system_error>

namespace kirari::test {

class ScratchDir {
 public:
  explicit ScratchDir(std::string_view name = "test") {
    std::random_device random;
    const std::uint64_t tag = (std::uint64_t{random()} << 32U) ^ random();
    path_ = std::filesystem::temp_directory_path() / std::format("kirari-{}-{:016x}", name, tag);
    std::filesystem::create_directories(path_);
  }
  ScratchDir(const ScratchDir&) = delete;
  ScratchDir& operator=(const ScratchDir&) = delete;
  ScratchDir(ScratchDir&&) = delete;
  ScratchDir& operator=(ScratchDir&&) = delete;
  ~ScratchDir() {
    std::error_code ignored;
    std::filesystem::remove_all(path_, ignored);
  }

  const std::filesystem::path& path() const { return path_; }
  std::filesystem::path operator/(const std::filesystem::path& name) const { return path_ / name; }

 private:
  std::filesystem::path path_;
};

// Le dossier temporaire du processus de test, à la place de temp_directory_path() : un par processus
// (ctest lance chaque cas dans le sien), effacé à la sortie.
inline const std::filesystem::path& scratch_root() {
  static const ScratchDir root("tests");
  return root.path();
}

}  // namespace kirari::test
