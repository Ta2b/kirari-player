// Temporary folders of the tests: each under a randomly drawn name, so that two tests launched together
// (ctest -j, two builds on the same machine, two accounts sharing /tmp) do not step on each other, and erased
// with their content. A fixed name under /tmp was shared between processes and stayed after the test.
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
    path_ = base() / std::format("kirari-{}-{:016x}", name, tag);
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
  // macOS: a session's own temporary folder (/var/folders/…/T) takes half of the 104 bytes of a socket's
  // path.
  static std::filesystem::path base() {
#ifdef __APPLE__
    return "/tmp";
#else
    return std::filesystem::temp_directory_path();
#endif
  }

  std::filesystem::path path_;
};

// The test process's temporary folder, instead of temp_directory_path(): one per process (ctest launches each
// case in its own), erased on exit.
inline const std::filesystem::path& scratch_root() {
  static const ScratchDir root("tests");
  return root.path();
}

}  // namespace kirari::test
