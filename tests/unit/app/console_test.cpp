// Whether the player's output goes to someone (console.h): on Linux, the two streams put on real files.
#include "app/play/system/console.h"

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"

#if !defined(_WIN32) && !defined(__APPLE__)
#include <array>
#include <fcntl.h>
#include <filesystem>
#include <unistd.h>

namespace kirari::app::play {
namespace {

// output_captured() with the standard output and the errors both appended to `file`.
bool captured_by(const std::filesystem::path& file) {
  std::filesystem::create_directories(file.parent_path());
  const std::array kept{::dup(STDOUT_FILENO), ::dup(STDERR_FILENO)};
  const int log = ::open(file.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0600);
  ::dup2(log, STDOUT_FILENO);
  ::dup2(log, STDERR_FILENO);
  const bool captured = output_captured();
  ::dup2(kept[0], STDOUT_FILENO);
  ::dup2(kept[1], STDERR_FILENO);
  for (const int fd : {kept[0], kept[1], log}) ::close(fd);
  return captured;
}

}  // namespace

TEST_CASE("Console: a file a script reads captures the output, the desktop session's log does not", "[app]") {
  const kirari::test::ScratchDir dir("console");
  CHECK(captured_by(dir / "errors.txt"));
  CHECK_FALSE(captured_by(dir / ".xsession-errors"));
  CHECK_FALSE(captured_by(dir / ".xsession-errors-:0"));
  CHECK_FALSE(captured_by(dir / "sddm" / "wayland-session.log"));
  CHECK_FALSE(captured_by(dir / "sddm" / "xorg-session.log"));
  CHECK(captured_by(dir / "wayland-session.log"));
}

}  // namespace kirari::app::play
#endif
