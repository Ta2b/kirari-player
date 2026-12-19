#include "app/play/system/update_swap.h"

#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/system/update_selftest.h"
#include "app/play/system/update_trial.h"

using namespace kirari::app::play;
namespace fs = std::filesystem;

namespace {

void write(const fs::path& file, const std::string& text) {
  fs::create_directories(file.parent_path());
  std::ofstream(file, std::ios::binary) << text;
}

std::string read(const fs::path& file) {
  std::ifstream in(file, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// An installed copy and the new version beside it.
void two_versions(const fs::path& dir) {
  write(dir / "old" / "kirari", "old player");
  write(dir / "old" / "lib" / "liba.so", "old lib");
  write(dir / "old" / "lib" / "libgone.so", "dropped");
  write(dir / "old" / "mine.txt", "the user's");
  write(dir / "old" / "kirari-files.txt", "kirari\nkirari-files.txt\nlib/liba.so\nlib/libgone.so\n");
  write(dir / "new" / "kirari", "new player");
  write(dir / "new" / "lib" / "liba.so", "new lib");
  write(dir / "new" / "lib" / "libnew.so", "added");
  write(dir / "new" / "kirari-files.txt", "kirari\nkirari-files.txt\nlib/liba.so\nlib/libnew.so\n");
}

}  // namespace

TEST_CASE("update swap: the new files in, the old ones kept until settled", "[update-swap]") {
  const kirari::test::ScratchDir dir("swap-settle");
  two_versions(dir.path());
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = dir / "old"};
  REQUIRE(swap_files(dir / "new", dir / "old", false));
  CHECK(read(dir / "old" / "kirari") == "new player");
  CHECK(read(dir / "old" / "lib" / "libnew.so") == "added");
  CHECK_FALSE(fs::exists(dir / "old" / "lib" / "libgone.so"));
  CHECK(read(dir / "old" / "mine.txt") == "the user's");
  CHECK(swap_kept(place));
  settle_swap(place);
  CHECK_FALSE(swap_kept(place));
  CHECK_FALSE(fs::exists(dir / "old" / "kirari.kirari-old"));
  CHECK_FALSE(fs::exists(dir / "old" / "lib" / "libgone.so.kirari-old"));
  CHECK(read(dir / "old" / "kirari") == "new player");
  // Nothing to undo any more.
  CHECK_FALSE(*roll_back_swap(place));
}

TEST_CASE("update swap: a rollback gives back exactly the old copy", "[update-swap]") {
  const kirari::test::ScratchDir dir("swap-rollback");
  two_versions(dir.path());
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = dir / "old"};
  REQUIRE(swap_files(dir / "new", dir / "old", false));
  const auto restored = roll_back_swap(place);
  REQUIRE(restored);
  CHECK(*restored);
  CHECK(read(dir / "old" / "kirari") == "old player");
  CHECK(read(dir / "old" / "lib" / "liba.so") == "old lib");
  CHECK(read(dir / "old" / "lib" / "libgone.so") == "dropped");
  CHECK_FALSE(fs::exists(dir / "old" / "lib" / "libnew.so"));
  CHECK_FALSE(fs::exists(dir / "old" / "lib" / "libnew.so.kirari-bad"));
  CHECK(read(dir / "old" / "mine.txt") == "the user's");
  CHECK_FALSE(swap_kept(place));
}

TEST_CASE("update swap: a swap cut in the middle is undone from its journal", "[update-swap]") {
  const kirari::test::ScratchDir dir("swap-cut");
  // The state a power cut leaves: the journal written, the player moved, the library not yet.
  write(dir / "old" / "kirari.kirari-old", "old player");
  write(dir / "old" / "kirari", "new player");
  write(dir / "old" / "lib" / "liba.so", "old lib");
  write(dir / "old" / ".kirari-update-journal", "R kirari\nR lib/liba.so\nA lib/libnew.so\nR ../outside\n");
  write(dir / "outside.kirari-old", "never touched");
  const InstallPlace place{.kind = InstallKind::WindowsZip, .target = dir / "old"};
  CHECK(swap_kept(place));
  REQUIRE(*roll_back_swap(place));
  CHECK(read(dir / "old" / "kirari") == "old player");
  CHECK(read(dir / "old" / "lib" / "liba.so") == "old lib");
  CHECK(fs::exists(dir / "outside.kirari-old"));
  CHECK_FALSE(swap_kept(place));
}

TEST_CASE("update swap: the AppImage keeps its old image until settled", "[update-swap]") {
  const kirari::test::ScratchDir dir("swap-appimage");
  const fs::path image = dir / "kirari.AppImage";
  write(image, "old image");
  write(dir / ".kirari.AppImage.99.0.0.kirari-new", "new image");
  const InstallPlace place{.kind = InstallKind::AppImage, .target = image};
  REQUIRE(swap_appimage(dir / ".kirari.AppImage.99.0.0.kirari-new", image));
  CHECK(read(image) == "new image");
  CHECK(swap_kept(place));
  REQUIRE(*roll_back_swap(place));
  CHECK(read(image) == "old image");
  CHECK_FALSE(swap_kept(place));
}

TEST_CASE("update trial: two launches without a clean closing bring the old version back", "[update-swap]") {
  const kirari::test::ScratchDir dir("trial-rollback");
  two_versions(dir.path());
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = dir / "old"};
  REQUIRE(swap_files(dir / "new", dir / "old", false));
  const fs::path state = dir / "update.toml";
  REQUIRE(save_update_state(
      state, {.latest_version = "99.0.0", .trial_version = "99.0.0", .trial_previous = "98.0.0"}));
  CHECK(begin_update_trial(state, place, "99.0.0") == TrialStep::Go);  // first launch: crashes
  CHECK(begin_update_trial(state, place, "99.0.0") == TrialStep::Go);  // second: crashes too
  CHECK(begin_update_trial(state, place, "99.0.0") == TrialStep::RolledBack);
  CHECK(read(dir / "old" / "kirari") == "old player");
  const UpdateState after = load_update_state(state);
  CHECK(after.refused_version == "99.0.0");
  CHECK(after.trial_version.empty());
  CHECK_FALSE(after.last_error.empty());
}

TEST_CASE("update trial: a clean closing keeps the new version", "[update-swap]") {
  const kirari::test::ScratchDir dir("trial-kept");
  two_versions(dir.path());
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = dir / "old"};
  REQUIRE(swap_files(dir / "new", dir / "old", false));
  const fs::path state = dir / "update.toml";
  REQUIRE(save_update_state(state, {.trial_version = "99.0.0", .trial_previous = "98.0.0"}));
  CHECK(begin_update_trial(state, place, "99.0.0") == TrialStep::Go);
  end_update_trial(state, place, "99.0.0");
  CHECK_FALSE(swap_kept(place));
  CHECK(load_update_state(state).trial_version.empty());
  CHECK(begin_update_trial(state, place, "99.0.0") == TrialStep::Go);
  CHECK(read(dir / "old" / "kirari") == "new player");
}

TEST_CASE("update trial: an installation cut at closing is undone at launch", "[update-swap]") {
  const kirari::test::ScratchDir dir("trial-cut");
  write(dir / "old" / "kirari.kirari-old", "old player");
  write(dir / "old" / "kirari", "new player");
  write(dir / "old" / ".kirari-update-journal", "R kirari\n");
  const fs::path state = dir / "update.toml";
  REQUIRE(save_update_state(state, {.swapping_version = "99.0.0"}));
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = dir / "old"};
  CHECK(begin_update_trial(state, place, "98.0.0") == TrialStep::RolledBack);
  CHECK(read(dir / "old" / "kirari") == "old player");
  const UpdateState after = load_update_state(state);
  CHECK(after.swapping_version.empty());
  CHECK(after.refused_version.empty());  // a cut is not the version's fault
}

TEST_CASE("update self-test: the swapped player must name its version", "[update-swap]") {
  CHECK(answers_version("kirari 0.14.0\n", "0.14.0"));
  CHECK_FALSE(answers_version("kirari 0.13.0", "0.14.0"));
  CHECK_FALSE(answers_version("error while loading shared libraries", "0.14.0"));
#ifndef _WIN32
  // A program that does not exist, or one that answers something else, does not pass.
  CHECK_FALSE(run_self_test("/nonexistent/kirari", "0.14.0"));
  CHECK_FALSE(run_self_test("/bin/true", "0.14.0"));
#endif
}
