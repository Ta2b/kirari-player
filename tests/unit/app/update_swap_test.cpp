#include "app/play/system/update_swap.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/system/update_record.h"
#include "app/play/system/update_selftest.h"
#include "app/play/system/update_trial.h"
#include "core/text_file.h"
#include "core/utf8_path.h"

using namespace kirari::app::play;
namespace fs = std::filesystem;

namespace {

// The player's name in the package: the swap puts it in last and brings it back first.
#ifdef _WIN32
const std::string kP = "kirari.exe";
#else
const std::string kP = "kirari";
#endif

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
  write(dir / "old" / kP, "old player");
  write(dir / "old" / "lib" / "liba.so", "old lib");
  write(dir / "old" / "lib" / "libgone.so", "dropped");
  write(dir / "old" / "mine.txt", "the user's");
  write(dir / "old" / "kirari-files.txt", kP + "\nkirari-files.txt\nlib/liba.so\nlib/libgone.so\n");
  write(dir / "new" / kP, "new player");
  write(dir / "new" / "lib" / "liba.so", "new lib");
  write(dir / "new" / "lib" / "libnew.so", "added");
  write(dir / "new" / "kirari-files.txt", kP + "\nkirari-files.txt\nlib/liba.so\nlib/libnew.so\n");
}

}  // namespace

TEST_CASE("update swap: the new files in, the old ones kept until settled", "[update-swap]") {
  const kirari::test::ScratchDir dir("swap-settle");
  two_versions(dir.path());
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = dir / "old"};
  REQUIRE(swap_files(dir / "new", dir / "old", false));
  CHECK(read(dir / "old" / kP) == "new player");
  CHECK(read(dir / "old" / "lib" / "libnew.so") == "added");
  CHECK_FALSE(fs::exists(dir / "old" / "lib" / "libgone.so"));
  CHECK(read(dir / "old" / "mine.txt") == "the user's");
  CHECK(swap_kept(place));
  settle_swap(place);
  CHECK_FALSE(swap_kept(place));
  CHECK_FALSE(fs::exists(dir / "old" / (kP + ".kirari-old")));
  CHECK_FALSE(fs::exists(dir / "old" / "lib" / "libgone.so.kirari-old"));
  CHECK(read(dir / "old" / kP) == "new player");
  // Nothing to undo any more.
  CHECK_FALSE(*roll_back_swap(place));
}

TEST_CASE("update swap: an old file that does not go at once goes at a later launch", "[update-swap]") {
  const kirari::test::ScratchDir dir("swap-settle-held");
  two_versions(dir.path());
  const InstallPlace place{.kind = InstallKind::WindowsZip, .target = dir / "old"};
  REQUIRE(swap_files(dir / "new", dir / "old", false));
  const fs::path held = dir / "old" / "lib" / "libgone.so.kirari-old";
  fail_renames_for_tests("libgone.so");  // an antivirus holds the old library
  settle_swap(place);
  fail_renames_for_tests("");
  REQUIRE(fs::exists(held));
  CHECK_FALSE(swap_kept(place));
  // Released: the next launch knows its name, although the new version does not list it.
  remove_set_aside(dir / "old");
  CHECK_FALSE(fs::exists(held));
  CHECK(read(dir / "old" / kP) == "new player");
}

TEST_CASE("update swap: a rollback gives back exactly the old copy", "[update-swap]") {
  const kirari::test::ScratchDir dir("swap-rollback");
  two_versions(dir.path());
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = dir / "old"};
  REQUIRE(swap_files(dir / "new", dir / "old", false));
  const auto restored = roll_back_swap(place);
  REQUIRE(restored);
  CHECK(*restored);
  CHECK(read(dir / "old" / kP) == "old player");
  CHECK(read(dir / "old" / "lib" / "liba.so") == "old lib");
  CHECK(read(dir / "old" / "lib" / "libgone.so") == "dropped");
  CHECK_FALSE(fs::exists(dir / "old" / "lib" / "libnew.so"));
  CHECK_FALSE(fs::exists(dir / "old" / "lib" / "libnew.so.kirari-bad"));
  CHECK(read(dir / "old" / "mine.txt") == "the user's");
  CHECK_FALSE(swap_kept(place));
}

TEST_CASE("update swap: a swap that fails gives the new files back to where they came from",
          "[update-swap]") {
  // Each file held in turn, so the swap stops at every place of the folder's order.
  for (const std::string& held : {kP, std::string("liba.so"), std::string("libgone.so"),
                                  std::string("libnew.so"), std::string("kirari-files.txt")}) {
    INFO(held);
    const kirari::test::ScratchDir dir("swap-given-back");
    two_versions(dir.path());
    fail_renames_for_tests(held);
    const auto refused = swap_files(dir / "new", dir / "old", false);
    fail_renames_for_tests("");
    CHECK_FALSE(refused);
    CHECK_FALSE(swap_kept({.kind = InstallKind::LinuxArchive, .target = dir / "old"}));
    CHECK(read(dir / "old" / kP) == "old player");
    CHECK(read(dir / "old" / "lib" / "liba.so") == "old lib");
    CHECK(read(dir / "old" / "lib" / "libgone.so") == "dropped");
    CHECK_FALSE(fs::exists(dir / "old" / "lib" / "libnew.so"));
    CHECK(read(dir / "new" / kP) == "new player");
    CHECK(read(dir / "new" / "lib" / "liba.so") == "new lib");
    CHECK(read(dir / "new" / "lib" / "libnew.so") == "added");
    CHECK(read(dir / "new" / "kirari-files.txt").contains("libnew.so"));
    // The second attempt, the file released, puts the whole version in.
    REQUIRE(swap_files(dir / "new", dir / "old", false));
    CHECK(read(dir / "old" / kP) == "new player");
    CHECK(read(dir / "old" / "lib" / "liba.so") == "new lib");
    CHECK(read(dir / "old" / "lib" / "libnew.so") == "added");
  }
}

TEST_CASE("update swap: Windows lists the player by its name and its version in place", "[update-swap]") {
  const auto listed = listed_values("99.0.0");
  CHECK(std::ranges::contains(listed, std::pair<std::string_view, std::string>("DisplayVersion", "99.0.0")));
  CHECK(std::ranges::contains(listed,
                              std::pair<std::string_view, std::string>("DisplayName", "Kirari Player")));
}

TEST_CASE("update swap: a swap cut in the middle is undone from its journal", "[update-swap]") {
  const kirari::test::ScratchDir dir("swap-cut");
  // The state a power cut leaves: the journal written, the player moved, the library not yet.
  write(dir / "old" / (kP + ".kirari-old"), "old player");
  write(dir / "old" / kP, "new player");
  write(dir / "old" / "lib" / "liba.so", "old lib");
  write(dir / "old" / ".kirari-update-journal",
        "R " + kP + "\nR lib/liba.so\nA lib/libnew.so\nR ../outside\n");
  write(dir / "outside.kirari-old", "never touched");
  const InstallPlace place{.kind = InstallKind::WindowsZip, .target = dir / "old"};
  CHECK(swap_kept(place));
  REQUIRE(*roll_back_swap(place));
  CHECK(read(dir / "old" / kP) == "old player");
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

// The copy as the closing leaves it: 99.0.0 swapped in, in trial.
InstallPlace installed_in_trial(const fs::path& dir) {
  two_versions(dir);
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = dir / "old"};
  REQUIRE(swap_files(dir / "new", dir / "old", false));
  REQUIRE(write_copy_record(place, {.version = "99.0.0", .previous = "98.0.0"}));
  return place;
}

TEST_CASE("update trial: two launches that end before a video bring the old version back", "[update-swap]") {
  const kirari::test::ScratchDir dir("trial-rollback");
  const InstallPlace place = installed_in_trial(dir.path());
  const fs::path state = dir / "update.toml";
  REQUIRE(save_update_state(state, {.latest_version = "99.0.0"}));
  // A crash, an error shown then the exit, the process killed: the same for the trial.
  CHECK(begin_update_trial(state, place, "99.0.0") == TrialStep::Go);
  CHECK(blocked_here(place));
  CHECK(begin_update_trial(state, place, "99.0.0") == TrialStep::Go);        // the first ended before a video
  CHECK(begin_update_trial(state, place, "99.0.0") == TrialStep::Relaunch);  // the second
  CHECK(read(dir / "old" / kP) == "old player");
  const UpdateState after = load_update_state(state);
  CHECK(after.refused_version == "99.0.0");
  CHECK_FALSE(after.notice.empty());  // said at the next video
  CHECK(read_copy_record(place).empty());
  // The version that fixes it installs as usual.
  CHECK_FALSE(blocked_here(place));
}

TEST_CASE("update trial: a launch that played a video is not a failure, however it ends", "[update-swap]") {
  const kirari::test::ScratchDir dir("trial-proved");
  const InstallPlace place = installed_in_trial(dir.path());
  const fs::path state = dir / "update.toml";
  // Each launch plays a few seconds, then the system shuts down.
  for (int launch = 0; launch < kTrialLaunches; ++launch) {
    CHECK(begin_update_trial(state, place, "99.0.0") == TrialStep::Go);
    prove_trial_launch(place, "99.0.0");
  }
  CHECK(read(dir / "old" / kP) == "new player");
  CHECK(read_copy_record(place).failures == 0);
  // Never a minute of video nor a clean closing: after kTrialLaunches launches, the old version is back.
  CHECK(begin_update_trial(state, place, "99.0.0") == TrialStep::Relaunch);
  CHECK(read(dir / "old" / kP) == "old player");
}

TEST_CASE("update trial: a clean closing without a video counts for nothing", "[update-swap]") {
  const kirari::test::ScratchDir dir("trial-home");
  const InstallPlace place = installed_in_trial(dir.path());
  const fs::path state = dir / "update.toml";
  for (int launch = 0; launch < 3; ++launch) {
    CHECK(begin_update_trial(state, place, "99.0.0") == TrialStep::Go);
    const auto held = lock_install(dir.path(), true);
    REQUIRE(held);
    close_update_trial(place, *held, "99.0.0");
  }
  CHECK(swap_kept(place));
  CHECK(read_copy_record(place).failures == 0);
  CHECK(read_copy_record(place).version == "99.0.0");
}

TEST_CASE("update trial: a clean closing after a video keeps the new version", "[update-swap]") {
  const kirari::test::ScratchDir dir("trial-kept");
  const InstallPlace place = installed_in_trial(dir.path());
  const fs::path state = dir / "update.toml";
  CHECK(begin_update_trial(state, place, "99.0.0") == TrialStep::Go);
  prove_trial_launch(place, "99.0.0");
  {
    const auto held = lock_install(dir.path(), true);
    REQUIRE(held);
    close_update_trial(place, *held, "99.0.0");
  }
  CHECK_FALSE(swap_kept(place));
  CHECK(read_copy_record(place).empty());
  CHECK(begin_update_trial(state, place, "99.0.0") == TrialStep::Go);
  CHECK(read(dir / "old" / kP) == "new player");
}

TEST_CASE("update trial: a minute of video keeps the new version", "[update-swap]") {
  const kirari::test::ScratchDir dir("trial-minute");
  const InstallPlace place = installed_in_trial(dir.path());
  const fs::path state = dir / "update.toml";
  CHECK(begin_update_trial(state, place, "99.0.0") == TrialStep::Go);
  end_update_trial(state, place, "99.0.0");
  CHECK_FALSE(swap_kept(place));
  CHECK(read_copy_record(place).empty());
}

TEST_CASE("update trial: the player goes in after what it needs, before what the old one needed goes",
          "[update-swap]") {
  const kirari::test::ScratchDir dir("swap-order");
  two_versions(dir.path());
  REQUIRE(swap_files(dir / "new", dir / "old", false));
  // The journal lists the moves in their order. Before the player, everything the new one needs, and first
  // what the old one does not know; after it, the library the old one still needed.
  const auto journal = kirari::core::read_text_file(dir / "old" / std::string(kSwapJournal));
  REQUIRE(journal);
  CHECK(journal->starts_with("A lib/libnew.so\n"));
  CHECK(journal->ends_with("R " + kP + "\nR lib/libgone.so\n"));
}

TEST_CASE("update trial: an unfinished rollback is tried again by the old player, nothing missing meanwhile",
          "[update-swap]") {
  const kirari::test::ScratchDir dir("trial-unfinished");
  const InstallPlace place = installed_in_trial(dir.path());
  REQUIRE(write_copy_record(
      place, {.version = "99.0.0", .previous = "98.0.0", .launches = 1, .failures = 1, .pending = true}));
  const fs::path state = dir / "update.toml";
  // The second failed launch: lib/liba.so cannot come back (held, as under Windows).
  fail_renames_for_tests("liba.so.kirari-old");
  CHECK(begin_update_trial(state, place, "99.0.0") == TrialStep::Broken);  // said, and the launch stops
  fail_renames_for_tests("");
  CHECK(read(dir / "old" / kP) == "old player");              // the player came back first
  CHECK(read(dir / "old" / "lib" / "liba.so") == "new lib");  // the new library stays until then
  CHECK(swap_kept(place));
  CHECK(read_copy_record(place).failures == kTrialFailures);
  // The next launch is the old player: the rollback goes on, nothing is settled.
  CHECK(begin_update_trial(state, place, "98.0.0") == TrialStep::Relaunch);
  CHECK(read(dir / "old" / "lib" / "liba.so") == "old lib");
  CHECK(read(dir / "old" / "lib" / "libgone.so") == "dropped");
  CHECK_FALSE(fs::exists(dir / "old" / "lib" / "libnew.so"));
  CHECK_FALSE(swap_kept(place));
  CHECK(read_copy_record(place).empty());
  CHECK(load_update_state(state).refused_version == "99.0.0");
}

TEST_CASE("update trial: a rollback due is not carried on over a version installed by hand",
          "[update-swap]") {
  const kirari::test::ScratchDir dir("trial-by-hand");
  const InstallPlace place = installed_in_trial(dir.path());
  REQUIRE(write_copy_record(
      place, {.version = "99.0.0", .previous = "98.0.0", .launches = 1, .failures = 1, .pending = true}));
  const fs::path state = dir / "update.toml";
  fail_renames_for_tests("liba.so.kirari-old");
  CHECK(begin_update_trial(state, place, "99.0.0") == TrialStep::Broken);
  fail_renames_for_tests("");
  REQUIRE(swap_kept(place));
  // The user unpacks 100.0.0 over the folder: the journal, the kept files and the record stay.
  write(dir / "old" / kP, "v100 player");
  write(dir / "old" / "lib" / "liba.so", "v100 lib");
  write(dir / "old" / "lib" / "libnew.so", "v100 libnew");
  write(dir / "old" / "kirari-files.txt", kP + "\nlib/liba.so\nlib/libnew.so\n");
  CHECK(begin_update_trial(state, place, "100.0.0") == TrialStep::Go);
  CHECK(read(dir / "old" / kP) == "v100 player");
  CHECK(read(dir / "old" / "lib" / "liba.so") == "v100 lib");
  CHECK(read(dir / "old" / "lib" / "libnew.so") == "v100 libnew");
  CHECK_FALSE(swap_kept(place));
  CHECK(read_copy_record(place).empty());
}

TEST_CASE("update trial: a rollback with nothing left to bring back says nothing", "[update-swap]") {
  const kirari::test::ScratchDir dir("trial-nothing");
  const InstallPlace place = installed_in_trial(dir.path());
  settle_swap(place);  // the kept files are gone (removed by hand)
  REQUIRE(
      write_copy_record(place, {.version = "99.0.0", .previous = "98.0.0", .failures = 1, .pending = true}));
  const fs::path state = dir / "update.toml";
  CHECK(begin_update_trial(state, place, "99.0.0") == TrialStep::Go);
  CHECK(read_copy_record(place).empty());
  CHECK(load_update_state(state).notice.empty());
  CHECK(load_update_state(state).refused_version.empty());
}

TEST_CASE("update trial: a self-test whose rollback did not finish says why at the next launch",
          "[update-swap]") {
  const kirari::test::ScratchDir dir("trial-selftest-left");
  two_versions(dir.path());
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = dir / "old"};
  REQUIRE(swap_files(dir / "new", dir / "old", false));
  REQUIRE(write_copy_record(place, {.swapping = "99.0.0", .previous = "98.0.0", .did_not_start = true}));
  const fs::path state = dir / "update.toml";
  CHECK(begin_update_trial(state, place, "98.0.0") == TrialStep::Relaunch);
  CHECK(read(dir / "old" / kP) == "old player");
  const UpdateState after = load_update_state(state);
  CHECK(after.refused_version == "99.0.0");
  CHECK(after.notice.contains("does not start"));
}

TEST_CASE("update trial: an AppImage swap cut before its rename starts as it is", "[update-swap]") {
  const kirari::test::ScratchDir dir("trial-appimage-link");
  const fs::path image = dir / "apps" / "Kirari.AppImage";
  write(image, "98 image");
  const InstallPlace place{.kind = InstallKind::AppImage, .target = image};
  // The cut came after the record and the link, before the rename: the backup is the image in place.
  REQUIRE(write_copy_record(place, {.swapping = "99.0.0", .previous = "98.0.0"}));
  fs::create_hard_link(image, appimage_backup(image));
  const fs::path state = dir / "update.toml";
  CHECK(begin_update_trial(state, place, "98.0.0") == TrialStep::Go);
  CHECK(read(image) == "98 image");
  CHECK_FALSE(swap_kept(place));
  CHECK(read_copy_record(place).empty());
}

TEST_CASE("update trial: an AppImage backup copy cut short is never put back", "[update-swap]") {
  const kirari::test::ScratchDir dir("trial-appimage-copy");
  const fs::path image = dir / "apps" / "Kirari.AppImage";
  write(image, "98 image, two hundred megabytes");
  const InstallPlace place{.kind = InstallKind::AppImage, .target = image};
  REQUIRE(write_copy_record(place, {.swapping = "99.0.0", .previous = "98.0.0"}));
  // Without links, the backup is copied under a temporary name first: a cut leaves only that.
  fs::path partial = appimage_backup(image);
  partial += ".kirari-part";
  write(partial, "98 ima");
  const fs::path state = dir / "update.toml";
  CHECK(begin_update_trial(state, place, "98.0.0") == TrialStep::Go);
  CHECK(read(image) == "98 image, two hundred megabytes");
}

TEST_CASE("update trial: an installation cut at closing is undone at launch", "[update-swap]") {
  const kirari::test::ScratchDir dir("trial-cut");
  write(dir / "old" / (kP + ".kirari-old"), "old player");
  write(dir / "old" / kP, "new player");
  write(dir / "old" / ".kirari-update-journal", "R " + kP + "\n");
  const fs::path state = dir / "update.toml";
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = dir / "old"};
  REQUIRE(write_copy_record(place, {.swapping = "99.0.0", .previous = "98.0.0"}));
  CHECK(begin_update_trial(state, place, "98.0.0") == TrialStep::Relaunch);
  CHECK(read(dir / "old" / kP) == "old player");
  CHECK(read_copy_record(place).empty());
  CHECK(load_update_state(state).refused_version.empty());  // a cut is not the version's fault
}

TEST_CASE("update trial: an installation cut at closing leaves its update ready to install",
          "[update-swap]") {
  const kirari::test::ScratchDir dir("trial-cut-ready");
  two_versions(dir.path());
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = dir / "old"};
  const fs::path prepared = dir / "old" / ".kirari-update" / "99.0.0" / "kirari";
  fs::create_directories(prepared.parent_path());
  fs::rename(dir / "new", prepared);
  const fs::path state = dir / "update.toml";
  REQUIRE(save_update_state(state, {.latest_version = "99.0.0",
                                    .ready_version = "99.0.0",
                                    .ready_path = kirari::core::to_utf8(prepared)}));
  // A power cut after a file added and one replaced: the player and the rest have not moved.
  const auto cut = [&] {
    write(dir / "old" / ".kirari-update-journal",
          "A lib/libnew.so\nR lib/liba.so\nR kirari-files.txt\nR " + kP + "\nR lib/libgone.so\n");
    fs::rename(prepared / "lib" / "libnew.so", dir / "old" / "lib" / "libnew.so");
    fs::rename(dir / "old" / "lib" / "liba.so", dir / "old" / "lib" / "liba.so.kirari-old");
    fs::rename(prepared / "lib" / "liba.so", dir / "old" / "lib" / "liba.so");
    REQUIRE(write_copy_record(place, {.swapping = "99.0.0", .previous = "98.0.0"}));
  };
  cut();
  CHECK(begin_update_trial(state, place, "98.0.0") == TrialStep::Relaunch);
  CHECK(read(dir / "old" / "lib" / "liba.so") == "old lib");
  CHECK_FALSE(fs::exists(dir / "old" / "lib" / "libnew.so"));
  // What "ready" says is true: the next installation finds every file.
  CHECK(load_update_state(state).ready_version == "99.0.0");
  CHECK(prepared_whole(prepared, place));
  CHECK(read(prepared / "lib" / "liba.so") == "new lib");
  // A tree that lacks a file all the same is no longer called ready.
  cut();
  fs::remove(prepared / kP);
  CHECK(begin_update_trial(state, place, "98.0.0") == TrialStep::Relaunch);
  CHECK(load_update_state(state).ready_version.empty());
}

TEST_CASE("update trial: each copy keeps its own trial", "[update-swap]") {
  const kirari::test::ScratchDir dir("trial-copies");
  const InstallPlace x = installed_in_trial(dir.path());
  write(dir / "y" / (kP + ".kirari-old"), "old player");
  write(dir / "y" / kP, "new player");
  write(dir / "y" / ".kirari-update-journal", "R " + kP + "\n");
  const InstallPlace y{.kind = InstallKind::LinuxArchive, .target = dir / "y"};
  REQUIRE(write_copy_record(y, {.swapping = "99.0.0", .previous = "98.0.0"}));
  const fs::path state = dir / "update.toml";
  // Y's cut installation cannot be undone at once: X's trial is untouched.
  fail_renames_for_tests("y/" + kP + ".kirari-old");
  CHECK(begin_update_trial(state, y, "98.0.0") == TrialStep::Broken);
  fail_renames_for_tests("");
  CHECK(read_copy_record(x) == CopyRecord{.version = "99.0.0", .previous = "98.0.0"});
  // Then undone: X's trial is still untouched, and X goes on with it.
  CHECK(begin_update_trial(state, y, "98.0.0") == TrialStep::Relaunch);
  CHECK(read(dir / "y" / kP) == "old player");
  CHECK(read_copy_record(x).version == "99.0.0");
  CHECK(begin_update_trial(state, x, "99.0.0") == TrialStep::Go);
  end_update_trial(state, x, "99.0.0");
  CHECK_FALSE(swap_kept(x));
  CHECK_FALSE(blocked_here(x));
  // An AppImage beside them has nothing to do with either.
  const InstallPlace image{.kind = InstallKind::AppImage, .target = dir / "kirari.AppImage"};
  CHECK(read_copy_record(image).empty());
  CHECK_FALSE(blocked_here(image));
}

TEST_CASE("update trial: a copy moved during its trial takes its trial along", "[update-swap]") {
  const kirari::test::ScratchDir dir("trial-moved");
  installed_in_trial(dir.path());
  const fs::path state = dir / "update.toml";
  fs::rename(dir / "old", dir / "moved");  // the user moves the portable folder
  const InstallPlace moved{.kind = InstallKind::LinuxArchive, .target = dir / "moved"};
  CHECK(begin_update_trial(state, moved, "99.0.0") == TrialStep::Go);
  CHECK(read_copy_record(moved).launches == 1);
  end_update_trial(state, moved, "99.0.0");  // a minute of video
  CHECK_FALSE(swap_kept(moved));
  CHECK_FALSE(blocked_here(moved));  // the next version installs here
}

TEST_CASE("update trial: a launch during the installation waits for it, then starts again", "[update-swap]") {
  const kirari::test::ScratchDir dir("trial-wait");
  const fs::path state = dir / "update.toml";
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = dir / "old"};
  REQUIRE(write_copy_record(place, {.swapping = "99.0.0"}));
  std::atomic<bool> held{false};
  std::jthread installing([&] {
    auto locked = lock_install(dir.path(), true);
    REQUIRE(locked);
    held.store(true);
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    // The installation ends cleanly: the mark goes before the lock is let go.
    REQUIRE(write_copy_record(place, {.version = "99.0.0"}));
  });
  while (!held.load()) std::this_thread::yield();
  const auto from = std::chrono::steady_clock::now();
  CHECK(begin_update_trial(state, place, "98.0.0") == TrialStep::Relaunch);
  CHECK(std::chrono::steady_clock::now() - from >= std::chrono::milliseconds(200));
  installing.join();
  // The interrupted mark was not taken for a cut installation: the files of the other process stay.
  CHECK(read_copy_record(place).version == "99.0.0");
}

#ifndef _WIN32
// Started from the old files just before the swap, it takes the install lock right after it.
TEST_CASE("update trial: an old player started before the swap keeps the way back", "[update-swap]") {
  const kirari::test::ScratchDir dir("trial-old-process");
  const InstallPlace place = installed_in_trial(dir.path());
  const fs::path state = dir / "update.toml";
  const fs::path player = installed_executable(place);
  const auto answering = [&](const std::string& version) {
    write(player, "#!/bin/sh\necho kirari " + version + "\n");
    fs::permissions(player, fs::perms::owner_all);
  };
  answering("99.0.0");
  CHECK(begin_update_trial(state, place, "98.0.0") == TrialStep::Relaunch);
  CHECK(swap_kept(place));
  CHECK(read_copy_record(place).version == "99.0.0");
  CHECK(read_copy_record(place).launches == 0);
  // The same version put back by hand over the copy: what was kept goes, as before.
  answering("98.0.0");
  CHECK(begin_update_trial(state, place, "98.0.0") == TrialStep::Go);
  CHECK_FALSE(swap_kept(place));
  CHECK(read_copy_record(place).empty());
}
#endif

TEST_CASE("update self-test: the swapped player must name its version", "[update-swap]") {
  CHECK(answers_version("kirari 0.14.0\n", "0.14.0"));
  CHECK_FALSE(answers_version("kirari 0.13.0", "0.14.0"));
  CHECK_FALSE(answers_version("error while loading shared libraries", "0.14.0"));
#ifndef _WIN32
  // A program that does not exist, or one that answers something else, does not pass.
  CHECK_FALSE(run_self_test("/nonexistent/kirari", "0.14.0"));
  CHECK_FALSE(run_self_test("/bin/true", "0.14.0"));
#endif
#ifdef KIRARI_PLAYER_EXE
  // The real player answers for its own version, and only for it.
  CHECK(run_self_test(KIRARI_PLAYER_EXE, installed_version()));
  CHECK_FALSE(run_self_test(KIRARI_PLAYER_EXE, "99.0.0"));
#endif
}

TEST_CASE("update swap: on a case-insensitive file system, a renamed case is not obsolete (D39-10)",
          "[update-swap]") {
  const kirari::test::ScratchDir dir("swap-case");
  write(dir / "old" / kP, "old player");
  write(dir / "old" / "Foo.dll", "old foo");
  write(dir / "old" / "Gone.DLL", "dropped");
  write(dir / "old" / "kirari-files.txt", kP + "\nkirari-files.txt\nFoo.dll\nGone.DLL\n");
  write(dir / "new" / kP, "new player");
  write(dir / "new" / "foo.dll", "new foo");
  write(dir / "new" / "kirari-files.txt", kP + "\nkirari-files.txt\nfoo.dll\n");
  REQUIRE(swap_files(dir / "new", dir / "old", /*case_insensitive=*/true));
  // Foo.dll is the incoming foo.dll under another case: not set aside as obsolete. Checked in the journal,
  // which names each file set aside as written: on a case-insensitive disk, foo.dll replaces Foo.dll and
  // keeps it as foo.dll.kirari-old, a name that Foo.dll.kirari-old also finds there.
  const auto journal = kirari::core::read_text_file(dir / "old" / std::string(kSwapJournal));
  REQUIRE(journal);
  CHECK_FALSE(journal->contains("Foo.dll"));
  CHECK(read(dir / "old" / "foo.dll") == "new foo");
  // Gone.DLL is set aside under its own name, as written in the list.
  CHECK_FALSE(fs::exists(dir / "old" / "Gone.DLL"));
  CHECK(read(dir / "old" / "Gone.DLL.kirari-old") == "dropped");
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = dir / "old"};
  REQUIRE(roll_back_swap(place));
  CHECK(read(dir / "old" / "Gone.DLL") == "dropped");
  CHECK(read(dir / "old" / kP) == "old player");
}
