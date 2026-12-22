// The outcome of an update kept in update.toml (update_outcome.h): written in English, shown in the
// interface's language at that moment, with the texts of older versions left as they are.
#include "app/play/system/update_outcome.h"

#include <filesystem>
#include <fstream>
#include <string>
#include <utility>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/system/update_record.h"
#include "app/play/system/update_thread.h"
#include "app/play/system/update_trial.h"
#include "app/play/system/updater.h"
#include "french_ui.h"

using namespace kirari::app::play;
namespace fs = std::filesystem;

namespace {

void write(const fs::path& file, const std::string& text) {
  fs::create_directories(file.parent_path());
  std::ofstream(file, std::ios::binary) << text;
}

std::string next_notice(const fs::path& state) {
  UpdateNews news{.file = state};
  const auto notice = take_update_notice(news, UpdateMode::Ask);
  return notice ? notice->str() : std::string();
}

// A copy whose version in trial already failed once, and the file it replaced.
InstallPlace failing_trial(const fs::path& dir) {
  write(dir / "app" / "liba.so", "new");
  write(dir / "app" / "liba.so.kirari-old", "old");
  write(dir / "app" / ".kirari-update-journal", "R liba.so\n");
  const InstallPlace place{.kind = InstallKind::LinuxArchive, .target = dir / "app"};
  REQUIRE(write_copy_record(
      place, {.version = "99.0.0", .previous = "98.0.0", .launches = 1, .failures = 1, .pending = true}));
  return place;
}

}  // namespace

TEST_CASE("update outcome: a rollback is told in the language of the launch that shows it",
          "[update-outcome]") {
  const kirari::test::ScratchDir dir("outcome-rollback");
  const fs::path state = dir / "update.toml";
  SECTION("written in English, shown in French") {
    CHECK(begin_update_trial(state, failing_trial(dir.path()), "99.0.0") == TrialStep::Relaunch);
    const FrenchUi french;
    CHECK(next_notice(state).starts_with("Kirari 99.0.0 s'est arrêté 2 fois"));
  }
  SECTION("written in French, shown in English") {
    {
      const FrenchUi french;
      CHECK(begin_update_trial(state, failing_trial(dir.path()), "99.0.0") == TrialStep::Relaunch);
    }
    CHECK(next_notice(state).starts_with("Kirari 99.0.0 stopped before playing a video 2 times"));
  }
  CHECK(load_update_state(state).notice.empty());
}

TEST_CASE("update outcome: each sentence is kept in English and shown translated", "[update-outcome]") {
  for (const auto& [outcome, french] :
       {std::pair{UpdateOutcome::Installed, "Kirari 99.0.0 est installé"},
        std::pair{UpdateOutcome::NotInstalled, "Kirari 99.0.0 n'a pas pu être installé"},
        std::pair{UpdateOutcome::DoesNotStart, "Kirari 99.0.0 ne démarre pas sur cet ordinateur"},
        std::pair{UpdateOutcome::StoppedEarly, "Kirari 99.0.0 s'est arrêté 6 fois avant"},
        std::pair{UpdateOutcome::PlayedNothing, "Kirari 99.0.0 n'a lu aucune vidéo en 6 lancements"},
        std::pair{UpdateOutcome::Interrupted, "l'installation de Kirari 99.0.0 a été interrompue"}}) {
    const std::string kept = kept_outcome(outcome, "99.0.0", 6);
    CHECK(shown_outcome(kept) == kept);
    const FrenchUi ui;
    CHECK(kept_outcome(outcome, "99.0.0", 6) == kept);
    CHECK(shown_outcome(kept).starts_with(french));
    CHECK(shown_outcome(kept + " (cannot restore /x: busy)").ends_with(" (cannot restore /x: busy)"));
  }
}

TEST_CASE("update outcome: the texts an older version kept stay readable", "[update-outcome]") {
  const FrenchUi ui;
  // Already translated, or a cause that is no outcome.
  CHECK(shown_outcome("Kirari 99.0.0 est installé") == "Kirari 99.0.0 est installé");
  CHECK(shown_outcome("téléchargement : HTTP 500") == "téléchargement : HTTP 500");
  CHECK(shown_outcome("Kirari 99.0.0 is installed twice") == "Kirari 99.0.0 is installed twice");
  CHECK(shown_outcome("the update server cannot be reached") ==
        i18n::tr("the update server cannot be reached"));
  CHECK(shown_outcome("Kirari") == "Kirari");
  CHECK(shown_outcome("").empty());
}
