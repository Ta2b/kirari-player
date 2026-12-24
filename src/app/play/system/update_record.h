// What a copy of the player keeps of its last update, beside its own files rather than in update.toml: the
// installation under way, then the trial of the version swapped in (update_trial.h). Another copy sharing
// update.toml never reads it.
//
//   folder    <folder>/.kirari-update-trial, which follows the folder when it is moved or renamed
//   AppImage  <folder>/.<name>.kirari-trial: an image moved or renamed leaves its record and its old image
//             behind, and its trial ends there; those left beside it go at a launch (clean_install_leftovers)
//
// Lines "key value"; an unknown key is ignored, a record that does not read is an empty one.
#pragma once

#include <expected>
#include <filesystem>
#include <string>

#include "app/play/system/update_install.h"
#include "core/types.h"

namespace kirari::app::play {

struct CopyRecord {
  std::string swapping;        // an installation under way: still set at a launch, it was cut and is undone
  std::string version;         // the version in trial
  std::string previous;        // the version it replaced, listed again by Windows after a rollback
  int launches = 0;            // launches of the version in trial so far
  int failures = 0;            // those that ended before a video; kTrialFailures or more: a rollback is due
  bool pending = false;        // the last launch has not played a video yet
  bool did_not_start = false;  // swapping: the self-test failed, and the rollback did not finish
  bool empty() const { return swapping.empty() && version.empty(); }
  friend bool operator==(const CopyRecord&, const CopyRecord&) = default;
};

std::filesystem::path copy_record_path(const InstallPlace& place);
CopyRecord read_copy_record(const InstallPlace& place);
// Written atomically; an empty record removes the file.
std::expected<void, Refusal> write_copy_record(const InstallPlace& place, const CopyRecord& record);

}  // namespace kirari::app::play
