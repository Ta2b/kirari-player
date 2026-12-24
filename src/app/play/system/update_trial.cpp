// The trial of an installed update (interface in update_trial.h).
#include "app/play/system/update_trial.h"

#include <algorithm>
#include <string>
#include <tuple>

#include "app/play/player/single_instance.h"
#include "app/play/system/update_outcome.h"
#include "app/play/system/update_record.h"
#include "app/play/system/update_selftest.h"
#include "app/play/system/update_swap.h"
#include "core/log.h"

namespace kirari::app::play {
namespace {

// The old files back; the copy forgets its record, update.toml says why at the next video. A rollback that
// cannot finish (a file held under Windows) keeps the record, marked as due, to try again at the next launch,
// and this launch stops: the folder is mixed. A swap no longer kept (its journal gone) has nothing to bring
// back: the record goes, without a word.
TrialStep roll_back(const std::filesystem::path& state_file, const InstallPlace& place, CopyRecord record,
                    const std::string& refused, const std::string& why) {
  if (!swap_kept(place)) {
    log_channel("app")->warn("update: nothing to bring back ({})", why);  // i18n-ok: log
    std::ignore = write_copy_record(place, {});
    return TrialStep::Go;
  }
  // refused: the version is given up. Otherwise its installation was cut in the middle, and what it had
  // already moved returns to the prepared update.
  const std::filesystem::path prepared =
      refused.empty() ? prepared_here(load_update_state(state_file), place) : std::filesystem::path();
  const auto restored = roll_back_swap(place, prepared);
  if (!restored || swap_kept(place)) {
    const std::string detail = restored ? why : why + " (" + restored.error().detail + ")";
    log_channel("app")->error("update: rollback unfinished: {}", detail);  // i18n-ok: log
    if (!record.version.empty()) record.failures = std::max(record.failures, kTrialFailures);
    record.pending = false;
    std::ignore = write_copy_record(place, record);
    std::ignore = change_update_state(state_file, [&](UpdateState& s) { s.last_error = detail; });
    return TrialStep::Broken;
  }
  // An image swap cut before its rename: the backup was the image in place, which never changed.
  if (!*restored && place.kind == InstallKind::AppImage) {
    std::ignore = write_copy_record(place, {});
    return TrialStep::Go;
  }
  if (!record.previous.empty()) set_listed_version(place, record.previous);
  log_channel("app")->warn("update: {}", why);  // i18n-ok: log
  std::ignore = write_copy_record(place, {});
  std::ignore = change_update_state(state_file, [&](UpdateState& s) {
    if (!refused.empty()) s.refused_version = refused;
    if (!prepared.empty() && !prepared_whole(prepared, place)) forget_ready(s);
    s.last_error = why;
    s.notice = why;
  });
  return TrialStep::Relaunch;
}

std::string failed_message(const CopyRecord& record) {
  return kept_outcome(UpdateOutcome::StoppedEarly, record.version, kTrialFailures);
}

// A version other than the two the record knows runs: installed by hand over the copy. What the record kept
// is not brought back over it.
TrialStep forget_over_hand_install(const InstallPlace& place, std::string_view installed) {
  log_channel("app")->info("update: {} installed by hand, the kept files go", installed);  // i18n-ok: log
  settle_swap(place);
  std::ignore = write_copy_record(place, {});
  return TrialStep::Go;
}

// The next launch of the version in trial counted, or the old one back.
TrialStep judge_trial(const std::filesystem::path& state_file, const InstallPlace& place, CopyRecord record,
                      std::string_view installed) {
  const bool known = installed == record.version || installed == record.previous;
  // A rollback already due and unfinished: tried again by either version (the old player comes back first,
  // the rest may still be new).
  if (record.failures >= kTrialFailures && swap_kept(place)) {
    if (!known) return forget_over_hand_install(place, installed);
    return roll_back(state_file, place, record, record.version, failed_message(record));
  }
  if (record.version != installed) {
    // The version it replaced: put back by hand, or a player started from the old files just before the swap,
    // which got here right after it.
    if (known && run_self_test(installed_executable(place), record.version)) {
      log_channel("app")->info("update: {} started before {} was installed, the player starts again",
                               installed, record.version);  // i18n-ok: log
      return TrialStep::Relaunch;
    }
    return forget_over_hand_install(place, installed);
  }
  // Pending: the last launch ended before it played a video, however it ended.
  const int failures = record.failures + (record.pending ? 1 : 0);
  if (failures >= kTrialFailures) {
    record.failures = failures;
    return roll_back(state_file, place, record, record.version, failed_message(record));
  }
  if (record.launches >= kTrialLaunches)
    return roll_back(state_file, place, record, record.version,
                     kept_outcome(UpdateOutcome::PlayedNothing, record.version, kTrialLaunches));
  ++record.launches;
  record.failures = failures;
  record.pending = true;
  std::ignore = write_copy_record(place, record);
  return TrialStep::Go;
}

TrialStep judge(const std::filesystem::path& state_file, const InstallPlace& place,
                std::string_view installed) {
  const CopyRecord record = read_copy_record(place);
  if (!record.swapping.empty()) {
    if (installed != record.swapping && installed != record.previous)
      return forget_over_hand_install(place, installed);
    // A self-test that failed, its rollback unfinished, or an installation cut in the middle.
    if (record.did_not_start)
      return roll_back(state_file, place, record, record.swapping,
                       kept_outcome(UpdateOutcome::DoesNotStart, record.swapping));
    return roll_back(state_file, place, record, {},
                     kept_outcome(UpdateOutcome::Interrupted, record.swapping));
  }
  if (!record.version.empty()) return judge_trial(state_file, place, record, installed);
  // A swap kept that no record names (the record lost): the version in place is the one that runs.
  if (swap_kept(place)) settle_swap(place);
  return TrialStep::Go;
}

void keep_trial(const InstallPlace& place, std::string_view installed) {
  settle_swap(place);
  std::ignore = write_copy_record(place, {});
  // Again: the version replaced, which installed this one, may not write all of them.
  set_listed_version(place, installed);
  log_channel("app")->info("update: {} kept", installed);  // i18n-ok: log
}

}  // namespace

TrialStep begin_update_trial(const std::filesystem::path& state_file, const InstallPlace& place) {
  return begin_update_trial(state_file, place, installed_version());
}

TrialStep begin_update_trial(const std::filesystem::path& state_file, const InstallPlace& place,
                             std::string_view installed) {
  if (place.kind == InstallKind::Elsewhere) return TrialStep::Go;
  // The closing player is installing: this process was started from the old files. Once it is done, the
  // player starts again on the files in place. A process that dies releases the lock.
  auto locked = lock_install(state_file.parent_path(), false);
  if (!locked && locked.error().code == RefusalCode::CacheBusy) {
    log_channel("app")->info("update: waiting for the installation in progress");  // i18n-ok: log
    keep_files_for_relaunch();
    locked = lock_install(state_file.parent_path(), true);
    if (!locked && locked.error().code == RefusalCode::CacheBusy) return TrialStep::Busy;
    return TrialStep::Relaunch;
  }
  if (!locked) return TrialStep::Go;
  return judge(state_file, place, installed);
}

bool on_trial_here(const InstallPlace& place, std::string_view installed) {
  const CopyRecord record = read_copy_record(place);
  return record.swapping.empty() && !record.version.empty() && record.version == installed &&
         record.failures < kTrialFailures;
}

void prove_trial_launch(const InstallPlace& place) {
  prove_trial_launch(place, installed_version());
}

void prove_trial_launch(const InstallPlace& place, std::string_view installed) {
  CopyRecord record = read_copy_record(place);
  if (!record.pending || !on_trial_here(place, installed)) return;
  record.pending = false;
  std::ignore = write_copy_record(place, record);
}

void end_update_trial(const std::filesystem::path& state_file, const InstallPlace& place) {
  end_update_trial(state_file, place, installed_version());
}

void end_update_trial(const std::filesystem::path& state_file, const InstallPlace& place,
                      std::string_view installed) {
  if (!on_trial_here(place, installed)) return;
  const auto locked = lock_install(state_file.parent_path(), true);
  if (!locked || !on_trial_here(place, installed)) return;
  keep_trial(place, installed);
}

void close_update_trial(const InstallPlace& place, const onnx::KeyLock& held) {
  close_update_trial(place, held, installed_version());
}

void close_update_trial(const InstallPlace& place, const onnx::KeyLock& held, std::string_view installed) {
  static_cast<void>(held);
  if (!on_trial_here(place, installed)) return;
  CopyRecord record = read_copy_record(place);
  // Closed before a video: neither a failure nor a proof.
  if (record.pending) {
    record.pending = false;
    std::ignore = write_copy_record(place, record);
    return;
  }
  keep_trial(place, installed);
}

}  // namespace kirari::app::play
