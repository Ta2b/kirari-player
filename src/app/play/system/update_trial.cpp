// The trial of an installed update (interface in update_trial.h).
#include "app/play/system/update_trial.h"

#include <string>
#include <system_error>

#include "app/play/i18n/i18n.h"
#include "app/play/system/update_swap.h"
#include "core/log.h"
#include "core/utf8_path.h"

namespace kirari::app::play {
namespace {

void forget_trial(UpdateState& s) {
  s.trial_version.clear();
  s.trial_place.clear();
  s.trial_previous.clear();
  s.trial_launches = 0;
  s.trial_failures = 0;
  s.trial_pending = false;
}

void forget_swapping(UpdateState& s) {
  s.swapping_version.clear();
  s.swapping_place.clear();
}

// A copy that update.toml names and that is no longer there (moved, renamed, deleted): what it kept is
// forgotten, otherwise it would hold every other copy back.
bool gone(const std::string& place) {
  std::error_code error;
  return !place.empty() && !std::filesystem::exists(core::path_from_utf8(place), error) && !error;
}

// The old files back; update.toml forgets the trial and says why at the next video. A rollback that cannot
// finish (a file held under Windows) keeps everything as it is, marked as failed, to try again at the next
// launch: until then, nothing settles the mixed files.
TrialStep roll_back(const std::filesystem::path& state_file, const InstallPlace& place,
                    const UpdateState& state, const std::string& refused, const std::string& why) {
  const auto restored = roll_back_swap(place);
  if (!restored || swap_kept(place)) {
    const std::string detail = restored ? why : why + " (" + restored.error().detail + ")";
    log_channel("app")->error("update: rollback unfinished: {}", detail);  // i18n-ok: log
    (void)change_update_state(state_file, [&](UpdateState& s) {
      s.last_error = detail;
      if (!s.trial_version.empty()) s.trial_failures = kTrialFailures;
      s.trial_pending = false;
    });
    return TrialStep::Go;
  }
  if (*restored && !state.trial_previous.empty()) set_listed_version(place, state.trial_previous);
  log_channel("app")->warn("update: {}", why);  // i18n-ok: log
  (void)change_update_state(state_file, [&](UpdateState& s) {
    forget_swapping(s);
    forget_trial(s);
    if (!refused.empty()) s.refused_version = refused;
    s.last_error = why;
    s.notice = why;
  });
  return *restored ? TrialStep::Relaunch : TrialStep::Go;
}

// The trial of this copy, if any: the next launch of the version in place counted, or the old one back.
TrialStep judge_trial(const std::filesystem::path& state_file, const InstallPlace& place,
                      const UpdateState& state, std::string_view installed) {
  if (state.trial_version != installed) {
    // Another version than the one in trial: installed by hand, or the trial was already undone.
    settle_swap(place);
    (void)change_update_state(state_file, forget_trial);
    return TrialStep::Go;
  }
  // Pending: the last launch ended before it played a video, however it ended.
  const int failures = state.trial_failures + (state.trial_pending ? 1 : 0);
  if (failures >= kTrialFailures)
    return roll_back(
        state_file, place, state, state.trial_version,
        i18n::tr_format("Kirari {} stopped before playing a video {} times: the previous version "
                        "is back until the next one",
                        state.trial_version, kTrialFailures));
  if (state.trial_launches >= kTrialLaunches)
    return roll_back(state_file, place, state, state.trial_version,
                     i18n::tr_format("Kirari {} played no video in {} launches: the previous version is back "
                                     "until the next one",
                                     state.trial_version, kTrialLaunches));
  (void)change_update_state(state_file, [&](UpdateState& s) {
    ++s.trial_launches;
    s.trial_failures = failures;
    s.trial_pending = true;
  });
  return TrialStep::Go;
}

TrialStep judge(const std::filesystem::path& state_file, const InstallPlace& place,
                std::string_view installed) {
  const auto read = read_update_state(state_file);
  if (!read) return TrialStep::Go;
  const UpdateState& state = *read;
  if (!state.swapping_version.empty()) {
    if (swapping_here(state, place))
      return roll_back(
          state_file, place, state, {},
          i18n::tr_format("the installation of Kirari {} was interrupted: the previous version is back",
                          state.swapping_version));
    if (gone(state.swapping_place)) (void)change_update_state(state_file, forget_swapping);
  }
  if (state.trial_version.empty()) return TrialStep::Go;
  if (!trial_here(state, place)) {
    if (gone(state.trial_place)) (void)change_update_state(state_file, forget_trial);
    return TrialStep::Go;
  }
  return judge_trial(state_file, place, state, installed);
}

// The version in trial, of this copy, with no rollback waiting.
bool on_trial_here(const UpdateState& state, const InstallPlace& place, std::string_view installed) {
  return !state.trial_version.empty() && state.trial_version == installed && trial_here(state, place) &&
         state.trial_failures < kTrialFailures;
}

void keep_trial(const std::filesystem::path& state_file, const InstallPlace& place,
                std::string_view installed) {
  settle_swap(place);
  (void)change_update_state(state_file, forget_trial);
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
  // player starts again on the files in place. The installation is bounded (unpacking, self-test); a process
  // that dies releases the lock.
  auto locked = lock_install(state_file.parent_path(), false);
  if (!locked && locked.error().code == RefusalCode::CacheBusy) {
    log_channel("app")->info("update: waiting for the installation in progress");  // i18n-ok: log
    do {
      locked = lock_install(state_file.parent_path(), true);
    } while (!locked && locked.error().code == RefusalCode::CacheBusy);
    return TrialStep::Relaunch;
  }
  if (!locked) return TrialStep::Go;
  return judge(state_file, place, installed);
}

void prove_trial_launch(const std::filesystem::path& state_file, const InstallPlace& place) {
  prove_trial_launch(state_file, place, installed_version());
}

void prove_trial_launch(const std::filesystem::path& state_file, const InstallPlace& place,
                        std::string_view installed) {
  const auto read = read_update_state(state_file);
  if (!read || !read->trial_pending || !on_trial_here(*read, place, installed)) return;
  (void)change_update_state(state_file, [](UpdateState& s) { s.trial_pending = false; });
}

void end_update_trial(const std::filesystem::path& state_file, const InstallPlace& place) {
  end_update_trial(state_file, place, installed_version());
}

void end_update_trial(const std::filesystem::path& state_file, const InstallPlace& place,
                      std::string_view installed) {
  const auto read = read_update_state(state_file);
  if (!read || !on_trial_here(*read, place, installed)) return;
  const auto locked = lock_install(state_file.parent_path(), true);
  if (!locked) return;
  keep_trial(state_file, place, installed);
}

void close_update_trial(const std::filesystem::path& state_file, const InstallPlace& place,
                        const onnx::KeyLock& held) {
  close_update_trial(state_file, place, held, installed_version());
}

void close_update_trial(const std::filesystem::path& state_file, const InstallPlace& place,
                        const onnx::KeyLock& held, std::string_view installed) {
  static_cast<void>(held);
  const auto read = read_update_state(state_file);
  if (!read || !on_trial_here(*read, place, installed)) return;
  // Closed before a video: neither a failure nor a proof.
  if (read->trial_pending) {
    (void)change_update_state(state_file, [](UpdateState& s) { s.trial_pending = false; });
    return;
  }
  keep_trial(state_file, place, installed);
}

}  // namespace kirari::app::play
