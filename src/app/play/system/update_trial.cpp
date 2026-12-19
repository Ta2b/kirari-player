// The trial of an installed update (interface in update_trial.h).
#include "app/play/system/update_trial.h"

#include <string>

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
}

// The trial belongs to this copy? Another copy sharing update.toml (an AppImage and an archive) leaves it.
bool trial_here(const UpdateState& state, const InstallPlace& place) {
  return state.trial_place.empty() || core::path_from_utf8(state.trial_place) == place.target;
}

// The old files back; update.toml forgets the trial and says why at the next video. A rollback that cannot
// finish (a file held under Windows) keeps everything as it is, to try again at the next launch.
TrialStep roll_back(const std::filesystem::path& state_file, const InstallPlace& place,
                    const UpdateState& state, const std::string& refused, const std::string& why) {
  const auto restored = roll_back_swap(place);
  if (!restored || swap_kept(place)) {
    const std::string detail = restored ? why : why + " (" + restored.error().detail + ")";
    log_channel("app")->error("update: rollback unfinished: {}", detail);  // i18n-ok: log
    (void)change_update_state(state_file, [&](UpdateState& s) { s.last_error = detail; });
    return TrialStep::Go;
  }
  if (*restored && !state.trial_previous.empty()) set_listed_version(place, state.trial_previous);
  log_channel("app")->warn("update: {}", why);  // i18n-ok: log
  (void)change_update_state(state_file, [&](UpdateState& s) {
    s.swapping_version.clear();
    forget_trial(s);
    if (!refused.empty()) s.refused_version = refused;
    s.last_error = why;
    s.notice = why;
  });
  return *restored ? TrialStep::Relaunch : TrialStep::Go;
}

TrialStep judge(const std::filesystem::path& state_file, const InstallPlace& place, bool previous_crashed,
                std::string_view installed) {
  const auto read = read_update_state(state_file);
  if (!read) return TrialStep::Go;
  const UpdateState& state = *read;
  if (!state.swapping_version.empty())
    return roll_back(
        state_file, place, state, {},
        i18n::tr_format("the installation of Kirari {} was interrupted: the previous version is back",
                        state.swapping_version));
  if (state.trial_version.empty() || !trial_here(state, place)) return TrialStep::Go;
  if (state.trial_version != installed) {
    // Another version than the one in trial: installed by hand, or the trial was already undone.
    settle_swap(place);
    (void)change_update_state(state_file, forget_trial);
    return TrialStep::Go;
  }
  // The first launch follows the old version's closing: only the next ones can find a crash of this one.
  const int failures = state.trial_failures + (previous_crashed && state.trial_launches > 0 ? 1 : 0);
  if (failures >= kTrialFailures)
    return roll_back(state_file, place, state, state.trial_version,
                     i18n::tr_format("Kirari {} stopped unexpectedly {} times: the previous version is back "
                                     "until the next one",
                                     state.trial_version, kTrialFailures));
  (void)change_update_state(state_file, [&](UpdateState& s) {
    ++s.trial_launches;
    s.trial_failures = failures;
  });
  return TrialStep::Go;
}

}  // namespace

TrialStep begin_update_trial(const std::filesystem::path& state_file, const InstallPlace& place,
                             bool previous_crashed) {
  return begin_update_trial(state_file, place, previous_crashed, installed_version());
}

TrialStep begin_update_trial(const std::filesystem::path& state_file, const InstallPlace& place,
                             bool previous_crashed, std::string_view installed) {
  if (place.kind == InstallKind::Elsewhere) return TrialStep::Go;
  // The closing player is installing: this process was started from the old files. Once it is done, the
  // player starts again on the files in place.
  auto locked = lock_install(state_file.parent_path(), false);
  if (!locked) {
    log_channel("app")->info("update: waiting for the installation in progress");  // i18n-ok: log
    if (lock_install(state_file.parent_path(), true)) return TrialStep::Relaunch;
    return TrialStep::Go;
  }
  return judge(state_file, place, previous_crashed, installed);
}

void end_update_trial(const std::filesystem::path& state_file, const InstallPlace& place) {
  end_update_trial(state_file, place, installed_version());
}

void end_update_trial(const std::filesystem::path& state_file, const InstallPlace& place,
                      std::string_view installed) {
  const auto read = read_update_state(state_file);
  if (!read || read->trial_version.empty() || read->trial_version != installed || !trial_here(*read, place))
    return;
  const auto locked = lock_install(state_file.parent_path(), true);
  if (!locked) return;
  settle_swap(place);
  (void)change_update_state(state_file, forget_trial);
  log_channel("app")->info("update: {} kept", installed);  // i18n-ok: log
}

}  // namespace kirari::app::play
