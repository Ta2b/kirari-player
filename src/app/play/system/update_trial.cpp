// The trial of an installed update (interface in update_trial.h).
#include "app/play/system/update_trial.h"

#include <string>

#include "app/play/i18n/i18n.h"
#include "app/play/system/update_swap.h"
#include "core/log.h"

namespace kirari::app::play {
namespace {

// The old files back; update.toml forgets the trial. why: for the page, in English, translated when shown.
TrialStep roll_back(const std::filesystem::path& state_file, const InstallPlace& place,
                    const UpdateState& state, const std::string& refused, std::string why) {
  const auto restored = roll_back_swap(place);
  if (!restored) {
    log_channel("app")->error("update: rollback: {}", restored.error().detail);  // i18n-ok: log
    why += " (" + restored.error().detail + ")";
  }
  if (restored && *restored && !state.trial_previous.empty()) set_listed_version(place, state.trial_previous);
  log_channel("app")->warn("update: {}", why);  // i18n-ok: log
  (void)change_update_state(state_file, [&](UpdateState& s) {
    s.swapping_version.clear();
    s.trial_version.clear();
    s.trial_previous.clear();
    s.trial_launches = 0;
    if (!refused.empty()) s.refused_version = refused;
    s.last_error = why;
  });
  return restored && *restored ? TrialStep::RolledBack : TrialStep::Go;
}

}  // namespace

TrialStep begin_update_trial(const std::filesystem::path& state_file, const InstallPlace& place) {
  return begin_update_trial(state_file, place, installed_version());
}

TrialStep begin_update_trial(const std::filesystem::path& state_file, const InstallPlace& place,
                             std::string_view installed) {
  if (place.kind == InstallKind::Elsewhere) return TrialStep::Go;
  const auto read = read_update_state(state_file);
  if (!read) return TrialStep::Go;
  const UpdateState& state = *read;
  if (!state.swapping_version.empty())
    return roll_back(
        state_file, place, state, {},
        i18n::tr_format("the installation of Kirari {} was interrupted: the previous version is back",
                        state.swapping_version));
  if (state.trial_version.empty()) return TrialStep::Go;
  if (state.trial_version != installed) {
    // Another version than the one in trial: installed by hand, or the trial was already undone.
    settle_swap(place);
    (void)change_update_state(state_file, [](UpdateState& s) {
      s.trial_version.clear();
      s.trial_previous.clear();
      s.trial_launches = 0;
    });
    return TrialStep::Go;
  }
  if (state.trial_launches >= kTrialLaunches)
    return roll_back(
        state_file, place, state, state.trial_version,
        i18n::tr_format("Kirari {} did not close properly after {} launches: the previous version "
                        "is back until the next one",
                        state.trial_version, kTrialLaunches));
  (void)change_update_state(state_file, [](UpdateState& s) { ++s.trial_launches; });
  return TrialStep::Go;
}

void end_update_trial(const std::filesystem::path& state_file, const InstallPlace& place) {
  end_update_trial(state_file, place, installed_version());
}

void end_update_trial(const std::filesystem::path& state_file, const InstallPlace& place,
                      std::string_view installed) {
  const auto read = read_update_state(state_file);
  if (!read || read->trial_version.empty() || read->trial_version != installed) return;
  settle_swap(place);
  (void)change_update_state(state_file, [](UpdateState& s) {
    s.trial_version.clear();
    s.trial_previous.clear();
    s.trial_launches = 0;
  });
  log_channel("app")->info("update: {} kept", installed);  // i18n-ok: log
}

}  // namespace kirari::app::play
