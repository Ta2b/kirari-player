// The end of a chain on the window's thread; the contract is in chain_teardown.h.
#include "app/play/player/chain_teardown.h"

#include <chrono>
#include <utility>

#include <SDL3/SDL_video.h>

#include "app/play/i18n/i18n.h"
#include "app/play/player/options.h"
#include "app/play/player/single_instance.h"
#include "app/play/screen/placebo_screen.h"

namespace kirari::app::play {
namespace {

// Tearing down a healthy chain (CUDA engines included) takes seconds (placebo_open.cpp).
constexpr std::chrono::seconds kTeardownLimit{60};

}  // namespace

void guard_chain_end(std::optional<CloseWatch>& guard, const Player& p, bool tell,
                     std::optional<RelaunchTarget> wanted) {
  guard.emplace(kTeardownLimit, [tell, &paths = p.paths, wanted = std::move(wanted),
                                 session = session_tracks(p.relaunch_tracks())] {
    if (tell) static_cast<void>(ask_stuck_relaunch(paths, wanted, session));
    exit_chain_stuck(tell);
  });
}

void guard_teardown(std::optional<CloseWatch>& guard, const Player& p, AfterChain after,
                    const std::optional<Reopen>& reopen) {
  if (after == AfterChain::Leaves || (p.paths.relaunch != nullptr && *p.paths.relaunch))
    mark_instance_closing();
  const bool asked = after == AfterChain::Leaves && p.quit;
  guard_chain_end(guard, p, !asked && !scripted_run(p.options),
                  relaunch_from_stuck(reopen, p.relaunch_tracks()));
}

void mask_before_teardown(Player& p, AfterChain after) {
  if (after == AfterChain::Leaves) {
    SDL_HideWindow(p.screen.window());
    SDL_SyncWindow(p.screen.window());
  } else if (after != AfterChain::Fails) {
    show_loading(p.screen, p.ui, i18n::ui_tr("Loading"));
  }
}

}  // namespace kirari::app::play
