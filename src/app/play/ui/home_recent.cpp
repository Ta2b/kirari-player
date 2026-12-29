// The "Resume" list in the home screen loop (home_recent.h).
#include "app/play/ui/home_recent.h"

#include <algorithm>
#include <cstddef>
#include <expected>
#include <utility>
#include <vector>

#include "app/play/session/resume.h"
#include "app/play/settings/paths.h"
#include "app/play/ui/home_screen.h"
#include "core/log.h"

namespace kirari::app::play {
namespace {

constexpr std::size_t kRecentShown = 6;  // a home screen card without scrolling in the default window

}  // namespace

void RecentStore::load(HomeView& view) const {
  view.recent = on ? recent_rows(recent_videos(file, kRecentShown)) : std::vector<RecentRow>{};
  view.chosen_recent.reset();  // another video may stand there
}

RecentStore recent_store(const HomeScreen& h, const HomeState& st, HomeView& view) {
  const RecentStore store{.file = paths::resume(h.settings_path.parent_path()),
                          .on = h.options.resume && st.engines.resume_position};
  store.load(view);
  return store;
}

bool recent_key(HomeView& view, const SDL_KeyboardEvent& key) {
  if (view.recent.empty() || view.behind) return false;
  if (!key.down || (key.mod & (SDL_KMOD_CTRL | SDL_KMOD_ALT | SDL_KMOD_GUI)) != 0) return false;
  std::optional<std::size_t>& chosen = view.chosen_recent;
  if (key.key == SDLK_RETURN || key.key == SDLK_KP_ENTER) {
    if (!chosen) return false;
    if (!key.repeat) view.open_recent = chosen;
    return true;
  }
  const bool forward = key.key == SDLK_DOWN || key.key == SDLK_RIGHT;
  if (!forward && key.key != SDLK_UP && key.key != SDLK_LEFT) return false;
  const std::size_t last = view.recent.size() - 1;
  if (forward)
    chosen = chosen ? std::min(*chosen + 1, last) : 0;
  else
    chosen = !chosen ? last : *chosen > 0 ? *chosen - 1 : 0;
  view.reveal_chosen = true;
  return true;
}

std::optional<std::filesystem::path> recent_actions(HomeView& view, const RecentStore& store) {
  const auto changed = [&](const std::expected<void, Refusal>& done) {
    if (!done) log_channel("app")->warn("resume memory: {}", done.error().detail);
    store.load(view);
  };
  if (const auto index = std::exchange(view.forget_recent, std::nullopt);
      index && *index < view.recent.size())
    changed(forget_video(store.file, view.recent[*index].file));
  if (std::exchange(view.forget_all, false)) changed(forget_all_videos(store.file));
  const auto index = std::exchange(view.open_recent, std::nullopt);
  if (!index || *index >= view.recent.size()) return std::nullopt;
  std::filesystem::path file = view.recent[*index].file;
  // The memory no longer holds it: the player finds nowhere to resume.
  if (std::exchange(view.from_start, false)) changed(forget_video(store.file, file));
  return file;
}

}  // namespace kirari::app::play
