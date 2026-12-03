// La liste « Reprendre » dans la boucle de l'accueil (home_recent.h).
#include "app/play/ui/home_recent.h"

#include <cstddef>
#include <expected>
#include <system_error>
#include <utility>
#include <vector>

#include "app/play/i18n/i18n.h"
#include "app/play/session/resume.h"
#include "app/play/settings/paths.h"
#include "app/play/ui/home_screen.h"
#include "core/log.h"

namespace kirari::app::play {
namespace {

constexpr std::size_t kRecentShown = 6;  // une carte d'accueil sans défilement

}  // namespace

void RecentStore::load(HomeView& view) const {
  view.recent = on ? recent_rows(recent_videos(file, kRecentShown)) : std::vector<RecentRow>{};
}

RecentStore recent_store(const HomeScreen& h, const HomeState& st, HomeView& view) {
  const RecentStore store{.file = paths::resume(h.settings_path.parent_path()),
                          .on = h.options.resume && st.engines.resume_position};
  store.load(view);
  return store;
}

std::optional<std::filesystem::path> recent_actions(HomeView& view, const RecentStore& store) {
  const auto changed = [&](const std::expected<void, Refusal>& done) {
    if (!done) log_channel("app")->warn("mémoire de reprise : {}", done.error().detail);
    store.load(view);
  };
  if (const auto index = std::exchange(view.forget_recent, std::nullopt);
      index && *index < view.recent.size())
    changed(forget_video(store.file, view.recent[*index].file));
  if (std::exchange(view.forget_all, false)) changed(forget_all_videos(store.file));
  const auto index = std::exchange(view.open_recent, std::nullopt);
  if (!index || *index >= view.recent.size()) return std::nullopt;
  std::error_code error;
  if (std::filesystem::is_regular_file(view.recent[*index].file, error)) return view.recent[*index].file;
  view.problem =
      i18n::tr_format("{} is no longer there (moved, or its drive is unplugged).", view.recent[*index].title);
  return std::nullopt;
}

}  // namespace kirari::app::play
