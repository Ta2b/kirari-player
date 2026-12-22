// The sentences of the list tracking (list_news.h).
#include "app/play/session/list_news.h"

namespace kirari::app::play {

bool list_trouble(const ListSent& sent) {
  return sent.outcome != ListOutcome::Moved && sent.outcome != ListOutcome::Completed;
}

std::string_view list_service_name(ListService service) {
  return service == ListService::AniList ? "AniList" : "MyAnimeList";
}

i18n::Translated list_sentence(const ListSent& sent, std::string_view services) {
  switch (sent.outcome) {
    case ListOutcome::Completed:
      return i18n::ui_tr_format("{}: series completed", services);
    case ListOutcome::SignedOut:
      return i18n::ui_tr_format("{}: the key was refused, connect again in the settings", services);
    case ListOutcome::Refused:
      return i18n::ui_tr_format("{}: the service refused this series, the list is not updated", services);
    case ListOutcome::Moved:
      break;
  }
  return i18n::ui_tr_format("{}: episode {} marked as watched", services, sent.episode);
}

i18n::Translated list_sentence(const ListSent& sent) {
  return list_sentence(sent, list_service_name(sent.service));
}

}  // namespace kirari::app::play
