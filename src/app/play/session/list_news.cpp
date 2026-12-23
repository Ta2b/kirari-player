// The sentences of the list tracking (list_news.h).
#include "app/play/session/list_news.h"

namespace kirari::app::play {

bool list_trouble(const ListSent& sent) {
  return sent.outcome != ListOutcome::Moved && sent.outcome != ListOutcome::Completed;
}

std::string_view list_outcome_name(ListOutcome outcome) {
  switch (outcome) {
    case ListOutcome::Moved:
      return "marked as watched";
    case ListOutcome::Completed:
      return "series completed";
    case ListOutcome::LeftOpen:
      return "marked as watched, series left open (numbering unknown)";
    case ListOutcome::OutsideSeries:
      return "not in the series, not sent";
    case ListOutcome::SignedOut:
      return "account to reconnect";
    case ListOutcome::UnknownSeries:
      return "series unknown to AniList, folder not tracked";
    case ListOutcome::Refused:
      break;
  }
  return "refused by the service";
}

std::string_view list_service_name(ListService service) {
  return service == ListService::AniList ? "AniList" : "MyAnimeList";
}

namespace {

i18n::Translated sentence_of(const ListSent& sent, std::string_view services) {
  switch (sent.outcome) {
    case ListOutcome::Completed:
      return i18n::ui_tr_format("{}: series completed", services);
    case ListOutcome::LeftOpen:
      return i18n::ui_tr_format(
          "{}: episode {} marked as watched, but not the series as completed: its numbering is uncertain",
          services, sent.episode);
    case ListOutcome::OutsideSeries:
      return i18n::ui_tr_format("{}: this series has no episode {}, the list is not updated", services,
                                sent.episode);
    case ListOutcome::SignedOut:
      return i18n::ui_tr_format("{}: the key was refused, connect again in the settings", services);
    case ListOutcome::Refused:
      return i18n::ui_tr_format("{}: the service refused this series, the list is not updated", services);
    case ListOutcome::UnknownSeries:
      return i18n::ui_tr_format(
          "AniList knows no series called \"{}\": your lists do not follow it (rename its files to try "
          "again)",
          sent.title);
    case ListOutcome::Moved:
      break;
  }
  return i18n::ui_tr_format("{}: episode {} marked as watched", services, sent.episode);
}

}  // namespace

i18n::Translated list_sentence(const ListSent& sent, std::string_view services) {
  const bool named = !sent.title.empty() && sent.outcome != ListOutcome::UnknownSeries;
  if (!named) return sentence_of(sent, services);
  return i18n::Translated::data(sent.title + " · ") + sentence_of(sent, services);
}

i18n::Translated list_sentence(const ListSent& sent) {
  return list_sentence(sent, list_service_name(sent.service));
}

}  // namespace kirari::app::play
