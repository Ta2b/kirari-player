// The notices of the list tracking (list_notices.h).
#include "app/play/player/list_notices.h"

#include <string>
#include <vector>

#include "app/play/i18n/i18n.h"
#include "app/play/ui/controls.h"

namespace kirari::app::play {
namespace {

// The lists that say the same thing share its sentence: "AniList, MyAnimeList: episode 12 marked as watched".
struct Said {
  ListSent sent;
  std::string services;
};

std::vector<Said> grouped(std::span<const ListSent> news) {
  std::vector<Said> said;
  for (const ListSent& one : news) {
    if (list_trouble(one)) continue;
    const std::string name(list_service_name(one.service));
    if (!said.empty() && said.back().sent.outcome == one.outcome && said.back().sent.episode == one.episode &&
        said.back().sent.title == one.title)
      said.back().services += ", " + name;
    else
      said.push_back({.sent = one, .services = name});
  }
  return said;
}

}  // namespace

void tell_lists(Controls& controls, std::span<const ListSent> news, std::int64_t now_us) {
  for (const ListSent& one : news)
    if (list_trouble(one)) controls.warn(list_sentence(one), now_us);
  i18n::Translated message;
  for (const Said& one : grouped(news)) {
    if (!message.empty()) message = message + i18n::Translated::data(" · ");
    message = message + list_sentence(one.sent, one.services);
  }
  if (!message.empty()) controls.notify(message, now_us);
}

}  // namespace kirari::app::play
