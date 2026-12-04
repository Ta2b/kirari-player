// Général > Application > Avancé, « Anime lists » (settings_lists.h).
#include "app/play/ui/menu/settings_lists.h"

#include <string>
#include <string_view>

#include <SDL3/SDL_misc.h>
#include <imgui.h>

#include "app/play/i18n/i18n.h"
#include "app/play/ui/menu/panel_controls.h"
#include "app/play/ui/menu/panel_style.h"

namespace kirari::app::play {
namespace {

using panel::kWarn;
using panel::note;
using panel::section;

const PlaySettings kDefaults{};

void warn(const std::string& text) {
  ImGui::PushStyleColor(ImGuiCol_Text, kWarn);
  panel::wrapped(text.c_str());
  ImGui::PopStyleColor();
}

// Le champ où se colle le jeton ou l'adresse, et son bouton : vrai au clic (ou Entrée) avec un texte.
bool pasted_field(const char* id, std::array<char, 2048>& text, const char* hint) {
  const ImGuiStyle& style = ImGui::GetStyle();
  ImGui::SetNextItemWidth(
      -(ImGui::CalcTextSize(i18n::tr("OK")).x + 2.0F * style.FramePadding.x + style.ItemSpacing.x));
  const bool entered =
      ImGui::InputTextWithHint(id, hint, text.data(), text.size(),
                               ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_Password);
  ImGui::SameLine();
  ImGui::BeginDisabled(text[0] == '\0');
  const bool clicked = ImGui::Button(i18n::tr("OK"));
  ImGui::EndDisabled();
  return (entered || clicked) && text[0] != '\0';
}

// L'état d'un compte sous sa case : connecté (et « Disconnect »), en cours, ou « Connect … ».
void account_line(ListService service, ListsNote& lists, const ListLoginState& state,
                  const std::optional<ListAccount>& account) {
  ImGui::PushID(static_cast<int>(service));
  const bool anilist = service == ListService::AniList;
  if (account) {
    note(i18n::tr_format("Connected as {}.", account->user));
    ImGui::SameLine();
    if (ImGui::SmallButton(i18n::tr("Disconnect"))) lists.job->disconnect(service);
  } else if (state.busy == service && (anilist || !state.waiting_browser)) {
    note(i18n::tr("Checking with the service…"));
  } else if (anilist && lists.anilist_opened) {
    panel::wrapped(i18n::tr("AniList shows a long code once you allow Kirari. Copy it and paste it here:"));
    if (pasted_field("##jeton", lists.anilist_pasted, i18n::tr("Code from AniList"))) {
      lists.job->paste_anilist(lists.anilist_pasted.data());
      lists.anilist_pasted.fill('\0');
      lists.anilist_opened = false;
    }
    if (ImGui::SmallButton(i18n::tr("Cancel"))) lists.anilist_opened = false;
  } else if (!anilist && state.busy == service) {
    panel::wrapped(
        i18n::tr("Allow Kirari in the MyAnimeList page of your browser; it comes back by itself. If "
                 "the browser shows an error page instead, paste its address here:"));
    if (pasted_field("##retour", lists.mal_pasted, i18n::tr("Address of the page"))) {
      lists.job->paste_mal(lists.mal_pasted.data());
      lists.mal_pasted.fill('\0');
    }
    if (ImGui::SmallButton(i18n::tr("Cancel"))) lists.job->cancel();
  } else {
    if (ImGui::Button(anilist ? i18n::tr("Connect AniList") : i18n::tr("Connect MyAnimeList"))) {
      if (anilist) {
        lists.anilist_opened = true;
        SDL_OpenURL(anilist_login_url().c_str());
      } else {
        SDL_OpenURL(lists.job->start_mal().c_str());
      }
    }
    panel::tip(
        anilist ? i18n::tr("Connect AniList") : i18n::tr("Connect MyAnimeList"),
        i18n::tr("Opens the page of the service in your browser, where you allow Kirari to update your "
                 "list. Kirari keeps the key it gets in its settings folder, readable by your account "
                 "only; Disconnect forgets it."));
  }
  if (state.failed == service && !state.error.empty())
    warn(i18n::tr_format("Not connected: {}", state.error));
  ImGui::PopID();
}

}  // namespace

void lists_section(PlaySettings& d, ListsNote& lists, ListTracker* tracker,
                   const std::filesystem::path& settings_dir) {
  if (!lists.job) lists.job = std::make_unique<ListLoginJob>(settings_dir);
  const ListLoginState state = lists.job->state();
  const ListAccounts accounts = lists.job->accounts();
  if (state.serial != lists.seen_serial) {
    lists.seen_serial = state.serial;
    if (tracker) tracker->accounts_changed();
  }
  section(i18n::tr("Anime lists"));
  panel::check(
      i18n::tr("Update my AniList list"), d.anilist_list, kDefaults.anilist_list,
      {.body = i18n::tr("When you have watched 85% of an episode, its number goes to your AniList list "
                        "(never backwards: an episode watched again changes nothing). The series of "
                        "a folder is asked once, on a small card at the top left. Recommended: off, "
                        "it uses the Internet."),
       .unavailable = accounts.anilist ? std::string_view() : i18n::tr("Connect AniList first.")});
  account_line(ListService::AniList, lists, state, accounts.anilist);
  panel::check(i18n::tr("Update my MyAnimeList list"), d.mal_list, kDefaults.mal_list,
               {.body = i18n::tr("The same for MyAnimeList, with the series found on AniList. Recommended: "
                                 "off, it uses the Internet."),
                .unavailable = accounts.mal ? std::string_view() : i18n::tr("Connect MyAnimeList first.")});
  account_line(ListService::MyAnimeList, lists, state, accounts.mal);
  const auto folder = tracker ? tracker->folder_series() : std::nullopt;
  if (!folder || !(d.anilist_list || d.mal_list)) return;
  note(folder->track ? i18n::tr_format("This folder: {}.", folder->title)
                     : i18n::tr("This folder is not tracked."));
  ImGui::SameLine();
  if (ImGui::SmallButton(i18n::tr("Change"))) tracker->forget_folder();
  panel::tip(i18n::tr("Change"), i18n::tr("Forgets the series of this folder: the card asks again."));
}

}  // namespace kirari::app::play
