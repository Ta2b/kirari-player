// General > Online (settings_online.h).
#include "app/play/ui/menu/settings_online.h"

#include <string>
#include <string_view>

#include <SDL3/SDL_misc.h>
#include <imgui.h>

#include "app/play/i18n/i18n.h"
#include "app/play/ui/menu/panel_controls.h"
#include "app/play/ui/menu/panel_style.h"

namespace kirari::app::play {
namespace {

using panel::note;
using panel::section;

void warn(const std::string& text) {
  ImGui::PushStyleColor(ImGuiCol_Text, theme::colors().warn);
  panel::wrapped(text.c_str());
  ImGui::PopStyleColor();
}

// The field where the token or the address is pasted, and its button: true on click (or Enter) with a text.
bool pasted_field(const char* id, std::array<char, 2048>& text, const char* hint) {
  ImGui::SetNextItemWidth(-(panel::button_width(i18n::tr("OK")) + ImGui::GetStyle().ItemSpacing.x));
  const bool entered =
      ImGui::InputTextWithHint(id, hint, text.data(), text.size(),
                               ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_Password);
  ImGui::SameLine();
  ImGui::BeginDisabled(text[0] == '\0');
  const bool clicked = panel::button(i18n::tr("OK"));
  ImGui::EndDisabled();
  return (entered || clicked) && text[0] != '\0';
}

// An account's state under its checkbox: connected (and "Disconnect"), in progress, or "Connect …".
void account_line(ListService service, ListsNote& lists, const ListLoginState& state,
                  const std::optional<ListAccount>& account) {
  ImGui::PushID(static_cast<int>(service));
  const bool anilist = service == ListService::AniList;
  if (panel::rows_open()) panel::next_row();
  if (account) {
    note(i18n::tr_format("Connected as {}.", account->user));
    panel::same_line_if_fits(i18n::tr("Disconnect"));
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
    if (ImGui::SmallButton(i18n::tr("Cancel"))) {
      lists.anilist_pasted.fill('\0');  // a half-pasted code does not stay in memory
      lists.anilist_opened = false;
    }
  } else if (!anilist && state.busy == service) {
    panel::wrapped(
        i18n::tr("Allow Kirari in the MyAnimeList page of your browser; it comes back by itself. If "
                 "the browser shows an error page instead, paste its address here:"));
    if (pasted_field("##retour", lists.mal_pasted, i18n::tr("Address of the page"))) {
      lists.job->paste_mal(lists.mal_pasted.data());
      lists.mal_pasted.fill('\0');
    }
    if (ImGui::SmallButton(i18n::tr("Cancel"))) {
      lists.mal_pasted.fill('\0');
      lists.job->cancel();
    }
  } else {
    const char* connect = anilist ? i18n::tr("Connect AniList") : i18n::tr("Connect MyAnimeList");
    if (panel::rows_open())
      panel::row_name(anilist ? "AniList" : "MyAnimeList", panel::button_width(connect));
    if (panel::button(connect)) {
      if (anilist) {
        lists.anilist_opened = true;
        SDL_OpenURL(anilist_login_url().c_str());
      } else {
        SDL_OpenURL(lists.job->start_mal().c_str());
      }
    }
    panel::tip(
        connect,
        i18n::tr("Opens the page of the service in your browser, where you allow Kirari to update your "
                 "list. Kirari keeps the key it gets in its settings folder, readable by your account "
                 "only; Disconnect forgets it."));
  }
  if (state.failed == service && !state.error.empty())
    warn(i18n::tr_format("Not connected: {}", state.error));
  ImGui::PopID();
}

// An account then its checkbox: the checkbox stays greyed as long as the account row above is not connected.
void lists_box(PlaySettings& d, ListsNote& lists, ListTracker* tracker,
               const std::filesystem::path& settings_dir) {
  if (!lists.job) lists.job = std::make_unique<ListLoginJob>(settings_dir);
  const ListLoginState state = lists.job->state();
  const ListAccounts accounts = lists.job->accounts();
  if (state.serial != lists.seen_serial) {
    lists.seen_serial = state.serial;
    if (tracker) tracker->accounts_changed();
  }
  section(i18n::tr("Anime lists"));
  account_line(ListService::AniList, lists, state, accounts.anilist);
  panel::check(
      i18n::tr("Update my AniList list"), d.anilist_list, panel::defaults().anilist_list,
      {.body = i18n::tr(
           "At 85% of an episode, its number goes to your AniList list. At least 2 minutes of it must have "
           "been watched (less if it is short), and an episode watched again changes nothing. Each series of "
           "a folder is asked once, on a small card at the top left. Recommended: "
           "off, it uses the Internet."),
       .unavailable = accounts.anilist ? std::string_view() : i18n::tr("Connect AniList first.")});
  if (!panel::rows_open()) ImGui::Spacing();
  account_line(ListService::MyAnimeList, lists, state, accounts.mal);
  panel::check(i18n::tr("Update my MyAnimeList list"), d.mal_list, panel::defaults().mal_list,
               {.body = i18n::tr("The same for MyAnimeList, with the series found on AniList. Recommended: "
                                 "off, it uses the Internet."),
                .unavailable = accounts.mal ? std::string_view() : i18n::tr("Connect MyAnimeList first.")});
  if (!tracker || !(d.anilist_list || d.mal_list)) return;
  for (const ListSent& trouble : tracker->troubles()) warn(list_sentence(trouble).str());
  const auto folder = tracker->folder_series();
  if (!folder) return;
  note(folder->track ? i18n::tr_format("This folder: {}.", folder->title)
                     : i18n::tr("This folder is not tracked."));
  panel::same_line_if_fits(i18n::tr("Change"));
  if (ImGui::SmallButton(i18n::tr("Change"))) tracker->forget_folder();
  panel::tip(i18n::tr("Change"), i18n::tr("Forgets the answer given for this video: the card asks again."));
}

}  // namespace

void online_page(PlaySettings& d, ListsNote& lists, ListTracker* tracker,
                 const std::filesystem::path& settings_dir) {
  note(i18n::tr("Nothing here leaves the computer until you turn it on."));
  if (!panel::begin_boxes()) return;
  panel::next_box();
  lists_box(d, lists, tracker, settings_dir);
  panel::next_box();
  // The themes requested online when the chapters do not mark them, before the episode comparison
  // (ThemeFinder::ask_online_first).
  section(i18n::tr("Openings and endings"));
  panel::check(i18n::tr("Ask AniSkip"), d.online_themes, panel::defaults().online_themes,
               {.body = i18n::tr(
                    "When the chapters do not mark them, the player asks AniSkip, a shared database of skip "
                    "times, before it compares episodes. The series title read from the file name goes to "
                    "AniList, then its "
                    "MyAnimeList number, the episode number and the video length go to AniSkip; nothing else "
                    "leaves the computer. Recommended: off, it uses the Internet.")});
  panel::check(
      i18n::tr("Ask AnimeThemes"), d.animethemes, panel::defaults().animethemes,
      {.body = i18n::tr(
           "Finds them by their music, when the chapters and AniSkip do not give them. The player "
           "downloads the opening and ending of the series from AnimeThemes (a few MB each) and looks for "
           "them in the sound of the episode, before it compares episodes. Only the "
           "series title (to AniList) and its MyAnimeList number (to AnimeThemes) leave the computer. "
           "Recommended: off, it uses the Internet.")});
  section(i18n::tr("Discord"));
  panel::check(
      i18n::tr("Show what I watch"), d.discord, panel::defaults().discord,
      {.body = i18n::tr(
           "Your Discord friends see \"Watching Kirari\", the series and the episode, with the time left. "
           "The series name comes from AniList (the title read from the file name goes there), else from "
           "the file name. The Discord app must run on this computer; it is found again when it starts "
           "later. Recommended: off, your friends see it.")});
  panel::end_boxes();
}

}  // namespace kirari::app::play
