// Les pistes et les langues telles que la barre et le menu les montrent ; le contrat est dans tracks.h.
#include "app/play/session/tracks.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <format>
#include <utility>

#include "app/play/i18n/i18n.h"
#include "core/text.h"
#include "media/language.h"
#include "media/track_language.h"

namespace kirari::app::play {
namespace {

// La seule table des noms de langue : une ligne par langue, les autres formes (« ja », « fra »,
// « zho ») s'y ramènent par media::canonical_language.
constexpr std::array<Language, 20> kLanguages{{
    {.code = "jpn", .name = "Japanese", .menu = true},
    {.code = "fre", .name = "French", .menu = true},
    {.code = "eng", .name = "English", .menu = true},
    {.code = "ger", .name = "German", .menu = true},
    {.code = "spa", .name = "Spanish", .menu = true},
    {.code = "ita", .name = "Italian", .menu = true},
    {.code = "por", .name = "Portuguese", .menu = true},
    {.code = "rus", .name = "Russian", .menu = true},
    {.code = "chi", .name = "Chinese", .menu = true},
    {.code = "kor", .name = "Korean", .menu = true},
    {.code = "ara", .name = "Arabic", .menu = true},
    {.code = "pol", .name = "Polish"},
    {.code = "dut", .name = "Dutch"},
    {.code = "tur", .name = "Turkish"},
    {.code = "ind", .name = "Indonesian"},
    {.code = "tha", .name = "Thai"},
    {.code = "vie", .name = "Vietnamese"},
    {.code = "may", .name = "Malay"},
    {.code = "hin", .name = "Hindi"},
    {.code = "ukr", .name = "Ukrainian"},
}};

constexpr auto kMenuLanguages = [] {
  std::array<Language, std::ranges::count(kLanguages, true, &Language::menu)> menu{};
  std::ranges::copy_if(kLanguages, menu.begin(), &Language::menu);
  return menu;
}();

// La langue primaire en minuscules (« en-US » : « en »).
std::string primary(std::string_view tag) {
  return core::ascii_lower(tag.substr(0, tag.find_first_of("-_")));
}

}  // namespace

std::string language_name(std::string_view tag) {
  const std::string code = primary(tag);
  if (code.empty() || code == "und" || code == "mul" || code == "zxx") return {};
  const std::string_view canonical = media::canonical_language(code);
  for (const Language& language : kLanguages) {
    if (language.code == canonical) return i18n::tr(language.name);
  }
  return std::string(tag);
}

std::span<const Language> menu_languages() {
  return kMenuLanguages;
}

bool same_language(std::string_view a, std::string_view b) {
  return media::canonical_language(primary(a)) == media::canonical_language(primary(b));
}

std::string track_label(const media::TrackInfo& track) {
  const std::string language = language_name(track.language);
  std::string label = language;
  const bool repeats = !language.empty() &&
                       core::ascii_lower(track.title).find(core::ascii_lower(language)) != std::string::npos;
  if (!track.title.empty() && !repeats)
    label = label.empty() ? track.title : std::format("{} · {}", label, track.title);
  if (!track.title.empty() && repeats) label = track.title;
  if (label.empty()) label = i18n::tr_format("Track {}", track.index);
  if (track.kind == media::TrackKind::Subtitle && track.codec != "ass" && track.codec != "ssa")
    label += std::format(" ({})", track.codec == "subrip" ? std::string("SRT") : track.codec);
  if (track.forced) label += i18n::tr(" · forced");
  return label;
}

std::optional<int> next_subtitle(const TrackMenu& menu) {
  if (menu.subtitles.empty()) return std::nullopt;
  if (!menu.subtitle_selected) return menu.subtitles.front().index;
  const auto here = std::ranges::find(menu.subtitles, *menu.subtitle_selected, &TrackEntry::index);
  if (here == menu.subtitles.end() || std::next(here) == menu.subtitles.end()) return std::nullopt;
  return std::next(here)->index;
}

std::optional<int> next_audio(const TrackMenu& menu) {
  if (menu.audio.empty()) return std::nullopt;
  if (!menu.audio_selected) return menu.audio.front().index;
  const auto here = std::ranges::find(menu.audio, *menu.audio_selected, &TrackEntry::index);
  if (here == menu.audio.end() || std::next(here) == menu.audio.end()) return menu.audio.front().index;
  return std::next(here)->index;
}

std::optional<TrackLike> track_like(const media::TrackInfo& track) {
  // La langue comme le choix automatique la lit : la balise, sinon le titre (« Français » sur une piste « und
  // »).
  std::string language = media::track_language(track);
  if (language_name(language).empty()) return std::nullopt;  // absente ou « und »
  return TrackLike{.language = std::move(language), .title = track.title};
}

std::optional<int> matching_track(std::span<const media::TrackInfo> tracks, media::TrackKind kind,
                                  const TrackLike& wanted, std::optional<int> fallback) {
  const auto alike = [&](const media::TrackInfo& track) {
    return track.kind == kind && same_language(media::track_language(track), wanted.language);
  };
  const auto same_title = std::ranges::find_if(
      tracks, [&](const media::TrackInfo& track) { return alike(track) && track.title == wanted.title; });
  if (same_title != tracks.end()) return same_title->index;
  if (fallback) {
    const auto chosen = std::ranges::find(tracks, *fallback, &media::TrackInfo::index);
    if (chosen != tracks.end() && alike(*chosen)) return chosen->index;
  }
  const auto first = std::ranges::find_if(tracks, alike);
  if (first != tracks.end()) return first->index;
  return std::nullopt;
}

}  // namespace kirari::app::play
