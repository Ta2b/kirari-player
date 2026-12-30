// The file's chapters (Matroska, MP4): where we are, where the bar's "previous chapter" and "next chapter"
// buttons lead (and Page Up / Page Down, as in mpv), and what the short message says about it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "app/play/i18n/i18n.h"

namespace kirari::app::play {

// What a chapter is according to its title, to colour the bar: opening theme, ending theme, preview of the
// next episode, or other. "Intro" is an opening, unless another chapter is one ("OP", "Opening"): it is then
// the cold open.
enum class ChapterKind : std::uint8_t { Other, Opening, Ending, Preview };

struct ChapterMark {
  std::int64_t start_us = 0;
  std::string title;  // empty: untitled
  bool found =
      false;  // a theme found by the search (with_themes): its English title is translated at display
  std::optional<ChapterKind> kind;  // read once for the whole list (read_chapter_kinds)
};

// Within this time from the start of the current chapter, "previous" leads to the chapter before; beyond it,
// to the start of the current chapter (like a track in an audio player).
inline constexpr std::int64_t kChapterRestartUs = 3'000'000;

// The chapter position_us falls in (the last one started), or nothing before the first.
std::optional<std::size_t> chapter_at(std::span<const ChapterMark> chapters, std::int64_t position_us);

// The chapter a step (+1 next, −1 previous) leads to from position_us, or nothing: no next chapter after the
// last.
std::optional<std::size_t> chapter_step(std::span<const ChapterMark> chapters, std::int64_t position_us,
                                        int direction);

// Where a chapter step leads from position_us, edges included: "next" at the last chapter leads to the end of
// the video (duration_us, hence to the end of the episode), "previous" at the first chapter or before it
// leads to the start. Nothing without chapters, or without a known duration at the last one.
std::optional<std::int64_t> chapter_step_target(std::span<const ChapterMark> chapters,
                                                std::int64_t position_us, std::int64_t duration_us,
                                                int direction);

// The kind of every chapter, from the titles, once the list is complete. Playback asks for the kinds at every
// drawn frame: a file of a thousand titled chapters must not be read again each time.
void read_chapter_kinds(std::span<ChapterMark> chapters);
// The kind of chapter k; read in the titles of the whole list when read_chapter_kinds did not.
ChapterKind chapter_kind(std::span<const ChapterMark> chapters, std::size_t k);
// A title alone, as a file's only chapter.
inline ChapterKind chapter_kind(const ChapterMark& chapter) {
  return chapter_kind(std::span(&chapter, 1), 0);
}

// Is chapter k a theme (opening, ending, intro, outro, credits) according to its title? "OP", "ED 2",
// "Opening", "Générique de fin"… Matroska titles have no standard; without a title, never.
bool is_credits_chapter(std::span<const ChapterMark> chapters, std::size_t k);
inline bool is_credits_chapter(const ChapterMark& chapter) {
  return is_credits_chapter(std::span(&chapter, 1), 0);
}

// Where "skip the theme" leads from position_us: the start of the next chapter if we are in a theme, the end
// of the video if it is the last chapter; nothing outside a theme.
std::optional<std::int64_t> credits_skip_target(std::span<const ChapterMark> chapters,
                                                std::int64_t position_us, std::int64_t duration_us);

// --- Themes found without chapters (theme_search.h) ---

struct ThemeRange {
  std::int64_t start_us = 0;
  std::int64_t end_us = 0;
  friend bool operator==(const ThemeRange&, const ThemeRange&) = default;
};

// The opening and the ending of an episode, found by comparing episodes (or nothing).
struct EpisodeThemes {
  std::optional<ThemeRange> opening;
  std::optional<ThemeRange> ending;
  friend bool operator==(const EpisodeThemes&, const EpisodeThemes&) = default;
};

// The themes the file's chapters do not have. Those they have take precedence: nothing replaces them, and the
// search only starts if one is missing. A file that marks the ending alone (common) therefore keeps the
// search for its opening.
struct MissingThemes {
  bool opening = true;
  bool ending = true;
  bool any() const { return opening || ending; }
};
MissingThemes themes_missing_from(std::span<const ChapterMark> chapters);

// The themes found, without those the file already has.
EpisodeThemes keep_missing(EpisodeThemes themes, MissingThemes missing);

// The file's chapters, with the found opening and ending put into them: an "Opening" or "Ending" chapter on
// each range, what follows takes back the title of the chapter it falls in (untitled otherwise). The bar
// colours them, "Skip opening" and the chapter buttons follow them like real chapters. Their kinds are read.
std::vector<ChapterMark> with_themes(std::span<const ChapterMark> chapters, const EpisodeThemes& themes);

// The title to show, that of a theme found by the search translated; empty: untitled.
i18n::Translated chapter_title(const ChapterMark& chapter);
// "Chapter 3/12 · Opening", or "Chapter 3/12" without a title.
i18n::Translated chapter_label(std::span<const ChapterMark> chapters, std::size_t index);

}  // namespace kirari::app::play
