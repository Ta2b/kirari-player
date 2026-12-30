// Chapters: position, step, themes and label; the contract is in chapters.h.
#include "app/play/session/chapters.h"

#include <algorithm>
#include <cctype>
#include <format>
#include <string_view>
#include <vector>

#include "app/play/i18n/i18n.h"
#include "app/play/session/latin_letters.h"
#include "core/text.h"
#include "core/utf8.h"

namespace kirari::app::play {

std::optional<std::size_t> chapter_at(std::span<const ChapterMark> chapters, std::int64_t position_us) {
  std::optional<std::size_t> found;
  for (std::size_t k = 0; k < chapters.size(); ++k) {
    if (chapters[k].start_us <= position_us) found = k;
  }
  return found;
}

std::optional<std::size_t> chapter_step(std::span<const ChapterMark> chapters, std::int64_t position_us,
                                        int direction) {
  if (chapters.empty()) return std::nullopt;
  const std::optional<std::size_t> here = chapter_at(chapters, position_us);
  if (direction > 0) {
    const std::size_t next = here ? *here + 1 : 0;
    return next < chapters.size() ? std::optional(next) : std::nullopt;
  }
  if (!here) return std::size_t{0};
  if (position_us - chapters[*here].start_us > kChapterRestartUs || *here == 0) return here;
  return *here - 1;
}

namespace {

// The title in lower case without its accents, a typographic apostrophe written "'": "GÉNÉRIQUE", "l’ending".
std::string plain_title(std::string_view title) {
  std::string out;
  for (std::size_t i = 0; i < title.size();) {
    const std::size_t length = std::max<std::size_t>(core::utf8_sequence_length(title, i), 1);
    const std::string_view written = title.substr(i, length);
    const char32_t c = core::utf8_code_point(written);
    if (length == 1)
      out.push_back(core::ascii_lower(written[0]));
    else
      out += c == 0x2019 ? "'" : latin_letter(c).value_or(written);
    i += length;
  }
  return out;
}

// The title's words: letters only, "OP2" gives "op".
std::vector<std::string_view> title_words(std::string_view title) {
  std::vector<std::string_view> words;
  std::size_t at = 0;
  while (at < title.size()) {
    while (at < title.size() && std::isalpha(static_cast<unsigned char>(title[at])) == 0) ++at;
    std::size_t end = at;
    while (end < title.size() && std::isalpha(static_cast<unsigned char>(title[end])) != 0) ++end;
    if (end > at) words.emplace_back(title.data() + at, end - at);
    at = end;
  }
  return words;
}

template <std::size_t N>
bool has_word(const std::vector<std::string_view>& words, const std::string_view (&list)[N]) {
  return std::ranges::any_of(
      words, [&](std::string_view word) { return std::ranges::find(list, word) != std::end(list); });
}

// "OP" and "ED" are marks, not words: alone, numbered ("ED 1", "OP2") or before a separator ("OP - title").
// Followed by an apostrophe or by another word, they are a name ("Ed's Adventure", "Ed Elric").
bool has_mark(std::string_view title, const std::vector<std::string_view>& words, std::string_view mark) {
  return std::ranges::any_of(words, [&](std::string_view word) {
    if (word != mark) return false;
    std::size_t after = static_cast<std::size_t>(word.data() - title.data()) + word.size();
    if (after < title.size() && title[after] == '\'') return false;
    while (after < title.size() && title[after] == ' ') ++after;
    return after == title.size() || std::isalpha(static_cast<unsigned char>(title[after])) == 0;
  });
}

// What stands between two words of the title.
std::string_view between(std::string_view a, std::string_view b) {
  return {a.data() + a.size(), static_cast<std::size_t>(b.data() - a.data()) - a.size()};
}

constexpr std::string_view kThemeWords[] = {"op",     "opening", "ed",        "ending",    "outro",
                                            "credit", "credits", "generique", "generiques"};

// "ED - After the Rain", "Opening 2: The Day After Ending": the theme is named, then its song.
bool names_song(const std::vector<std::string_view>& words) {
  if (words.size() < 2 || !std::ranges::contains(kThemeWords, words[0])) return false;
  const std::string_view gap = between(words[0], words[1]);
  return gap.contains(':') || gap.contains(" - ");
}

// "Post-credits scene", "Mid-credits", "Après le générique": what comes after a theme, or in the middle of
// it, is a part of the episode. Only an article comes between the two words: "After the Rain (ED)" is a song.
bool after_theme(const std::vector<std::string_view>& words) {
  constexpr std::string_view kAfter[] = {"post", "after", "mid", "apres", "pendant", "mi"};
  constexpr std::string_view kArticles[] = {"the", "end", "closing", "of", "le",  "la",
                                            "les", "l",   "du",      "de", "des", "fin"};
  const auto joined = [&](std::size_t k) {
    const std::string_view gap = k < words.size() ? between(words[k - 1], words[k]) : std::string_view();
    return gap == " " || gap == "-" || gap == "'" || (gap == " - " && k == 1);  // "Post - Credits"
  };
  const bool song = names_song(words);
  for (std::size_t i = 0; i < words.size(); ++i) {
    if (!std::ranges::contains(kAfter, words[i]) || (song && i > 1)) continue;
    std::size_t next = i + 1;
    while (joined(next) && std::ranges::contains(kArticles, words[next])) ++next;
    if (joined(next) && std::ranges::contains(kThemeWords, words[next])) return true;
  }
  return false;
}

// The kind read in one title; `intro` says whether "Intro" counts as an opening.
ChapterKind kind_of_title(const ChapterMark& chapter, bool intro) {
  const std::string title = plain_title(chapter.title);
  const std::vector<std::string_view> words = title_words(title);
  constexpr std::string_view kPreview[] = {"preview", "next", "apercu", "suivant"};
  if (has_word(words, kPreview) || title.contains("予告")) return ChapterKind::Preview;
  // "Avant-générique", "Pre-credits", "Preview": what comes before a theme is not one.
  constexpr std::string_view kBefore[] = {"avant", "pre", "preview", "recap"};
  // Japanese titles: アバン (pre-credits) and 予告 (preview) are not themes; オープニング, エンディング and
  // スタッフ (credits roll) are.
  constexpr std::string_view kBeforeJa[] = {"アバン", "予告"};
  const auto contains = [&](std::string_view part) { return title.contains(part); };
  if (has_word(words, kBefore) || std::ranges::any_of(kBeforeJa, contains) || after_theme(words))
    return ChapterKind::Other;
  constexpr std::string_view kOpening[] = {"opening"};
  constexpr std::string_view kIntro[] = {"intro"};
  constexpr std::string_view kCredits[] = {"credits", "credit", "generique", "generiques"};
  constexpr std::string_view kStart[] = {"debut", "ouverture", "intro", "introduction"};
  const bool credits = has_word(words, kCredits);
  const bool start = has_word(words, kStart);
  if (has_word(words, kOpening) || (intro && has_word(words, kIntro)) || has_mark(title, words, "op") ||
      title.contains("オープニング") || (credits && start))
    return ChapterKind::Opening;
  constexpr std::string_view kScene[] = {"scene"};
  if (has_word(words, kScene)) return ChapterKind::Other;  // "Credits scene"
  constexpr std::string_view kEnding[] = {"ending", "outro"};
  constexpr std::string_view kEndingJa[] = {"エンディング", "スタッフ"};
  if (has_word(words, kEnding) || has_mark(title, words, "ed") || std::ranges::any_of(kEndingJa, contains) ||
      credits)
    return ChapterKind::Ending;
  return ChapterKind::Other;
}

}  // namespace

void read_chapter_kinds(std::span<ChapterMark> chapters) {
  bool opening = false;
  for (ChapterMark& chapter : chapters) {
    chapter.kind = kind_of_title(chapter, false);
    opening = opening || chapter.kind == ChapterKind::Opening;
  }
  if (opening) return;  // "Intro" is then the cold open
  for (ChapterMark& chapter : chapters) chapter.kind = kind_of_title(chapter, true);
}

ChapterKind chapter_kind(std::span<const ChapterMark> chapters, std::size_t k) {
  if (const std::optional<ChapterKind>& read = chapters[k].kind) return *read;
  // "Intro" next to an "OP" or "Opening" chapter is the cold open, part of the episode.
  const bool other_opening = std::ranges::any_of(chapters, [&](const ChapterMark& chapter) {
    return &chapter != &chapters[k] && kind_of_title(chapter, false) == ChapterKind::Opening;
  });
  return kind_of_title(chapters[k], !other_opening);
}

bool is_credits_chapter(std::span<const ChapterMark> chapters, std::size_t k) {
  const ChapterKind kind = chapter_kind(chapters, k);
  return kind == ChapterKind::Opening || kind == ChapterKind::Ending;
}

std::optional<std::int64_t> chapter_step_target(std::span<const ChapterMark> chapters,
                                                std::int64_t position_us, std::int64_t duration_us,
                                                int direction) {
  if (chapters.empty()) return std::nullopt;
  const std::optional<std::size_t> step = chapter_step(chapters, position_us, direction);
  if (direction > 0) {
    if (step) return chapters[*step].start_us;
    return duration_us > 0 ? std::optional(duration_us) : std::nullopt;
  }
  // At the first chapter (or before it), "previous" goes back to the start of the video, even if the first
  // chapter starts further on.
  return step && *step > 0 ? chapters[*step].start_us : 0;
}

std::optional<std::int64_t> credits_skip_target(std::span<const ChapterMark> chapters,
                                                std::int64_t position_us, std::int64_t duration_us) {
  const std::optional<std::size_t> here = chapter_at(chapters, position_us);
  if (!here || !is_credits_chapter(chapters, *here)) return std::nullopt;
  if (*here + 1 < chapters.size()) return chapters[*here + 1].start_us;
  return duration_us > 0 ? std::optional(duration_us) : std::nullopt;
}

MissingThemes themes_missing_from(std::span<const ChapterMark> chapters) {
  MissingThemes missing;
  for (std::size_t k = 0; k < chapters.size(); ++k) {
    const ChapterKind kind = chapter_kind(chapters, k);
    if (kind == ChapterKind::Opening) missing.opening = false;
    if (kind == ChapterKind::Ending) missing.ending = false;
  }
  return missing;
}

EpisodeThemes keep_missing(EpisodeThemes themes, MissingThemes missing) {
  if (!missing.opening) themes.opening.reset();
  if (!missing.ending) themes.ending.reset();
  return themes;
}

std::vector<ChapterMark> with_themes(std::span<const ChapterMark> chapters, const EpisodeThemes& themes) {
  std::vector<ChapterMark> out(chapters.begin(), chapters.end());
  const auto title_at = [&](std::int64_t at_us) {
    const auto here = chapter_at(chapters, at_us);
    return here ? chapters[*here].title : std::string();
  };
  const auto place = [&](const std::optional<ThemeRange>& range, const char* title) {
    if (!range || range->end_us <= range->start_us) return;
    std::erase_if(out, [&](const ChapterMark& mark) {
      return mark.start_us >= range->start_us && mark.start_us <= range->end_us;
    });
    out.push_back(ChapterMark{.start_us = range->end_us, .title = title_at(range->end_us)});
    out.push_back(ChapterMark{.start_us = range->start_us, .title = title, .found = true});
  };
  place(themes.opening, "Opening");
  place(themes.ending, "Ending");
  std::ranges::stable_sort(out, {}, &ChapterMark::start_us);
  if ((themes.opening || themes.ending) && !out.empty() && out.front().start_us > 0)
    out.insert(out.begin(), ChapterMark{.start_us = 0, .title = title_at(0)});
  read_chapter_kinds(out);
  return out;
}

i18n::Translated chapter_title(const ChapterMark& chapter) {
  if (chapter.found) return chapter.title == "Opening" ? i18n::ui_tr("Opening") : i18n::ui_tr("Ending");
  return i18n::Translated::data(chapter.title);
}

i18n::Translated chapter_label(std::span<const ChapterMark> chapters, std::size_t index) {
  i18n::Translated label = i18n::ui_tr_format("Chapter {}/{}", index + 1, chapters.size());
  if (index >= chapters.size() || chapters[index].title.empty()) return label;
  return label + i18n::Translated::data(" · ") + chapter_title(chapters[index]);
}

}  // namespace kirari::app::play
