// Chapitres : position, pas, génériques et libellé ; le contrat est dans chapters.h.
#include "app/play/session/chapters.h"

#include <algorithm>
#include <cctype>
#include <format>
#include <string_view>
#include <vector>

#include "app/play/i18n/i18n.h"
#include "core/text.h"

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

// Le titre en minuscules ASCII, É capital (U+00C9) compris : la mise en minuscules ASCII le laisse, et
// « GÉNÉRIQUE » doit se reconnaître.
std::string lowered_title(const ChapterMark& chapter) {
  std::string title = core::ascii_lower(chapter.title);
  for (std::size_t at = title.find("\xC3\x89"); at != std::string::npos; at = title.find("\xC3\x89", at + 2))
    title.replace(at, 2, "\xC3\xA9");
  return title;
}

// Les mots du titre : lettres seules, « OP2 » donne « op ».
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

}  // namespace

bool is_credits_chapter(const ChapterMark& chapter) {
  const std::string title = lowered_title(chapter);
  const std::vector<std::string_view> words = title_words(title);
  // « Avant-générique », « Pre-credits », « Preview » : ce qui précède un générique n'en est pas un. « Pré »
  // s'écrit « pr » une fois le é écarté du découpage en lettres ASCII (C14-03).
  constexpr std::string_view kBefore[] = {"avant", "pre", "pr", "preview", "recap"};
  // Les titres japonais (P3.82) : アバン (avant-générique) et 予告 (aperçu) n'en sont pas ; オープニング,
  // エンディング et スタッフ (générique des crédits) en sont.
  constexpr std::string_view kBeforeJa[] = {"アバン", "予告"};
  constexpr std::string_view kCreditsJa[] = {"オープニング", "エンディング", "スタッフ"};
  const auto contains = [&](std::string_view part) { return title.contains(part); };
  if (has_word(words, kBefore) || std::ranges::any_of(kBeforeJa, contains)) return false;
  constexpr std::string_view kWords[] = {"op",    "ed",      "opening", "ending",   "intro",
                                         "outro", "credits", "credit",  "generique"};
  return has_word(words, kWords) || title.contains("générique") || std::ranges::any_of(kCreditsJa, contains);
}

ChapterKind chapter_kind(const ChapterMark& chapter) {
  const std::string title = lowered_title(chapter);
  const std::vector<std::string_view> words = title_words(title);
  constexpr std::string_view kPreview[] = {"preview", "next", "apercu", "aper", "suivant"};
  if (has_word(words, kPreview) || title.contains("予告")) return ChapterKind::Preview;
  if (!is_credits_chapter(chapter)) return ChapterKind::Other;
  constexpr std::string_view kOpening[] = {"op", "opening", "intro"};
  if (has_word(words, kOpening) || title.contains("オープニング") || title.contains("début"))
    return ChapterKind::Opening;
  return ChapterKind::Ending;  // « ED », « Ending », « Outro », « Credits », « Générique de fin », スタッフ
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
  // Au premier chapitre (ou avant lui), « précédent » ramène au début de la vidéo, même si le premier
  // chapitre commence plus loin.
  return step && *step > 0 ? chapters[*step].start_us : 0;
}

std::optional<std::int64_t> credits_skip_target(std::span<const ChapterMark> chapters,
                                                std::int64_t position_us, std::int64_t duration_us) {
  const std::optional<std::size_t> here = chapter_at(chapters, position_us);
  if (!here || !is_credits_chapter(chapters[*here])) return std::nullopt;
  if (*here + 1 < chapters.size()) return chapters[*here + 1].start_us;
  return duration_us > 0 ? std::optional(duration_us) : std::nullopt;
}

MissingThemes themes_missing_from(std::span<const ChapterMark> chapters) {
  MissingThemes missing;
  for (const ChapterMark& chapter : chapters) {
    const ChapterKind kind = chapter_kind(chapter);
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
    out.push_back(ChapterMark{.start_us = range->start_us, .title = title});
  };
  place(themes.opening, "Opening");
  place(themes.ending, "Ending");
  std::ranges::stable_sort(out, {}, &ChapterMark::start_us);
  if ((themes.opening || themes.ending) && !out.empty() && out.front().start_us > 0)
    out.insert(out.begin(), ChapterMark{.start_us = 0, .title = title_at(0)});
  return out;
}

i18n::Translated chapter_label(std::span<const ChapterMark> chapters, std::size_t index) {
  i18n::Translated label = i18n::ui_tr_format("Chapter {}/{}", index + 1, chapters.size());
  if (index < chapters.size() && !chapters[index].title.empty())
    label = label + i18n::Translated::data(" · " + chapters[index].title);
  return label;
}

}  // namespace kirari::app::play
