// The search for neighbouring subtitles; the contract is in external_subtitles.h. This file adds the
// comparison of names without tags and the language read in the name.
#include "app/play/session/external_subtitles.h"

#include <algorithm>
#include <cctype>
#include <format>
#include <iterator>
#include <optional>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>

#include "app/play/i18n/i18n.h"
#include "app/play/session/folder_scan.h"
#include "app/play/session/tracks.h"
#include "core/log.h"
#include "core/text.h"
#include "core/utf8_path.h"
#include "media/language.h"
#include "media/selection.h"
#include "media/track.h"
#include "media/track_language.h"
#include "subs/subtitle_track.h"
#include "subs/text_encoding.h"

namespace kirari::app::play {
namespace {

// The first token after the video's name that is a known language: its tag ("fr", "eng") and its name. Tokens
// are separated by a dot, an underscore or a space ("2_English", "Subs/fr").
std::pair<std::string, std::string> language_of(std::string_view tags) {
  std::size_t at = 0;
  while (at < tags.size()) {
    std::size_t end = tags.find_first_of("._ ", at);
    if (end == std::string_view::npos) end = tags.size();
    const std::string tag(tags.substr(at, end - at));
    if (!tag.empty()) {
      const std::string name = language_name(tag);
      if (!name.empty() && name != tag) return {tag, name};
      // "English" spelled out, and the marks of the releases ("vostfr", "chs").
      if (const std::string_view named = media::language_from_title(tag); !named.empty())
        return {std::string(named), language_name(named)};
    }
    at = end + 1;
  }
  return {};
}

bool digit(char c) {
  return c >= '0' && c <= '9';
}

// An episode number in brackets ("05", "05v2", "1"): kept by `loose`, since dropping it makes every episode
// of the folder match. A year ("2019") is not one, so that "(2019)" can still be dropped.
std::string_view episode_group(std::string_view group) {
  std::size_t digits = 0;
  while (digits < group.size() && digit(group[digits])) ++digits;
  if (digits == 0) return {};
  const std::string_view rest = group.substr(digits);
  if (!rest.empty() &&
      !(rest.size() > 1 && rest.front() == 'v' && std::ranges::all_of(rest.substr(1), digit)))
    return {};
  const std::string_view number = group.substr(0, digits);
  if (number.size() == 4 && (number.starts_with("19") || number.starts_with("20"))) return {};
  return number;
}

// The name without the tags in brackets or parentheses ("[Group]", "[1080p]", "(BD)") but with their episode
// numbers, underscores as spaces, spaces merged: "[G] Show_-_01 [1080p]" and "Show - 01" are equal, and
// "[G] Show [05][1080p]" is "show 05", never "show". The other tags go to `groups`.
struct Loose {
  std::string name;
  std::vector<std::string> groups;
};

Loose loose(std::string_view name) {
  Loose read;
  std::string& out = read.name;
  int depth = 0;
  std::size_t open = 0;
  bool after_group = false;
  const auto space = [&] {
    if (!out.empty() && out.back() != ' ') out.push_back(' ');
  };
  for (std::size_t i = 0; i < name.size(); ++i) {
    const char c = name[i];
    if (c == '[' || c == '(') {
      if (depth++ == 0) open = i + 1;
    } else if ((c == ']' || c == ')') && depth > 0) {
      if (--depth == 0) {
        const std::string_view group = name.substr(open, i - open);
        const std::string_view number = episode_group(group);
        if (number.empty()) {
          read.groups.emplace_back(group);
        } else {
          space();
          out += number;
          after_group = true;
        }
      }
    } else if (depth == 0) {
      const char k = c == '_' ? ' ' : c;
      if (after_group && k != ' ' && k != '.') space();
      after_group = false;
      if (k != ' ' || (!out.empty() && out.back() != ' ')) out.push_back(k);
    }
  }
  while (!out.empty() && out.back() == ' ') out.pop_back();
  return read;
}

// The first tag after the name names another video: the number goes on ("Episode 01" then ".5", the recap
// 01.5), or a version or a part ("v2", "part2", "ep3").
bool names_another_video(std::string_view video, std::string_view rest) {
  const std::string_view tag = rest.substr(1, rest.find('.', 1) - 1);
  if (tag.empty()) return false;
  if (digit(tag.front())) return !video.empty() && digit(video.back());
  for (const std::string_view mark : {"v", "part", "pt", "ep"}) {
    if (tag.size() > mark.size() && tag.starts_with(mark) &&
        std::ranges::all_of(tag.substr(mark.size()), digit))
      return true;
  }
  return false;
}

// What the subtitle's name says besides the title: what follows the video's name (".fr"), then its groups,
// those the video's name does not have (" [english]") and those it has too. `exact` says whether the name
// matched as it is or only without its groups.
struct Tags {
  std::string rest;
  std::string groups;
  std::string shared;
  bool exact = true;
};

// Nothing if the file is not named after the video.
std::optional<Tags> tags_after(const std::string& name, const std::string& stem) {
  const Loose own = loose(name);
  const Loose video = loose(stem);
  bool exact = true;
  for (const auto& [n, v] : {std::pair{name, stem}, std::pair{own.name, video.name}}) {
    if (!v.empty() && n.starts_with(v)) {
      Tags tags{.rest = n.substr(v.size()), .groups = {}, .shared = {}, .exact = exact};
      // "Épisode 010.srt" is not "Épisode 01", nor "Épisode 01.5.srt".
      if (tags.rest.empty() || (tags.rest.front() == '.' && !names_another_video(v, tags.rest))) {
        for (const std::string& group : own.groups)
          (std::ranges::contains(video.groups, group) ? tags.shared : tags.groups) += " [" + group + "]";
        return tags;
      }
    }
    exact = false;
  }
  return std::nullopt;
}

// "forced" among the words of the tags ("eng.forced", "3_English [Forced]").
bool forced_in(std::string_view tags) {
  std::string word;
  for (const char c : std::string(tags) + ' ') {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) {
      word.push_back(core::ascii_lower(c));
    } else {
      if (word == "forced") return true;
      word.clear();
    }
  }
  return false;
}

// The language of a file named after the video. A word of the title ("It Came…") is not one: it is read in
// what the file adds to the video's name, then in the tags of the release, which both names have ("[VOSTFR]",
// "Film.2010.VOSTFR.BDRip", "Show - 05 VOSTFR").
std::pair<std::string, std::string> language_beside(const std::filesystem::path& path, const Tags& tags) {
  if (auto named = language_of(tags.rest); !named.first.empty()) return named;
  if (const std::string_view named = media::language_from_title(tags.groups); !named.empty())
    return {std::string(named), language_name(named)};
  const std::string stem = core::to_utf8(path.stem());
  // These name the subtitles, whatever the group beside them says of the sound ("161 VOSTFR (JAP)").
  const std::string lower = core::ascii_lower(stem);
  if (lower.contains("vostfr") || lower.contains("subfrench")) return {"fre", language_name("fre")};
  if (const std::string_view named = media::language_from_title(tags.shared); !named.empty())
    return {std::string(named), language_name(named)};
  return language_of(core::ascii_lower(subs::name_hint(stem, tags.rest)));
}

// name: the file's, without its extension.
void add(std::vector<ExternalSubtitle>& found, const std::filesystem::path& path, const std::string& name,
         const std::optional<Tags>& after_video) {
  const auto [tag, language] = after_video ? language_beside(path, *after_video) : language_of(name);
  found.push_back(
      {.path = path,
       .label = language.empty()
                    ? i18n::tr_format("External · {}", core::to_utf8(path.filename()))
                    : i18n::tr_format("External · {} · {}", language, core::to_utf8(path.filename())),
       .language = tag,
       .forced = forced_in(after_video ? after_video->rest + after_video->groups : name),
       .tags = after_video ? std::optional(after_video->rest) : std::nullopt,
       .groups = after_video ? after_video->groups : std::string()});
}

bool is_subs_dir(const std::string& name) {
  return name == "subs" || name == "sub" || name == "subtitles" || name == "subtitle";
}

// The subtitles of one folder for the video `stem`, and in a Subs/ folder (`subs`) those of its Subs/<video
// name>/ subfolders. A name read without its tags only counts when no name of the folder matches as it is:
// "[G] Show [05]" must not take another episode's file when its own is there.
void scan_folder(const std::filesystem::path& dir, bool subs, const std::string& stem,
                 std::vector<ExternalSubtitle>& found) {
  std::vector<ExternalSubtitle> exact;
  std::vector<ExternalSubtitle> close;
  std::error_code error;
  std::size_t scanned = 0;
  for (std::filesystem::directory_iterator it(dir, error), end; !error && it != end; it.increment(error)) {
    if (++scanned > kMaxScannedEntries) {
      const auto log = log_channel("subs");
      log->warn("neighbouring subtitle search: {} entries read, the rest is ignored", kMaxScannedEntries);
      break;
    }
    const std::filesystem::path& path = it->path();
    std::error_code entry;  // distinct from the iterator's
    if (subs && it->is_directory(entry)) {
      if (const auto folder = tags_after(core::ascii_lower(core::to_utf8(path.filename())), stem)) {
        std::error_code inner;
        std::size_t inside = 0;  // the same bound as the two other walks
        for (std::filesystem::directory_iterator sub(path, inner), stop;
             !inner && sub != stop && ++inside <= kMaxScannedEntries; sub.increment(inner)) {
          std::error_code file_error;
          if (!sub->is_regular_file(file_error) || !subs::external_script(sub->path())) continue;
          const std::string name = core::ascii_lower(core::to_utf8(sub->path().stem()));
          add(folder->exact ? exact : close, sub->path(), name, tags_after(name, stem));
        }
      }
      continue;
    }
    // The name first, a stat per entry only for what starts like the video.
    if (!subs::external_script(path)) continue;
    const std::string name = core::ascii_lower(core::to_utf8(path.stem()));
    const auto tags = tags_after(name, stem);
    if (tags && it->is_regular_file(entry)) add(tags->exact ? exact : close, path, name, tags);
  }
  std::ranges::move(exact.empty() ? close : exact, std::back_inserter(found));
}

}  // namespace

std::string choice_title(const ExternalSubtitle& subtitle) {
  return subtitle.tags ? *subtitle.tags + subtitle.groups : core::to_utf8(subtitle.path.filename());
}

std::vector<ExternalSubtitle> find_external_subtitles(const std::filesystem::path& video,
                                                      std::span<const std::string> wanted) {
  std::vector<ExternalSubtitle> found;
  const std::filesystem::path dir =
      video.has_parent_path() ? video.parent_path() : std::filesystem::path(".");
  const std::string stem = core::ascii_lower(core::to_utf8(video.stem()));
  if (stem.empty()) return found;
  // The video's folder, then its Subs/ folders: a file with the video's name, or any file of a Subs/<video
  // name>/ subfolder ("Subs/Episode 01/2_English.srt").
  std::vector<std::filesystem::path> dirs{dir};
  std::error_code error;
  std::size_t scanned = 0;
  for (std::filesystem::directory_iterator it(dir, error), end; !error && it != end; it.increment(error)) {
    if (++scanned > kMaxScannedEntries) {
      log_channel("subs")->warn("subtitle folder search: {} entries read, the rest is ignored",
                                kMaxScannedEntries);
      break;
    }
    std::error_code entry;  // an unreadable entry does not stop the walk
    if (it->is_directory(entry) && is_subs_dir(core::ascii_lower(core::to_utf8(it->path().filename()))))
      dirs.push_back(it->path());
  }
  for (std::size_t d = 0; d < dirs.size(); ++d) scan_folder(dirs[d], d > 0, stem, found);
  // The wanted language first: the cut at kMaxExternalSubtitles must not leave it out. Within a language, the
  // dialogue before a forced, signs or SDH track, which the name order would put first (".en.forced" before
  // ".en.srt"): the first file is the one played when the container has no readable track.
  std::ranges::sort(found, {}, [&](const ExternalSubtitle& s) {
    const bool dialogue = !s.forced && media::is_full_dialogue(media::TrackInfo{.title = choice_title(s)});
    return std::tuple(-media::language_score(wanted, s.language), !dialogue,
                      core::to_utf8(s.path.filename()));
  });
  if (found.size() > kMaxExternalSubtitles) found.resize(kMaxExternalSubtitles);
  return found;
}

std::optional<std::string> tags_after_video(const std::filesystem::path& subtitles,
                                            const std::filesystem::path& video) {
  const auto stem = [](const std::filesystem::path& path) {
    return core::ascii_lower(core::to_utf8(path.stem()));
  };
  auto tags = tags_after(stem(subtitles), stem(video));
  return tags ? std::optional(std::move(tags->rest)) : std::nullopt;
}

}  // namespace kirari::app::play
