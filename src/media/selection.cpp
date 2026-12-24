// Track choice at opening (selection.h): presets first, then the language lists, each track ranked.
//
// Rules taken from the-database-mpv player/loadfile.c:561-604 (compare_track) and 653-733
// (select_default_track), reduced to a file's internal tracks and to mpv's default options
// (subs-fallback=default, subs-fallback-forced=yes). Behavior pinned by tests/unit/media/selection_test.cpp.
#include "media/selection.h"

#include <algorithm>
#include <cctype>
#include <iterator>
#include <string>
#include <string_view>
#include <tuple>

extern "C" {
#include <libavcodec/codec_par.h>
}

#include "av/input_whitelist.h"
#include "core/text.h"
#include "media/language.h"
#include "media/track_language.h"

namespace kirari::media {
namespace {

// Order key: larger = preferred. The lowest index wins ties. (language, complete track, type-specific
// criterion, default flag, -index)
using Rank = std::tuple<int, bool, int, bool, int>;

template <class RankOf>
std::optional<int> best_track(std::span<const TrackInfo> tracks, TrackKind kind, RankOf rank_of) {
  std::optional<int> best;
  std::optional<Rank> best_rank;
  for (const TrackInfo& track : tracks) {
    if (track.kind != kind) continue;
    const std::optional<Rank> rank = rank_of(track);
    if (!rank) continue;
    if (!best_rank || *rank > *best_rank) {
      best = track.index;
      best_rank = rank;
    }
  }
  return best;
}

const TrackInfo* find_track(std::span<const TrackInfo> tracks, std::optional<int> index) {
  if (!index) return nullptr;
  for (const TrackInfo& track : tracks) {
    if (track.index == *index) return &track;
  }
  return nullptr;
}

}  // namespace

// A track of signs, songs only ("S&S"), forced lines, commentary or for the hard of hearing only comes after
// a complete track of the same language.
bool is_full_dialogue(const TrackInfo& track) {
  if (track.commentary) return false;
  std::string word;
  const auto special = [&] {
    static constexpr std::string_view kWords[] = {
        "sign", "signs", "song", "songs", "lyric", "lyrics", "commentary", "commentaries", "sdh", "cc",
        "hearing",
        // The French words. "karaok": "Karaoké", the é ending the ASCII word.
        "panneau", "panneaux", "chanson", "chansons", "paroles", "karaoke", "karaok", "commentaire",
        "commentaires", "malentendants", "sourds",
        // A forced track named without its flag. "forc": "Forcé", "Forcés".
        "forced", "forc"};
    return std::ranges::find(kWords, word) != std::end(kWords);
  };
  const auto whole = [&] {
    static constexpr std::string_view kWords[] = {"full",    "dialogue", "dialogues", "dialog",
                                                  "dialogs", "complet",  "complets",  "complete"};
    return std::ranges::find(kWords, word) != std::end(kWords);
  };
  bool found = false;
  for (const char c : track.title + ' ') {
    // ASCII only, whatever the process locale: a UTF-8 byte never counts as a letter.
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')) {
      word += core::ascii_lower(c);
    } else {
      if (!word.empty() && whole()) return true;
      found = found || (!word.empty() && special());
      word.clear();
    }
  }
  // "S&S" (signs and songs) splits into two one-letter words: searched as a sequence, alone.
  const std::string lower = core::ascii_lower(' ' + track.title + ' ');
  const auto alone = [&](std::string_view w) {
    for (std::size_t at = lower.find(w); at != std::string::npos; at = lower.find(w, at + 1)) {
      const auto alnum = [](char c) { return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9'); };
      if (!alnum(lower[at - 1]) && !alnum(lower[at + w.size()])) return true;
    }
    return false;
  };
  found = found || alone("s&s") || alone("s & s");
  // Japanese titles (看板 signs, 歌詞 lyrics, 解説 and コメ… commentary): UTF-8 is not split into words, the
  // byte sequence is searched.
  static constexpr std::string_view kJapanese[] = {"\xE7\x9C\x8B\xE6\x9D\xBF", "\xE6\xAD\x8C\xE8\xA9\x9E",
                                                   "\xE8\xA7\xA3\xE8\xAA\xAC", "\xE3\x82\xB3\xE3\x83\xA1"};
  for (const std::string_view w : kJapanese) found = found || track.title.find(w) != std::string::npos;
  return !found;
}

bool subtitle_readable(std::string_view codec) {
  // Unknown codec (empty): readable, any refusal comes later. mov_text (MP4) and WebVTT pass as text; image
  // formats (PGS, VobSub, DVB) are not read by the subtitle module.
  return codec.empty() || codec == "ass" || codec == "ssa" || codec == "subrip" || codec == "srt" ||
         codec == "text" || codec == "mov_text" || codec == "webvtt";
}

bool subtitle_image(std::string_view codec) {
  return codec == "hdmv_pgs_subtitle" || codec == "dvd_subtitle" || codec == "dvb_subtitle" ||
         codec == "xsub" || codec == "dvb_teletext";
}

bool audio_readable(const TrackInfo& track) {
  return !track.parameters || av::decoder_allowed(track.parameters->av().codec_id);
}

namespace {

// The best readable subtitle track in the wanted languages (complete dialogue first), otherwise nothing.
std::optional<int> subtitle_in(std::span<const TrackInfo> tracks, const std::vector<std::string>& wanted) {
  return best_track(tracks, TrackKind::Subtitle, [&](const TrackInfo& t) -> std::optional<Rank> {
    if (!subtitle_readable(t.codec)) return std::nullopt;
    const int score = language_score(wanted, track_language(t));
    // Flagged for the hard of hearing, a track still has the whole dialogue: after a plain one, before signs.
    const int plain = t.forced ? 0 : t.hearing_impaired ? 1 : 2;
    if (score > 0) return Rank{score, is_full_dialogue(t), plain, t.is_default, -t.index};
    return std::nullopt;
  });
}

std::optional<int> audio_in(std::span<const TrackInfo> tracks, const std::string& language) {
  if (language == kOriginalAudio) {
    return best_track(tracks, TrackKind::Audio, [](const TrackInfo& t) -> std::optional<Rank> {
      if (!t.original) return std::nullopt;
      return Rank{0, true, t.is_default, false, -t.index};
    });
  }
  const std::vector<std::string> wanted{language};
  return best_track(tracks, TrackKind::Audio, [&](const TrackInfo& t) -> std::optional<Rank> {
    const int score = language_score(wanted, track_language(t));
    if (score <= 0) return std::nullopt;
    return Rank{score, true, t.is_default, false, -t.index};
  });
}

}  // namespace

std::optional<int> played_video(std::span<const TrackInfo> tracks) {
  return best_track(tracks, TrackKind::Video, [](const TrackInfo& t) -> std::optional<Rank> {
    if (t.attached_picture) return std::nullopt;
    // The larger one: a broadcast can carry its mobile picture before the main one.
    return Rank{t.is_default ? 1 : 0, true, t.width * t.height, false, -t.index};
  });
}

std::vector<TrackInfo> tracks_to_choose(std::span<const TrackInfo> tracks) {
  std::vector<TrackInfo> kept(tracks.begin(), tracks.end());
  const auto keep = [&kept](TrackKind kind, const auto& wanted) {
    const auto left = [&](const TrackInfo& t) { return t.kind == kind && wanted(t); };
    if (std::ranges::any_of(kept, left))
      std::erase_if(kept, [&](const TrackInfo& t) { return t.kind == kind && !wanted(t); });
  };
  keep(TrackKind::Audio, audio_readable);
  keep(TrackKind::Subtitle, [](const TrackInfo& t) { return subtitle_readable(t.codec); });
  // Before the language, as mpv does (preferred_program): the sound of another channel is not this picture's.
  if (const TrackInfo* video = find_track(tracks, played_video(tracks)); video && !video->programs.empty()) {
    const auto beside = [video](const TrackInfo& t) {
      return t.programs.empty() ||
             std::ranges::find_first_of(t.programs, video->programs) != t.programs.end();
    };
    keep(TrackKind::Audio, beside);
    keep(TrackKind::Subtitle, beside);
  }
  return kept;
}

TrackChoice choose_tracks(std::span<const TrackInfo> all, const LanguagePriorities& priorities_in) {
  const std::vector<TrackInfo> tracks = tracks_to_choose(all);
  LanguagePriorities priorities = priorities_in;
  TrackChoice choice;
  choice.video = played_video(tracks);
  for (const LanguagePreset& preset : priorities.presets) {
    // A preset without an audio language takes the track the file prefers.
    const std::optional<int> audio = preset.audio.empty()
                                         ? best_track(tracks, TrackKind::Audio,
                                                      [](const TrackInfo& t) -> std::optional<Rank> {
                                                        return Rank{0, true, t.is_default, false, -t.index};
                                                      })
                                         : audio_in(tracks, preset.audio);
    if (!audio) continue;
    std::optional<int> subtitle;
    if (!preset.subtitles.empty()) {
      subtitle = subtitle_in(tracks, {preset.subtitles});
      if (!subtitle) continue;
    }
    choice.audio = audio;
    choice.subtitle = subtitle;
    return choice;
  }
  // No whole preset: their languages, rank by rank, join the lists.
  for (const LanguagePreset& preset : priorities.presets) {
    if (!preset.audio.empty() && preset.audio != kOriginalAudio) priorities.audio.push_back(preset.audio);
    if (!preset.subtitles.empty()) priorities.subtitles.push_back(preset.subtitles);
  }
  choice.audio = best_track(tracks, TrackKind::Audio, [&](const TrackInfo& t) -> std::optional<Rank> {
    return Rank{language_score(priorities.audio, track_language(t)), true, t.is_default, false, -t.index};
  });

  choice.subtitle = subtitle_in(tracks, priorities.subtitles);
  if (choice.subtitle) return choice;

  // No wanted language: forced signs in the audio's language, otherwise the default.
  const TrackInfo* audio = find_track(tracks, choice.audio);
  const std::string audio_language = audio != nullptr ? track_language(*audio) : std::string{};
  const std::vector<std::string> audio_only{audio_language};
  choice.subtitle = best_track(tracks, TrackKind::Subtitle, [&](const TrackInfo& t) -> std::optional<Rank> {
    if (!subtitle_readable(t.codec)) return std::nullopt;
    const bool forced_match =
        t.forced && !audio_language.empty() && language_score(audio_only, track_language(t)) > 0;
    if (!forced_match && !t.is_default) return std::nullopt;
    return Rank{0, is_full_dialogue(t), forced_match, t.is_default, -t.index};
  });
  return choice;
}

}  // namespace kirari::media
