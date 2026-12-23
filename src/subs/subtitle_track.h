// libass subtitle track: a container's ASS header followed by its packets, a container's text track (SRT,
// UTF-8), or an external file.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "core/types.h"
#include "subs/ass_library.h"
#include "subs/srt.h"
#include "subs/timebase.h"
#include "subs/vsfilter_color.h"

struct ass_track;

namespace kirari::subs {

// Maximum size of a script read whole (external file, header).
inline constexpr std::size_t kMaxScriptBytes = std::size_t{64} << 20;
// Maximum size of a packet.
inline constexpr std::size_t kMaxPacketBytes = std::size_t{1} << 20;
// Cumulative caps of a container track: as much text as an external script, and a million events, well beyond
// a karaoke film. Beyond, packets are discarded.
inline constexpr std::size_t kMaxTrackBytes = kMaxScriptBytes;
inline constexpr int kMaxTrackEvents = 1 << 20;

enum class TrackKind : std::uint8_t {
  Ass,   // Matroska packets "ReadOrder,Layer,Style,Name,MarginL,MarginR,MarginV,Effect,Text"
  Text,  // SRT or WebVTT text packets in UTF-8 (TextMarkup), <i>, <font>… tags
};

struct SubtitlePacket {
  std::int64_t start_us = 0;
  std::int64_t duration_us = 0;
  std::string data;
};

// The extension of an external file SubtitleTrack::load() reads: .ass, .ssa, .srt or .vtt, whatever its case.
bool external_script(const std::filesystem::path& path);

class SubtitleTrack {
 public:
  // A container's ASS track, from its CodecPrivate. Refused if the header is empty, too big or without a
  // recognized ASS section.
  static std::expected<SubtitleTrack, Refusal> from_header(const AssLibrary& library,
                                                           std::string_view header);
  // A container's text track, on the header text_track_header(look).
  static std::expected<SubtitleTrack, Refusal> text(const AssLibrary& library,
                                                    TextLook look = TextLook::Outline,
                                                    TextMarkup markup = TextMarkup::Srt);
  // Complete ASS or SSA script, in memory.
  static std::expected<SubtitleTrack, Refusal> from_ass(const AssLibrary& library, std::string_view script);
  // Complete SRT file, in memory.
  static std::expected<SubtitleTrack, Refusal> from_srt(const AssLibrary& library, std::string_view file,
                                                        TextLook look = TextLook::Outline);
  // External file of an extension that external_script() knows, of at most kMaxScriptBytes. tags: what its
  // name adds to the video's (".fr.forced"), where the encoding is read; without it, the last suffixes of the
  // name (text_encoding.h: name_suffixes).
  static std::expected<SubtitleTrack, Refusal> load(const AssLibrary& library,
                                                    const std::filesystem::path& path,
                                                    TextLook look = TextLook::Outline,
                                                    std::optional<std::string_view> tags = std::nullopt);

  // Adds a packet; a duplicate, seen again after a seek, is ignored. Refused: timestamp, duration or size out
  // of bounds; full track (kMaxTrackBytes, kMaxTrackEvents), reported once, the following packets discarded
  // silently.
  std::expected<void, Refusal> add_packet(const SubtitlePacket& packet);

  TrackKind kind() const { return kind_; }
  // The offset, in µs, from now_us to the start of the line movement steps further (−1: the previous one, +1:
  // the next); nothing if there is none (ass_step_sub).
  std::optional<std::int64_t> step_us(std::int64_t now_us, int movement) const;
  // The offset, in µs, from now_us to the next start or end of a line: the instant what the track shows
  // changes, beyond a line's animations; nothing if there are none left.
  std::optional<std::int64_t> change_us(std::int64_t now_us) const;
  // The track's lines, start and end in µs, in script order (alignment on the audio).
  struct EventSpan {
    std::int64_t start_us = 0;
    std::int64_t end_us = 0;
  };
  std::vector<EventSpan> event_spans() const;
  int event_count() const;
  // The script's "YCbCr Matrix" header; None for a text track.
  ScriptMatrix script_matrix() const;
  // The script carries a [Fonts] section: libass attached its fonts to the library while reading it, a
  // renderer that has already rendered must see them again.
  bool embeds_fonts() const { return embeds_fonts_; }
  // The styles whose font is family (case-insensitive) take replacement, widened by scale_x; returns their
  // count. The events' \fn tags do not change.
  int substitute_font(std::string_view family, std::string_view replacement, double scale_x);
  ass_track* get() const { return track_.get(); }

 private:
  struct Free {
    void operator()(ass_track* track) const;
  };
  SubtitleTrack(std::unique_ptr<ass_track, Free> track, TrackKind kind, bool embeds_fonts);
  static std::expected<SubtitleTrack, Refusal> create(const AssLibrary& library, TrackKind kind,
                                                      std::string_view header);
  // Complete SRT or WebVTT file.
  static std::expected<SubtitleTrack, Refusal> from_cues(const AssLibrary& library, std::string_view file,
                                                         TextLook look, TextMarkup markup);

  std::unique_ptr<ass_track, Free> track_;
  TrackKind kind_;
  TextMarkup markup_ = TextMarkup::Srt;
  bool embeds_fonts_ = false;
  // Text packets already seen (start, duration, text): libass only deduplicates by ReadOrder, which text does
  // not have.
  std::set<std::tuple<std::int64_t, std::int64_t, std::string>> seen_text_;
  std::size_t bytes_ = 0;  // text of the retained packets
  bool full_ = false;      // a cumulative cap reached, already reported
};

}  // namespace kirari::subs
