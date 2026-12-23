// libass subtitle tracks (subtitle_track.h): reading scripts and SRTs, container packets, font replacement in
// styles.
#include "subs/subtitle_track.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include <ass/ass.h>

#include "core/error_folder.h"
#include "core/text.h"
#include "core/utf8_path.h"
#include "subs/log.h"
#include "subs/srt.h"
#include "subs/text_encoding.h"
#include "subs/timebase.h"

namespace kirari::subs {
namespace {

// --- Reading scripts ---

std::string lowercase_extension(const std::filesystem::path& path) {
  std::string extension = core::to_utf8(path.extension());
  for (char& c : extension) c = core::ascii_lower(c);
  return extension;
}

// libass reads the fonts of a [Fonts] section, whatever its case.
bool has_fonts_section(std::string_view script) {
  constexpr std::string_view kSection = "[fonts]";
  return !std::ranges::search(script, kSection, [](char a, char b) {
            return core::ascii_lower(a) == b;
          }).empty();
}

// Reads at most the measured size: a file that grows during the read does not enlarge the allocation.
std::expected<std::string, Refusal> read_script(const std::filesystem::path& path,
                                                std::optional<std::string_view> tags) {
  std::error_code error;
  const std::uintmax_t size = std::filesystem::file_size(path, error);
  if (error) {
    return refuse(RefusalCode::SubtitleUnreadable,
                  std::format("{}: {}", core::to_utf8(path.filename()), error.message()));
  }
  if (size > kMaxScriptBytes) {
    return refuse(
        RefusalCode::SubtitleUnreadable,
        std::format("{}: {} bytes, beyond {}", core::to_utf8(path.filename()), size, kMaxScriptBytes));
  }
  std::ifstream file(path, std::ios::binary);
  std::string text(static_cast<std::size_t>(size), '\0');
  file.read(text.data(), static_cast<std::streamsize>(text.size()));
  if (!file.is_open() || file.bad()) {
    return refuse(RefusalCode::SubtitleUnreadable, std::format("{}: read", core::to_utf8(path.filename())));
  }
  text.resize(static_cast<std::size_t>(file.gcount()));
  return to_utf8(text, name_hint(core::to_utf8(path.stem()), tags));
}

}  // namespace

// --- Creating tracks ---

bool external_script(const std::filesystem::path& path) {
  const std::string extension = lowercase_extension(path);
  return extension == ".ass" || extension == ".ssa" || extension == ".srt" || extension == ".vtt";
}

void SubtitleTrack::Free::operator()(ass_track* track) const {
  ass_free_track(track);
}

SubtitleTrack::SubtitleTrack(std::unique_ptr<ass_track, Free> track, TrackKind kind, bool embeds_fonts)
    : track_(std::move(track)), kind_(kind), embeds_fonts_(embeds_fonts) {}

std::expected<SubtitleTrack, Refusal> SubtitleTrack::create(const AssLibrary& library, TrackKind kind,
                                                            std::string_view header) {
  if (header.empty() || header.size() > kMaxScriptBytes) {
    return refuse(RefusalCode::SubtitleFormat, std::format("ASS header of {} bytes", header.size()));
  }
  std::unique_ptr<ass_track, Free> track(ass_new_track(library.get()));
  if (track == nullptr) return refuse(RefusalCode::LibassFailed, "ass_new_track");
  ass_process_codec_private(track.get(), header.data(), static_cast<int>(header.size()));
  if (track->track_type == ass_track::TRACK_TYPE_UNKNOWN) {
    return refuse(RefusalCode::SubtitleFormat, "header without ScriptType or recognized style sections");
  }
  if (kind == TrackKind::Text) {
    // A text track (SRT, Matroska text) was not written for VSFilter: Unicode line breaking (a CJK line
    // without spaces finally breaks), bidirectional bracket pairs and whole-text layout, like mpv for
    // converted subtitles (libass ass.h, ASS_Feature). A feature absent from this libass (without libunibreak
    // or a recent FriBidi) returns -1: the track stays readable.
    for (const ASS_Feature feature :
         {ASS_FEATURE_WRAP_UNICODE, ASS_FEATURE_BIDI_BRACKETS, ASS_FEATURE_WHOLE_TEXT_LAYOUT})
      ass_track_set_feature(track.get(), feature, 1);
  }
  return SubtitleTrack(std::move(track), kind, has_fonts_section(header));
}

std::expected<SubtitleTrack, Refusal> SubtitleTrack::from_header(const AssLibrary& library,
                                                                 std::string_view header) {
  return create(library, TrackKind::Ass, header);
}

std::expected<SubtitleTrack, Refusal> SubtitleTrack::text(const AssLibrary& library, TextLook look,
                                                          TextMarkup markup) {
  auto track = create(library, TrackKind::Text, text_track_header(look));
  if (track) track->markup_ = markup;
  return track;
}

std::expected<SubtitleTrack, Refusal> SubtitleTrack::from_ass(const AssLibrary& library,
                                                              std::string_view script) {
  if (script.size() > kMaxScriptBytes) {
    return refuse(RefusalCode::SubtitleUnreadable, std::format("ASS script of {} bytes", script.size()));
  }
  std::string copy(script);  // ass_read_memory takes a modifiable char*
  std::unique_ptr<ass_track, Free> track(ass_read_memory(library.get(), copy.data(), copy.size(), nullptr));
  if (track == nullptr)
    return refuse(RefusalCode::SubtitleFormat, "ASS script without a [Script Info] section");
  return SubtitleTrack(std::move(track), TrackKind::Ass, has_fonts_section(script));
}

std::expected<SubtitleTrack, Refusal> SubtitleTrack::from_cues(const AssLibrary& library,
                                                               std::string_view file, TextLook look,
                                                               TextMarkup markup) {
  if (file.size() > kMaxScriptBytes) {
    return refuse(RefusalCode::SubtitleUnreadable, std::format("text subtitles of {} bytes", file.size()));
  }
  std::vector<std::string> skipped;
  auto cues = markup == TextMarkup::WebVtt ? parse_webvtt(file, &skipped) : parse_srt(file, &skipped);
  if (!cues) return std::unexpected(std::move(cues.error()));
  auto track = text(library, look, markup);
  if (!track) return track;
  // A badly converted file loses its cues by the thousand.
  const auto log = make_logger();
  ErrorFolder folder;
  const auto warn = [&](const std::vector<std::string>& lines) {
    for (const std::string& line : lines) log->warn("{}", line);
  };
  const auto note = [&](std::string_view fault) {
    warn(folder.push(fault, std::chrono::steady_clock::now()));
  };
  for (const std::string& what : skipped) note(std::format("{}: cue ignored", what));
  for (SrtCue& cue : *cues) {
    const SubtitlePacket packet{
        .start_us = cue.start_us, .duration_us = cue.end_us - cue.start_us, .data = std::move(cue.text)};
    // A cue out of bounds (30-hour credits, text over 1 MB) is discarded like malformed cues, without making
    // the file refused.
    if (auto added = track->add_packet(packet); !added)
      note(std::format("cue at {} µs set aside: {}", cue.start_us, added.error().detail));
  }
  warn(folder.take_counts());
  return track;
}

std::expected<SubtitleTrack, Refusal> SubtitleTrack::load(const AssLibrary& library,
                                                          const std::filesystem::path& path, TextLook look,
                                                          std::optional<std::string_view> tags) {
  if (!external_script(path)) {
    return refuse(RefusalCode::SubtitleFormat,
                  std::format("{}: unknown extension", core::to_utf8(path.filename())));
  }
  auto script = read_script(path, tags);
  if (!script) return std::unexpected(std::move(script.error()));
  const std::string extension = lowercase_extension(path);
  if (extension == ".srt") {  // or a WebVTT under that name
    return from_cues(library, *script, look,
                     script->starts_with("WEBVTT") ? TextMarkup::WebVtt : TextMarkup::Srt);
  }
  if (extension == ".vtt") return from_cues(library, *script, look, TextMarkup::WebVtt);
  return from_ass(library, *script);
}

// --- Packets ---

std::expected<void, Refusal> SubtitleTrack::add_packet(const SubtitlePacket& packet) {
  if (!timestamp_in_range(packet.start_us) || packet.duration_us < 0 ||
      packet.duration_us > kMaxEventDurationUs || packet.data.size() > kMaxPacketBytes) {
    return refuse(RefusalCode::FieldOutOfRange,
                  std::format("subtitle packet: start {} µs, duration {} µs, {} bytes", packet.start_us,
                              packet.duration_us, packet.data.size()));
  }
  if (bytes_ >= kMaxTrackBytes || track_->n_events >= kMaxTrackEvents) {
    if (full_) return {};
    full_ = true;
    return refuse(RefusalCode::FieldOutOfRange,
                  std::format("subtitle track full: {} events, {} bytes; the rest is set aside",
                              track_->n_events, bytes_));
  }
  const std::int64_t start_ms = to_ms(packet.start_us);
  const std::int64_t duration_ms = to_ms(packet.start_us + packet.duration_us) - start_ms;

  if (kind_ == TrackKind::Ass) {
    const int before = track_->n_events;
    ass_process_chunk(track_.get(), packet.data.data(), static_cast<int>(packet.data.size()), start_ms,
                      duration_ms);
    if (track_->n_events > before) bytes_ += packet.data.size();  // libass discards a ReadOrder seen again
    return {};
  }
  // Text: one ReadOrder per distinct packet, and the Matroska line of a Default event.
  if (!seen_text_.emplace(packet.start_us, packet.duration_us, packet.data).second) return {};
  bytes_ += packet.data.size();
  const std::string line = std::format(
      "{},0,Default,,0,0,0,,{}", seen_text_.size() - 1,
      markup_ == TextMarkup::WebVtt ? webvtt_text_to_ass(packet.data) : srt_text_to_ass(packet.data));
  ass_process_chunk(track_.get(), line.data(), static_cast<int>(line.size()), start_ms, duration_ms);
  return {};
}

// --- Styles and script header ---

int SubtitleTrack::substitute_font(std::string_view family, std::string_view replacement, double scale_x) {
  int count = 0;
  for (int i = 0; i < track_->n_styles; ++i) {
    ass_style& style = track_->styles[i];
    if (style.FontName == nullptr || !core::iequal(style.FontName, family)) continue;
    // libass frees FontName with free() (ass_free_style): the copy comes from malloc.
    char* name = static_cast<char*>(std::malloc(replacement.size() + 1));  // NOLINT(*-no-malloc)
    if (name == nullptr) break;
    std::memcpy(name, replacement.data(), replacement.size());
    name[replacement.size()] = '\0';
    std::free(style.FontName);  // NOLINT(*-no-malloc)
    style.FontName = name;
    style.ScaleX *= scale_x;
    ++count;
  }
  return count;
}

std::optional<std::int64_t> SubtitleTrack::step_us(std::int64_t now_us, int movement) const {
  // libass returns 0 when nothing is found on that side (and for a line that starts at this very instant).
  const long long shift_ms = ass_step_sub(track_.get(), now_us / 1000, movement);
  if (shift_ms == 0) return std::nullopt;
  return std::int64_t{shift_ms} * 1000 - now_us % 1000;
}

std::optional<std::int64_t> SubtitleTrack::change_us(std::int64_t now_us) const {
  // libass counts in ms and shows a line on [Start, Start + Duration): the next change is the first of these
  // edges after now_us's millisecond.
  const long long now_ms = now_us / 1000;
  std::optional<long long> next_ms;
  for (int i = 0; i < track_->n_events; ++i) {
    const ASS_Event& event = track_->events[i];
    for (const long long edge : {event.Start, event.Start + event.Duration}) {
      if (edge > now_ms && (!next_ms || edge < *next_ms)) next_ms = edge;
    }
  }
  if (!next_ms) return std::nullopt;
  return std::int64_t{*next_ms} * 1000 - now_us;
}

std::vector<SubtitleTrack::EventSpan> SubtitleTrack::event_spans() const {
  std::vector<EventSpan> out;
  out.reserve(static_cast<std::size_t>(track_->n_events));
  for (int i = 0; i < track_->n_events; ++i) {
    const ASS_Event& event = track_->events[i];
    out.push_back({.start_us = event.Start * 1000, .end_us = (event.Start + event.Duration) * 1000});
  }
  return out;
}

int SubtitleTrack::event_count() const {
  return track_->n_events;
}

ScriptMatrix SubtitleTrack::script_matrix() const {
  switch (track_->YCbCrMatrix) {
    case YCBCR_DEFAULT:
      return ScriptMatrix::Absent;
    case YCBCR_NONE:
      return ScriptMatrix::None;
    case YCBCR_BT601_TV:
      return ScriptMatrix::Bt601Tv;
    default:
      return ScriptMatrix::Other;
  }
}

}  // namespace kirari::subs
