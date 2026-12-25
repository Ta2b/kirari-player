// Demuxing (demuxer.h): opening restricted to files and episode formats, track description, packet reading
// with retries, seek to a checked keyframe.
#include "media/demuxer.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <format>
#include <limits>
#include <set>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

extern "C" {
#include <libavcodec/packet.h>
#include <libavformat/avio.h>
#include <libavutil/dict.h>
#include <libavutil/dovi_meta.h>
#include <libavutil/parseutils.h>
#include <libavutil/time.h>
}

#include "av/file_input.h"
#include "av/input_whitelist.h"
#include "av/read_retry.h"
#include "core/frame.h"
#include "core/utf8_path.h"
#include "media/av_util.h"
#include "media/frame_rate.h"
#include "media/log.h"
#include "media/mkv_chapters.h"
#include "media/picture_crop.h"
#include "media/selection.h"
#include "media/tag_text.h"
#include "media/video_bounds.h"

namespace kirari::media {

// --- State ---

struct Demuxer::State {
  std::unique_ptr<av::FileInput> input;  // read by format, closed after it
  FormatPtr format;
  std::vector<TrackInfo> tracks;
  std::vector<Chapter> chapters;
  ChapterLayout chapter_layout;  // ordered editions or linked segments, which FFmpeg flattens
  std::int64_t start_us = 0;
  std::int64_t duration_us = 0;
  std::int64_t played_duration_us = 0;
  PacketPtr scratch;            // receives av_read_frame before being shared
  std::deque<Packet> pushback;  // read by the seek to check its keyframe, returned by read()
  std::shared_ptr<spdlog::logger> log = make_logger();
  std::uint32_t file_seeks = 0;
  std::atomic<bool> interrupted{false};  // read by FFmpeg's interrupt callback
  std::uint64_t packets_read = 0;        // packets returned by av_read_frame since opening
  ReadFault fault;                       // for the tests: reads that fail on purpose

  std::expected<std::optional<Packet>, Refusal> read_file();
  int read_frame(AVPacket* packet);
  std::expected<bool, Refusal> on_read_error(int err, av::ReadRetry& retry);
  std::expected<std::optional<Packet>, Refusal> peek_keyframe(int reference, std::int64_t until_us);
  int reposition(int reference, std::int64_t ts, int flags);
  std::expected<void, Refusal> seek_stream(int reference, std::int64_t ts, int flags, std::string_view what);
  std::expected<void, Refusal> seek_start(int reference);
  std::expected<std::optional<Packet>, Refusal> land(std::int64_t aim_us, std::int64_t until_us,
                                                     int reference);
  std::expected<std::int64_t, Refusal> seek_before(std::int64_t target_us, int reference, SeekTarget where);
  std::expected<std::optional<std::int64_t>, Refusal> seek_after(std::int64_t target_us, int reference);
  std::int64_t indexed_before(std::int64_t target_us, int reference) const;
  std::int64_t known_extent_us(int reference) const;
  std::int64_t last_end_us = 0;  // end of the last packet read, for known_extent_us
  void note_chapter_layout(std::string_view shown);
};

namespace {

// --- Read bounds and failures ---

// At most this many images read to find the first keyframe after a seek, and this much memory for them and
// for the packets of the other tracks between them. The other tracks are not counted: TrueHD alone has 1200
// packets per second, and a count of all packets would stop before the end of a GOP.
constexpr int kMaxPeekImages = 1024;
constexpr std::size_t kMaxPeekBytes = std::size_t{256} << 20;
// At most this many steps back to find a keyframe displayed at or before the target. A container without a
// keyframe index steps back by kFirstRewindStepUs, doubled at each step: 0.5 s, 1 s… past a GOP of 60 s.
constexpr int kMaxRewinds = 12;
constexpr std::int64_t kFirstRewindStepUs = 500'000;
// An aim before the first dts of any file: with B-frames, the first keyframe decodes before the first image
// is displayed, and an aim at 0 lands after it in a container without an index.
constexpr std::int64_t kBeforeStartUs = -60'000'000;
constexpr std::int64_t kAnywhere = std::numeric_limits<std::int64_t>::max();
// How long after its dts a keyframe can be displayed, for a container that does not say when (AVI, old MPEG-4
// in MKV): 16 images at 24 fps, the most a codec decodes after it and displays before it.
constexpr std::int64_t kMaxReorderUs = 700'000;

// The file read through an AVIOContext opened separately: FFmpeg's interrupt cuts it.
class AvioSource final : public ByteSource {
 public:
  AvioSource(const std::string& url, const AVIOInterruptCB& interrupt) {
    if (av::open_file(&io_, url, 0, interrupt) < 0) io_ = nullptr;
  }
  ~AvioSource() override {
    if (io_ != nullptr) avio_closep(&io_);
  }
  AvioSource(const AvioSource&) = delete;
  AvioSource& operator=(const AvioSource&) = delete;

  std::uint64_t size() override {
    if (io_ == nullptr) return 0;
    const std::int64_t bytes = avio_size(io_);
    return bytes > 0 ? static_cast<std::uint64_t>(bytes) : 0;
  }
  bool read(std::uint64_t offset, std::span<std::uint8_t> out) override {
    if (io_ == nullptr) return false;
    if (avio_seek(io_, static_cast<std::int64_t>(offset), SEEK_SET) < 0) return false;
    return avio_read(io_, out.data(), static_cast<int>(out.size())) == static_cast<int>(out.size());
  }

 private:
  AVIOContext* io_ = nullptr;
};

// --- Paths and tags ---

// A track or chapter title comes from the file; clean_tag_text bounds and cleans it.
std::string tag(const AVDictionary* metadata, const char* key) {
  const AVDictionaryEntry* entry = av_dict_get(metadata, key, nullptr, 0);
  if (entry == nullptr || entry->value == nullptr) return {};
  return clean_tag_text(entry->value);
}

// FFmpeg reads any "letters:" prefix of at least two characters as a protocol ("Re:Zero 01.mkv" → "Protocol
// not found"). The player only opens files: absolute path and explicit "file:" protocol. FFmpeg expects a
// UTF-8 path, Windows included.
std::string open_url(const std::filesystem::path& path) {
  std::error_code ec;
  const std::filesystem::path absolute = std::filesystem::absolute(path, ec);
  return "file:" + core::to_utf8(ec ? path : absolute);
}

// `name` among those FFmpeg gives the container ("matroska,webm").
bool is_container(const AVFormatContext& format, std::string_view name) {
  return std::string_view(format.iformat->name).find(name) != std::string_view::npos;
}

// --- Track description ---

std::optional<TrackKind> kind_of(AVMediaType type) {
  switch (type) {
    case AVMEDIA_TYPE_VIDEO:
      return TrackKind::Video;
    case AVMEDIA_TYPE_AUDIO:
      return TrackKind::Audio;
    case AVMEDIA_TYPE_SUBTITLE:
      return TrackKind::Subtitle;
    case AVMEDIA_TYPE_ATTACHMENT:
      return TrackKind::Attachment;
    default:
      return std::nullopt;
  }
}

// The length a Matroska muxer writes in a track's tags, "00:23:40.120000000"; FFmpeg appends the tag's
// language to its name when it has one ("DURATION-eng"). 0: none, or unreadable.
std::int64_t tagged_duration_us(const AVStream& stream) {
  const AVDictionaryEntry* entry = av_dict_get(stream.metadata, "DURATION", nullptr, 0);
  if (entry == nullptr) entry = av_dict_get(stream.metadata, "DURATION-", nullptr, AV_DICT_IGNORE_SUFFIX);
  std::int64_t length_us = 0;
  if (entry == nullptr || av_parse_time(&length_us, entry->value, 1) < 0) return 0;
  return std::max<std::int64_t>(length_us, 0);
}

// The longest picture or sound track; 0 if one of them does not say.
std::int64_t played_duration_of(const AVFormatContext& format) {
  std::int64_t longest_us = 0;
  for (unsigned i = 0; i < format.nb_streams; ++i) {
    const AVStream& stream = *format.streams[i];
    const AVMediaType type = stream.codecpar->codec_type;
    const bool played =
        type == AVMEDIA_TYPE_AUDIO ||
        (type == AVMEDIA_TYPE_VIDEO && (stream.disposition & AV_DISPOSITION_ATTACHED_PIC) == 0);
    if (!played) continue;
    const std::int64_t length_us = tagged_duration_us(stream);
    if (length_us == 0) return 0;
    longest_us = std::max(longest_us, length_us);
  }
  return longest_us;
}

// FFmpeg writes the lengths of a Matroska file from the instant 0; mkvmerge, from the first timestamp, as the
// player counts. The file is FFmpeg's by its tag, which a remux can keep: the index must agree, its last
// point before that length.
bool lengths_from_zero(const AVFormatContext& format, AVStream* video) {
  const AVDictionaryEntry* writer = av_dict_get(format.metadata, "encoder", nullptr, 0);
  if (writer == nullptr || !std::string_view(writer->value).starts_with("Lavf")) return false;
  const int count = avformat_index_get_entries_count(video);
  const AVIndexEntry* last = count > 0 ? avformat_index_get_entry(video, count - 1) : nullptr;
  return last != nullptr &&
         av_rescale_q(last->timestamp, video->time_base, AV_TIME_BASE_Q) <= format.duration;
}

// The track the start of the file is aimed on: the sound that begins before `reference`, or `reference`.
// FFmpeg aims at a keyframe of the track it is given, and what the others hold before it is dropped
// (Matroska) or skipped (MP4).
int start_track(const AVFormatContext& format, const std::vector<TrackInfo>& tracks, int reference) {
  int first = reference;
  for (const TrackInfo& track : tracks) {
    const AVStream& stream = *format.streams[track.index];
    const AVStream& best = *format.streams[first];
    if (track.kind != TrackKind::Audio || stream.start_time == AV_NOPTS_VALUE ||
        best.start_time == AV_NOPTS_VALUE)
      continue;
    if (av_compare_ts(stream.start_time, stream.time_base, best.start_time, best.time_base) < 0)
      first = track.index;
  }
  return first;
}

// The Cues (the MKV's index) are only read at the first seek; a seek to the start loads them so that
// known_extent_us sees how far the file really goes, without touching the position of a seek refused later.
// On a track the index ignores, the seek fails and loses what the opening has already read: the played one
// then takes over.
void load_cues(AVFormatContext& format, int first, int played, std::int64_t start_us) {
  const auto to_start = [&](int index) {
    return av_seek_frame(&format, index, from_us(0, format.streams[index]->time_base, start_us),
                         AVSEEK_FLAG_BACKWARD) >= 0;
  };
  if (!to_start(first) && first != played) static_cast<void>(to_start(played));
}

Rational frame_rate_of(const AVStream& stream) {
  const auto said = [](AVRational rate) { return Rational{rate.num, rate.den}; };
  return track_frame_rate({.average = said(stream.avg_frame_rate),
                           .coded = said(stream.codecpar->framerate),
                           .base = said(stream.r_frame_rate)});
}

// The number of chapters kept.
constexpr std::size_t kMaxChapters = 1000;

// The attached fonts copied per opening do not exceed this total, the one bridges.h passes to libass; the
// rest is set aside before any copy.
constexpr std::int64_t kMaxAttachmentBytes = std::int64_t{256} << 20;
// Nor this number: each one makes libass reload its fonts.
constexpr int kMaxAttachedFonts = 500;

// A video track outside the bounds of a playable source, or nothing.
std::optional<Refusal> out_of_bounds(const AVCodecParameters& par) {
  return video_out_of_bounds(par.width, par.height);
}

// What remains of the fonts to copy in one opening.
struct FontBudget {
  std::int64_t bytes = 0;
  int count = 0;
  bool fits(int size) const { return size <= bytes && count > 0; }
  void take(int size) {
    bytes -= size;
    --count;
  }
};

// An attachment that is not a font is not copied at all: FFmpeg already keeps a whole copy of it, a second
// one is waste.
std::expected<TrackInfo, Refusal> describe(const AVFormatContext& format, const AVStream& stream,
                                           TrackKind kind, FontBudget& fonts) {
  const AVCodecParameters& par = *stream.codecpar;
  std::shared_ptr<const CodecParameters> parameters;
  if (kind != TrackKind::Attachment ||
      (is_font_attachment(tag(stream.metadata, "filename"), tag(stream.metadata, "mimetype")) &&
       fonts.fits(par.extradata_size))) {
    auto copied = CodecParameters::copy_of(par);
    if (!copied) return std::unexpected(copied.error());
    parameters = std::move(*copied);
    if (kind == TrackKind::Attachment) fonts.take(par.extradata_size);
  }

  TrackInfo info{
      .index = stream.index,
      .kind = kind,
      .codec = avcodec_get_name(par.codec_id),
      .language = tag(stream.metadata, "language"),
      .title = tag(stream.metadata, "title"),
      .is_default = (stream.disposition & AV_DISPOSITION_DEFAULT) != 0,
      .forced = (stream.disposition & AV_DISPOSITION_FORCED) != 0,
      .attached_picture = (stream.disposition & AV_DISPOSITION_ATTACHED_PIC) != 0,
      .original = (stream.disposition & AV_DISPOSITION_ORIGINAL) != 0,
      .commentary = (stream.disposition & AV_DISPOSITION_COMMENT) != 0,
      .hearing_impaired = (stream.disposition & AV_DISPOSITION_HEARING_IMPAIRED) != 0,
      .duration_us = duration_to_us(stream.duration, stream.time_base),
      .parameters = std::move(parameters),
  };
  if (info.language == "und") info.language.clear();  // "undetermined": absent
  if (kind == TrackKind::Video) {
    // Logical size of the picture; the decoding crop must neither hide the source nor allow an export.
    info.crop = container_crop(par);
    info.width = par.width - info.crop.left - info.crop.right;
    info.height = par.height - info.crop.top - info.crop.bottom;
    info.frame_rate = frame_rate_of(stream);
    // 29.97 fps interlaced, the telecine of a 23.976 anime: the chain receives the original images.
    const bool interlaced = par.field_order != AV_FIELD_UNKNOWN && par.field_order != AV_FIELD_PROGRESSIVE;
    info.interlaced = interlaced;
    // A hypothesis: Demuxer::set_inverse_telecine corrects it after measurement.
    if (interlaced && std::int64_t{info.frame_rate.num} * 1001 == std::int64_t{info.frame_rate.den} * 30000) {
      info.inverse_telecine = true;
      info.frame_rate = {24000, 1001};
    }
    AVRational sar =
        stream.sample_aspect_ratio.num > 0 ? stream.sample_aspect_ratio : par.sample_aspect_ratio;
    if (std::string_view(format.iformat->name).starts_with("matroska")) sar = shown_shape(sar, par);
    if (sar.num > 0 && sar.den > 0) info.sample_aspect = {sar.num, sar.den};
    switch (par.color_space) {
      case AVCOL_SPC_BT709:
        info.color_matrix = ColorMatrix::Bt709;
        break;
      case AVCOL_SPC_BT470BG:
      case AVCOL_SPC_SMPTE170M:
        info.color_matrix = ColorMatrix::Bt601;
        break;
      case AVCOL_SPC_BT2020_NCL:
        info.color_matrix = ColorMatrix::Bt2020Ncl;
        break;
      // Constant luminance (YcCbcCrc) is not a linear matrix; reading it as NCL would distort luminance and
      // colors. Without a tag, the matrix is guessed from the size, and open() logs it.
      case AVCOL_SPC_BT2020_CL:
      default:
        break;
    }
    info.full_range = par.color_range == AVCOL_RANGE_JPEG;
    if (const AVPacketSideData* dovi =
            av_packet_side_data_get(par.coded_side_data, par.nb_coded_side_data, AV_PKT_DATA_DOVI_CONF);
        dovi != nullptr && dovi->size >= sizeof(AVDOVIDecoderConfigurationRecord))
      info.dolby_vision_profile =
          reinterpret_cast<const AVDOVIDecoderConfigurationRecord*>(dovi->data)->dv_profile;
  } else if (kind == TrackKind::Audio) {
    info.sample_rate = par.sample_rate;
    info.channels = par.ch_layout.nb_channels;
  } else if (kind == TrackKind::Attachment) {
    info.filename = tag(stream.metadata, "filename");
    info.mime_type = tag(stream.metadata, "mimetype");
  }
  return info;
}

}  // namespace

// --- Opening ---

Demuxer::Demuxer(std::unique_ptr<State> state) : state_(std::move(state)) {}
Demuxer::Demuxer(Demuxer&&) noexcept = default;
Demuxer& Demuxer::operator=(Demuxer&&) noexcept = default;
Demuxer::~Demuxer() = default;

// The parts of an ordered edition go onto the Demuxer's timeline; what the player does not play (chapters
// from another file) is logged.
void Demuxer::State::note_chapter_layout(std::string_view shown) {
  for (ChapterPart& part : chapter_layout.parts) {
    part.start_us = std::max<std::int64_t>(add_saturated(part.start_us, -start_us), 0);
    if (part.end_us != ChapterPart::kToEnd) part.end_us = add_saturated(part.end_us, -start_us);
  }
  if (!chapter_layout.parts.empty())
    log->info("{}: ordered edition, {} parts played in its order", shown, chapter_layout.parts.size());
  else if (chapter_layout.ordered)
    log->info("{}: ordered edition not played or without a part in this file, played in file order", shown);
  if (chapter_layout.linked)
    log->warn("{}: chapters linked to other files are not supported, they are not played", shown);
}

// The programs that name a stream.
static std::vector<int> programs_of(const AVFormatContext& format, const AVStream& stream) {
  std::vector<int> ids;
  for (const AVProgram* program : std::span(format.programs, format.nb_programs)) {
    const std::span streams(program->stream_index, program->nb_stream_indexes);
    if (std::ranges::contains(streams, static_cast<unsigned>(stream.index))) ids.push_back(program->id);
  }
  return ids;
}

// The file's tracks, in state->tracks.
static std::expected<void, Refusal> describe_streams(const AVFormatContext& format,
                                                     std::vector<TrackInfo>& tracks, spdlog::logger& log,
                                                     const std::string& shown, OpenOptions options) {
  const AVFormatContext* raw = &format;
  // A video track outside the bounds (thumbnails, a 1920×200 banner) is set aside with a warning; the file is
  // only refused if no playable video remains.
  std::optional<Refusal> dropped_video;
  bool has_video = false;
  FontBudget fonts{.bytes = options.attachments ? kMaxAttachmentBytes : 0,
                   .count = options.attachments ? kMaxAttachedFonts : 0};
  for (unsigned i = 0; i < raw->nb_streams; ++i) {
    const AVStream& stream = *raw->streams[i];
    const std::optional<TrackKind> kind = kind_of(stream.codecpar->codec_type);
    if (!kind) continue;
    if (*kind == TrackKind::Attachment && !options.attachments) continue;
    if (*kind == TrackKind::Video && (stream.disposition & AV_DISPOSITION_ATTACHED_PIC) == 0) {
      // An announced size outside any episode (16384×4, 16384×16384) would make engines of that shape be
      // built for minutes, kept in cache, then refused for lack of video memory.
      if (auto refused = out_of_bounds(*stream.codecpar)) {
        log.warn("{}: track {} set aside, {}", shown, stream.index, refused->detail);
        if (!dropped_video) dropped_video = std::move(refused);
        continue;
      }
      has_video = true;
    }
    if (*kind == TrackKind::Attachment && !fonts.fits(stream.codecpar->extradata_size) &&
        is_font_attachment(tag(stream.metadata, "filename"), tag(stream.metadata, "mimetype")))
      log.warn("{}: attached font {} ({} bytes) set aside, beyond {} MiB or {} fonts", shown, stream.index,
               stream.codecpar->extradata_size, kMaxAttachmentBytes >> 20, kMaxAttachedFonts);
    if (*kind == TrackKind::Video && stream.codecpar->color_space == AVCOL_SPC_BT2020_CL)
      log.warn("{}: constant-luminance BT.2020 matrix not supported, guessed from the size", shown);
    auto info = describe(format, stream, *kind, fonts);
    if (!info) return std::unexpected(info.error());
    info->programs = programs_of(format, stream);
    if (info->crop.any())
      log.info("{}: track {}, {}x{} of {}x{} shown, the edges the file hides left out", shown, info->index,
               info->width, info->height, stream.codecpar->width, stream.codecpar->height);
    tracks.push_back(std::move(*info));
  }
  if (dropped_video && !has_video) return std::unexpected(std::move(*dropped_video));
  return {};
}

std::expected<Demuxer, Refusal> Demuxer::open(const std::filesystem::path& path, OpenOptions options,
                                              std::stop_token stop) {
  auto state = std::make_unique<State>();
  // Stopping sets the flag that FFmpeg's interrupt callback reads, during opening too; if already requested,
  // it is set right away and opening refuses at its first read.
  const std::stop_callback cancel(std::move(stop), [flag = &state->interrupted] { flag->store(true); });
  const std::string where = open_url(path);
  const std::string shown = core::to_utf8(path.filename());  // the log only has the file name
  // Closed during opening: said as such, not as a damaged file.
  const auto failed = [&state, &shown](int err) {
    return refuse_av(err == AVERROR_EXIT || state->interrupted.load() ? RefusalCode::Cancelled
                                                                      : RefusalCode::MediaUnreadable,
                     shown, err);
  };
  // The interrupt callback reads the state's flag, which keeps its address when the Demuxer moves.
  const AVIOInterruptCB interrupt{
      .callback = [](void* opaque) { return static_cast<State*>(opaque)->interrupted.load() ? 1 : 0; },
      .opaque = state.get()};
  auto input = av::FileInput::open(where, path, interrupt);
  if (!input) return failed(input.error());
  state->input = std::move(*input);
  AVFormatContext* raw = avformat_alloc_context();
  if (raw == nullptr) return refuse(RefusalCode::MediaUnreadable, shown + ": out of memory");
  raw->interrupt_callback = interrupt;
  raw->pb = state->input->context();
  // Only "file" is allowed: the player does not open URLs, and a playlist file must not follow one.
  AVDictionary* av_options = nullptr;
  av_dict_set(&av_options, "protocol_whitelist", "file", 0);
  // Only episode containers and decoders (input_whitelist.h); a .mkv file that is actually an ffconcat list
  // or an obscure format is refused as an unknown format.
  av_dict_set(&av_options, "format_whitelist", av::kAllowedDemuxers, 0);
  av_dict_set(&av_options, "codec_whitelist", av::kAllowedDecoders, 0);
  const int opened = avformat_open_input(&raw, where.c_str(), nullptr, &av_options);
  av_dict_free(&av_options);
  if (opened < 0) return failed(opened);
  state->format.reset(raw);
  if (const int err = avformat_find_stream_info(raw, nullptr); err < 0) return failed(err);
  state->start_us = raw->start_time == AV_NOPTS_VALUE ? 0 : raw->start_time;
  state->duration_us = raw->duration == AV_NOPTS_VALUE || raw->duration < 0 ? 0 : raw->duration;
  state->played_duration_us = played_duration_of(*raw);

  if (auto described = describe_streams(*raw, state->tracks, *state->log, shown, options); !described)
    return std::unexpected(std::move(described.error()));
  // Several Matroska editions (or a repeated chapter) give the same chapter several times: a set sets them
  // aside in O(n log n), and at most kMaxChapters are kept (100,000 chapters took 7 s per opening).
  std::set<std::pair<std::int64_t, std::string>> seen;
  for (unsigned i = 0; i < raw->nb_chapters && state->chapters.size() < kMaxChapters; ++i) {
    const AVChapter& chapter = *raw->chapters[i];
    Chapter next{.start_us = to_us(chapter.start, chapter.time_base, state->start_us),
                 .end_us = to_us(chapter.end, chapter.time_base, state->start_us),
                 .title = tag(chapter.metadata, "title")};
    // A Matroska chapter without ChapterTimeEnd: kNoPts would make end − start overflow.
    if (next.end_us == kNoPts || next.end_us < next.start_us) next.end_us = next.start_us;
    if (seen.emplace(next.start_us, next.title).second) state->chapters.push_back(std::move(next));
  }
  if (raw->nb_chapters > kMaxChapters && state->chapters.size() == kMaxChapters)
    state->log->info("{}: {} chapters, {} kept", shown, raw->nb_chapters, kMaxChapters);
  if (is_container(*raw, "matroska")) {
    if (const std::optional<int> video = played_video(state->tracks)) {
      load_cues(*raw, start_track(*raw, state->tracks, *video), *video, state->start_us);
      if (state->start_us > 0 && lengths_from_zero(*raw, raw->streams[*video])) {
        state->duration_us = std::max<std::int64_t>(state->duration_us - state->start_us, 0);
        state->played_duration_us = std::max<std::int64_t>(state->played_duration_us - state->start_us, 0);
      }
    }
    // Through a separate AVIOContext, which carries the closing's interrupt callback, and not through a
    // std::ifstream nothing cuts. The demuxer's read position is not touched.
    AvioSource chapters_source(where, interrupt);
    state->chapter_layout = read_chapter_layout(chapters_source);
    state->note_chapter_layout(shown);
  }
  state->scratch.reset(av_packet_alloc());
  if (!state->scratch) return refuse(RefusalCode::MediaUnreadable, shown + ": out of memory");
  state->input->retry_reads(
      [log = state->log](int err) { log->warn("file read: {}, retrying", av_error_text(err)); });
  state->log->debug("{}: {} tracks, {} chapters, {} µs", shown, state->tracks.size(), state->chapters.size(),
                    state->duration_us);
  return Demuxer(std::move(state));
}

// --- Tracks and interruption ---

void Demuxer::interrupt() {
  state_->interrupted.store(true);
}

const std::vector<TrackInfo>& Demuxer::tracks() const {
  return state_->tracks;
}
const std::vector<Chapter>& Demuxer::chapters() const {
  return state_->chapters;
}
ChapterLayout Demuxer::chapter_layout() const {
  return state_->chapter_layout;
}
std::int64_t Demuxer::duration_us() const {
  return state_->duration_us;
}
std::int64_t Demuxer::played_duration_us() const {
  return state_->played_duration_us;
}

const TrackInfo* Demuxer::track(int index) const {
  const auto it = std::ranges::find(state_->tracks, index, &TrackInfo::index);
  return it == state_->tracks.end() ? nullptr : &*it;
}

void Demuxer::set_inverse_telecine(int index, bool telecine) {
  const auto it = std::ranges::find(state_->tracks, index, &TrackInfo::index);
  if (it == state_->tracks.end() || it->inverse_telecine == telecine) return;
  it->inverse_telecine = telecine;
  it->frame_rate = telecine ? Rational{24000, 1001} : Rational{30000, 1001};
}

void Demuxer::set_soft_telecine(int index) {
  const auto it = std::ranges::find(state_->tracks, index, &TrackInfo::index);
  if (it == state_->tracks.end()) return;
  it->soft_telecine = true;
  it->inverse_telecine = false;
  it->frame_rate = {24000, 1001};
}

void Demuxer::set_field_match(int index, bool match) {
  const auto it = std::ranges::find(state_->tracks, index, &TrackInfo::index);
  if (it != state_->tracks.end()) it->field_match = match;
}

void Demuxer::set_frame_color(int index, const ColorInfo& color) {
  const auto it = std::ranges::find(state_->tracks, index, &TrackInfo::index);
  if (it != state_->tracks.end()) it->frame_color = color;
}

void Demuxer::set_resized(int index, const DecodedFrame& seen) {
  const auto it = std::ranges::find(state_->tracks, index, &TrackInfo::index);
  if (it != state_->tracks.end()) follow_resize(*it, seen);
}

std::expected<void, Refusal> Demuxer::keep_only(std::span<const int> tracks) {
  for (const int index : tracks) {
    if (track(index) == nullptr) return refuse(RefusalCode::TrackUnavailable, std::format("track {}", index));
  }
  const auto kept = [tracks](int index) { return std::ranges::find(tracks, index) != tracks.end(); };
  const AVFormatContext& ctx = *state_->format;
  for (unsigned i = 0; i < ctx.nb_streams; ++i) {
    ctx.streams[i]->discard = kept(static_cast<int>(i)) ? AVDISCARD_DEFAULT : AVDISCARD_ALL;
  }
  std::erase_if(state_->pushback, [&](const Packet& packet) { return !kept(packet.track); });
  return {};
}

// --- Reading packets ---

std::expected<std::optional<Packet>, Refusal> Demuxer::read() {
  if (!state_->pushback.empty()) {
    Packet packet = std::move(state_->pushback.front());
    state_->pushback.pop_front();
    return packet;
  }
  return state_->read_file();
}

void Demuxer::fail_reads(ReadFault fault) {
  state_->fault = fault;
  if (fault.io_budget_ms > 0) state_->input->set_budget(fault.io_budget_ms);
}

int Demuxer::State::read_frame(AVPacket* packet) {
  if (fault.count > 0 && packets_read >= fault.after_packets) {
    if (fault.error == AVERROR_INVALIDDATA) {
      --fault.count;
      return fault.error;
    }
    const int count = std::exchange(fault.count, 0);
    if (fault.handle)
      input->fail_handle(fault.error);
    else
      input->fail_reads(count, fault.error);
  }
  const int err = av_read_frame(format.get(), packet);
  if (err >= 0) ++packets_read;
  return err;
}

// What av_read_frame's error means. Returns true for a real end of file, false for "retry", a refusal
// otherwise. Three causes, three codes: an interruption (closing), Cancelled; a disk or network failure,
// IoFailed; damaged data, DecodeFailed.
std::expected<bool, Refusal> Demuxer::State::on_read_error(int err, av::ReadRetry& retry) {
  if (err == AVERROR_EXIT || interrupted.load())
    return refuse_av(RefusalCode::Cancelled, "packet read interrupted", AVERROR_EXIT);
  const auto refused = [](RefusalCode code, std::string_view where, int cause) {
    auto refusal = refuse_av(code, where, cause);
    refusal.error().recoverable = true;
    return refusal;
  };
  // Many demuxers turn a lost file into an end of file (matroska from the second read, MP4 through avio_feof,
  // AVI, MPEG-TS): the file itself tells the cause, or the episode would end silently.
  if (const int lost = input->lost(); lost < 0) {
    if (av::io_error_may_heal(lost, true))
      return refused(RefusalCode::IoFailed, std::format("packet read, after {} attempts", input->attempts()),
                     lost);
    return refused(RefusalCode::DecodeFailed, "packet read, error that does not heal", lost);
  }
  if (err == AVERROR_EOF) return true;
  if (err != AVERROR_INVALIDDATA)
    return refused(RefusalCode::DecodeFailed, "packet read, error that does not heal", err);
  const int attempts = retry.attempts(err);
  if (!retry.may_retry(err))
    return refused(RefusalCode::DecodeFailed, std::format("packet read, after {} attempts", attempts + 1),
                   err);
  // A single warning per series: a damaged block can cost dozens of retries.
  if (attempts == 0) log->warn("packet read: {}, retrying", av_error_text(err));
  retry.wait(err, [] { return false; });
  return false;
}

// A read error does not stop the video: a failing file is retried under the demuxer (av/file_input.h),
// damaged data here; if it lasts, playback stops there as at the end of the file, through a `recoverable`
// refusal that the source treats as an end of stream. Only an interruption (closing) stays a refusal that
// stops the source.
std::expected<std::optional<Packet>, Refusal> Demuxer::State::read_file() {
  const AVFormatContext& ctx = *format;
  AVPacket* raw = scratch.get();
  av::ReadRetry retry;
  while (true) {
    if (const int err = read_frame(raw); err < 0) {
      auto verdict = on_read_error(err, retry);
      if (!verdict) return std::unexpected(std::move(verdict.error()));
      if (*verdict) return std::nullopt;  // end of the file
      continue;
    }
    // Not all containers skip the discarded streams themselves (MKV does not).
    if (ctx.streams[raw->stream_index]->discard < AVDISCARD_ALL) break;
    av_packet_unref(raw);
  }
  const AVRational time_base = ctx.streams[raw->stream_index]->time_base;
  // A single scale for the whole player: microseconds from the start.
  raw->pts = raw->pts == AV_NOPTS_VALUE ? AV_NOPTS_VALUE : to_us(raw->pts, time_base, start_us);
  raw->dts = raw->dts == AV_NOPTS_VALUE ? AV_NOPTS_VALUE : to_us(raw->dts, time_base, start_us);
  raw->duration = duration_to_us(raw->duration, time_base);
  raw->time_base = kMicroseconds;
  if (raw->pts != AV_NOPTS_VALUE)
    last_end_us = std::max(last_end_us, add_saturated(raw->pts, std::max<std::int64_t>(raw->duration, 0)));

  Packet packet{
      .track = raw->stream_index,
      .pts_us = raw->pts == AV_NOPTS_VALUE ? kNoPts : raw->pts,
      .dts_us = raw->dts == AV_NOPTS_VALUE ? kNoPts : raw->dts,
      .duration_us = raw->duration,
      .keyframe = (raw->flags & AV_PKT_FLAG_KEY) != 0,
  };
  std::shared_ptr<AVPacket> shared(av_packet_alloc(), PacketFree{});
  if (!shared) return refuse(RefusalCode::DecodeFailed, "packet read: out of memory");
  av_packet_move_ref(shared.get(), raw);
  packet.av = std::move(shared);
  return packet;
}

// --- Seek ---

// Reads up to the first keyframe of `reference`; everything read stays in pushback, in file order.
// std::nullopt: none decoded up to `until_us`, end of the file or bound reached.
std::expected<std::optional<Packet>, Refusal> Demuxer::State::peek_keyframe(int reference,
                                                                            std::int64_t until_us) {
  std::size_t held = 0;
  for (int images = 0; images < kMaxPeekImages && held < kMaxPeekBytes;) {
    auto packet = read_file();
    if (!packet) return std::unexpected(packet.error());
    if (!*packet) return std::nullopt;
    pushback.push_back(**packet);
    held += (*packet)->footprint();
    if ((*packet)->track != reference) continue;
    if ((*packet)->keyframe) return packet;
    if ((*packet)->dts_us != kNoPts && (*packet)->dts_us > until_us) return std::nullopt;
    ++images;
  }
  return std::nullopt;
}

int Demuxer::State::reposition(int reference, std::int64_t ts, int flags) {
  pushback.clear();
  ++file_seeks;
  input->resume();
  return av_seek_frame(format.get(), reference, ts, flags);
}

std::expected<void, Refusal> Demuxer::State::seek_stream(int reference, std::int64_t ts, int flags,
                                                         std::string_view what) {
  if (const int err = reposition(reference, ts, flags); err < 0) {
    return refuse_av(RefusalCode::SeekFailed, what, err);
  }
  return {};
}

// The start of the file, with the sound that begins before the image. MPEG-TS, M2TS and MPEG-PS have no
// index: FFmpeg would land on the first packet of the aimed track, past the images or the sound written
// before it; in an FLV it refuses an aim before the first keyframe. Their first byte is the start of every
// track.
std::expected<void, Refusal> Demuxer::State::seek_start(int reference) {
  if (is_container(*format, "mpeg") || is_container(*format, "flv"))
    return seek_stream(-1, 0, AVSEEK_FLAG_BYTE, "seek to the first byte");
  const bool indexed = is_container(*format, "matroska") || is_container(*format, "mp4");
  const int first = indexed ? start_track(*format, tracks, reference) : reference;
  return seek_stream(first, from_us(kBeforeStartUs, format->streams[first]->time_base, start_us),
                     AVSEEK_FLAG_BACKWARD, "seek to the start");
}

// Moves the file to aim_us, then gives the first keyframe read there up to until_us (peek_keyframe). When the
// sound begins before the image, FFmpeg's generic search refuses an aim before the first keyframe (FLV): the
// start of the file is that aim's place.
std::expected<std::optional<Packet>, Refusal> Demuxer::State::land(std::int64_t aim_us, std::int64_t until_us,
                                                                   int reference) {
  const AVStream& stream = *format->streams[reference];
  const bool before_images =
      stream.start_time != AV_NOPTS_VALUE && aim_us < to_us(stream.start_time, stream.time_base, start_us);
  auto moved = aim_us <= kBeforeStartUs
                   ? seek_start(reference)
                   : seek_stream(reference, from_us(aim_us, stream.time_base, start_us), AVSEEK_FLAG_BACKWARD,
                                 std::format("seek to {} µs", aim_us));
  if (!moved && before_images && input->lost() >= 0) moved = seek_start(reference);
  if (!moved) return std::unexpected(moved.error());
  return peek_keyframe(reference, until_us);
}

// av_seek_frame can return a keyframe displayed after the target: index in dts (MP4 with B-frames), open GOP,
// no index at all (MPEG-TS, M2TS, MPEG-PS: the keyframe after the aimed dts). The images between the target
// and it would never decode. So we step back before its dts, then by growing steps while no keyframe comes
// before the previous aim, at most kMaxRewinds times, or until the start of the file: the target precedes the
// first image. Each landing only reads up to the previous one, which has already seen what follows.
// Returns the pts of the keyframe where reading resumes, kNoPts if unknown.
std::expected<std::int64_t, Refusal> Demuxer::State::seek_before(std::int64_t target_us, int reference,
                                                                 SeekTarget where) {
  const bool reorders = format->streams[reference]->codecpar->video_delay > 0;
  // Without a pts, an exact seek does not count on a keyframe whose image could come out after the target.
  const auto shown_by_target = [&](const Packet& key) {
    if (key.pts_us != kNoPts) return key.pts_us <= target_us;
    if (key.dts_us == kNoPts || !reorders || where != SeekTarget::PreviousKeyframe) return true;
    return key.dts_us <= target_us - kMaxReorderUs;
  };
  std::int64_t aim_us = target_us;
  std::int64_t until_us = target_us;
  std::int64_t landed_us = target_us;  // aim of the last successful seek
  std::int64_t step_us = kFirstRewindStepUs;
  for (int rewind = 0; rewind <= kMaxRewinds; ++rewind) {
    auto key = land(aim_us, until_us, reference);
    if (!key && rewind > 0) {
      // A container can refuse to aim before its first keyframe (avidec, generic search): the one already
      // found is the first, we start again from it.
      log->debug("seek to {} µs: step back refused ({}), back to {} µs", target_us, key.error().detail,
                 landed_us);
      key = land(landed_us, kAnywhere, reference);
      if (!key) return std::unexpected(key.error());
      return *key ? (*key)->pts_us : kNoPts;
    }
    if (!key) return std::unexpected(key.error());
    const std::int64_t key_pts = *key ? (*key)->pts_us : kNoPts;
    if (*key && shown_by_target(**key)) return key_pts;
    if (aim_us <= kBeforeStartUs) return key_pts;
    landed_us = aim_us;
    const std::int64_t key_us = !*key ? kNoPts : (*key)->dts_us != kNoPts ? (*key)->dts_us : key_pts;
    if (key_us != kNoPts && key_us <= aim_us) {
      aim_us = key_us - 1;
      until_us = aim_us;
      log->debug("seek to {} µs: keyframe shown at {} µs, stepping back to {} µs", target_us, key_pts,
                 aim_us);
      continue;
    }
    // No keyframe between this aim and the previous one: either the target precedes the first image, or the
    // container has no keyframe index and seeks by dts (MPEG-TS, M2TS, MPEG-PS), landing after the keyframe
    // before each aim. Step back by growing steps until a keyframe at or before the target, or the start of
    // the file.
    until_us = aim_us <= 0 ? kAnywhere : aim_us;
    aim_us = aim_us <= 0 ? kBeforeStartUs : std::max<std::int64_t>(0, aim_us - step_us);
    step_us *= 2;
    log->debug("seek to {} µs: no keyframe at or before it from {} µs, stepping back to {} µs", target_us,
               landed_us, aim_us);
  }
  return kNoPts;
}

// First keyframe at or after the target, by the pts read; std::nullopt if there is none (target after the
// last keyframe).
std::expected<std::optional<std::int64_t>, Refusal> Demuxer::State::seek_after(std::int64_t target_us,
                                                                               int reference) {
  const AVRational time_base = format->streams[reference]->time_base;
  if (const int err = reposition(reference, from_us(target_us, time_base, start_us), 0); err < 0) {
    // A file lost during the search is not a missing keyframe: a second search would wait as long.
    if (input->lost() < 0)
      return refuse_av(RefusalCode::SeekFailed, std::format("seek to {} µs", target_us), err);
    return std::nullopt;
  }
  auto key = peek_keyframe(reference, kAnywhere);
  if (!key) return std::unexpected(key.error());
  if (!*key || (*key)->pts_us == kNoPts) return std::nullopt;
  return (*key)->pts_us;
}

// The keyframe at or before the target according to the container's index, when that index is in pts (MKV:
// the Cues, loaded by the first seek); kNoPts otherwise (MP4 stores its own in dts, others have none).
std::int64_t Demuxer::State::indexed_before(std::int64_t target_us, int reference) const {
  if (!is_container(*format, "matroska")) return kNoPts;
  AVStream* stream = format->streams[reference];
  const int at = av_index_search_timestamp(stream, from_us(target_us, stream->time_base, start_us),
                                           AVSEEK_FLAG_BACKWARD);
  const AVIndexEntry* entry = at < 0 ? nullptr : avformat_index_get_entry(stream, at);
  if (entry == nullptr || (entry->flags & AVINDEX_KEYFRAME) == 0) return kNoPts;
  return to_us(entry->timestamp, stream->time_base, start_us);
}

std::int64_t Demuxer::State::known_extent_us(int reference) const {
  if (duration_us <= 0) return 0;  // unknown duration: no bound
  std::int64_t extent = std::max(duration_us, last_end_us);
  AVStream* stream = format->streams[reference];
  const int count = avformat_index_get_entries_count(stream);
  if (const AVIndexEntry* last = count > 0 ? avformat_index_get_entry(stream, count - 1) : nullptr;
      last != nullptr)
    extent = std::max(extent, to_us(last->timestamp, stream->time_base, start_us));
  return extent;
}

std::expected<void, Refusal> Demuxer::seek(std::int64_t target_us, int reference, SeekTarget where) {
  if (track(reference) == nullptr)
    return refuse(RefusalCode::TrackUnavailable, std::format("track {}", reference));
  // The announced duration is sometimes shorter than the content (MKV remuxed without updating the header).
  // Allowed is everything the file has already shown: the duration, the last packet read, the last point of
  // the container's index (an MKV's Cues).
  const std::int64_t extent_us = state_->known_extent_us(reference);
  if (target_us < 0 || (extent_us > 0 && target_us > extent_us)) {
    return refuse(RefusalCode::SeekFailed,
                  std::format("target {} µs outside [0, {}] µs", target_us, extent_us));
  }

  if (where == SeekTarget::PreviousKeyframe) {
    auto before = state_->seek_before(target_us, reference, where);
    if (!before) return std::unexpected(before.error());
    return {};
  }
  // Fast seek: the two keyframes around the target, compared on their read pts (an index in dts would
  // mislead), and the closer one wins.
  auto after = state_->seek_after(target_us, reference);
  if (!after) return std::unexpected(after.error());
  // Index in pts: the keyframe before is read there without repositioning the file, and reading stays on the
  // one after when it is the closer.
  if (*after) {
    const std::int64_t indexed = state_->indexed_before(target_us, reference);
    if (indexed != kNoPts && indexed <= target_us &&
        time_distance(**after, target_us) < time_distance(indexed, target_us))
      return {};
  }
  auto before = state_->seek_before(target_us, reference, where);
  if (!before) return std::unexpected(before.error());
  if (!*after || *before == kNoPts || time_distance(**after, target_us) >= time_distance(*before, target_us))
    return {};
  auto again = state_->seek_after(target_us, reference);
  if (!again) return std::unexpected(again.error());
  return {};
}

std::expected<void, Refusal> Demuxer::seek_file(std::int64_t target_us, int reference) {
  if (track(reference) == nullptr)
    return refuse(RefusalCode::TrackUnavailable, std::format("track {}", reference));
  const std::int64_t aim_us = std::max<std::int64_t>(target_us, 0);
  const AVRational time_base = state_->format->streams[reference]->time_base;
  // The start of the file, except for the containers that refuse an aim before their first keyframe (AVI),
  // where 0 is that keyframe.
  if (aim_us == 0 && state_->seek_start(reference)) return {};
  return state_->seek_stream(reference, from_us(aim_us, time_base, state_->start_us), AVSEEK_FLAG_BACKWARD,
                             std::format("file seek to {} µs", aim_us));
}

std::expected<void, Refusal> Demuxer::seek_byte(std::int64_t file_pos) {
  if (const int err = state_->reposition(-1, file_pos, AVSEEK_FLAG_BYTE); err < 0)
    return refuse_av(RefusalCode::SeekFailed, std::format("seek to byte {}", file_pos), err);
  return {};
}

std::uint32_t Demuxer::file_seeks() const {
  return state_->file_seeks;
}

std::int64_t Demuxer::bytes_read() const {
  const AVIOContext* io = state_->format->pb;
  return io != nullptr ? io->bytes_read : 0;
}

}  // namespace kirari::media
