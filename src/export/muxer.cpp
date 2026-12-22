// An export's mux (muxer.h): the encoded video, then the source's copied tracks (audio, subtitles, attached
// fonts), its chapters and its metadata, in a partial file renamed at the end.
#include "export/muxer.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>

extern "C" {
#include <libavutil/common.h>
#include <libavutil/dict.h>
#include <libavutil/mathematics.h>
#include <libavutil/mem.h>
}

#include "av/file_input.h"
#include "av/input_whitelist.h"
#include "av/read_retry.h"
#include "core/log.h"
#include "core/utf8_path.h"
#include "export/export_writer.h"
#include "export/partial_file.h"

namespace kirari::exporter {
namespace {

// --- Times, paths and tags ---

// Copied packets go up to 0.5 s ahead of the video: the mux interleaves them without waiting.
constexpr std::int64_t kCopyLeadUs = 500'000;

std::string file_url(const std::filesystem::path& path) {
  std::error_code error;
  const auto absolute = std::filesystem::absolute(path, error);
  return "file:" + core::to_utf8(error ? path : absolute);
}

std::int64_t to_us(std::int64_t ts, AVRational time_base) {
  return av_rescale_q(ts, time_base, kMicroseconds);
}

const char* tag(const AVDictionary* metadata, const char* key) {
  const AVDictionaryEntry* entry = av_dict_get(metadata, key, nullptr, 0);
  return entry != nullptr ? entry->value : nullptr;
}

// A write the mux or the file refused. A full disk is said as such: the other codes read as a file that
// cannot be opened, or an encoder that failed.
std::unexpected<Refusal> write_refused(RefusalCode code, std::string_view where, int err) {
  return refuse_av(err == AVERROR(ENOSPC) ? RefusalCode::InsufficientSpace : code, where, err);
}

// --- What the container carries ---

// An attachment the MKV can write: a name, and a MIME type given, or deducible from the codec or from a
// font's extension. The missing type is set on the output.
bool attachment_ready(const AVStream& in, AVDictionary** out_metadata) {
  const char* filename = tag(in.metadata, "filename");
  if (filename == nullptr) return false;
  if (tag(in.metadata, "mimetype") != nullptr) return true;
  const AVCodecDescriptor* descriptor = avcodec_descriptor_get(in.codecpar->codec_id);
  if (descriptor != nullptr && descriptor->mime_types != nullptr) return true;
  const std::string_view name(filename);
  const char* mime = nullptr;
  if (name.ends_with(".ttf") || name.ends_with(".TTF") || name.ends_with(".ttc") || name.ends_with(".TTC")) {
    mime = "application/x-truetype-font";
  } else if (name.ends_with(".otf") || name.ends_with(".OTF")) {
    mime = "application/vnd.ms-opentype";
  }
  if (mime == nullptr) return false;
  av_dict_set(out_metadata, "mimetype", mime, 0);
  return true;
}

// A copied track the container carries without a refusal at the header. avformat_query_codec accepts almost
// everything in MP4 and MOV, but movenc refuses FLAC and Opus outside MP4, TrueHD everywhere
// ("experimental"), MP3 under 16 kHz in MP4; for subtitles, it only carries mov_text.
bool carried(Container container, const AVCodecParameters& par, const AVOutputFormat& format) {
  if (avformat_query_codec(&format, par.codec_id, FF_COMPLIANCE_NORMAL) != 1) return false;
  if (container == Container::Matroska) return true;
  switch (par.codec_id) {
    case AV_CODEC_ID_AAC:
    case AV_CODEC_ID_AC3:
    case AV_CODEC_ID_EAC3:
    case AV_CODEC_ID_ALAC:
    case AV_CODEC_ID_MOV_TEXT:
      return true;
    case AV_CODEC_ID_MP3:
      return container == Container::Mov || par.sample_rate >= 16'000;
    case AV_CODEC_ID_FLAC:
    case AV_CODEC_ID_OPUS:
    case AV_CODEC_ID_DTS:
      return container == Container::Mp4;
    case AV_CODEC_ID_PCM_S16LE:
    case AV_CODEC_ID_PCM_S16BE:
    case AV_CODEC_ID_PCM_S24LE:
    case AV_CODEC_ID_PCM_S24BE:
      return container == Container::Mov;
    default:
      return false;
  }
}

// --- Chapters ---

// The chapters on the file's timeline, which starts at 0 like the video (start_us: the source's start).
std::expected<void, Refusal> copy_chapters(const AVFormatContext& in, AVFormatContext& out,
                                           std::int64_t start_us) {
  if (in.nb_chapters == 0) return {};
  out.chapters = static_cast<AVChapter**>(av_calloc(in.nb_chapters, sizeof(AVChapter*)));
  if (out.chapters == nullptr) return refuse(RefusalCode::EncodeFailed, "mux: chapters");
  for (unsigned i = 0; i < in.nb_chapters; ++i) {
    const AVChapter& from = *in.chapters[i];
    auto* to = static_cast<AVChapter*>(av_mallocz(sizeof(AVChapter)));
    if (to == nullptr) return refuse(RefusalCode::EncodeFailed, "mux: chapter");
    to->id = from.id;
    to->time_base = from.time_base;
    const std::int64_t shift = av_rescale_q(start_us, kMicroseconds, from.time_base);
    to->start = std::max<std::int64_t>(0, av_sat_sub64(from.start, shift));
    to->end = std::max<std::int64_t>(to->start, av_sat_sub64(from.end, shift));
    av_dict_copy(&to->metadata, from.metadata, 0);
    out.chapters[out.nb_chapters++] = to;
  }
  return {};
}

}  // namespace

// --- Opening and closing ---

std::expected<Muxer, Refusal> Muxer::open(const std::filesystem::path& source,
                                          const std::filesystem::path& output, int video_stream,
                                          CopyChoice choice) {
  Muxer m;
  m.choice_ = choice;
  m.output_path_ = output;
  // The file is written alongside, then renamed: cancelling or failing leaves intact a file that already
  // carries that name. The format is given by its name, not by the extension.
  m.partial_path_ = partial_path_for(output);
  const std::optional<Container> container = container_of(output);
  if (!container)
    return refuse(RefusalCode::FileUnwritable,
                  std::format("{}: neither .mkv, .mp4 nor .mov", core::to_utf8(output)));
  m.container_ = *container;
  const std::string source_text = core::to_utf8(source);
  const std::string source_url = file_url(source);
  m.reading_stop_ = std::make_unique<std::stop_token>();
  const AVIOInterruptCB interrupt{
      .callback = [](void* stop) { return static_cast<std::stop_token*>(stop)->stop_requested() ? 1 : 0; },
      .opaque = m.reading_stop_.get()};
  auto file = av::FileInput::open(source_url, interrupt);
  if (!file) return refuse_av(RefusalCode::MediaUnreadable, source_text, file.error());
  m.source_ = std::move(*file);
  AVFormatContext* input = avformat_alloc_context();
  if (input == nullptr) return refuse(RefusalCode::MediaUnreadable, source_text + ": out of memory");
  input->interrupt_callback = interrupt;
  input->pb = m.source_->context();
  AVDictionary* input_options = nullptr;
  av_dict_set(&input_options, "protocol_whitelist", "file", 0);
  av_dict_set(&input_options, "format_whitelist", av::kAllowedDemuxers, 0);
  av_dict_set(&input_options, "codec_whitelist", av::kAllowedDecoders, 0);
  const int opened = avformat_open_input(&input, source_url.c_str(), nullptr, &input_options);
  av_dict_free(&input_options);
  if (opened < 0) return refuse_av(RefusalCode::MediaUnreadable, source_text, opened);
  m.input_.reset(input);
  if (const int err = avformat_find_stream_info(input, nullptr); err < 0)
    return refuse_av(RefusalCode::MediaUnreadable, std::format("{}: stream", source_text), err);
  const bool chosen = video_stream >= 0 && std::cmp_less(video_stream, input->nb_streams) &&
                      input->streams[video_stream]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO;
  m.source_video_ =
      chosen ? video_stream : av_find_best_stream(input, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
  m.source_->retry_reads([](int err) {
    log_channel("export")->warn("reading the copied tracks: {}, retrying", av_error_text(err));
  });
  if (input->start_time != AV_NOPTS_VALUE)
    m.start_us_ = av_rescale_q(input->start_time, AV_TIME_BASE_Q, kMicroseconds);
  const std::string output_text = file_url(m.partial_path_);
  const std::string format(format_name(m.container_));
  if (const int err =
          avformat_alloc_output_context2(&m.output_, nullptr, format.c_str(), output_text.c_str());
      err < 0)
    return refuse_av(RefusalCode::FileUnwritable, output_text, err);
  m.pending_.reset(av_packet_alloc());
  if (!m.pending_) return refuse(RefusalCode::EncodeFailed, "mux: memory");
  return m;
}

Muxer::Muxer(Muxer&& other) noexcept
    : output_path_(std::move(other.output_path_)),
      partial_path_(std::move(other.partial_path_)),
      copy_error_(std::move(other.copy_error_)),
      left_out_(std::move(other.left_out_)),
      container_(other.container_),
      reading_stop_(std::move(other.reading_stop_)),
      source_(std::move(other.source_)),
      input_(std::move(other.input_)),
      output_(std::exchange(other.output_, nullptr)),
      map_(std::move(other.map_)),
      source_video_(other.source_video_),
      choice_(other.choice_),
      encoder_time_base_(other.encoder_time_base_),
      start_us_(other.start_us_),
      pending_(std::move(other.pending_)),
      pending_us_(other.pending_us_),
      written_(other.written_),
      last_dts_(other.last_dts_),
      copies_done_(other.copies_done_),
      opened_(std::exchange(other.opened_, false)),
      finished_(other.finished_),
      fault_(other.fault_),
      copies_read_(other.copies_read_),
      dropped_copies_(other.dropped_copies_),
      failed_renames_(other.failed_renames_) {}

Muxer::~Muxer() {
  if (opened_ && !finished_) {
    abandon();
    return;
  }
  close_output();
}

int Muxer::close_output() {
  if (output_ == nullptr) return 0;
  int err = 0;
  if (output_->pb != nullptr && (output_->oformat->flags & AVFMT_NOFILE) == 0)
    err = avio_closep(&output_->pb);
  avformat_free_context(output_);
  output_ = nullptr;
  return err;
}

void Muxer::abandon() {
  close_output();
  if (opened_) {
    std::error_code ignored;
    std::filesystem::remove(partial_path_, ignored);
    opened_ = false;
  }
}

AVRational Muxer::source_aspect() const {
  if (source_video_ < 0) return {0, 1};
  const AVStream& video = *input_->streams[source_video_];
  return video.sample_aspect_ratio.num > 0 ? video.sample_aspect_ratio : video.codecpar->sample_aspect_ratio;
}

ColorInfo Muxer::source_color() const {
  return source_video_ < 0 ? ColorInfo{} : color_of(*input_->streams[source_video_]->codecpar);
}

std::int64_t Muxer::bytes() const {
  return output_ != nullptr && output_->pb != nullptr ? avio_tell(output_->pb) : written_;
}

// Whether the source's track is copied; the media tracks left out are kept for left_out(). extra: the
// metadata an attachment needs to be written.
bool Muxer::copied_track(unsigned i, AVDictionary** extra) {
  const auto log = log_channel("export");
  const AVStream& st = *input_->streams[i];
  const AVMediaType type = st.codecpar->codec_type;
  const std::string_view container = label(container_);
  if (type == AVMEDIA_TYPE_AUDIO || type == AVMEDIA_TYPE_SUBTITLE) {
    if (carried(container_, *st.codecpar, *output_->oformat)) return true;
    log->warn("track {} ({}) not copied: {} cannot carry it", i, avcodec_get_name(st.codecpar->codec_id),
              container);
    left_out_.push_back(std::format("{} {}", type == AVMEDIA_TYPE_AUDIO ? "audio" : "subtitles",
                                    avcodec_get_name(st.codecpar->codec_id)));
    return false;
  }
  if (type == AVMEDIA_TYPE_VIDEO && std::cmp_not_equal(i, source_video_)) {
    // A cover image (attached picture) or another video track: the export carries the encoded video only.
    const bool cover = (st.disposition & AV_DISPOSITION_ATTACHED_PIC) != 0;
    log->warn("{} {} not copied", cover ? "cover image" : "video track", i);
    left_out_.push_back(cover ? "cover image"
                              : std::format("video {}", avcodec_get_name(st.codecpar->codec_id)));
    return false;
  }
  if (type != AVMEDIA_TYPE_ATTACHMENT) return false;
  if (carries_attachments(container_) && attachment_ready(st, extra)) return true;
  if (!carries_attachments(container_))
    log->warn("attachment {} not copied: {} carries none", i, container);
  else
    log->warn("attachment {} not copied: neither name nor type", i);
  if (!std::ranges::contains(left_out_, "attachments")) left_out_.emplace_back("attachments");
  return false;
}

// --- Header and tracks ---

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
std::expected<void, Refusal> Muxer::begin(const AVCodecContext& encoder) {
  const auto log = log_channel("export");
  encoder_time_base_ = encoder.time_base;
  const AVFormatContext& in = *input_;
  AVFormatContext& out = *output_;
  const std::string_view container = label(container_);
  if (avformat_query_codec(out.oformat, encoder.codec_id, FF_COMPLIANCE_NORMAL) != 1) {
    return refuse(RefusalCode::EncodeFailed, std::format("{} cannot carry {}: choose .mkv", container,
                                                         avcodec_get_name(encoder.codec_id)));
  }
  av_dict_copy(&out.metadata, in.metadata, 0);

  // The encoded video first: players take the first video track.
  AVStream* video = avformat_new_stream(&out, nullptr);
  if (video == nullptr) return refuse(RefusalCode::EncodeFailed, "mux: video track");
  if (const int err = avcodec_parameters_from_context(video->codecpar, &encoder); err < 0)
    return refuse_av(RefusalCode::EncodeFailed, "mux: video parameters", err);
  video->time_base = encoder.time_base;
  video->avg_frame_rate = encoder.framerate;
  video->sample_aspect_ratio = encoder.sample_aspect_ratio;
  video->disposition = AV_DISPOSITION_DEFAULT;
  // hvc1: the stream parameters in the header (AV_CODEC_FLAG_GLOBAL_HEADER), which Apple reads.
  if (container_ != Container::Matroska && encoder.codec_id == AV_CODEC_ID_HEVC)
    video->codecpar->codec_tag = MKTAG('h', 'v', 'c', '1');
  if (source_video_ >= 0) {
    for (const char* key : {"language", "title"}) {
      if (const char* value = tag(in.streams[source_video_]->metadata, key))
        av_dict_set(&video->metadata, key, value, 0);
    }
  }

  // The source's other tracks, copied, if the container can carry them.
  map_.assign(in.nb_streams, -1);
  for (unsigned i = 0; i < in.nb_streams; ++i) {
    AVStream& st = *in.streams[i];
    const AVMediaType type = st.codecpar->codec_type;
    AVDictionary* extra = nullptr;
    const bool keep = copied_track(i, &extra);
    if (!keep) {
      av_dict_free(&extra);
      st.discard = AVDISCARD_ALL;
      continue;
    }
    AVStream* copy = avformat_new_stream(&out, nullptr);
    if (copy == nullptr) {
      av_dict_free(&extra);
      return refuse(RefusalCode::EncodeFailed, "mux: copied track");
    }
    if (const int err = avcodec_parameters_copy(copy->codecpar, st.codecpar); err < 0) {
      av_dict_free(&extra);
      return refuse_av(RefusalCode::EncodeFailed, "mux: copied parameters", err);
    }
    copy->codecpar->codec_tag = 0;
    copy->time_base = st.time_base;
    copy->disposition = st.disposition;
    const int chosen = type == AVMEDIA_TYPE_AUDIO      ? choice_.audio
                       : type == AVMEDIA_TYPE_SUBTITLE ? choice_.subtitle
                                                       : -1;
    const bool decided = chosen >= 0 || (type == AVMEDIA_TYPE_SUBTITLE && choice_.subtitles_off);
    if (decided) {
      copy->disposition &= ~AV_DISPOSITION_DEFAULT;
      if (std::cmp_equal(chosen, i)) copy->disposition |= AV_DISPOSITION_DEFAULT;
    }
    av_dict_copy(&copy->metadata, st.metadata, 0);
    av_dict_copy(&copy->metadata, extra, 0);
    av_dict_free(&extra);
    map_[i] = copy->index;
  }

  // The chapters, as ffmpeg -map_chapters copies them.
  if (auto ok = copy_chapters(in, out, start_us_); !ok) return ok;

  if ((out.oformat->flags & AVFMT_NOFILE) == 0) {
    purge_stale_partials(output_path_.parent_path());
    // Exclusive reservation: if two exports touch the same destination, neither opens the other's temporary.
    // The MP4 mux must be able to reopen its own to move the index.
    std::ofstream claim(partial_path_, std::ios::binary | std::ios::out | std::ios::noreplace);
    if (!claim) return refuse(RefusalCode::FileUnwritable, core::to_utf8(partial_path_));
    opened_ = true;
    claim.close();
    if (!claim) return refuse(RefusalCode::FileUnwritable, core::to_utf8(partial_path_));
    if (const int err = avio_open(&out.pb, out.url, AVIO_FLAG_WRITE); err < 0)
      return write_refused(RefusalCode::FileUnwritable, core::to_utf8(partial_path_), err);
  }
  AVDictionary* options = nullptr;
  if (const int timescale = video_timescale(encoder.framerate.num, encoder.framerate.den);
      container_ != Container::Matroska && timescale > 0) {
    av_dict_set_int(&options, "video_track_timescale", timescale, 0);
  }
  // The index (moov) at the head of the MP4 and MOV, for streaming playback from the start.
  if (container_ != Container::Matroska) av_dict_set(&options, "movflags", "+faststart", 0);
  const int header = avformat_write_header(&out, &options);
  av_dict_free(&options);
  if (header < 0) return write_refused(RefusalCode::EncodeFailed, "mux: header", header);
  // No track to copy: read_copy would read the whole source file for nothing.
  if (std::ranges::all_of(map_, [](int index) { return index < 0; })) {
    copies_done_ = true;
    return {};
  }
  return read_copy({});
}

// --- Packets ---

int Muxer::read_source() {
  if (fault_.count > 0 && copies_read_ >= fault_.after_packets) {
    if (fault_.error == AVERROR_INVALIDDATA) {
      --fault_.count;
      return fault_.error;
    }
    source_->fail_reads(std::exchange(fault_.count, 0), fault_.error);
  }
  const int err = av_read_frame(input_.get(), pending_.get());
  if (err >= 0) ++copies_read_;
  return err;
}

// What a failed read of the source means. True: damaged data, the container goes on to the next block. False:
// the copies stop there, reported by copy_error() except at the end of the file and on a requested stop; the
// encoded video stays. A failing file has already been retried under the demuxer (av/file_input.h).
bool Muxer::retry_copy(int err, av::ReadRetry& retry, const std::stop_token& stop) {
  if (stop.stop_requested()) return false;
  // Many demuxers turn a lost file into an end of file: the file itself tells the cause.
  if (const int lost = source_->lost(); lost < 0) err = lost;
  if (err == AVERROR_EOF) return false;
  if (err == AVERROR_INVALIDDATA && retry.may_retry(err)) {
    if (retry.attempts(err) == 0)
      log_channel("export")->warn("reading the copied tracks: {}, retrying", av_error_text(err));
    return retry.wait(err, [] { return false; });
  }
  copy_error_ = av_error_text(err);
  log_channel("export")->warn("reading the copied tracks stopped: {}", copy_error_);
  return false;
}

std::expected<void, Refusal> Muxer::read_copy(const std::stop_token& stop) {
  *reading_stop_ = stop;
  av::ReadRetry retry;
  while (true) {
    if (const int err = read_source(); err < 0) {
      if (retry_copy(err, retry, stop)) continue;
      copies_done_ = true;
      return {};
    }
    const int index = pending_->stream_index;
    if (index < 0 || static_cast<std::size_t>(index) >= map_.size() ||
        map_[static_cast<std::size_t>(index)] < 0) {
      av_packet_unref(pending_.get());
      continue;
    }
    const AVRational time_base = input_->streams[index]->time_base;
    const std::int64_t ts = pending_->dts != AV_NOPTS_VALUE ? pending_->dts : pending_->pts;
    // On the file's timeline, like the video: otherwise with the previous one.
    if (ts != AV_NOPTS_VALUE) pending_us_ = av_sat_sub64(to_us(ts, time_base), start_us_);
    return {};
  }
}

std::expected<void, Refusal> Muxer::write_copies(std::int64_t until_us, const std::stop_token& stop) {
  while (!copies_done_ && pending_us_ <= until_us) {
    const auto index = static_cast<std::size_t>(pending_->stream_index);
    AVStream* to = output_->streams[map_[index]];
    av_packet_rescale_ts(pending_.get(), input_->streams[index]->time_base, to->time_base);
    // The source's start goes away, as ffmpeg does: a Blu-ray m2ts that starts at 10:00 gives a file that
    // starts at 0, with the video (RingFrame instants count from the source's start).
    std::int64_t shift = -av_rescale_q(start_us_, kMicroseconds, to->time_base);
    if (choice_.audio_delay_us != 0 && to->codecpar->codec_type == AVMEDIA_TYPE_AUDIO)
      shift = av_sat_add64(shift, av_rescale_q(choice_.audio_delay_us, kMicroseconds, to->time_base));
    if (shift != 0) {
      if (pending_->pts != AV_NOPTS_VALUE)
        pending_->pts = std::max<std::int64_t>(AV_NOPTS_VALUE + 1, av_sat_add64(pending_->pts, shift));
      if (pending_->dts != AV_NOPTS_VALUE)
        pending_->dts = std::max<std::int64_t>(AV_NOPTS_VALUE + 1, av_sat_add64(pending_->dts, shift));
    }
    pending_->stream_index = to->index;
    pending_->pos = -1;
    if (const int err = av_interleaved_write_frame(output_, pending_.get()); err < 0) {
      // A packet the mux refuses (EINVAL: a dts that goes back in a damaged source) is dropped and the
      // track goes on: reading errors of these tracks do not stop the export either. A write error (full
      // disk) stops it.
      if (err != AVERROR(EINVAL)) return write_refused(RefusalCode::EncodeFailed, "mux: copied packet", err);
      av_packet_unref(pending_.get());
      if (dropped_copies_++ == 0)
        log_channel("export")->warn("copied track {}: packet refused by the mux ({}), dropped", index,
                                    av_error_text(err));
    }
    if (auto next = read_copy(stop); !next) return next;
  }
  return {};
}

std::expected<void, Refusal> Muxer::write_video(AVPacket& packet, const std::stop_token& stop) {
  const std::int64_t ts = packet.dts != AV_NOPTS_VALUE ? packet.dts : packet.pts;
  if (ts != AV_NOPTS_VALUE) {
    if (auto copied = write_copies(av_sat_add64(to_us(ts, encoder_time_base_), kCopyLeadUs), stop); !copied)
      return copied;
  }
  AVStream* video = output_->streams[0];
  av_packet_rescale_ts(&packet, encoder_time_base_, video->time_base);
  packet.stream_index = video->index;
  // Two instants in the same step of the track: the second moves to the next step (MKV tolerates equality,
  // MP4 and MOV refuse it).
  if (packet.dts != AV_NOPTS_VALUE) {
    if (packet.dts <= last_dts_) {
      if (container_ != Container::Matroska) {
        if (last_dts_ == std::numeric_limits<std::int64_t>::max())
          return refuse(RefusalCode::EncodeFailed, "mux: no step left after the last DTS");
        log_channel("export")->debug("video dts {} after {}: moved by one step", packet.dts, last_dts_);
        packet.dts = last_dts_ + 1;
        if (packet.pts != AV_NOPTS_VALUE && packet.pts < packet.dts) packet.pts = packet.dts;
      }
    }
    last_dts_ = std::max(last_dts_, packet.dts);
  }
  if (const int err = av_interleaved_write_frame(output_, &packet); err < 0)
    return write_refused(RefusalCode::EncodeFailed, "mux: video packet", err);
  return {};
}

// --- End of the file ---

namespace {

// Waits between two renames; false: stop was requested.
bool pause_rename(const std::stop_token& stop) {
  constexpr auto kStep = std::chrono::milliseconds(50);
  for (auto waited = std::chrono::milliseconds(0); waited < std::chrono::milliseconds(kRenamePauseMs);
       waited += kStep) {
    if (stop.stop_requested()) return false;
    std::this_thread::sleep_for(kStep);
  }
  return !stop.stop_requested();
}

}  // namespace

std::error_code Muxer::rename_to_destination() {
  if (failed_renames_ > 0) {
    --failed_renames_;
    return std::make_error_code(std::errc::device_or_resource_busy);
  }
  std::error_code moved;
  std::filesystem::rename(partial_path_, output_path_, moved);
  return moved;
}

std::unexpected<Refusal> Muxer::cancelled() {
  abandon();
  return refuse(RefusalCode::EncodeFailed, "export cancelled before the file took its name");
}

std::expected<void, Refusal> Muxer::place_finished(const std::stop_token& stop) {
  // The file is complete: it takes the old one's place, in a single step. On Windows the rename is refused
  // while another program holds the old file or scans the new one: it is tried again.
  std::error_code moved;
  for (int attempt = 0; attempt < kRenameAttempts; ++attempt) {
    if (attempt > 0 && !pause_rename(stop)) return cancelled();
    moved = rename_to_destination();
    if (!moved) return {};
    log_channel("export")->warn("{}: rename refused ({}), attempt {} of {}",
                                core::to_utf8(output_path_.filename()), moved.message(), attempt + 1,
                                kRenameAttempts);
  }
  // Hours of encoding are not thrown away: the file stays, under a free name next to the destination if one
  // is accepted, otherwise as the partial file. Neither abandon() nor the destructor removes it any more.
  opened_ = false;
  std::filesystem::path kept = partial_path_;
  constexpr int kKeptNames = 100;
  std::error_code error;
  for (int n = 1; n < kKeptNames; ++n) {
    std::filesystem::path name = output_path_.stem();
    name += core::path_from_utf8(std::format(" (export {})", n));
    name += output_path_.extension();
    const std::filesystem::path candidate = output_path_.parent_path() / name;
    if (std::filesystem::exists(candidate, error)) continue;
    std::filesystem::rename(partial_path_, candidate, error);
    if (!error) kept = candidate;
    break;
  }
  log_channel("export")->warn("{}: not replaced ({}), the finished export is kept as {}",
                              core::to_utf8(output_path_.filename()), moved.message(),
                              core::to_utf8(kept.filename()));
  return std::unexpected(Refusal{
      .code = RefusalCode::FileUnwritable, .detail = core::to_utf8(kept), .key = std::string(kKeptFileKey)});
}

std::expected<void, Refusal> Muxer::finish(const std::stop_token& stop) {
  if (auto copied = write_copies(std::numeric_limits<std::int64_t>::max(), stop); !copied) return copied;
  if (dropped_copies_ > 1)
    log_channel("export")->warn("{} copied packets refused by the mux, dropped", dropped_copies_);
  if (const int err = av_write_trailer(output_); err < 0)
    return write_refused(RefusalCode::EncodeFailed, "mux: end of file", err);
  written_ = bytes();
  if (const int err = close_output(); err < 0) {  // the last buffer flush failed: truncated file
    abandon();
    return write_refused(RefusalCode::FileUnwritable, core::to_utf8(output_path_), err);
  }
  // Cancelled while the end was written (an MP4 index moved on a slow disk takes seconds): the destination
  // is not touched.
  if (stop.stop_requested()) return cancelled();
  if (auto placed = place_finished(stop); !placed) return placed;
  finished_ = true;
  opened_ = false;
  return {};
}

}  // namespace kirari::exporter
