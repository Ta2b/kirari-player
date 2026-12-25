// Video decoding (video_decoder.h): opening by attempts, software fallback before or during the stream with
// packet replay, each image's duration from the next one, deinterlacing, exact seek.
#include "media/video_decoder.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <deque>
#include <format>
#include <limits>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

extern "C" {
#include <libavutil/cpu.h>
#include <libavutil/dict.h>
#include <libavutil/hwcontext.h>
#include <libavutil/mathematics.h>
#include <libavutil/pixdesc.h>
}

#include "av/input_whitelist.h"
#include "media/av_util.h"
#include "media/deinterlace.h"
#include "media/frame_data.h"
#include "media/hw_device.h"
#include "media/log.h"
#include "media/picture_crop.h"
#include "media/pulldown.h"

namespace kirari::media {

// --- Threads and timestamps ---

namespace {

// pts + duration, kNoPts if either is missing or if the sum overflows (a forged file). The duration is never
// negative.
std::int64_t end_of(std::int64_t pts, std::int64_t duration) {
  if (pts == kNoPts || duration < 0 || pts > std::numeric_limits<std::int64_t>::max() - duration)
    return kNoPts;
  return pts + duration;
}

// Software decoding threads: the requested value, or one per core (affinity included) up to
// kAutoDecoderThreads. FFmpeg would take up to 16, that is 15 images of delay before the first.
int software_threads(int requested) {
  if (requested > 0) return requested;
  return std::clamp(av_cpu_count(), 1, kAutoDecoderThreads);
}

FieldMode field_mode_of(const TrackInfo& track) {
  if (track.soft_telecine) return FieldMode::FilmPassages;
  if (track.inverse_telecine) return FieldMode::InverseTelecine;
  return track.field_match ? FieldMode::MatchFields : FieldMode::Deinterlace;
}

// fieldmatch only reads 8 bits, and FFmpeg reduces the images to them without a word. A second input (ppsrc)
// takes them untouched, but FFmpeg 9.1 then sizes its copies of the first by the depth of the second, and
// sews lines of the wrong field.
void warn_if_reduced(const AVFrame& frame, FieldMode mode, spdlog::logger& log) {
  const AVPixFmtDescriptor* desc = av_pix_fmt_desc_get(static_cast<AVPixelFormat>(frame.format));
  if (mode == FieldMode::Deinterlace || desc == nullptr || desc->comp[0].depth <= 8) return;
  log.warn("interlaced frames: their fields are matched in 8 bits, {} loses the others", desc->name);
}

}  // namespace

int background_decoder_threads() {
  // The same rule everywhere. A 4K 10-bit HEVC on 1 thread decodes at 20 fps: the shot pre-analysis would not
  // finish before the episode, and the analyzed boundary would advance 2 to 4 times slower under Windows.
  // Under Linux, FFmpeg's threads inherit their creator's nice 10 and I/O priority; under Windows they do not
  // inherit its background mode and run at normal priority, behind the playback threads in MMCSS only.
  return std::clamp(static_cast<int>(std::thread::hardware_concurrency()) / 2, 2, 4);
}

// --- Decoder state ---

struct VideoDecoder::State {
  // Packets kept at most before the first image, for the software reopening.
  static constexpr std::size_t kMaxReplayPackets = 64;

  HwDevice hw;  // declared before codec: destroyed after it
  CodecContextPtr codec;
  TrackInfo opened;           // the opening's track, for the software reopening
  int requested_threads = 0;  // DecoderOptions::threads
  HwApi api = HwApi::Software;
  bool software_allowed = false;
  bool download = false;
  bool full_host_formats = false;  // DecoderOptions::full_host_formats
  bool host_422 = false;           // DecoderOptions::host_422
  int extra_hw_frames = 0;         // of the current attempt
  bool direct = false;             // NVDEC without safety copy (DecoderOptions::direct_surfaces)
  bool grain_split = false;        // AV1 grain exported, not applied (DecoderOptions::grain_split)
  int safe_extra_hw_frames = 0;    // the attempt's extra surfaces when the safety copy stays
  std::vector<Attempt> rejected;
  std::optional<Packet> pending;  // refused by EAGAIN, sent again at the next receive()
  bool starved = false;           // next_image(): the codec wants a packet first
  bool drained = false;
  std::int64_t next_pts_us = kNoPts;
  std::int64_t nominal_duration_us = 0;
  int data_errors = 0;
  // Switch to software before the first image (get_format): the hardware context only decodes on one thread,
  // it is reopened in software on the requested threads and the packets sent since opening (sent) are
  // replayed (replay), the end of stream after them if it had gone.
  bool output = false;       // an image returned since opening
  bool replayable = true;    // sent holds all packets sent since opening
  bool reopen = false;       // to reopen in software when FFmpeg returns
  bool ended = false;        // send_end called
  bool end_pending = false;  // send_end to send again after replay
  std::vector<Packet> sent;
  std::deque<Packet> replay;
  // A switch after the first image also reopens in software, on the requested threads, from the last packet
  // if it is a keyframe, otherwise from the next one (wait_key).
  std::optional<Packet> last;
  bool wait_key = false;
  // The packets sent since the last keyframe already shown (hardware decoding only, bounded), the first of
  // them from sent once the first image is out. A driver error then reopens in software from that keyframe,
  // without freezing the image until the next one; delivered_us discards what has already been shown
  // (catching_up). Starting from the last keyframe sent lost the held image (held) when it preceded it: a
  // failure on a GOP's keyframe skipped the last image of the previous one.
  static constexpr std::size_t kMaxGopPackets = 2048;
  static constexpr std::size_t kMaxGopBytes = std::size_t{48} << 20;
  std::deque<Packet> gop;
  std::size_t gop_bytes = 0;
  int gop_keys = 0;  // keyframes in gop, the first included
  bool gop_valid = false;
  std::int64_t delivered_us = kNoPts;  // pts of the last image handed downstream
  bool catching_up = false;
  PulldownClock pulldown;     // the instants of a soft telecine
  Deinterlacer deinterlacer;  // interlaced software images, through bwdif
  bool deinterlace_flushed = false;
  std::optional<std::int64_t> skip_before;  // VideoDecoder::skip_before
  FramePtr last_skipped;                    // the last dropped image, brought out again at the end of the
                                            // stream
  // Each image waits for the next one, whose pts gives its true duration. The packet's is no better in VFR:
  // Matroska takes it from DefaultDuration, the average period. It is only used as a last resort (last image,
  // unknown pts).
  FramePtr held;
  std::shared_ptr<spdlog::logger> log = make_logger();
  std::optional<ColorInfo> last_color;  // the last valid color, for an image whose tag is refused
  bool color_fallback_logged = false;
  std::chrono::steady_clock::time_point last_data_log;
  int data_errors_unlogged = 0;
  // VideoDecoder::fail_as_hardware: the software decoder plays a hardware decoder, which gives up at image
  // fault_after.
  bool posing_as_hardware = false;
  int fault_after = -1;
  int fault_error = 0;
  int frames_received = 0;

  // An image in host memory coming from a hardware decoder: it switched to software by itself. The software
  // decoder playing a hardware decoder (fail_as_hardware) returns no other kind.
  void note_host_frame(const AVFrame& frame) {
    if (frame.hw_frames_ctx == nullptr && !posing_as_hardware)
      fall_back("the decoder returned a software frame");
  }

  // The failure set by fail_as_hardware, in place of the received image.
  int injected(int err, AVFrame& frame) {
    if (fault_after < 0 || err < 0 || frames_received++ != fault_after) return err;
    fault_after = -1;
    av_frame_unref(&frame);
    return fault_error;
  }

  // --- Errors and software fallback ---

  // Damaged data: the image concerned is lost, decoding continues. At most one line per second with the
  // count: a damaged stream at 24 fps must not write 24 lines per second on the source thread.
  void data_error(std::string_view where) {
    ++data_errors;
    ++data_errors_unlogged;
    const auto now = std::chrono::steady_clock::now();
    if (data_errors > 1 && now - last_data_log < std::chrono::seconds(1)) return;
    log->warn("invalid data ({}): {} frame(s) lost, decoding continues", where, data_errors_unlogged);
    data_errors_unlogged = 0;
    last_data_log = now;
  }

  void fall_back(std::string_view why) {
    if (api == HwApi::Software) return;
    log->warn("{}: {}; software decoding", name(api), why);
    rejected.push_back(
        {api, Refusal{RefusalCode::HwDecodeUnavailable, std::format("{}: {}", name(api), why)}});
    api = HwApi::Software;
  }

  // A hardware decoder error mid-stream (driver, pool, profile beyond its means) reopens it in software,
  // once, when the attempts allow it. True if reopened.
  bool recover(int err, std::string_view where) {
    if (api == HwApi::Software || !software_allowed || err == AVERROR(EAGAIN) || err == AVERROR_INVALIDDATA ||
        err == AVERROR_EOF)
      return false;
    fall_back(refuse_av(RefusalCode::DecodeFailed, where, err).error().detail);
    return reopen_software();
  }

  // A hardware image software must take over from, when it can (true: reopened in software). An interlaced
  // image (field unknown to the container) would come out woven, without bwdif: software deinterlaces it. An
  // image that stays on the GPU (not copied to host memory by deliver) in a pool format the chain does not
  // read there (P012 before FFmpeg named it, 4:2:2 or 4:4:4 from Vulkan Video): software converts it, instead
  // of a refusal that stops playback.
  bool leave_hardware_for(const AVFrame& frame) {
    if (frame.hw_frames_ctx == nullptr || !software_allowed || !(output || replayable)) return false;
    if ((frame.flags & AV_FRAME_FLAG_INTERLACED) != 0) {
      fall_back("interlaced frame, deinterlaced in software");
      return reopen_software();
    }
    // FFmpeg crops a hardware image on the right and at the bottom only: the rest would stay in the picture.
    if (frame.crop_left != 0 || frame.crop_top != 0) {
      fall_back("picture cropped on the left or at the top, cropped in software");
      return reopen_software();
    }
    if ((download && !hw.shared) || device_frame_readable(frame)) return false;
    const AVPixelFormat pool =
        reinterpret_cast<const AVHWFramesContext*>(frame.hw_frames_ctx->data)->sw_format;
    const char* named = av_get_pix_fmt_name(pool);
    fall_back(std::format("pixel format {} not read on the GPU", named != nullptr ? named : "unknown"));
    return reopen_software();
  }

  // Picks the hardware format if it is offered. extra_hw_frames is set here, for this format only: under
  // NVDEC it only increases ulNumDecodeSurfaces (nvdec.c:416), the CUDA pool allocating its images on demand.
  static AVPixelFormat get_format(AVCodecContext* ctx, const AVPixelFormat* formats) {
    auto& self = *static_cast<State*>(ctx->opaque);
    if (self.hw.device) {
      for (const AVPixelFormat* format = formats; *format != AV_PIX_FMT_NONE; ++format) {
        if (*format == self.hw.format) {
          // The stream's size may have changed since opening (concatenation, reassembled TS): a size beyond
          // the cap takes back the safety copy and its surfaces, not fifty or so kept 4K surfaces.
          if (self.direct && std::int64_t{ctx->coded_width} * ctx->coded_height > kMaxDirectSurfacePixels) {
            self.direct = false;
            self.extra_hw_frames = self.safe_extra_hw_frames;
            ctx->hwaccel_flags &= ~AV_HWACCEL_FLAG_UNSAFE_OUTPUT;
            self.log->info("NVDEC: safety copy back, {}x{} beyond 1440p", ctx->coded_width,
                           ctx->coded_height);
          }
          ctx->extra_hw_frames = self.extra_hw_frames;
          return *format;
        }
      }
      self.fall_back("hardware format not offered by get_format (profile, size or driver)");
      if (!self.software_allowed) return AV_PIX_FMT_NONE;
      self.reopen = self.output || self.replayable;
    }
    return avcodec_default_get_format(ctx, formats);
  }

  // Exact seek: an image before the target that nothing references is not decoded, it would be dropped. Only
  // more than kNonRefMarginUs before the target, where it cannot cover the target (an image with a variable
  // rate can last), and never on an interlaced track: bwdif and IVTC read the neighboring images.
  static constexpr std::int64_t kNonRefMarginUs = 1'000'000;
  bool skips_nonref(const Packet& packet) const {
    return skip_before && packet.pts_us != kNoPts && packet.pts_us < *skip_before - kNonRefMarginUs &&
           !opened.interlaced && !opened.telecined() && !deinterlacer.active();
  }

  // avcodec_send_packet, the packet kept for a reopening as long as no image has come out.
  int submit(const Packet& packet) {
    const bool keep = !output && replayable && sent.size() < kMaxReplayPackets;
    if (!output && !keep) replayable = false;
    if (keep) sent.push_back(packet);
    codec->skip_frame = skips_nonref(packet) ? AVDISCARD_NONREF : AVDISCARD_DEFAULT;
    const int err = avcodec_send_packet(codec.get(), packet.av.get());
    if (keep && err == AVERROR(EAGAIN)) sent.pop_back();
    if (output && err != AVERROR(EAGAIN)) {
      last = packet;
      if (api != HwApi::Software) track_gop(packet);
    }
    return err;
  }

  static bool is_key(const Packet& packet) { return (packet.av->flags & AV_PKT_FLAG_KEY) != 0; }

  void reset_gop(bool valid) {
    gop.clear();
    gop_bytes = 0;
    gop_keys = 0;
    gop_valid = valid;
  }

  // Removes the packets before the second kept keyframe; false if there is only one.
  bool drop_to_next_key() {
    if (gop_keys < 2) return false;
    const auto next = std::find_if(gop.begin() + 1, gop.end(), is_key);
    for (auto it = gop.begin(); it != next; ++it) gop_bytes -= it->footprint();
    gop.erase(gop.begin(), next);
    --gop_keys;
    return true;
  }

  void track_gop(const Packet& packet) {
    const bool key = is_key(packet);
    if (key && !gop_valid) reset_gop(true);
    if (!gop_valid) return;
    gop.push_back(packet);
    gop_bytes += packet.footprint();
    if (key) ++gop_keys;
    while (gop.size() > kMaxGopPackets || gop_bytes > kMaxGopBytes) {
      if (!drop_to_next_key())
        return reset_gop(false);  // too long: the fallback for a switch after the
                                  // first image
    }
  }

  // The first image is out: what was kept to replay from the opening becomes the first GOP.
  void first_image() {
    output = true;
    if (api != HwApi::Software && replayable) {
      for (const Packet& packet : sent) track_gop(packet);
    }
    sent.clear();
    sent.shrink_to_fit();
  }

  // At each image handed over: the GOPs before the last keyframe already shown are no longer needed for
  // replay.
  void trim_gop() {
    while (gop_keys >= 2) {
      const auto next = std::find_if(gop.begin() + 1, gop.end(), is_key);
      if (next->pts_us == kNoPts || next->pts_us > delivered_us) return;
      drop_to_next_key();
    }
  }

  // True if the decoder is reopened, the packets to replay in replay. Without an openable software decoder,
  // the switched context keeps the stream, on a single thread.
  bool reopen_software() {
    reopen = false;
    replayable = false;
    HwDevice old_hw = std::exchange(hw, HwDevice{});  // declared before: destroyed after the codec
    CodecContextPtr old_codec = std::move(codec);
    const AVCodec* decoder = avcodec_find_decoder(opened.parameters->av().codec_id);
    auto reopened = decoder != nullptr
                        ? open_codec(*decoder, opened, requested_threads)
                        : std::expected<void, Refusal>(std::unexpected(Refusal{
                              RefusalCode::DecoderUnavailable, std::format("no {} decoder", opened.codec)}));
    if (!reopened) {
      codec = std::move(old_codec);
      hw = std::move(old_hw);
      sent.clear();
      log->warn("single-threaded software decoding, reopening refused: {}", reopened.error().detail);
      return false;
    }
    direct = false;
    if (output) {
      // The held image comes from the driver being left: its asynchronous copy no longer has an event to wait
      // for. It is dropped, and is decoded again in software with what follows; so is the last image skipped
      // before a seek's target, which release_covering would otherwise give out.
      held.reset();
      last_skipped.reset();
      const bool key = last && (last->av->flags & AV_PKT_FLAG_KEY) != 0;
      replay.clear();
      if (gop_valid && !gop.empty() && is_key(gop.front())) {
        replay.assign(gop.begin(), gop.end());
        catching_up = delivered_us != kNoPts;
        wait_key = false;
      } else {
        if (key) replay.push_back(*last);
        wait_key = !key;
        if (wait_key) pending.reset();
      }
      reset_gop(false);
    } else {
      replay.assign(sent.begin(), sent.end());
    }
    sent.clear();
    if (pending) {
      replay.push_back(std::move(*pending));
      pending.reset();
    }
    end_pending = ended;
    log->info("software decoding reopened on {} threads, {} packets replayed", codec->thread_count,
              replay.size());
    return true;
  }

  // --- Image output and replay ---

  // One image asked of the codec: nothing, with starved set, when it wants a packet first.
  std::expected<std::optional<DecodedFrame>, Refusal> next_image();
  std::expected<bool, Refusal> resubmit();
  std::expected<std::optional<DecodedFrame>, Refusal> last_images();

  // Timestamp and end-of-copy event of a ready image. A timestamp gap is filled by the previous image plus
  // its duration. Without a previous image (start, or after a flush), it stays unknown: kNoPts, never an
  // invented 0.
  void complete_color(AVFrame& frame) const;
  bool skipped(FramePtr& frame);
  void release_covering(const AVFrame& next);
  bool already_shown(const AVFrame& frame);
  std::expected<std::optional<DecodedFrame>, Refusal> deliver(FramePtr frame);
  std::expected<std::optional<DecodedFrame>, Refusal> timed(FramePtr frame);

  std::expected<std::optional<DecodedFrame>, Refusal> finish(FramePtr frame) {
    const std::int64_t pts =
        frame->best_effort_timestamp == AV_NOPTS_VALUE ? next_pts_us : frame->best_effort_timestamp;
    const std::int64_t duration = frame->duration > 0 ? frame->duration : nominal_duration_us;
    next_pts_us = end_of(pts, duration);
    if (pts != kNoPts) {
      delivered_us = pts;
      trim_gop();
    }
    ReadyEvent ready;
    if (hw.stream && frame->hw_frames_ctx != nullptr) {
      auto recorded = hw.stream->record();
      if (!recorded) return std::unexpected(recorded.error());
      ready = std::move(*recorded);
    }
    const std::int64_t file_us = opened.telecined() ? frame->pts : AV_NOPTS_VALUE;
    // After the deinterlacing: an edge of two lines would swap the fields of the chroma.
    ask_crop(*frame, opened.crop, opened.parameters->av());
    bool fallback_used = false;
    auto decoded = to_decoded_frame(std::move(frame), pts, duration, std::move(ready), full_host_formats,
                                    host_422, last_color ? &*last_color : nullptr, &fallback_used);
    if (!decoded) return std::unexpected(std::move(decoded.error()));
    decoded->file_us = file_us;
    if (fallback_used) {
      if (!color_fallback_logged)
        log->warn("frame colour tag outside the vocabulary: the previous colour stays");
      color_fallback_logged = true;
    } else {
      last_color = decoded->color;
    }
    return decoded;
  }

  // The packets to replay, then the end of stream; stopped by EAGAIN, resumed at the next receive().
  std::expected<void, Refusal> resend() {
    while (!replay.empty()) {
      const int err = avcodec_send_packet(codec.get(), replay.front().av.get());
      if (err == AVERROR(EAGAIN)) return {};
      if (err == AVERROR_INVALIDDATA) {
        data_error("replayed packet");
      } else if (err < 0) {
        return refuse_av(RefusalCode::DecodeFailed, "replayed packet", err);
      }
      replay.pop_front();
    }
    if (end_pending) {
      end_pending = false;
      const int err = avcodec_send_packet(codec.get(), nullptr);
      if (err < 0 && err != AVERROR_EOF) return refuse_av(RefusalCode::DecodeFailed, "end of stream", err);
    }
    return {};
  }

  // --- Opening the codec ---

  std::expected<void, Refusal> open_codec(const AVCodec& decoder, const TrackInfo& track, int threads,
                                          const std::string& resize = {}) {
    CodecContextPtr ctx(avcodec_alloc_context3(&decoder));
    if (!ctx) return refuse(RefusalCode::DecoderUnavailable, "codec context: out of memory");
    if (const int err = avcodec_parameters_to_context(ctx.get(), &track.parameters->av()); err < 0) {
      return refuse_av(RefusalCode::DecoderUnavailable, "track parameters", err);
    }
    ctx->pkt_timebase = kMicroseconds;  // Demuxer returns packets in microseconds
    ctx->opaque = this;
    ctx->get_format = &State::get_format;
    // hwaccels gain nothing from frame threads; software does.
    ctx->thread_count = hw.device ? 1 : software_threads(threads);
    if (hw.device) ctx->hw_device_ctx = av_buffer_ref(hw.device.get());
    if (direct) ctx->hwaccel_flags |= AV_HWACCEL_FLAG_UNSAFE_OUTPUT;
    // The stream's cropping to the pixel: by default FFmpeg rounds the left side to its memory alignment.
    ctx->flags |= AV_CODEC_FLAG_UNALIGNED;
    // AV1 only: the H.274 grain of H.264 and HEVC has no resynthesis on screen, it would disappear.
    if (grain_split && ctx->codec_id == AV_CODEC_ID_AV1)
      ctx->export_side_data |= AV_CODEC_EXPORT_DATA_FILM_GRAIN;
    AVDictionary* settings = nullptr;
    (void)av_dict_set(&settings, "codec_whitelist", av::kAllowedDecoders, 0);  // input_whitelist.h
    if (!resize.empty()) (void)av_dict_set(&settings, "resize", resize.c_str(), 0);
    const int err = avcodec_open2(ctx.get(), &decoder, &settings);
    av_dict_free(&settings);
    if (err < 0)
      return refuse_av(RefusalCode::DecoderUnavailable, std::format("{}: avcodec_open2", name(api)), err);
    codec = std::move(ctx);
    return {};
  }

  std::expected<void, Refusal> try_attempt(HwApi attempt, const TrackInfo& track,
                                           const DecoderOptions& options) {
    const AVCodecID id = track.parameters->av().codec_id;
    api = attempt;
    hw = HwDevice{};
    direct = false;
    // One more surface for the image timed() holds until the next one.
    extra_hw_frames = options.extra_hw_frames + 1;
    safe_extra_hw_frames = extra_hw_frames;
    if (attempt == HwApi::Software) {
      const AVCodec* decoder = avcodec_find_decoder(id);
      if (decoder == nullptr) {
        return refuse(RefusalCode::DecoderUnavailable, std::format("no {} decoder", avcodec_get_name(id)));
      }
      // The image reduced by NVDEC, otherwise the ordinary software decoder.
      if (!options.cuvid_resize.empty() && !track.reducible()) {
        log->info("track {}: full-size software decoding",
                  track.in_fields() ? "in fields" : "with hidden edges");
      } else if (!options.cuvid_resize.empty()) {
        if (const AVCodec* reduced = cuvid_decoder(id); reduced == nullptr) {
          log->info("no NVDEC decoder of {} in FFmpeg: full-size software decoding", avcodec_get_name(id));
        } else if (auto opened_reduced = open_codec(*reduced, track, 1, options.cuvid_resize);
                   !opened_reduced) {
          log->info("{} refused ({}): full-size software decoding", reduced->name,
                    opened_reduced.error().detail);
        } else {
          log->info("{}: frames reduced to {}", reduced->name, options.cuvid_resize);
          return {};
        }
      }
      return open_codec(*decoder, track, options.threads);
    }
    auto device = open_hw_device(id, attempt, options);
    if (!device) return std::unexpected(device.error());
    hw = std::move(*device);
    if (attempt == HwApi::Vulkan) {
      if (auto queue = vulkan_decode_queue(*hw.device, id); !queue) return std::unexpected(queue.error());
    }
    if (attempt == HwApi::Cuda && options.direct_surfaces > 0) {
      const std::int64_t pixels = std::int64_t{track.width} * track.height;
      direct = pixels <= kMaxDirectSurfacePixels;
      if (direct) {
        // The downstream holds direct_surfaces of them and timed() one more (held): without this +1, the
        // extra surface would not map and the image would be lost.
        extra_hw_frames = std::max(extra_hw_frames, std::min(options.direct_surfaces + 1, kMaxExtraHwFrames));
      } else {
        log->info("NVDEC: safety copy kept, {}x{} beyond 1440p", track.width, track.height);
      }
    }
    return open_codec(*hw.codec, track, options.threads);
  }
};

// --- Opening ---

namespace {

std::expected<void, Refusal> check_options(const TrackInfo& track, const DecoderOptions& options) {
  if (track.kind != TrackKind::Video || !track.parameters) {
    return refuse(RefusalCode::TrackUnavailable, std::format("track {}: not a video track", track.index));
  }
  if (options.attempts.empty()) return refuse(RefusalCode::FieldOutOfRange, "DecoderOptions.attempts empty");
  for (auto it = options.attempts.begin(); it != options.attempts.end(); ++it) {
    if (std::find(it + 1, options.attempts.end(), *it) != options.attempts.end()) {
      return refuse(RefusalCode::FieldOutOfRange,
                    std::format("DecoderOptions.attempts: {} twice", name(*it)));
    }
  }
  if (options.extra_hw_frames < 0 || options.extra_hw_frames > kMaxExtraHwFrames) {
    return refuse(RefusalCode::FieldOutOfRange,
                  std::format("DecoderOptions.extra_hw_frames = {}", options.extra_hw_frames));
  }
  if (options.direct_surfaces < 0 || options.direct_surfaces > kMaxExtraHwFrames) {
    return refuse(RefusalCode::FieldOutOfRange,
                  std::format("DecoderOptions.direct_surfaces = {}", options.direct_surfaces));
  }
  if (options.threads < 0 || options.threads > kMaxDecoderThreads) {
    return refuse(RefusalCode::FieldOutOfRange, std::format("DecoderOptions.threads = {}", options.threads));
  }
  return {};
}

}  // namespace

VideoDecoder::VideoDecoder(std::unique_ptr<State> state) : state_(std::move(state)) {}
VideoDecoder::VideoDecoder(VideoDecoder&&) noexcept = default;
VideoDecoder& VideoDecoder::operator=(VideoDecoder&&) noexcept = default;
VideoDecoder::~VideoDecoder() = default;

std::expected<VideoDecoder, Refusal> VideoDecoder::open(const TrackInfo& track,
                                                        const DecoderOptions& options) {
  if (auto valid = check_options(track, options); !valid) return std::unexpected(valid.error());
  auto state = std::make_unique<State>();
  state->opened = track;
  state->requested_threads = options.threads;
  state->software_allowed = std::ranges::contains(options.attempts, HwApi::Software);
  state->download = options.download;
  state->full_host_formats = options.full_host_formats;
  state->host_422 = options.host_422;
  state->grain_split = options.grain_split;
  state->pulldown = PulldownClock(track);
  state->deinterlacer = Deinterlacer(field_mode_of(track));
  if (track.frame_rate.num > 0 && track.frame_rate.den > 0) {
    state->nominal_duration_us = av_rescale(1'000'000, track.frame_rate.den, track.frame_rate.num);
  }
  // H.264 High 4:2:2 and 4:4:4: no video block in GPU memory gives an image the chain reads there; the
  // hardware attempts, which would open then back off, are skipped when software is allowed. High 10 (Hi10P,
  // old fansubs) is tried: NVDEC decodes it from the RTX 50 on, and a block that cannot refuses it in
  // get_format, where software takes over with the packets replayed.
  const AVCodecParameters& av = track.parameters->av();
  constexpr int kProfileMask = 0xFF;  // without the Intra and Constraint bits
  const int h264_profile = av.profile == AV_PROFILE_UNKNOWN ? 0 : av.profile & kProfileMask;
  const bool hardware_hopeless =
      state->software_allowed && av.codec_id == AV_CODEC_ID_H264 &&
      (h264_profile == AV_PROFILE_H264_HIGH_422 || h264_profile == AV_PROFILE_H264_HIGH_444_PREDICTIVE);
  // An interlaced track is decoded in software, where bwdif deinterlaces it before SPAN.
  const bool interlaced =
      state->software_allowed && av.field_order != AV_FIELD_UNKNOWN && av.field_order != AV_FIELD_PROGRESSIVE;
  // NVDEC and Vulkan Video would return full or 4:2:2 chroma in GPU memory, which neither ingestion takes
  // there. D3D11VA and VA-API copy to host memory, where the image is converted: they stay.
  const bool chroma_beyond = chroma_beyond_420(av);
  // Nor would they hide the top or the left edge of an image in GPU memory.
  const bool device_hopeless = state->software_allowed && (chroma_beyond || track.crop.needs_host());
  for (const HwApi attempt : options.attempts) {
    if ((hardware_hopeless || interlaced) && attempt != HwApi::Software) {
      state->log->info("track {}: {} skipped, {}", track.index, name(attempt),
                       interlaced ? "interlaced track" : "no hardware decoder for this H.264 profile");
      continue;
    }
    if (device_hopeless &&
        (attempt == HwApi::Cuda || (attempt == HwApi::Vulkan && is_vulkan_video_codec(av.codec_id)))) {
      state->log->info("track {}: {} skipped, {} (software decoding)", track.index, name(attempt),
                       chroma_beyond ? "chroma beyond 4:2:0" : "the file hides the top or the left edge");
      continue;
    }
    auto opened = state->try_attempt(attempt, track, options);
    if (opened) {
      state->log->info("track {}: {} decoded by {}", track.index, track.codec, name(attempt));
      if (state->direct) {
        state->log->info("NVDEC: surfaces rendered without a copy, {} frames held at most",
                         options.direct_surfaces);
      }
      return VideoDecoder(std::move(state));
    }
    state->log->info("track {}: {} set aside: {}", track.index, name(attempt), opened.error().detail);
    state->rejected.push_back({attempt, opened.error()});
    state->hw = HwDevice{};
  }
  std::string detail = std::format("track {} ({})", track.index, track.codec);
  for (const Attempt& attempt : state->rejected) detail += std::format(" ; {}", attempt.why.detail);
  return refuse(RefusalCode::DecoderUnavailable, std::move(detail));
}

// --- Decoding ---

HwApi VideoDecoder::api() const {
  return state_->api;
}
int VideoDecoder::threads() const {
  return state_->codec ? state_->codec->thread_count : 0;
}
std::span<const Attempt> VideoDecoder::rejected() const {
  return state_->rejected;
}
int VideoDecoder::data_errors() const {
  return state_->data_errors;
}
bool VideoDecoder::direct_surfaces() const {
  return state_->direct && state_->api == HwApi::Cuda;
}
int VideoDecoder::hw_surfaces() const {
  const AVBufferRef* frames = state_->codec->hw_frames_ctx;
  if (frames == nullptr) return 0;
  return reinterpret_cast<const AVHWFramesContext*>(frames->data)->initial_pool_size;
}
bool VideoDecoder::drained() const {
  return state_->drained;
}

// avcodec_send_packet takes the packet even when it returns AVERROR_INVALIDDATA: the error can come from a
// previous image, decoded during the send.
std::expected<void, Refusal> VideoDecoder::send(const Packet& packet) {
  State& s = *state_;
  if (s.pending) return refuse(RefusalCode::DecodeFailed, "previous packet still pending");
  if (!packet.av) return refuse(RefusalCode::DecodeFailed, "packet without data");
  if (s.wait_key) {  // reopened mid-stream, we start again from a keyframe
    if ((packet.av->flags & AV_PKT_FLAG_KEY) == 0) return {};
    s.wait_key = false;
  }
  if (!s.replay.empty()) {  // behind the replayed packets
    s.replay.push_back(packet);
    return {};
  }
  const int err = s.submit(packet);
  if (s.reopen) {
    // Packet received: it is in the replay; refused by EAGAIN, it goes after the others.
    if (err == AVERROR(EAGAIN)) s.pending = packet;
    if (s.reopen_software() || err == AVERROR(EAGAIN)) return {};
  }
  if (err == AVERROR(EAGAIN)) {
    s.pending = packet;
  } else if (err == AVERROR_INVALIDDATA) {
    s.data_error(std::format("sending the packet at {} µs", packet.pts_us));
  } else if (err < 0 && s.recover(err, "sending a packet")) {
    return {};
  } else if (err < 0) {
    return refuse_av(RefusalCode::DecodeFailed, std::format("sending the packet at {} µs", packet.pts_us),
                     err);
  }
  return {};
}

std::expected<void, Refusal> VideoDecoder::send_end() {
  State& s = *state_;
  s.ended = true;
  if (!s.replay.empty()) {
    s.end_pending = true;
    return {};
  }
  const int err = avcodec_send_packet(s.codec.get(), nullptr);
  if (s.reopen && s.reopen_software()) return {};
  if (err < 0 && err != AVERROR_EOF) return refuse_av(RefusalCode::DecodeFailed, "end of stream", err);
  return {};
}

// Without an image, the caller sends the next packet: not while the one refused by EAGAIN still waits. The
// codec gives several images back in a row after a closed GOP (HEVC) or with frame threads (AV1), and an
// image before a seek's target gives nothing to the caller: the codec is asked again until it takes that
// packet. A starved codec has just emptied its own packet: it has room, so the packet is sent once more.
std::expected<std::optional<DecodedFrame>, Refusal> VideoDecoder::receive() {
  State& s = *state_;
  for (bool starved = false;;) {
    auto out = s.next_image();
    if (!out || *out || !s.pending || s.drained || (starved && s.starved)) return out;
    starved = s.starved;
  }
}

// The packet refused by EAGAIN, sent again. False when the decoder has just switched to software: nothing to
// receive before the replay.
std::expected<bool, Refusal> VideoDecoder::State::resubmit() {
  if (!pending) return true;
  const int err = submit(*pending);
  if (reopen) {
    if (err != AVERROR(EAGAIN)) pending.reset();  // received: already in sent
    if (reopen_software()) return false;
  }
  if (err == AVERROR_INVALIDDATA) data_error("sending a pending packet");
  if (err >= 0 || err == AVERROR_INVALIDDATA) pending.reset();
  if (err < 0 && err != AVERROR(EAGAIN) && err != AVERROR_INVALIDDATA) {
    if (recover(err, "sending a pending packet")) return false;
    return refuse_av(RefusalCode::DecodeFailed, "sending a pending packet", err);
  }
  return true;
}

// End of stream in the codec: the images still held here, one per call, then drained.
std::expected<std::optional<DecodedFrame>, Refusal> VideoDecoder::State::last_images() {
  if (held) return deliver(std::move(held));  // the last one, at the average period
  if (deinterlacer.active() && !deinterlace_flushed) {
    deinterlace_flushed = true;
    if (auto flushed = deinterlacer.flush(); !flushed) return std::unexpected(flushed.error());
    if (auto last_frame = deinterlacer.pull(); !last_frame) {
      return std::unexpected(last_frame.error());
    } else if (*last_frame) {
      return finish(std::move(*last_frame));
    }
  }
  if (last_skipped) return deliver(std::move(last_skipped));
  drained = true;
  return std::nullopt;
}

std::expected<std::optional<DecodedFrame>, Refusal> VideoDecoder::State::next_image() {
  State& s = *this;
  s.starved = false;
  if (auto resent = s.resend(); !resent) return std::unexpected(resent.error());
  if (s.pending && s.replay.empty()) {
    const auto taken = s.resubmit();
    if (!taken) return std::unexpected(taken.error());
    if (!*taken) return std::nullopt;
  }
  // An image held by bwdif (the end of stream, or an image ahead) comes out before another is decoded.
  if (auto ready = s.deinterlacer.pull(); !ready) {
    return std::unexpected(ready.error());
  } else if (*ready) {
    return s.finish(std::move(*ready));
  }
  FramePtr frame(av_frame_alloc());
  if (!frame) return refuse(RefusalCode::DecodeFailed, "frame: out of memory");
  // With frame threads, a damaged image's error comes out here, once per image: each new call advances by one
  // image, at most one per thread in flight.
  int err = s.injected(avcodec_receive_frame(s.codec.get(), frame.get()), *frame);
  for (int errors = 0; err == AVERROR_INVALIDDATA && errors < kMaxDecoderThreads; ++errors) {
    s.data_error("receiving a frame");
    err = avcodec_receive_frame(s.codec.get(), frame.get());
  }
  // The switched context's possible image will come out again from the replay.
  if (s.reopen && s.reopen_software()) return std::nullopt;
  if (err == AVERROR(EAGAIN)) {
    s.starved = true;
    return std::nullopt;
  }
  if (err == AVERROR_EOF) return s.last_images();
  if (err < 0 && s.recover(err, "receiving a frame")) return std::nullopt;
  if (err < 0) return refuse_av(RefusalCode::DecodeFailed, "receiving a frame", err);
  s.note_host_frame(*frame);
  if (s.leave_hardware_for(*frame)) return std::nullopt;
  if (!s.output) s.first_image();

  s.complete_color(*frame);
  s.pulldown.time(*frame);
  if (s.skipped(frame)) return std::nullopt;
  s.release_covering(*frame);
  return s.timed(std::move(frame));
}

// The container's colour, for what the stream leaves out: FFmpeg's HEVC decoder clears it from its context
// when the SPS has none, while the screen follows it.
void VideoDecoder::State::complete_color(AVFrame& frame) const {
  if (!opened.parameters) return;
  const AVCodecParameters& tagged = opened.parameters->av();
  if (frame.colorspace == AVCOL_SPC_UNSPECIFIED) frame.colorspace = tagged.color_space;
  if (frame.color_primaries == AVCOL_PRI_UNSPECIFIED) frame.color_primaries = tagged.color_primaries;
  if (frame.color_trc == AVCOL_TRC_UNSPECIFIED) frame.color_trc = tagged.color_trc;
  if (frame.color_range == AVCOL_RANGE_UNSPECIFIED) frame.color_range = tagged.color_range;
}

// --- Timestamp and output of an image ---

// The image comes out when the next one arrives, with the difference of their pts as duration.
std::expected<std::optional<DecodedFrame>, Refusal> VideoDecoder::State::timed(FramePtr frame) {
  FramePtr previous = std::exchange(held, std::move(frame));
  if (!previous) return std::nullopt;
  const std::int64_t from = previous->best_effort_timestamp;
  const std::int64_t to = held->best_effort_timestamp;
  const bool known = from != AV_NOPTS_VALUE && to != AV_NOPTS_VALUE && to > from;
  if (known && (from >= 0 || to <= std::numeric_limits<std::int64_t>::max() + from))
    previous->duration = to - from;
  return deliver(std::move(previous));
}

// An image before skip_before's target: its timestamp is set now (the gap after it is filled from it), and it
// stays the last dropped one, the previous one then being passed for good. The packet's duration is the
// container's average period, wrong at a variable rate; an image is therefore only dropped when the next one,
// with a pts before the target too, proves it does not cover the target (see release_covering).
bool VideoDecoder::State::skipped(FramePtr& frame) {
  if (already_shown(*frame)) return true;
  if (!skip_before || deinterlacer.active() || (frame->flags & AV_FRAME_FLAG_INTERLACED) != 0) return false;
  if (held) return false;  // interlaced, about to make the deinterlacer active
  const std::int64_t pts =
      frame->best_effort_timestamp == AV_NOPTS_VALUE ? next_pts_us : frame->best_effort_timestamp;
  if (pts == kNoPts || pts >= *skip_before) return false;
  const std::int64_t duration = frame->duration > 0 ? frame->duration : nominal_duration_us;
  frame->best_effort_timestamp = pts;
  next_pts_us = end_of(pts, std::max<std::int64_t>(duration, 1));
  last_skipped = std::move(frame);
  return true;
}

// The replay from the keyframe goes back over images already shown, which do not come out again.
bool VideoDecoder::State::already_shown(const AVFrame& frame) {
  if (!catching_up) return false;
  const std::int64_t at = frame.best_effort_timestamp;
  if (at != AV_NOPTS_VALUE && delivered_us != kNoPts && at <= delivered_us) return true;
  catching_up = false;
  return false;
}

// The first image at or after the target arrives. The last dropped one covers it when this one is strictly
// after the target: it comes out first, with the difference of their pts as duration (timed()). Otherwise it
// is dropped.
void VideoDecoder::State::release_covering(const AVFrame& next) {
  FramePtr previous = std::move(last_skipped);
  if (!previous || held || !skip_before) return;
  const std::int64_t pts =
      next.best_effort_timestamp == AV_NOPTS_VALUE ? next_pts_us : next.best_effort_timestamp;
  if (pts != kNoPts && pts > *skip_before) held = std::move(previous);
}

// The copy into host memory, deinterlacing, then the timestamp.
std::expected<std::optional<DecodedFrame>, Refusal> VideoDecoder::State::deliver(FramePtr frame) {
  State& s = *this;
  // The images of a shared device stay on the GPU: their owner reads them in place.
  if (s.download && !s.hw.shared && frame->hw_frames_ctx != nullptr) {
    FramePtr host(av_frame_alloc());
    if (!host) return refuse(RefusalCode::DecodeFailed, "frame: out of memory");
    if (const int copied = av_hwframe_transfer_data(host.get(), frame.get(), 0); copied < 0) {
      // The same driver failure as on sending or receiving: software takes over from the last keyframe.
      if (s.recover(copied, "copying the hardware frame to host memory")) return std::nullopt;
      return refuse_av(RefusalCode::DecodeFailed, "copying the hardware frame to host memory", copied);
    }
    if (const int props = av_frame_copy_props(host.get(), frame.get()); props < 0)
      return refuse_av(RefusalCode::DecodeFailed, "properties of the copied frame", props);
    frame = std::move(host);
  }
  // An interlaced image in host memory goes through bwdif, with one image of delay.
  if (frame->hw_frames_ctx == nullptr &&
      (s.deinterlacer.active() || (frame->flags & AV_FRAME_FLAG_INTERLACED) != 0)) {
    if (!s.deinterlacer.active()) {
      s.log->info("interlaced frames: {}", s.opened.soft_telecine ? "telecine or true video, by their fields"
                                           : s.opened.inverse_telecine
                                               ? "inverse telecine (fieldmatch, decimate)"
                                           : s.opened.field_match ? "same-instant fields (fieldmatch, bwdif)"
                                                                  : "bwdif deinterlacing");
      warn_if_reduced(*frame, field_mode_of(s.opened), *s.log);
    }
    if (auto pushed = s.deinterlacer.push(std::move(frame)); !pushed) return std::unexpected(pushed.error());
    auto out = s.deinterlacer.pull();
    if (!out) return std::unexpected(out.error());
    if (!*out) return std::nullopt;
    frame = std::move(*out);
  }
  return s.finish(std::move(frame));
}

// --- Seek ---

void VideoDecoder::skip_before(std::optional<std::int64_t> target_us) {
  state_->skip_before = target_us;
  if (!target_us) state_->last_skipped.reset();
}

std::expected<void, Refusal> VideoDecoder::fail_as_hardware(HwApi api, int after_frames, int error) {
  State& s = *state_;
  // Frame threads would still read the hardware device in get_format while the switch takes it away.
  if (auto single = s.open_codec(*s.codec->codec, s.opened, 1); !single) return single;
  s.api = api;
  s.posing_as_hardware = true;
  s.fault_after = after_frames;
  s.fault_error = error;
  return {};
}

void VideoDecoder::flush() {
  State& s = *state_;
  s.skip_before.reset();
  s.last_skipped.reset();
  s.held.reset();
  avcodec_flush_buffers(s.codec.get());
  // On one thread (all hardware decoding), FFmpeg's HEVC decoder keeps its queue of ready images through the
  // flush: they belong to the old position. Reading them sets the pts correction again, hence the second
  // flush.
  if (FramePtr stale(av_frame_alloc()); stale && avcodec_receive_frame(s.codec.get(), stale.get()) == 0) {
    while (avcodec_receive_frame(s.codec.get(), stale.get()) == 0) {
    }
    avcodec_flush_buffers(s.codec.get());
  }
  s.pending.reset();
  s.replay.clear();
  s.sent.clear();
  s.end_pending = false;
  s.ended = false;
  s.drained = false;
  s.next_pts_us = kNoPts;
  s.pulldown.jump();
  s.deinterlacer.reset();
  s.deinterlace_flushed = false;
  s.reset_gop(false);
  s.catching_up = false;
  s.delivered_us = kNoPts;
  // A seek restarts from an access point the demuxer chose: the wait for a key packet after a mid-stream
  // software fallback no longer applies (a stream with progressive intra refresh has no packet marked key).
  s.wait_key = false;
}

}  // namespace kirari::media
