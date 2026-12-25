// Writing an export (export_writer.h): the thread that encodes the images handed to it, fills the fixed rate
// and passes the packets to the mux.
#include "export/export_writer.h"

#include <algorithm>
#include <cstdlib>
#include <format>
#include <limits>
#include <utility>

extern "C" {
#include <libavutil/common.h>
#include <libavutil/mathematics.h>
}

#include "core/log.h"
#include "core/thread.h"
#include "core/utf8_path.h"
#include "export/av_handles.h"
#include "export/muxer.h"
#include "export/video_encoder.h"

namespace kirari::exporter {

// --- Fixed frame rate ---

std::int64_t repeats_between(std::int64_t previous_us, std::int64_t next_us, int fps_num, int fps_den) {
  if (fps_num <= 0 || fps_den <= 0 || next_us <= previous_us || previous_us == kNoPts) return 0;
  const std::int64_t gap = av_sat_sub64(next_us, previous_us);
  if (gap == std::numeric_limits<std::int64_t>::max()) return 0;
  const std::int64_t periods = av_rescale(gap, fps_num, 1'000'000LL * fps_den);
  return periods > 1 && periods <= kMaxRepeatRun + 1 ? periods - 1 : 0;
}

RateGrid::RateGrid(int fps_num, int fps_den) {
  if (fps_num <= 0 || fps_den <= 0) return;
  timescale_ = video_timescale(fps_num, fps_den);
  if (timescale_ <= 0) return;
  period_ = av_rescale(timescale_, fps_den, fps_num);
  tolerance_us_ = std::min(kGridToleranceUs, av_rescale(1'000'000, fps_den, fps_num) / 4);
}

std::int64_t RateGrid::place(std::int64_t pts_us) {
  // Out of any video's range: the steps would overflow.
  constexpr std::int64_t kFarthestUs = std::numeric_limits<std::int64_t>::max() / 4;
  if (period_ <= 0 || pts_us == kNoPts || pts_us > kFarthestUs || pts_us < -kFarthestUs) return pts_us;
  const auto to_us = [&](std::int64_t steps) { return av_rescale(steps, 1'000'000, timescale_); };
  const std::int64_t at = av_rescale(pts_us, timescale_, 1'000'000);
  const std::int64_t placed = to_us(origin_ + av_rescale(at - origin_, 1, period_) * period_);
  if (std::abs(placed - pts_us) <= tolerance_us_) return placed;
  origin_ = at;
  return to_us(at);
}

// --- Thread state and images ---

struct ExportWriter::State {
  Muxer muxer;
  std::unique_ptr<FrameEncoder> encoder;
  AvColor color;
  int width = 0;
  int height = 0;
  int fps_num = 0;
  int fps_den = 1;
  bool constant_rate = true;
  RateGrid grid;  // fixed rate
  std::int64_t last_pts = 0;
  bool any = false;  // an image already encoded: last_pts is valid
  // Images received at an instant already past, shifted right after the previous one: a duplicate instant
  // upstream (rate), reported in the log rather than hidden.
  std::int64_t shifted = 0;
  FramePtr last;  // fixed rate: the last encoded image, to repeat
};

namespace {

// A Picture's memory as seen by FFmpeg: release called when the last reference goes.
void release_picture(void* opaque, std::uint8_t* /*data*/) {
  auto* release = static_cast<std::function<void()>*>(opaque);
  if (*release) (*release)();
  delete release;  // NOLINT(cppcoreguidelines-owning-memory): returned by av_buffer_create
}

// The FFmpeg image reads the Picture's host memory; release goes with its last reference.
std::expected<void, Refusal> bind_picture(AVFrame& frame, Picture& picture, const ExportWriter::State& s) {
  frame.format = pixel_format(s.encoder->layout());
  frame.width = s.width;
  frame.height = s.height;
  auto* release = new std::function<void()>(std::move(picture.release));  // NOLINT: to FFmpeg
  frame.buf[0] =
      av_buffer_create(picture.planes[0], picture.bytes, release_picture, release, AV_BUFFER_FLAG_READONLY);
  if (frame.buf[0] == nullptr) {
    release_picture(release, nullptr);
    return std::unexpected(Refusal{RefusalCode::EncodeFailed, "frame: memory"});
  }
  for (std::size_t p = 0; p < picture.planes.size(); ++p) {
    frame.data[p] = picture.planes[p];
    frame.linesize[p] = picture.pitches[p];
  }
  return {};
}

// The image's instant on the file's timeline, which starts at 0 for the video and the copied tracks alike
// (Muxer: the source's start removed).
// At a fixed rate, on the grid (RateGrid).
std::expected<std::int64_t, Refusal> picture_pts(ExportWriter::State& s, std::int64_t pts,
                                                 spdlog::logger& log) {
  if (pts == kNoPts) return refuse(RefusalCode::EncodeFailed, "frame: invalid presentation timestamp");
  if (s.constant_rate) pts = s.grid.place(pts);
  if (!s.any || pts > s.last_pts) return pts;
  if (s.last_pts == std::numeric_limits<std::int64_t>::max())
    return refuse(RefusalCode::EncodeFailed, "frame: no step left after the last timestamp");
  if (s.shifted++ == 0)
    log.warn("frame at {} µs, not after the previous one ({} µs): moved to {} µs", pts, s.last_pts,
             s.last_pts + 1);
  return s.last_pts + 1;
}

// Fixed rate: the last encoded image, repeated in equal parts up to next_pts, which puts them on the grid
// both ends are on. Returns how many repetitions were encoded.
std::expected<std::int64_t, Refusal> repeat_last(ExportWriter::State& s, std::int64_t next_pts,
                                                 const std::stop_token& stop,
                                                 const FrameEncoder::PacketSink& sink) {
  if (!s.last) return 0;
  const std::int64_t repeats = repeats_between(s.last_pts, next_pts, s.fps_num, s.fps_den);
  const std::int64_t from = s.last_pts;
  const std::int64_t gap = next_pts - from;
  std::int64_t done = 0;
  for (std::int64_t k = 1; k <= repeats && !stop.stop_requested(); ++k) {
    FramePtr copy(av_frame_clone(s.last.get()));  // one more reference on the same memory
    if (!copy) return std::unexpected(Refusal{RefusalCode::EncodeFailed, "frame: memory"});
    copy->pts = from + av_rescale(gap, k, repeats + 1);
    copy->duration = gap / (repeats + 1);
    s.last_pts = copy->pts;
    if (auto encoded = s.encoder->encode(copy.get(), sink); !encoded) return std::unexpected(encoded.error());
    ++done;
  }
  return done;
}

}  // namespace

// --- Opening ---

std::expected<std::unique_ptr<ExportWriter>, Refusal> ExportWriter::open(const WriterConfig& config) {
  auto muxer = Muxer::open(config.source, config.output, config.source_video, config.copies);
  if (!muxer) return std::unexpected(std::move(muxer.error()));
  auto encoder = VideoEncoder::open(EncoderSetup{
      .width = config.width,
      .height = config.height,
      .fps_num = config.fps_num,
      .fps_den = config.fps_den,
      .sample_aspect = {config.sar_num, config.sar_den},
      .color = config.color,
      .codec = config.codec,
      .quality = config.quality,
      .vendor = config.vendor,
      .cuda_ordinal = config.cuda_ordinal,
      .vulkan_device = config.vulkan_device,
      .held_frames =
          static_cast<int>(config.caller_frames + config.queue_depth + (config.constant_rate ? 1U : 0U))});
  if (!encoder) return std::unexpected(std::move(encoder.error()));
  return start(config, std::move(*muxer), std::make_unique<VideoEncoder>(std::move(*encoder)));
}

std::expected<std::unique_ptr<ExportWriter>, Refusal> ExportWriter::open(
    const WriterConfig& config, std::unique_ptr<FrameEncoder> encoder) {
  auto muxer = Muxer::open(config.source, config.output, config.source_video, config.copies);
  if (!muxer) return std::unexpected(std::move(muxer.error()));
  return start(config, std::move(*muxer), std::move(encoder));
}

std::expected<std::unique_ptr<ExportWriter>, Refusal> ExportWriter::start(
    const WriterConfig& config, Muxer&& muxer, std::unique_ptr<FrameEncoder> encoder) {
  if (auto begun = muxer.begin(encoder->context()); !begun) return std::unexpected(std::move(begun.error()));
  std::unique_ptr<ExportWriter> writer(new ExportWriter());
  writer->layout_ = encoder->layout();
  writer->upload_ = encoder->upload();
  writer->color_ = config.color;
  writer->encoder_ = std::format("{} · {}", label(config.codec), encoder->label());
  if (config.sar_num > 0 && config.sar_den > 0)
    writer->pixel_shape_ = static_cast<double>(config.sar_num) / config.sar_den;
  writer->output_ = config.output;
  writer->queue_depth_ = std::max<std::size_t>(config.queue_depth, 1);
  writer->state_ = std::make_unique<State>(State{.muxer = std::move(muxer),
                                                 .encoder = std::move(encoder),
                                                 .color = av_color(config.color),
                                                 .width = config.width,
                                                 .height = config.height,
                                                 .fps_num = config.fps_num,
                                                 .fps_den = config.fps_den,
                                                 .constant_rate = config.constant_rate,
                                                 .grid = RateGrid(config.fps_num, config.fps_den)});
  ExportWriter* self = writer.get();
  auto thread =
      start_thread("export", ThreadReport([self](const Refusal& refusal) {
                     const std::scoped_lock lock(self->mutex_);
                     if (!self->failure_) self->failure_ = refusal;
                     self->done_ = true;
                     self->wake_.notify_all();
                   }),
                   [self](const std::stop_token& stop, const ThreadReport& /*report*/) { self->run(stop); });
  if (!thread) return std::unexpected(std::move(thread.error()));
  writer->thread_ = std::move(*thread);
  return writer;
}

// --- Caller side ---

void OwnedFrameFree::operator()(AVFrame* frame) const noexcept {
  av_frame_free(&frame);
}

ExportWriter::~ExportWriter() {
  if (thread_.joinable()) {
    thread_.request_stop();
    wake_.notify_all();
    thread_.join();
  }
  for (const Picture& picture : queue_) {
    if (picture.release) picture.release();
  }
  queue_.clear();
  state_.reset();  // the encoder returns its last images; an unfinished mux deletes the file
}

bool ExportWriter::try_push(Picture&& picture) {
  {
    const std::scoped_lock lock(mutex_);
    if (done_ || finishing_ || failure_ || queue_.size() >= queue_depth_) return false;
    queue_.push_back(std::move(picture));
  }
  wake_.notify_all();
  return true;
}

void ExportWriter::begin_finish() {
  const std::scoped_lock lock(mutex_);
  finishing_ = true;
  wake_.notify_all();
}

bool ExportWriter::done() const {
  const std::scoped_lock lock(mutex_);
  return done_;
}

std::expected<void, Refusal> ExportWriter::finish() {
  begin_finish();
  {
    std::unique_lock lock(mutex_);
    wake_.wait(lock, [this] { return done_; });
  }
  if (thread_.joinable()) thread_.join();
  const std::scoped_lock lock(mutex_);
  if (failure_) return std::unexpected(*failure_);
  return {};
}

const std::vector<std::string>& ExportWriter::left_out() const {
  return state_->muxer.left_out();
}

bool ExportWriter::abandon() {
  if (thread_.joinable()) {
    thread_.request_stop();
    wake_.notify_all();
    thread_.join();
  }
  const std::scoped_lock lock(mutex_);
  return placed_;
}

std::string ExportWriter::warning() const {
  const std::scoped_lock lock(mutex_);
  return warning_;
}

std::optional<Refusal> ExportWriter::failure() const {
  const std::scoped_lock lock(mutex_);
  return failure_;
}

AVBufferRef* ExportWriter::vulkan_frames() const {
  const FrameEncoder& encoder = *state_->encoder;
  if (encoder.upload() != Upload::Vulkan || !encoder.shared_device()) return nullptr;
  return encoder.frames_context();
}

AVBufferRef* ExportWriter::cuda_frames() const {
  const FrameEncoder& encoder = *state_->encoder;
  return encoder.upload() == Upload::Cuda ? encoder.frames_context() : nullptr;
}

WriterProgress ExportWriter::progress() const {
  return WriterProgress{.frames = frames_.load(), .repeated = repeated_.load(), .bytes = bytes_.load()};
}

// --- Writing thread ---

void ExportWriter::run(const std::stop_token& stop) {
  State& s = *state_;
  const auto log = log_channel("export");
  const FrameEncoder::PacketSink sink = [&](AVPacket& packet) -> std::expected<void, Refusal> {
    // An encoder being flushed still holds a hundred images: a cancelled export does not wait for them.
    if (stop.stop_requested()) return refuse(RefusalCode::Cancelled, "export cancelled");
    auto written = s.muxer.write_video(packet, stop);
    bytes_.store(s.muxer.bytes());
    return written;
  };
  const auto fail = [&](Refusal refusal) {
    if (refusal.code == RefusalCode::Cancelled) return;  // the sink's own, given back by the encoder
    log->error("export stopped: {} {}", name(refusal.code), refusal.detail);
    const std::scoped_lock lock(mutex_);
    if (!failure_) failure_ = std::move(refusal);
    done_ = true;
    wake_.notify_all();
  };
  FramePtr frame(av_frame_alloc());
  if (!frame) return fail(Refusal{RefusalCode::EncodeFailed, "frame: memory"});
  while (true) {
    Picture picture;
    {
      std::unique_lock lock(mutex_);
      wake_.wait(lock, stop, [this] { return !queue_.empty() || finishing_; });
      if (stop.stop_requested()) return;  // abandon: the destructor returns the images and deletes the file
      if (queue_.empty()) break;          // finish(): everything is encoded
      picture = std::move(queue_.front());
      queue_.pop_front();
    }
    av_frame_unref(frame.get());
    if (picture.frame != nullptr) {
      // An image of the encoder, rendered on the GPU: taken as is, with its synchronization.
      av_frame_move_ref(frame.get(), picture.frame.get());
      picture.frame.reset();
    } else if (auto bound = bind_picture(*frame, picture, s); !bound) {
      return fail(std::move(bound.error()));
    }
    frame->color_primaries = s.color.primaries;
    frame->color_trc = s.color.transfer;
    frame->colorspace = s.color.matrix;
    frame->color_range = s.color.range;
    frame->chroma_location = s.color.siting;
    auto pts = picture_pts(s, picture.pts_us, *log);
    if (!pts) return fail(std::move(pts.error()));
    auto repeated = repeat_last(s, *pts, stop, sink);
    if (!repeated) return fail(std::move(repeated.error()));
    frames_.fetch_add(*repeated);
    repeated_.fetch_add(*repeated);
    if (stop.stop_requested()) return;
    s.last_pts = *pts;
    s.any = true;
    frame->pts = *pts;
    // An image's duration, so that the last one has one (without it, a final hold is lost): the output's
    // nominal period.
    if (s.fps_num > 0) frame->duration = av_rescale(1'000'000, s.fps_den, s.fps_num);
    if (s.constant_rate) {
      s.last.reset(av_frame_clone(frame.get()));
      if (!s.last) return fail(Refusal{RefusalCode::EncodeFailed, "frame: memory"});
    }
    auto encoded = s.encoder->encode(frame.get(), sink);
    av_frame_unref(frame.get());
    if (!encoded) return fail(std::move(encoded.error()));
    frames_.fetch_add(1);
  }
  s.last.reset();  // returned before the flush: the caller gets all its images back after finish()
  if (auto flushed = s.encoder->encode(nullptr, sink); !flushed) return fail(std::move(flushed.error()));
  // Cancelled during the flush: the destination is not touched (the destructor deletes the partial file).
  if (stop.stop_requested()) return;
  if (auto closed = s.muxer.finish(stop); !closed) return fail(std::move(closed.error()));
  bytes_.store(s.muxer.bytes());
  {
    const std::scoped_lock lock(mutex_);
    warning_ = s.muxer.copy_error();
  }
  log->info("export written: {} frames of which {} repeated, {} MB, {}", frames_.load(), repeated_.load(),
            bytes_.load() / 1'000'000, core::to_utf8(output_));
  if (s.shifted > 0) log->warn("{} frames received at an instant already past, moved", s.shifted);
  const std::scoped_lock lock(mutex_);
  placed_ = true;
  done_ = true;
  wake_.notify_all();
}

}  // namespace kirari::exporter
