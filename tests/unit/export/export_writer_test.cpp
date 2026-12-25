// Writing an export with a fake encoder that keeps N images before returning them, like NVENC with its
// lookahead: the conversion buffers read in place do not come back as long as the encoder holds them, and a
// handful of buffers (FrameExport's kBuffers) runs out; copied into the encoder's images, they come back as
// soon as the copy is done and the export advances whatever N is. Without a GPU: the mux writes real fake
// packets into an MKV.
#include "export/export_writer.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "../../support/scratch_dir.h"
#include "clip_writer.h"
#include "export/av_handles.h"
#include "export/partial_file.h"
#include "export/video_encoder.h"

namespace kirari::exporter {
namespace {

using namespace std::chrono_literals;

constexpr int kWidth = 64;
constexpr int kHeight = 48;
constexpr std::int64_t kFrameUs = 40'000;
// The conversion buffers (FrameExportSetup::buffers by default): read in place, that is all the encoder can
// hold before the export freezes.
constexpr std::size_t kBuffers = 7;

// An encoder that keeps the last `hold` images received (a reference on their memory, like NVENC reading in
// place) and returns one fake packet per image; flushed, it returns everything. Gate closed (close_gate), it
// stops at the start of each image until open_gate.
class HoldingEncoder : public FrameEncoder {
 public:
  explicit HoldingEncoder(std::size_t hold, AVRational rate = {25, 1})
      : hold_(hold), ctx_(avcodec_alloc_context3(nullptr)), packet_(av_packet_alloc()) {
    ctx_->codec_type = AVMEDIA_TYPE_VIDEO;
    ctx_->codec_id = AV_CODEC_ID_FFV1;
    ctx_->width = kWidth;
    ctx_->height = kHeight;
    ctx_->pix_fmt = AV_PIX_FMT_YUV420P10LE;
    ctx_->time_base = kMicroseconds;
    ctx_->framerate = rate;
  }
  ~HoldingEncoder() override { release_all(); }
  HoldingEncoder(const HoldingEncoder&) = delete;
  HoldingEncoder& operator=(const HoldingEncoder&) = delete;

  const AVCodecContext& context() const override { return *ctx_; }
  Layout layout() const override { return Layout::Yuv420p10; }
  Upload upload() const override { return Upload::Host; }
  AVBufferRef* frames_context() const override { return nullptr; }
  bool shared_device() const override { return false; }
  const std::string& label() const override { return label_; }

  // On the export thread: no Catch2 assertion here, a refusal instead.
  std::expected<void, Refusal> encode(AVFrame* frame, const PacketSink& sink) override {
    if (frame == nullptr) {
      release_all();
      return {};
    }
    entered_.fetch_add(1);
    {
      std::unique_lock lock(gate_mutex_);
      gate_.wait(lock, [this] { return !gate_closed_; });
    }
    AVFrame* kept = av_frame_clone(frame);
    if (kept == nullptr) return refuse(RefusalCode::EncodeFailed, "fake encoder: memory");
    held_.push_back(kept);
    while (held_.size() > hold_) {
      av_frame_free(&held_.front());
      held_.pop_front();
    }
    pts_.push_back(frame->pts);
    seen_.fetch_add(1);
    if (av_new_packet(packet_.get(), 16) < 0) return refuse(RefusalCode::EncodeFailed, "fake packet");
    packet_->pts = frame->pts;
    packet_->dts = frame->pts;
    packet_->flags = AV_PKT_FLAG_KEY;
    auto sunk = sink(*packet_);
    av_packet_unref(packet_.get());
    return sunk;
  }

  int seen() const { return seen_.load(); }
  int entered() const { return entered_.load(); }  // images started, gate passed or not
  void close_gate() {
    const std::scoped_lock lock(gate_mutex_);
    gate_closed_ = true;
  }
  void open_gate() {
    {
      const std::scoped_lock lock(gate_mutex_);
      gate_closed_ = false;
    }
    gate_.notify_all();
  }
  // The pts received, to read after finish() (the thread is joined).
  const std::vector<std::int64_t>& pts() const { return pts_; }

 private:
  void release_all() {
    for (AVFrame*& frame : held_) av_frame_free(&frame);
    held_.clear();
  }

  std::size_t hold_;
  CodecContextPtr ctx_;
  PacketPtr packet_;
  std::string label_ = "fake";
  std::deque<AVFrame*> held_;
  std::vector<std::int64_t> pts_;
  std::atomic<int> seen_{0};
  std::atomic<int> entered_{0};
  std::mutex gate_mutex_;
  std::condition_variable gate_;
  bool gate_closed_ = false;
};

// The conversion buffers: taken free, returned by Picture::release (from the export thread) or as soon as
// they are copied into an encoder image.
struct Buffers {
  Buffers() {
    for (std::size_t i = 0; i < kBuffers; ++i) {
      memory[i].assign(bytes(), 0);
      free[i].store(true);
    }
  }
  static std::size_t bytes() { return luma_bytes() + 2 * chroma_bytes(); }
  static std::size_t luma_bytes() { return static_cast<std::size_t>(kWidth) * 2 * kHeight; }
  static std::size_t chroma_bytes() { return static_cast<std::size_t>(kWidth) * (kHeight / 2); }
  std::optional<std::size_t> take() {
    for (std::size_t i = 0; i < kBuffers; ++i) {
      if (free[i].exchange(false)) return i;
    }
    return std::nullopt;
  }
  std::size_t free_count() const {
    std::size_t n = 0;
    for (const auto& f : free)
      if (f.load()) ++n;
    return n;
  }
  // The image read in place by the encoder: the buffer comes back when it returns it.
  Picture in_place(std::size_t i, std::int64_t pts_us) {
    std::uint8_t* base = memory[i].data();
    return Picture{.planes = {base, base + luma_bytes(), base + luma_bytes() + chroma_bytes()},
                   .pitches = {kWidth * 2, kWidth, kWidth},
                   .bytes = bytes(),
                   .pts_us = pts_us,
                   .release = [this, i] { free[i].store(true); }};
  }

  std::array<std::vector<std::uint8_t>, kBuffers> memory;
  std::array<std::atomic<bool>, kBuffers> free;
};

std::filesystem::path source_clip() {
  static const auto path = media::test::write_clip(media::test::ClipSpec{
      .name = "export-writer-source.mkv", .width = kWidth, .height = kHeight, .frames = 10});
  REQUIRE(path);
  return *path;
}

WriterConfig config_for(const std::filesystem::path& output) {
  return WriterConfig{.source = source_clip(),
                      .output = output,
                      .width = kWidth,
                      .height = kHeight,
                      .fps_num = 25,
                      .fps_den = 1,
                      .codec = Codec::Lossless,
                      .quality = Quality::VeryHigh};
}

// Hands the image over, waiting for room in the queue; fails if the export has stopped.
void push(ExportWriter& writer, Picture&& picture) {
  for (int i = 0; i < 5000; ++i) {
    if (writer.try_push(std::move(picture))) return;
    const auto failure = writer.failure();
    if (failure) FAIL("export stopped: " << failure->detail);
    std::this_thread::sleep_for(1ms);
  }
  FAIL("writer queue never free");
}

void wait_seen(const HoldingEncoder& encoder, int count) {
  for (int i = 0; i < 5000 && encoder.seen() < count; ++i) std::this_thread::sleep_for(1ms);
  REQUIRE(encoder.seen() == count);
}

std::filesystem::path output_path(const char* name) {
  const std::filesystem::path path = kirari::test::scratch_root() / name;
  std::filesystem::remove(path);
  return path;
}

}  // namespace

TEST_CASE("Writer: read in place, the buffers stay with the encoder that keeps N frames (E9)",
          "[export][writer]") {
  const std::filesystem::path output = output_path("kirari-export-writer-in-place.mkv");
  auto encoder = std::make_unique<HoldingEncoder>(8);  // more than there are buffers
  const HoldingEncoder* fake = encoder.get();
  auto writer = ExportWriter::open(config_for(output), std::move(encoder));
  REQUIRE(writer);
  CHECK((*writer)->layout() == Layout::Yuv420p10);
  CHECK((*writer)->upload() == Upload::Host);
  CHECK((*writer)->cuda_frames() == nullptr);

  Buffers buffers;
  for (std::size_t n = 0; n < kBuffers; ++n) {
    const auto i = buffers.take();
    REQUIRE(i);
    push(**writer, buffers.in_place(*i, static_cast<std::int64_t>(n) * kFrameUs));
  }
  wait_seen(*fake, static_cast<int>(kBuffers));
  // The export freezes: no buffer comes back as long as the encoder holds the images.
  CHECK(buffers.free_count() == 0);
  std::this_thread::sleep_for(50ms);
  CHECK(buffers.free_count() == 0);
  CHECK_FALSE(buffers.take());

  // Flushed, the encoder returns everything.
  REQUIRE((*writer)->finish());
  CHECK(buffers.free_count() == kBuffers);
  CHECK((*writer)->progress().frames == static_cast<std::int64_t>(kBuffers));
  CHECK((*writer)->progress().bytes > 0);
  writer->reset();
  std::error_code error;
  CHECK(std::filesystem::file_size(output, error) > 0);
  std::filesystem::remove(output, error);
}

TEST_CASE("Writer: copied into the encoder's frames, the buffers come back at once", "[export][writer]") {
  const std::filesystem::path output = output_path("kirari-export-writer-pool.mkv");
  auto encoder = std::make_unique<HoldingEncoder>(8);
  const HoldingEncoder* fake = encoder.get();
  auto writer = ExportWriter::open(config_for(output), std::move(encoder));
  REQUIRE(writer);

  Buffers buffers;
  constexpr int kFrames = 30;
  for (int n = 0; n < kFrames; ++n) {
    const auto i = buffers.take();
    REQUIRE(i);  // a buffer is always free: returned as soon as it is copied, not at the end of encoding
    AVFrame* pool = av_frame_alloc();
    REQUIRE(pool != nullptr);
    pool->format = AV_PIX_FMT_YUV420P10LE;
    pool->width = kWidth;
    pool->height = kHeight;
    REQUIRE(av_frame_get_buffer(pool, 0) == 0);
    buffers.free[*i].store(true);  // the copy done, the buffer goes back to the renderer
    push(**writer,
         Picture{.pts_us = std::int64_t{n} * kFrameUs, .frame = kirari::exporter::OwnedFrame(pool)});
  }
  REQUIRE((*writer)->finish());
  CHECK(fake->seen() == kFrames);
  CHECK(buffers.free_count() == kBuffers);
  CHECK((*writer)->progress().frames == kFrames);
  const std::vector<std::int64_t>& pts = fake->pts();
  REQUIRE(pts.size() == kFrames);
  for (std::size_t n = 1; n < pts.size(); ++n) CHECK(pts[n] > pts[n - 1]);
  CHECK(pts[1] - pts[0] == kFrameUs);
  writer->reset();
  std::error_code error;
  CHECK(std::filesystem::file_size(output, error) > 0);
  std::filesystem::remove(output, error);
}

TEST_CASE("Writer: the queue holds queue_depth frames, not one more", "[export][writer]") {
  const std::size_t depth = GENERATE(kDefaultQueueDepth, std::size_t{8});
  const std::filesystem::path output = output_path("kirari-export-writer-depth.mkv");
  auto encoder = std::make_unique<HoldingEncoder>(0);
  HoldingEncoder* fake = encoder.get();
  fake->close_gate();
  WriterConfig config = config_for(output);
  config.queue_depth = depth;
  auto writer = ExportWriter::open(config, std::move(encoder));
  REQUIRE(writer);

  std::vector<std::vector<std::uint8_t>> memory(depth + 2, std::vector<std::uint8_t>(Buffers::bytes()));
  const auto picture = [&](std::size_t n) {
    std::uint8_t* base = memory[n].data();
    return Picture{.planes = {base, base + Buffers::luma_bytes(),
                              base + Buffers::luma_bytes() + Buffers::chroma_bytes()},
                   .pitches = {kWidth * 2, kWidth, kWidth},
                   .bytes = Buffers::bytes(),
                   .pts_us = static_cast<std::int64_t>(n) * kFrameUs,
                   .release = [] {}};
  };
  // The first leaves the queue and waits at the encoder's gate: the queue receives depth of them.
  push(**writer, picture(0));
  for (int i = 0; i < 5000 && fake->entered() < 1; ++i) std::this_thread::sleep_for(1ms);
  REQUIRE(fake->entered() == 1);
  for (std::size_t n = 1; n <= depth; ++n) CHECK((*writer)->try_push(picture(n)));
  CHECK_FALSE((*writer)->try_push(picture(depth + 1)));

  fake->open_gate();
  REQUIRE((*writer)->finish());
  CHECK((*writer)->progress().frames == static_cast<std::int64_t>(depth + 1));
  writer->reset();
  std::error_code error;
  std::filesystem::remove(output, error);
}

// The end of the writing (D41-07): begin_finish returns at once, the window keeps pumping its events until
// done(), even while the encoder is still busy.
TEST_CASE("Writer: the end starts without blocking the caller", "[export][writer]") {
  const std::filesystem::path output = output_path("kirari-export-writer-finish.mkv");
  auto encoder = std::make_unique<HoldingEncoder>(0);
  HoldingEncoder* fake = encoder.get();
  fake->close_gate();
  auto writer = ExportWriter::open(config_for(output), std::move(encoder));
  REQUIRE(writer);
  std::vector<std::uint8_t> memory(Buffers::bytes());
  std::uint8_t* base = memory.data();
  push(**writer, Picture{.planes = {base, base + Buffers::luma_bytes(),
                                    base + Buffers::luma_bytes() + Buffers::chroma_bytes()},
                         .pitches = {kWidth * 2, kWidth, kWidth},
                         .bytes = Buffers::bytes(),
                         .pts_us = 0,
                         .release = [] {}});
  for (int i = 0; i < 5000 && fake->entered() < 1; ++i) std::this_thread::sleep_for(1ms);
  REQUIRE(fake->entered() == 1);

  (*writer)->begin_finish();
  CHECK_FALSE((*writer)->done());
  CHECK_FALSE((*writer)->try_push(Picture{}));  // no more frames once the end has begun
  fake->open_gate();
  for (int i = 0; i < 5000 && !(*writer)->done(); ++i) std::this_thread::sleep_for(1ms);
  CHECK((*writer)->done());
  REQUIRE((*writer)->finish());
  CHECK((*writer)->progress().frames == 1);
  CHECK(std::filesystem::exists(output));
  writer->reset();
  std::error_code error;
  std::filesystem::remove(output, error);
}

TEST_CASE("Writer: repeats of the fixed cadence", "[export][writer]") {
  CHECK(repeats_between(0, 40'000, 25, 1) == 0);
  CHECK(repeats_between(0, 59'999, 25, 1) == 0);  // less than one and a half periods
  CHECK(repeats_between(0, 60'000, 25, 1) == 1);  // rounded to nearest
  CHECK(repeats_between(0, 80'000, 25, 1) == 1);
  CHECK(repeats_between(0, 120'000, 25, 1) == 2);
  // ×2 on 23.976 fps: a pair left without interpolation digs a one-image gap.
  CHECK(repeats_between(0, 41'708, 48'000, 1'001) == 1);
  CHECK(repeats_between(0, 20'854, 48'000, 1'001) == 0);
  CHECK(repeats_between(100, 100, 25, 1) == 0);
  CHECK(repeats_between(100, 50, 25, 1) == 0);
  CHECK(repeats_between(0, 1'000'000, 0, 1) == 0);
  // An hour without an image: a timestamp jump, not a held drawing.
  CHECK(repeats_between(0, std::int64_t{3'600} * 1'000'000, 25, 1) == 0);
  CHECK(repeats_between(0, (kMaxRepeatRun + 1) * 40'000, 25, 1) == kMaxRepeatRun);
  const auto maximum = std::numeric_limits<std::int64_t>::max();
  CHECK(repeats_between(0, maximum / 2, 25, 1) == 0);
  CHECK(repeats_between(-maximum, maximum, 25, 1) == 0);
}

// 25 fps: instants 80, 200 and 240 ms are missing (a cut, a drawing held on two images).
constexpr std::array<std::int64_t, 5> kShownUs{0, 40'000, 120'000, 160'000, 280'000};

std::vector<std::int64_t> write_shown(const char* name, bool constant_rate, WriterProgress& progress,
                                      std::span<const std::int64_t> shown = kShownUs,
                                      AVRational rate = {25, 1}) {
  const std::filesystem::path output = output_path(name);
  auto encoder = std::make_unique<HoldingEncoder>(2, rate);
  const HoldingEncoder* fake = encoder.get();
  WriterConfig config = config_for(output);
  config.fps_num = rate.num;
  config.fps_den = rate.den;
  config.constant_rate = constant_rate;
  auto writer = ExportWriter::open(config, std::move(encoder));
  REQUIRE(writer);
  Buffers buffers;
  for (const std::int64_t pts : shown) {
    auto i = buffers.take();
    for (int wait = 0; wait < 5000 && !i; ++wait) {
      std::this_thread::sleep_for(1ms);
      i = buffers.take();
    }
    REQUIRE(i);
    push(**writer, buffers.in_place(*i, pts));
  }
  REQUIRE((*writer)->finish());
  // The repetitions read the repeated image's memory: everything comes back once the encoder is flushed.
  CHECK(buffers.free_count() == kBuffers);
  progress = (*writer)->progress();
  std::vector<std::int64_t> pts = fake->pts();
  writer->reset();
  std::error_code error;
  CHECK(std::filesystem::file_size(output, error) > 0);
  std::filesystem::remove(output, error);
  return pts;
}

TEST_CASE("Writer: at a fixed cadence, the previous frame fills the missing instants", "[export][writer]") {
  WriterProgress progress;
  const std::vector<std::int64_t> pts = write_shown("kirari-export-writer-constant.mkv", true, progress);
  REQUIRE(pts.size() == 8);
  for (std::size_t n = 1; n < pts.size(); ++n) CHECK(pts[n] - pts[n - 1] == kFrameUs);
  CHECK(progress.frames == 8);
  CHECK(progress.repeated == 3);
}

TEST_CASE("Writer: at a variable cadence, the missing instants stay empty", "[export][writer]") {
  WriterProgress progress;
  const std::vector<std::int64_t> pts = write_shown("kirari-export-writer-variable.mkv", false, progress);
  REQUIRE(pts.size() == kShownUs.size());
  for (std::size_t n = 1; n < pts.size(); ++n) CHECK(pts[n] - pts[0] == kShownUs[n]);
  CHECK(progress.frames == static_cast<std::int64_t>(kShownUs.size()));
  CHECK(progress.repeated == 0);
}

TEST_CASE("Writer: an MP4 keeps each instant on its step, at 120000/1001 fps (E5)", "[export][writer]") {
  // A source with PCM audio, subtitles and a font: none of it goes into an MP4, and the header is still
  // written.
  static const auto source = media::test::write_clip(media::test::ClipSpec{
      .name = "export-writer-mp4-source.mkv",
      .width = kWidth,
      .height = kHeight,
      .frames = 10,
      .audio = {{.language = "jpn"}},
      .subtitles = {{.language = "fre", .events = {{.start_ms = 0, .duration_ms = 200, .text = "Hello"}}}},
      .attachments = {{.filename = "Police.ttf", .mime_type = "font/ttf", .data = "police"}},
      .chapters = {{.start_ms = 0, .end_ms = 200, .title = "Start"}}});
  REQUIRE(source);
  const std::filesystem::path output = output_path("kirari-export-writer-exact.mp4");
  constexpr AVRational kRate{120'000, 1'001};
  WriterConfig config = config_for(output);
  config.source = *source;
  config.fps_num = kRate.num;
  config.fps_den = kRate.den;
  config.constant_rate = false;
  auto writer = ExportWriter::open(config, std::make_unique<HoldingEncoder>(1, kRate));
  if (!writer) FAIL(writer.error().detail);
  // F41-11: the tracks left out are said with the export's end, not only in the log.
  const std::vector<std::string>& left_out = (*writer)->left_out();
  REQUIRE(left_out.size() == 3);
  CHECK(left_out[0].starts_with("audio "));
  CHECK(left_out[1] == "subtitles ass");
  CHECK(left_out[2] == "attachments");  // the fonts, once however many
  Buffers buffers;
  for (std::int64_t n = 0; n < static_cast<std::int64_t>(kBuffers); ++n) {
    const auto i = buffers.take();
    REQUIRE(i);
    // The instant to the microsecond, as the rate gives it: 0, 8342, 16683…
    push(**writer, buffers.in_place(*i, (n * kRate.den * 1'000'000 + kRate.num / 2) / kRate.num));
  }
  REQUIRE((*writer)->finish());
  writer->reset();

  AVFormatContext* raw = nullptr;
  REQUIRE(avformat_open_input(&raw, output.string().c_str(), nullptr, nullptr) == 0);
  const FormatPtr input(raw);
  REQUIRE(avformat_find_stream_info(raw, nullptr) >= 0);
  // The video alone, and the chapter text track movenc adds (read as data).
  int media = 0;
  for (unsigned i = 0; i < raw->nb_streams; ++i)
    if (raw->streams[i]->codecpar->codec_type != AVMEDIA_TYPE_DATA) ++media;
  CHECK(media == 1);
  CHECK(raw->nb_chapters == 1);
  const AVStream& video = *raw->streams[0];
  CHECK(video.time_base.num == 1);
  CHECK(video.time_base.den == kRate.num);
  std::vector<std::int64_t> pts;
  const PacketPtr packet(av_packet_alloc());
  while (av_read_frame(raw, packet.get()) >= 0) {
    if (packet->stream_index == 0) pts.push_back(packet->pts);
    av_packet_unref(packet.get());
  }
  REQUIRE(pts.size() == kBuffers);
  for (std::size_t n = 1; n < pts.size(); ++n) CHECK(pts[n] - pts[n - 1] == kRate.den);
  std::error_code error;
  std::filesystem::remove(output, error);
}

// A Matroska whose hidden edges are cut has another shape in the player than the one FFmpeg reads.
TEST_CASE("Writer: the pixel shape is the one given, not the source file's", "[export][writer]") {
  const std::filesystem::path output = output_path("kirari-export-writer-shape.mkv");
  WriterConfig config = config_for(output);
  config.sar_num = 4;
  config.sar_den = 3;
  auto writer = ExportWriter::open(config);
  if (!writer) FAIL(writer.error().detail);
  CHECK((*writer)->pixel_shape() == Catch::Approx(4.0 / 3.0));
  REQUIRE((*writer)->layout() == Layout::Yuv420p10);
  Buffers buffers;
  const auto i = buffers.take();
  REQUIRE(i);
  push(**writer, buffers.in_place(*i, 0));
  REQUIRE((*writer)->finish());
  writer->reset();

  AVFormatContext* raw = nullptr;
  REQUIRE(avformat_open_input(&raw, output.string().c_str(), nullptr, nullptr) == 0);
  const FormatPtr input(raw);
  REQUIRE(avformat_find_stream_info(raw, nullptr) >= 0);
  const AVRational& shape = raw->streams[0]->sample_aspect_ratio;
  CHECK(shape.num == 4);
  CHECK(shape.den == 3);
  std::error_code error;
  std::filesystem::remove(output, error);
}

TEST_CASE("Writer: FFV1 refused in a MOV, an unknown extension too", "[export][writer]") {
  const auto mov = ExportWriter::open(config_for(output_path("kirari-export-writer-ffv1.mov")),
                                      std::make_unique<HoldingEncoder>(1));
  REQUIRE_FALSE(mov);
  CHECK(mov.error().code == RefusalCode::EncodeFailed);
  CHECK_FALSE(std::filesystem::exists(kirari::test::scratch_root() / "kirari-export-writer-ffv1.mov"));
  const auto avi = ExportWriter::open(config_for(output_path("kirari-export-writer.avi")),
                                      std::make_unique<HoldingEncoder>(1));
  REQUIRE_FALSE(avi);
  CHECK(avi.error().code == RefusalCode::FileUnwritable);
}

TEST_CASE("Writer: an encoder refusal stops the export and says so", "[export][writer]") {
  // An encoder that refuses from the first image: the thread stops, try_push refuses afterwards.
  class RefusingEncoder final : public HoldingEncoder {
   public:
    RefusingEncoder() : HoldingEncoder(1) {}
    std::expected<void, Refusal> encode(AVFrame* frame, const PacketSink& /*sink*/) override {
      if (frame == nullptr) return {};
      return refuse(RefusalCode::EncodeFailed, "fake encoder: frame refused");
    }
  };
  const std::filesystem::path output = output_path("kirari-export-writer-refused.mkv");
  auto writer = ExportWriter::open(config_for(output), std::make_unique<RefusingEncoder>());
  REQUIRE(writer);
  Buffers buffers;
  push(**writer, buffers.in_place(0, 0));
  for (int i = 0; i < 5000 && !(*writer)->failure(); ++i) std::this_thread::sleep_for(1ms);
  const auto failure = (*writer)->failure();
  REQUIRE(failure);
  CHECK(failure->code == RefusalCode::EncodeFailed);
  CHECK(failure->detail == "fake encoder: frame refused");
  CHECK_FALSE((*writer)->try_push(buffers.in_place(1, kFrameUs)));
  CHECK_FALSE((*writer)->finish());
  writer->reset();  // abandoned: the partial file is deleted
  std::error_code error;
  CHECK_FALSE(std::filesystem::exists(output, error));
}

TEST_CASE("Writer: a refused export leaves the file that already had that name intact", "[export][writer]") {
  class RefusingEncoder final : public HoldingEncoder {
   public:
    RefusingEncoder() : HoldingEncoder(1) {}
    std::expected<void, Refusal> encode(AVFrame* frame, const PacketSink& /*sink*/) override {
      if (frame == nullptr) return {};
      return refuse(RefusalCode::EncodeFailed, "fake encoder: frame refused");
    }
  };
  const std::filesystem::path output = output_path("kirari-export-writer-existing.mkv");
  {
    std::ofstream previous(output, std::ios::binary | std::ios::trunc);
    previous << "old export";
  }
  // The folder's export temporaries: their name (partial_path_for) cannot be guessed, we count them.
  const auto partials = [&] {
    std::error_code error;
    int count = 0;
    for (const auto& entry : std::filesystem::directory_iterator(output.parent_path(), error))
      count += is_partial_file(entry.path()) ? 1 : 0;
    return count;
  };
  const int partials_before = partials();
  {
    auto writer = ExportWriter::open(config_for(output), std::make_unique<RefusingEncoder>());
    REQUIRE(writer);
    Buffers buffers;
    push(**writer, buffers.in_place(0, 0));
    for (int i = 0; i < 5000 && !(*writer)->failure(); ++i) std::this_thread::sleep_for(1ms);
    REQUIRE((*writer)->failure());
  }  // abandoned: only the partial file disappears
  std::ifstream kept(output, std::ios::binary);
  std::string content((std::istreambuf_iterator<char>(kept)), std::istreambuf_iterator<char>());
  CHECK(content == "old export");
  CHECK(partials() == partials_before);
  std::error_code error;
  std::filesystem::remove(output, error);
}

TEST_CASE("Writer: cancelling an export lets the other one to the same destination finish",
          "[export][writer]") {
  const auto output = output_path("kirari-export-writer-overlap.mkv");
  auto first = ExportWriter::open(config_for(output), std::make_unique<HoldingEncoder>(1));
  REQUIRE(first);
  auto second = ExportWriter::open(config_for(output), std::make_unique<HoldingEncoder>(1));
  REQUIRE(second);
  first->reset();
  Buffers buffers;
  push(**second, buffers.in_place(0, 0));
  REQUIRE((*second)->finish());
  CHECK(std::filesystem::is_regular_file(output));
  std::filesystem::remove(output);
}

// F41-06: Escape twice during "Finishing the export": the writer is abandoned while the encoder is flushed;
// the file that already had that name stays, the new one is not put in its place.
TEST_CASE("Writer: abandoned during the end, the destination is not touched", "[export][writer]") {
  class SlowFlush final : public HoldingEncoder {
   public:
    SlowFlush() : HoldingEncoder(1) {}
    std::expected<void, Refusal> encode(AVFrame* frame, const PacketSink& sink) override {
      if (frame == nullptr) {
        flushing.store(true);
        std::unique_lock lock(mutex);
        gate.wait(lock, [this] { return open; });
      }
      return HoldingEncoder::encode(frame, sink);
    }
    void release() {
      {
        const std::scoped_lock lock(mutex);
        open = true;
      }
      gate.notify_all();
    }
    std::atomic<bool> flushing{false};
    std::mutex mutex;
    std::condition_variable gate;
    bool open = false;
  };
  const std::filesystem::path output = output_path("kirari-export-writer-cancel-end.mkv");
  {
    std::ofstream previous(output, std::ios::binary | std::ios::trunc);
    previous << "old export";
  }
  auto encoder = std::make_unique<SlowFlush>();
  SlowFlush* fake = encoder.get();
  auto writer = ExportWriter::open(config_for(output), std::move(encoder));
  REQUIRE(writer);
  Buffers buffers;
  push(**writer, buffers.in_place(0, 0));
  (*writer)->begin_finish();
  for (int i = 0; i < 5000 && !fake->flushing.load(); ++i) std::this_thread::sleep_for(1ms);
  REQUIRE(fake->flushing.load());
  std::thread cancel([&] { writer->reset(); });  // as export_run abandons it
  std::this_thread::sleep_for(50ms);             // the stop requested while the flush still runs
  fake->release();
  cancel.join();
  std::ifstream kept(output, std::ios::binary);
  const std::string content((std::istreambuf_iterator<char>(kept)), std::istreambuf_iterator<char>());
  CHECK(content == "old export");
  kept.close();
  std::error_code error;
  std::filesystem::remove(output, error);
}

// A software encoder holds a hundred images of a 4K film: cancelled, the export does not wait for them all.
TEST_CASE("Writer: abandoned during the flush, the encoder is not emptied to the end", "[export][writer]") {
  static constexpr int kHeld = 500;
  class LongFlush final : public HoldingEncoder {
   public:
    explicit LongFlush(std::atomic<int>& flushed) : HoldingEncoder(1), flushed_(flushed) {}
    std::expected<void, Refusal> encode(AVFrame* frame, const PacketSink& sink) override {
      if (frame != nullptr) return HoldingEncoder::encode(frame, sink);
      const PacketPtr packet(av_packet_alloc());
      for (int n = 1; n <= kHeld; ++n) {
        std::this_thread::sleep_for(10ms);
        if (av_new_packet(packet.get(), 16) < 0) return refuse(RefusalCode::EncodeFailed, "fake packet");
        packet->pts = packet->dts = n * kFrameUs;
        packet->flags = AV_PKT_FLAG_KEY;
        auto sunk = sink(*packet);
        av_packet_unref(packet.get());
        if (!sunk) return sunk;
        flushed_.fetch_add(1);
      }
      return {};
    }

   private:
    std::atomic<int>& flushed_;
  };
  const std::filesystem::path output = output_path("kirari-export-writer-cancel-flush.mkv");
  std::filesystem::remove(output);
  std::atomic<int> flushed{0};
  auto writer = ExportWriter::open(config_for(output), std::make_unique<LongFlush>(flushed));
  REQUIRE(writer);
  Buffers buffers;
  push(**writer, buffers.in_place(0, 0));
  (*writer)->begin_finish();
  for (int i = 0; i < 5000 && flushed.load() == 0; ++i) std::this_thread::sleep_for(1ms);
  REQUIRE(flushed.load() > 0);
  CHECK_FALSE((*writer)->abandon());
  CHECK(flushed.load() < kHeld);
  CHECK_FALSE((*writer)->failure());  // the stop is not a failure of the export
  writer->reset();
  CHECK_FALSE(std::filesystem::exists(output));
}

TEST_CASE("Writer: abandoning a finished export says it was too late", "[export][writer]") {
  const std::filesystem::path output = output_path("kirari-export-writer-late-cancel.mkv");
  auto writer = ExportWriter::open(config_for(output), std::make_unique<HoldingEncoder>(1));
  REQUIRE(writer);
  Buffers buffers;
  push(**writer, buffers.in_place(0, 0));
  (*writer)->begin_finish();
  for (int i = 0; i < 5000 && !(*writer)->done(); ++i) std::this_thread::sleep_for(1ms);
  REQUIRE((*writer)->done());
  CHECK((*writer)->abandon());  // the file is in place: the caller reports a finished export
  writer->reset();
  CHECK(std::filesystem::exists(output));
  std::error_code error;
  std::filesystem::remove(output, error);
}

TEST_CASE("Writer: the fixed cadence's grid", "[export][writer]") {
  RateGrid film(24'000, 1'001);
  CHECK(film.place(0) == 0);
  CHECK(film.place(42'000) == 41'708);
  CHECK(film.place(83'000) == 83'417);
  CHECK(film.place(125'000) == 125'125);
  // 33 ms later, off the grid: the instant stays (to the step of the MP4 timescale), and the grid goes on
  // from it.
  const std::int64_t off = film.place(158'000);
  CHECK(std::abs(off - 158'000) <= 21);
  CHECK(std::abs(film.place(200'000) - (off + 41'708)) <= 1);
  RateGrid exact(25, 1);
  CHECK(exact.place(40'000) == 40'000);
  CHECK(exact.place(81'000) == 80'000);
  RateGrid unknown(0, 1);
  CHECK(unknown.place(123'456) == 123'456);
  CHECK(film.place(std::numeric_limits<std::int64_t>::max()) == std::numeric_limits<std::int64_t>::max());
  CHECK(film.place(kNoPts) == kNoPts);
}

// The instants of a variable-rate source, rounded to the millisecond as an MKV gives them: frames of
// period_us from start_us.
void append_passage(std::vector<std::int64_t>& instants, double start_us, double period_us, int frames) {
  for (int n = 0; n < frames; ++n)
    instants.push_back(std::llround((start_us + n * period_us) / 1'000.0) * 1'000);
}

TEST_CASE("Writer: a faster passage does not shift the rest of the file", "[export][writer]") {
  // Declared 23.976 fps, with a passage at 29.97 then one at 59.94, back to 23.976: the sound is copied at
  // its own instants, so each frame must stay on its source's.
  constexpr double kFilmUs = 1'001'000.0 / 24.0;
  std::vector<std::int64_t> source;
  append_passage(source, 0.0, kFilmUs, 24);
  append_passage(source, 24 * kFilmUs, 1'001'000.0 / 30.0, 30);
  append_passage(source, 24 * kFilmUs + 1'001'000.0, 1'001'000.0 / 60.0, 60);
  append_passage(source, 24 * kFilmUs + 2'002'000.0, kFilmUs, 24);
  WriterProgress progress;
  const std::vector<std::int64_t> written =
      write_shown("kirari-export-writer-faster.mkv", true, progress, source, {24'000, 1'001});
  CHECK(progress.repeated == 0);
  REQUIRE(written.size() == source.size());
  std::int64_t worst = 0;
  for (std::size_t n = 0; n < source.size(); ++n) worst = std::max(worst, std::abs(written[n] - source[n]));
  CHECK(worst <= kGridToleranceUs);
  // The steady passages keep equal steps.
  for (std::size_t n = 1; n < 24; ++n) CHECK(std::abs(written[n] - written[n - 1] - 41'708) <= 1);
  for (std::size_t n = 116; n < written.size(); ++n)
    CHECK(std::abs(written[n] - written[n - 1] - 41'708) <= 1);
}

TEST_CASE("Writer: a video that starts half a period late keeps equal steps", "[export][writer]") {
  // A grid from 0 would round these instants one way or the other: repeats and pushed frames.
  std::vector<std::int64_t> source;
  append_passage(source, 20'854.0, 1'001'000.0 / 24.0, 48);
  WriterProgress progress;
  const std::vector<std::int64_t> written =
      write_shown("kirari-export-writer-late.mkv", true, progress, source, {24'000, 1'001});
  CHECK(progress.repeated == 0);
  REQUIRE(written.size() == source.size());
  for (std::size_t n = 1; n < written.size(); ++n) CHECK(std::abs(written[n] - written[n - 1] - 41'708) <= 1);
}

// F41-09: an MKV source timed to the millisecond, exported to MP4 at a fixed rate: every frame lasts the same
// number of steps (1001 at 24000/1001 fps), where the source's instants gave 1008, 984, 1008.
TEST_CASE("Writer: at a fixed cadence, an MP4 from instants to the millisecond keeps equal steps",
          "[export][writer]") {
  const std::filesystem::path output = output_path("kirari-export-writer-grid.mp4");
  constexpr AVRational kRate{24'000, 1'001};
  WriterConfig config = config_for(output);
  config.fps_num = kRate.num;
  config.fps_den = kRate.den;
  config.constant_rate = true;
  auto writer = ExportWriter::open(config, std::make_unique<HoldingEncoder>(1, kRate));
  if (!writer) FAIL(writer.error().detail);
  Buffers buffers;
  for (std::int64_t n = 0; n < static_cast<std::int64_t>(kBuffers); ++n) {
    const auto i = buffers.take();
    REQUIRE(i);
    // The instant rounded to the millisecond, as an MKV source gives it: 0, 42, 83, 125 ms…
    const std::int64_t exact_us = (n * kRate.den * 1'000'000 + kRate.num / 2) / kRate.num;
    push(**writer, buffers.in_place(*i, (exact_us + 500) / 1'000 * 1'000));
  }
  REQUIRE((*writer)->finish());
  CHECK((*writer)->progress().repeated == 0);
  writer->reset();

  AVFormatContext* raw = nullptr;
  REQUIRE(avformat_open_input(&raw, output.string().c_str(), nullptr, nullptr) == 0);
  const FormatPtr input(raw);
  REQUIRE(avformat_find_stream_info(raw, nullptr) >= 0);
  CHECK(raw->streams[0]->time_base.den == kRate.num);
  std::vector<std::int64_t> pts;
  const PacketPtr packet(av_packet_alloc());
  while (av_read_frame(raw, packet.get()) >= 0) {
    if (packet->stream_index == 0) pts.push_back(packet->pts);
    av_packet_unref(packet.get());
  }
  REQUIRE(pts.size() == kBuffers);
  for (std::size_t n = 1; n < pts.size(); ++n) CHECK(pts[n] - pts[n - 1] == kRate.den);
  std::error_code error;
  std::filesystem::remove(output, error);
}

}  // namespace kirari::exporter
