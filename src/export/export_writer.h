// Writing an export: the images converted by the renderer (YUV 4:2:0 in host memory, or in CUDA memory for
// NVENC), encoded by the first encoder that opens (encoder_choice.h: the GPU's hardware first), then written
// into an MKV, MP4 or MOV (container.h) with whatever else the source carries and the container accepts,
// copied as is or rewritten without loss (track_copy.h): audio and subtitle tracks, attached fonts, chapters
// and metadata. FFmpeg stays out of this header.
//
// An "export" thread encodes and writes: push() hands it an image without copying it (the encoder reads the
// caller's memory, then calls release), finish() flushes the encoder and closes the file. Destroyed without
// finish(), the export is abandoned and the partial file deleted. At a fixed rate, it keeps a reference on
// the last encoded image, which it repeats at the missing instants: one more caller image held at a time.
#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "core/frame.h"
#include "core/types.h"
#include "export/container.h"
#include "export/encoder_choice.h"
#include "export/owned_frame.h"

struct AVBufferRef;
struct AVFrame;

namespace kirari::exporter {

class FrameEncoder;
class Muxer;

// --- Configuration ---

// The key of the refusal of a finished file that could not take the destination's name (another program
// holds the old one): its detail is the path where the complete file was kept.
inline constexpr std::string_view kKeptFileKey = "export.kept-file";

// Default depth of the writing queue (WriterConfig::queue_depth).
inline constexpr std::size_t kDefaultQueueDepth = 4;

struct WriterConfig {
  std::filesystem::path source;  // the file read: its other tracks, chapters and metadata
  int source_video = -1;         // the video stream chosen by the player (Muxer::open); -1: the best
  CopyChoice copies;             // default tracks and delays of playback
  std::filesystem::path output;  // .mkv, .mp4 or .mov (export/container.h), replaced if it exists
  int width = 0;                 // encoded size, even
  int height = 0;
  int fps_num = 0;  // output rate (source × interpolation): a reference for rate control
  int fps_den = 1;
  int sar_num = 0;  // the source's pixel shape, as the player shows it (TrackInfo::sample_aspect); 0: unknown
  int sar_den = 1;
  ColorInfo color;  // that of the converted images: the stream says it, the source's tags are not read again
  Codec codec = Codec::Hevc;
  Quality quality = Quality::VeryHigh;
  GpuVendor vendor = GpuVendor::Other;  // render GPU: the encoder tried first
  int cuda_ordinal = -1;                // its CUDA ordinal, for NVENC (EncoderSetup); -1: unknown
  // The screen's Vulkan device (AVHWDeviceContext, borrowed): the Vulkan Video encoder receives images
  // rendered on the GPU there (vulkan_frames()) instead of creating another one and uploading each image from
  // the host. nullptr: its own device.
  AVBufferRef* vulkan_device = nullptr;
  // Images handed over and not yet encoded: try_push refuses beyond. 8 in the export's "throughput" profile
  // (app/play/export/export_depth.h).
  std::size_t queue_depth = kDefaultQueueDepth;
  // Encoder images (cuda_frames()) the caller holds at once, rendered and not yet handed over (FrameExport:
  // its buffers): the CUDA pool counts them on top of the queue.
  std::size_t caller_frames = 6;
  // Fixed rate: each image on the grid of fps_num / fps_den (RateGrid), and the previous image repeated at
  // the grid instants the chain does not produce (scene cut, held drawing: the pair is not interpolated), for
  // a file that editing software reads at fps_num / fps_den. False: the source's instants as they are, and
  // these instants missing, variable rate.
  bool constant_rate = true;
};

// --- Fixed frame rate ---

// Longest run of repetitions filled (five minutes at 120 fps): a larger gap is a timestamp jump in the
// source, not a held image, and stays as is.
inline constexpr std::int64_t kMaxRepeatRun = 36'000;

// The grid of a fixed rate. A source timed to the millisecond (MKV) gives 0, 42, 83 ms at 23.976 fps: on the
// grid, each image lasts the same number of steps of an MP4 timescale. The grid only takes that rounding out:
// an image further from it than kGridToleranceUs (a passage faster than the declared rate, an average rate, a
// late start) keeps its instant and the grid starts again from it, so the picture never leaves the copied
// sound.
class RateGrid {
 public:
  RateGrid() = default;
  RateGrid(int fps_num, int fps_den);
  // The instant to write for an image at pts_us, in µs, at most kGridToleranceUs away. pts_us unchanged
  // without a known rate.
  std::int64_t place(std::int64_t pts_us);

 private:
  // In steps of the MP4 timescale of the rate (container.h, video_timescale): a period is a whole number of
  // them. 0: no grid.
  std::int64_t timescale_ = 0;
  std::int64_t period_ = 0;
  std::int64_t origin_ = 0;
  std::int64_t tolerance_us_ = 0;
};
// An origin and an image each rounded to the millisecond are at most 1 ms off; twice that. A quarter of a
// period at most.
inline constexpr std::int64_t kGridToleranceUs = 2'000;

// Fixed rate: how many times the image at previous_us repeats before the one at next_us, so that the gap,
// split into equal parts, approaches the period 10⁶ × fps_den / fps_num µs. Rounded to nearest: a gap of less
// than one and a half periods repeats nothing. The k-th repetition falls at previous_us + k × (next_us −
// previous_us) / (n + 1).
std::int64_t repeats_between(std::int64_t previous_us, std::int64_t next_us, int fps_num, int fps_den);

// --- Images and progress ---

// A converted image, in the layout of the open encoder (layout()), in host memory. The memory stays with the
// caller until release, called once when the encoder no longer reads it, from any thread.
struct Picture {
  std::array<std::uint8_t*, 3> planes{};
  std::array<int, 3> pitches{};  // bytes per row
  std::size_t bytes = 0;         // extent of the memory, from the first plane to the end of the last
  std::int64_t pts_us = 0;       // presentation instant, from the start of the file (RingFrame)
  // Or an encoder image (vulkan_frames(), cuda_frames()), already rendered or copied on the GPU: writing
  // takes it and frees it; planes, bytes and release do not count.
  OwnedFrame frame;
  std::function<void()> release;
};

struct WriterProgress {
  std::int64_t frames = 0;    // images encoded, repetitions included
  std::int64_t repeated = 0;  // of which fixed-rate repetitions
  std::int64_t bytes = 0;     // bytes written
};

// --- Writing ---

class ExportWriter {
 public:
  // Opens the source, the encoder (the first candidate that accepts) and the file, writes the header and
  // starts the thread. Refused: MediaUnreadable (source), EncoderUnavailable (with the encoders tried),
  // FileUnwritable, InsufficientSpace (a full disk), EncodeFailed, ThreadUnavailable.
  static std::expected<std::unique_ptr<ExportWriter>, Refusal> open(const WriterConfig& config);
  // Likewise with an encoder already opened in place of FFmpeg's (video_encoder.h): the writing tests give it
  // a fake encoder that keeps N images (export_writer_test.cpp).
  static std::expected<std::unique_ptr<ExportWriter>, Refusal> open(const WriterConfig& config,
                                                                    std::unique_ptr<FrameEncoder> encoder);
  ~ExportWriter();
  ExportWriter(const ExportWriter&) = delete;
  ExportWriter& operator=(const ExportWriter&) = delete;

  Layout layout() const { return layout_; }
  Upload upload() const { return upload_; }  // Cuda: NVENC, the Pictures can be its frames (cuda_frames())
  // The frames context of the Vulkan Video encoder on the shared device (WriterConfig), borrowed: the
  // Pictures can be its images (Picture::frame). nullptr: another encoder, or its own device.
  AVBufferRef* vulkan_frames() const;
  // The encoder's CUDA frames context (NVENC), borrowed: the Pictures can be its images (Picture::frame),
  // copied on the GPU. nullptr: another encoder.
  AVBufferRef* cuda_frames() const;
  const ColorInfo& color() const { return color_; }        // the stream's tag: the renderer encodes this way
  const std::string& encoder() const { return encoder_; }  // "HEVC 10 bits · NVENC"
  // The pixel shape (SAR, width / height) the file says, the source's; 1 when the source does not say.
  double pixel_shape() const { return pixel_shape_; }

  // Hands an image to the thread, without waiting. false: queue full (the image stays with the caller,
  // release is not called) or export stopped by a refusal (failure()).
  bool try_push(Picture&& picture);
  // Starts the end without waiting: no more images, the thread encodes those handed over, flushes the
  // encoder, copies the rest of the tracks and closes the file (MP4 and MOV rewrite it to move the index).
  // The caller keeps its window alive until done(); destroying the writer before abandons the file.
  void begin_finish();
  // The thread has finished: the file is closed, or a refusal stopped it.
  bool done() const;
  // All handed-over images encoded, the encoder flushed, the copied tracks through to the end and the file
  // closed. Blocks until then. Refused: the thread's first; kKeptFileKey when the finished file could not
  // replace the destination and was kept elsewhere.
  std::expected<void, Refusal> finish();
  // Cancels: stops the thread and waits for it, without finishing. True if it was too late: the file was
  // already complete and in place (the caller then reports a finished export). After it, only progress()
  // and the destructor.
  bool abandon();
  // The source's tracks the file does not carry (Muxer::left_out), known from the opening.
  const std::vector<std::string>& left_out() const;
  // The refusal that stopped the thread, if any.
  std::optional<Refusal> failure() const;
  WriterProgress progress() const;
  // After a successful finish(): non-empty if reading the copied tracks (audio, subtitles) was interrupted by
  // a source error. The file is written but these tracks stop before the end.
  std::string warning() const;

  struct State;  // FFmpeg: encoder context and mux, in export_writer.cpp

 private:
  ExportWriter() = default;
  // The file started (header written) and the thread launched, on an open source and an encoder.
  static std::expected<std::unique_ptr<ExportWriter>, Refusal> start(const WriterConfig& config,
                                                                     Muxer&& muxer,
                                                                     std::unique_ptr<FrameEncoder> encoder);
  void run(const std::stop_token& stop);

  std::size_t queue_depth_ = kDefaultQueueDepth;
  std::unique_ptr<State> state_;
  Layout layout_ = Layout::P010;
  Upload upload_ = Upload::Host;
  ColorInfo color_;
  std::string encoder_;
  double pixel_shape_ = 1.0;
  std::filesystem::path output_;
  mutable std::mutex mutex_;
  std::condition_variable_any wake_;
  std::deque<Picture> queue_;       // under mutex_
  bool finishing_ = false;          // under mutex_: no more images, flush and close
  bool done_ = false;               // under mutex_: the thread has finished (closed, or refused)
  bool placed_ = false;             // under mutex_: the finished file is at its destination
  std::optional<Refusal> failure_;  // under mutex_
  std::string warning_;             // under mutex_
  std::atomic<std::int64_t> frames_{0};
  std::atomic<std::int64_t> repeated_{0};
  std::atomic<std::int64_t> bytes_{0};
  std::jthread thread_;
};

}  // namespace kirari::exporter
