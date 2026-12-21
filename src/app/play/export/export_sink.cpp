// The export's CUDA sink; the contract is in export_sink.h.
#include "app/play/export/export_sink.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <format>
#include <thread>
#include <utility>

extern "C" {
#include <libavutil/frame.h>
#include <libavutil/hwcontext.h>
}

#include "core/log.h"

namespace kirari::app::play {
namespace {

kernels::Matrix matrix_of(ColorMatrix matrix) {
  switch (matrix) {
    case ColorMatrix::Bt601:
      return kernels::Matrix::Bt601;
    case ColorMatrix::Bt2020Ncl:
      return kernels::Matrix::Bt2020Ncl;
    case ColorMatrix::Bt709:
    case ColorMatrix::Rgb:
      break;
  }
  return kernels::Matrix::Bt709;
}

kernels::Siting siting_of(ChromaSiting siting) {
  switch (siting) {
    case ChromaSiting::Center:
      return kernels::Siting::Center;
    case ChromaSiting::TopLeft:
      return kernels::Siting::TopLeft;
    case ChromaSiting::Left:
      break;
  }
  return kernels::Siting::Left;
}

}  // namespace

FrameSource pool_frames(AVBufferRef* frames) {
  return [frames]() -> std::expected<exporter::OwnedFrame, Refusal> {
    exporter::OwnedFrame frame(av_frame_alloc());
    if (!frame) return refuse(RefusalCode::GpuMemoryExhausted, "export: encoder frame");
    // The encoder's pool grows on demand (VideoEncoder allocates it ahead for the export).
    if (const int err = av_hwframe_get_buffer(frames, frame.get(), 0); err < 0) {
      return refuse(RefusalCode::GpuMemoryExhausted, std::format("export: av_hwframe_get_buffer: {}", err));
    }
    return frame;
  };
}

std::optional<std::string> sink_blocker(bool yuv_targets, bool cuda_frames, exporter::Layout layout,
                                        ColorMatrix matrix, ExportSize size, ExportSize chain, bool graded,
                                        bool av1_grain) {
  if (graded) return "anime HDR grade applied at render";
  if (av1_grain) return "AV1 grain added back at render";
  if (!yuv_targets) return "the backend does not write YUV";
  if (!cuda_frames) return "the encoder does not read CUDA memory";
  if (layout != exporter::Layout::P010 && layout != exporter::Layout::Nv12)
    return "encoder layout other than P010 or NV12";
  if (matrix == ColorMatrix::Rgb) return "stream tagged RGB";
  if (size != chain) {
    return std::format("encoded size {}x{} differs from the chain output {}x{}", size.width, size.height,
                       chain.width, chain.height);
  }
  return std::nullopt;
}

ExportSinkSetup sink_setup(FrameSource frames, ExportSize size, exporter::Layout layout,
                           const ColorInfo& color, std::uint32_t slots) {
  return ExportSinkSetup{
      .frames = std::move(frames),
      .width = size.width,
      .height = size.height,
      .format = layout == exporter::Layout::Nv12 ? kernels::Format::Nv12 : kernels::Format::P010,
      .matrix = matrix_of(color.matrix),
      .range = color.range == ColorRange::Full ? kernels::Range::Full : kernels::Range::Limited,
      .siting = siting_of(color.siting),
      .slots = slots};
}

ExportSink::ExportSink(ExportSinkSetup setup) : setup_(std::move(setup)) {}

std::expected<std::shared_ptr<ExportSink>, Refusal> ExportSink::open(ExportSinkSetup setup) {
  if (setup.slots == 0 || setup.slots > kMaxRingSlots)
    return refuse(RefusalCode::FieldOutOfRange, std::format("export: 1 to {} slots", kMaxRingSlots));
  if (!kernels::valid_frame_dimension(setup.width) || !kernels::valid_frame_dimension(setup.height)) {
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("export: {}x{}, even dimensions expected", setup.width, setup.height));
  }
  if (setup.format != kernels::Format::Nv12 && setup.format != kernels::Format::P010)
    return refuse(RefusalCode::FormatUnsupported, "export: NV12 or P010 expected");
  if (!setup.frames) return refuse(RefusalCode::FieldOutOfRange, "export: no frame source");
  std::shared_ptr<ExportSink> sink(new ExportSink(std::move(setup)));
  const ExportSinkSetup& s = sink->setup_;
  for (std::uint32_t i = 0; i < s.slots; ++i) {
    auto frame = s.frames();
    if (!frame) return std::unexpected(std::move(frame.error()));
    const AVFrame& made = **frame;
    sink->frames_.push_back(std::move(*frame));  // returned by the destructor, even when refused
    if (auto ok = sink->check(made); !ok) return std::unexpected(std::move(ok.error()));
    sink->descs_.push_back(
        RingSlotDesc{.index = i, .generation = s.generation, .width = s.width, .height = s.height});
  }
  sink->issued_.assign(s.slots, 0);
  return sink;
}

ExportSink::~ExportSink() {
  // The writes promised and not yet signalled: the GPU may still be writing their frames. The wait lasts as
  // long as signals keep coming.
  const auto stall = std::chrono::microseconds(kStallTimeoutUs);
  auto until = std::chrono::steady_clock::now() + stall;
  std::uint64_t seen = signalled();
  bool drained = false;
  while (!lost_.load(std::memory_order_relaxed)) {
    drained = true;
    {
      const std::scoped_lock lock(mutex_);
      for (std::size_t i = 0; i < issued_.size(); ++i)
        drained = drained && fences_->done[i].load(std::memory_order_acquire) >= issued_[i];
    }
    if (drained) break;
    const auto now = std::chrono::steady_clock::now();
    if (const std::uint64_t now_seen = signalled(); now_seen != seen) {
      seen = now_seen;
      until = now + stall;
    }
    if (now >= until) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  if (!drained) {
    // A backend callback can still come: its signals and the frames stay, lost.
    log_channel("app")->warn("export: YUV writes never signalled, their frames are not rendered");
    [[maybe_unused]] const Fences* kept = fences_.release();
    for (exporter::OwnedFrame& frame : frames_) [[maybe_unused]]
      const AVFrame* lost = frame.release();
    return;
  }
}

std::uint64_t ExportSink::signalled() const {
  std::uint64_t sum = 0;
  for (std::uint32_t i = 0; i < setup_.slots; ++i) sum += fences_->done[i].load(std::memory_order_acquire);
  return sum;
}

std::expected<void, Refusal> ExportSink::check(const AVFrame& frame) const {
  const std::size_t row =
      static_cast<std::size_t>(setup_.width) * static_cast<std::size_t>(kernels::info(setup_.format).bytes);
  for (int p = 0; p < 2; ++p) {
    if (frame.data[p] == nullptr || frame.linesize[p] <= 0 ||
        static_cast<std::size_t>(frame.linesize[p]) < row)
      return refuse(RefusalCode::ShapeInvalid, std::format("export: plane {} of the encoder frame", p));
  }
  if (frame.width != setup_.width || frame.height != setup_.height) {
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("export: encoder frame {}x{} instead of {}x{}", frame.width, frame.height,
                              setup_.width, setup_.height));
  }
  return {};
}

gpu::YuvTarget ExportSink::target(std::uint32_t slot, std::uint64_t done_value) const {
  const std::scoped_lock lock(mutex_);
  if (slot >= frames_.size()) return {};  // write_yuv refuses an empty target
  const AVFrame& frame = *frames_[slot];
  issued_[slot] = std::max(issued_[slot], done_value);
  // In CUDA memory, data is the device address: FFmpeg does not dereference it.
  return gpu::YuvTarget{.luma = std::bit_cast<std::uintptr_t>(frame.data[0]),
                        .chroma = std::bit_cast<std::uintptr_t>(frame.data[1]),
                        .luma_pitch = static_cast<std::size_t>(frame.linesize[0]),
                        .chroma_pitch = static_cast<std::size_t>(frame.linesize[1]),
                        .width = setup_.width,
                        .height = setup_.height,
                        .format = setup_.format,
                        .matrix = setup_.matrix,
                        .range = setup_.range,
                        .siting = setup_.siting,
                        .dither = kernels::Dither::Bayer8,
                        .done = &fences_->done[slot],
                        .done_value = done_value};
}

bool ExportSink::ready(const RingFrame& frame) const {
  return frame.slot < setup_.slots &&
         fences_->done[frame.slot].load(std::memory_order_acquire) >= frame.ready_value;
}

std::expected<exporter::OwnedFrame, Refusal> ExportSink::take(std::uint32_t slot) {
  if (slot >= setup_.slots) return refuse(RefusalCode::FieldOutOfRange, std::format("export: slot {}", slot));
  auto fresh = setup_.frames();
  if (!fresh) return std::unexpected(std::move(fresh.error()));
  if (auto ok = check(**fresh); !ok) return std::unexpected(std::move(ok.error()));
  const std::scoped_lock lock(mutex_);
  return std::exchange(frames_[slot], std::move(*fresh));
}

}  // namespace kirari::app::play
