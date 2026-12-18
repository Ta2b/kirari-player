// An export's video encoder: the first candidate of encoder_choice.h that opens, its images received in host
// memory (uploaded to VA-API or Vulkan surfaces, or to CUDA memory, when it asks) or already in CUDA memory
// (NVENC reads them as is), its packets returned one by one. Internal to the module.
#pragma once

#include <expected>
#include <functional>
#include <string>

#include "core/frame.h"
#include "core/types.h"
#include "export/av_handles.h"
#include "export/encoder_choice.h"

namespace kirari::exporter {

// What writing (export_writer.cpp) expects from an open encoder. VideoEncoder is one through FFmpeg; the
// writing tests use a fake encoder that keeps N images before returning them, like NVENC with its lookahead
// (export_writer_test.cpp).
class FrameEncoder {
 public:
  using PacketSink = std::function<std::expected<void, Refusal>(AVPacket&)>;

  FrameEncoder() = default;
  FrameEncoder(const FrameEncoder&) = delete;
  FrameEncoder& operator=(const FrameEncoder&) = delete;
  FrameEncoder(FrameEncoder&&) = default;
  FrameEncoder& operator=(FrameEncoder&&) = default;
  virtual ~FrameEncoder() = default;

  virtual const AVCodecContext& context() const = 0;
  virtual Layout layout() const = 0;
  virtual Upload upload() const = 0;                // how the open encoder receives its images
  virtual AVBufferRef* frames_context() const = 0;  // nullptr for a host encoder
  virtual bool shared_device() const = 0;
  virtual const std::string& label() const = 0;  // "NVENC (hevc_nvenc)"
  // Encodes an image in layout()'s format, dated in context()'s time base: in host memory, uploaded to the
  // device if the encoder asks; or already in the device's format (AV_PIX_FMT_CUDA, hw_frames_ctx set on
  // frames_context()), sent as is. nullptr flushes the encoder. Each ready packet goes through sink. Refused:
  // EncodeFailed.
  virtual std::expected<void, Refusal> encode(AVFrame* frame, const PacketSink& sink) = 0;
};

struct EncoderSetup {
  int width = 0;
  int height = 0;
  int fps_num = 0;
  int fps_den = 1;
  AVRational sample_aspect{0, 1};  // the source's; {0, 1}: unknown
  ColorInfo color;
  Codec codec = Codec::Hevc;
  Quality quality = Quality::VeryHigh;
  GpuVendor vendor = GpuVendor::Other;
  // CUDA ordinal of the render GPU, for an encoder that reads CUDA memory (Upload::Cuda): its primary
  // context, that of the kernels and the export; -1: unknown, device 0.
  int cuda_ordinal = -1;
  // The render Vulkan device (AVHWDeviceContext, borrowed), for a Vulkan Video encoder: its images are
  // rendered there (shared_device()). nullptr: the encoder creates its own.
  AVBufferRef* vulkan_device = nullptr;
  // Encoder images the export holds outside it (caller's buffers and writing queue, WriterConfig): the CUDA
  // pool allocates them on top of those NVENC keeps.
  int held_frames = 10;
};

class VideoEncoder final : public FrameEncoder {
 public:
  // Refused: EncoderUnavailable, with each candidate tried and its reason.
  static std::expected<VideoEncoder, Refusal> open(const EncoderSetup& setup);

  const AVCodecContext& context() const override { return *ctx_; }
  Layout layout() const override { return layout_; }
  Upload upload() const override { return upload_; }
  AVBufferRef* frames_context() const override { return ctx_->hw_frames_ctx; }
  // Vulkan on the render device: its images (frames_context()) are rendered into their planes when the GPU
  // allows it (COLOR_ATTACHMENT), and sent as is (AV_PIX_FMT_VULKAN).
  bool shared_device() const override { return shared_; }
  const std::string& label() const override { return label_; }

  std::expected<void, Refusal> encode(AVFrame* frame, const PacketSink& sink) override;

 private:
  VideoEncoder() = default;
  std::expected<void, Refusal> drain(const PacketSink& sink);

  BufferPtr device_;  // the encoder's CUDA, VA-API or Vulkan device; empty for a host encoder
  CodecContextPtr ctx_;
  FramePtr hw_frame_;
  PacketPtr packet_;
  Upload upload_ = Upload::Host;
  Layout layout_ = Layout::P010;
  bool shared_ = false;
  std::string label_;
};

}  // namespace kirari::exporter
