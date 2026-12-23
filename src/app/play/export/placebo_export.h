// The export as the screen sees it: each ring frame rendered by libplacebo at the output size, in the
// encoder's layout (YUV 4:2:0, 10 bits in P010 or in separate planes), with its best scaling filters, then
// copied without waiting into buffers the encoder reads as is. No subtitles, no interface: the ring frame as
// the chain made it, at least as fine as on screen. The screen's finishing passes go through it in the
// screen's order (placebo_screen.cpp, video_hooks): AV1 grain, Anime4K, which the screen holds for the open
// chain (PlaceboScreen::set_anime4k) and which doubles the ring's work frame to the encoded size, on an SDR
// source only, sharpening, then the anime HDR grade when the export asks for it (FrameExportSetup::grade): a
// grade of its own, on an HDR10 or SDR BT.709 target. Debanding and peak detection follow the screen's rules
// too. Only the flash limiter and the final window filter stay out. A frame of another pixel shape than the
// file's is placed between black bars (frame_area.h).
//
// Three paths. For NVENC, device buffers exported to CUDA: the planes are copied into them on the GPU, then
// by a CUDA copy into a frame of the encoder's pool, and the buffer leaves again at once; nothing goes back
// through the host. (The encoder keeps each frame for its lookahead, dozens: read in place, the handful of
// buffers would run out and the export would freeze.) For Vulkan Video on the screen's device, rendering goes
// directly into the planes of the encoder's frames, synchronized by their semaphore
// (placebo_export_vulkan.cpp). Otherwise, host buffers read back from the GPU, which the encoder reads (FFV1)
// or uploads to its surfaces (VA-API, Vulkan without sharing).
//
// The slot goes back to the gpu thread as soon as the render is submitted: the copy reads the output
// textures, not the ring. The buffers rotate: render and copy → ready → read by the encoder → free.
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include <libplacebo/gpu.h>
#include <libplacebo/renderer.h>

#include "app/play/screen/placebo_screen.h"
#include "core/frame.h"
#include "core/gpu_device.h"
#include "core/ring.h"
#include "core/types.h"
#include "export/export_writer.h"
#include "media/cuda_driver.h"
#include "render/film_grain.h"
#include "render/grade.h"
#include "render/grade_params.h"
#include "render/sharpen.h"

struct AVBufferRef;
struct AVFrame;

namespace kirari::app::play {

// CUDA ordinal of the rendering device, for the encoder that reads CUDA memory (NVENC); -1 without CUDA:
// another vendor's GPU, missing driver, or device not found by its UUID.
int export_cuda_ordinal(const GpuDevice& device);

// How each frame is rendered: libplacebo's finest filters (EWA Lanczos), dithering to the output's depth, and
// black bars drawn around a frame that does not fill the picture.
pl_render_params export_render_params();

struct FrameExportSetup {
  int width = 0;  // encoded size, even
  int height = 0;
  exporter::Layout layout = exporter::Layout::P010;
  ColorInfo color;  // that of the ring frames, kept as is
  // The encoder's CUDA frames context (ExportWriter::cuda_frames(), borrowed): device buffers exported to
  // CUDA, copied into its frames. If the export or the import fails, host buffers as for the other encoders:
  // the encoder uploads its frames itself.
  AVBufferRef* cuda_frames = nullptr;
  // The frames context of the Vulkan Video encoder on the screen's device (ExportWriter::vulkan_frames(),
  // borrowed): the frames are rendered into its planes and entrusted as is. If their planes cannot be
  // rendered on this GPU, host buffers.
  AVBufferRef* vulkan_frames = nullptr;
  // Conversion buffers (Vulkan encoder frames rendered and not yet entrusted, for vulkan_frames), from 1 to
  // FrameExport::kMaxBuffers: 11 in the "throughput" profile (export_depth.h).
  std::size_t buffers = 7;
  // The export's anime HDR grade (export_job.h, export_grade): its parameters for the target, PQ BT.2020 at
  // peak grade->peak (grade_pq) or SDR BT.1886, and its look's LUT stack; nothing: the ring frame as is.
  // color must then be this target's tag (export_color).
  std::optional<render::GradeParams> grade;
  bool grade_pq = false;
  std::array<std::shared_ptr<const render::CubeLut>, render::kLookSlots> looks{};
  // The AV1 grain set aside at decode time (RingFrame::grain), put back as on screen before Anime4K and the
  // grade, at the Grain setting: 0 to 100 % (docs/av1-grain.md).
  int grain_percent = 100;
  // The Debanding box: libplacebo debands a frame the engine did not deband before SPAN
  // (RingFrame::debanded), without its grain under the grade, as on screen.
  bool deband = false;
  // Sharpening, 0 to 100 % (render/sharpen.h), on the screen's pass.
  int sharpness = 0;
};

class FrameExport {
 public:
  static constexpr std::size_t kMaxBuffers = 12;

  // Refusals: missing texture format or one without render or readback (FeatureUnavailable), memory.
  static std::expected<std::unique_ptr<FrameExport>, Refusal> open(PlaceboScreen& screen,
                                                                   const FrameExportSetup& setup);
  // Why setup.grade would not open on this GPU (its hooks, a look LUT), checked before the writer opens: a
  // refused grade then leaves a file without the grade, tagged with the source's colour, instead of
  // stopping the export.
  static std::optional<Refusal> grade_problem(PlaceboScreen& screen, const FrameExportSetup& setup);
  // Waits for the copies in progress. The buffers still read by the encoder must be returned before: the
  // writing (ExportWriter) goes first.
  ~FrameExport();
  FrameExport(const FrameExport&) = delete;
  FrameExport& operator=(const FrameExport&) = delete;

  bool cuda() const { return cuda_.has_value(); }      // the frames are copied into the encoder's
  bool vulkan() const { return vulkan_.has_value(); }  // rendered into the encoder's frames
  bool has_room() const;                               // a free buffer: convert() can follow
  // Renders the ring frame into a free buffer and starts its copy. shape: its pixel shape over the file's, 1
  // when they are the same (frame_area.h). The slot is returned in every case: freed, to post to the gpu
  // thread. failure: VendorCallFailed, or SequenceOrder without a free buffer.
  struct Converted {
    SlotFree freed;
    std::optional<Refusal> failure;
  };
  Converted convert(const RingFrame& frame, double shape);
  // The oldest copied frame, in the order of the convert() calls, entrusted to push; if push refuses it, it
  // stays ready. false: nothing ready, or refused. Refusals: the copy to the encoder's frame (CUDA:
  // GpuMemoryExhausted, HwDecodeUnavailable naming the call).
  std::expected<bool, Refusal> deliver(const std::function<bool(exporter::Picture&&)>& push);
  // No frame being copied, rendered or ready.
  bool idle() const {
    return order_.empty() && (!vulkan_ || vulkan_->pending.empty()) && (!cuda_ || cuda_->pending.empty());
  }

 private:
  struct Buffer {
    std::uint8_t* data = nullptr;  // host, aligned to 4 KiB: the readback can import it without a copy
    pl_buf buf = nullptr;          // or device, exported to CUDA (null data)
    media::ImportedMemory memory;  // its CUDA address
    int planes_done = 0;           // finished host plane readbacks (libplacebo callbacks)
    std::size_t set = 0;           // the plane set read back (planes_)
    bool in_flight = false;        // being copied or ready
    std::int64_t pts_us = 0;
    std::atomic<bool> held{false};  // read by the encoder, returned by Picture::release
  };
  // An encoder frame, rendered or copied, to entrust to it with its instant.
  struct Pending {
    exporter::OwnedFrame frame;
    std::int64_t pts_us = 0;
  };
  struct Cuda {
    std::shared_ptr<media::CudaDriver> driver;
    media::PrimaryContext primary;  // held: the buffers are returned after the encoder
    std::uintptr_t stream = 0;      // non-blocking stream of the copies to the pool's frames
    AVBufferRef* frames = nullptr;  // own reference on the encoder's frames context
    std::deque<Pending> pending;    // copied, to entrust in order
  };
  // The Vulkan Video encoder's frames: one frame taken from the pool per render, its two planes wrapped in
  // textures (reused as long as the frame comes back from the pool), rendered between a wait and a signal of
  // its semaphore, then entrusted to the writing with the frame.
  struct VulkanFrames {
    AVBufferRef* frames = nullptr;  // own reference on the frames context
    struct Wrap {
      std::uint64_t image = 0;  // VkImage
      std::array<pl_tex, 2> planes{};
    };
    std::vector<Wrap> wraps;
    std::deque<Pending> pending;  // rendered, to entrust in order
  };
  FrameExport(PlaceboScreen& screen, const FrameExportSetup& setup);
  // The device buffers, exported then imported into the primary context of the rendering GPU, and the stream
  // of their copies to the frames of frames. Refusals: FeatureUnavailable (no buffer export), those of the
  // CUDA driver, GpuMemoryExhausted.
  std::expected<void, Refusal> open_cuda(pl_gpu gpu, AVBufferRef* frames);
  // The grade of setup.grade and its target. Refusals: the grade's hooks or a LUT do not read.
  std::expected<void, Refusal> open_grade(pl_gpu gpu);
  void close_cuda(pl_gpu gpu);
  // The ready buffers each copied into a frame of the encoder's pool, then the oldest copied frame entrusted.
  std::expected<bool, Refusal> deliver_cuda(Cuda& c, const std::function<bool(exporter::Picture&&)>& push);
  // A frame taken from the pool, the buffer's planes copied into it, the copy finished.
  std::expected<exporter::OwnedFrame, Refusal> copy_to_pool(const Cuda& c, const Buffer& buffer);
  // The encoder's frames: a trial frame taken from the pool, its planes wrapped and renderable. Refusals
  // FeatureUnavailable (plane format, no render), VendorCallFailed.
  std::expected<void, Refusal> open_vulkan(pl_gpu gpu, AVBufferRef* frames);
  void close_vulkan(pl_gpu gpu);
  std::expected<std::array<pl_tex, 2>, Refusal> wrap_planes(VulkanFrames& v, pl_gpu gpu,
                                                            const AVFrame& frame);
  Converted convert_vulkan(VulkanFrames& v, const RingFrame& frame, double shape);
  bool deliver_vulkan(VulkanFrames& v, const std::function<bool(exporter::Picture&&)>& push);
  // Renders the ring frame into these output planes (one per plane of the layout; packed: 10-bit planes in
  // 16, rx10) and returns the slot.
  Converted render(const RingFrame& frame, double shape, std::span<const pl_tex> targets, bool packed);
  bool ready(Buffer& buffer);

  PlaceboScreen& screen_;
  FrameExportSetup setup_;
  pl_renderer renderer_ = nullptr;
  std::unique_ptr<render::FilmGrain> grain_ = std::make_unique<render::FilmGrain>();
  std::optional<render::Grade> grade_;      // setup.grade applied: its hooks after Anime4K's
  std::optional<render::Sharpen> sharpen_;  // setup.sharpness above 0
  pl_color_space graded_color_{};           // the grade's target: HDR10 or BT.709
  // Two sets of output planes, one after the other: rendering a frame does not wait for the readback of the
  // previous one (separate transfer queue on most GPUs).
  static constexpr std::size_t kPlaneSets = 2;
  std::array<std::array<pl_tex, 3>, kPlaneSets> planes_{};
  std::size_t next_set_ = 0;
  int plane_count_ = 0;
  std::array<std::size_t, 3> offsets_{};  // the planes one after the other: chroma after luma, same pitch
  std::array<std::size_t, 3> pitches_{};
  std::array<std::size_t, 3> row_bytes_{};  // useful bytes of a line of each plane, and lines
  std::array<int, 3> rows_{};
  std::size_t bytes_ = 0;
  bool async_ = true;  // host readback by callback; otherwise blocking (GPU without callbacks)
  std::optional<Cuda> cuda_;
  std::optional<VulkanFrames> vulkan_;
  std::array<Buffer, kMaxBuffers> storage_;
  std::span<Buffer> buffers_;      // the first setup.buffers of storage_
  std::deque<std::size_t> order_;  // buffers being copied or ready, in convert() order
};

}  // namespace kirari::app::play
