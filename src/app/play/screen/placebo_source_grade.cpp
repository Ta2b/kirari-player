// The grade before the warp (source_grade.h), on the libplacebo side: two images on the ring protocol
// (core/ring.h), the input the backend writes and the output it reads back, a separate grade. A source goes
// straight through it (Grade::draw); a renderer serves what that cannot do, debanding and the conversions
// Grade::takes() refuses. Everything runs on the upscaling thread; pl_gpu is safe there
// (pl_gpu_limits.thread_safe under Vulkan).
#include <chrono>
#include <format>
#include <string>
#include <string_view>
#include <utility>

#include "app/play/screen/placebo_impl.h"
#include "chain/run/source_grade.h"
#include "core/log.h"

namespace kirari::app::play {
namespace {

constexpr std::uint32_t kIn = 0;
constexpr std::uint32_t kOut = 1;
// The slot number the backend sees for these two images. They carry the generation of the screen's ring, and
// the CUDA backend recognizes an imported slot by its number alone within the generation (CudaBackend::slot):
// with 0 and 1, it would write into the screen's slots 0 and 1 and wait on their semaphores, and playback
// would freeze. The last two numbers (64 at most) stay outside the ring.
constexpr std::uint32_t kBackendIndex = 62;

pl_frame frame_of(pl_tex tex, const pl_color_space& color) {
  pl_frame frame{};
  frame.num_planes = 1;
  frame.planes[0].texture = tex;
  frame.planes[0].components = 3;
  frame.planes[0].component_mapping[0] = 0;
  frame.planes[0].component_mapping[1] = 1;
  frame.planes[0].component_mapping[2] = 2;
  frame.repr = pl_color_repr_rgb;
  frame.color = color;
  frame.crop = {0, 0, static_cast<float>(tex->params.w), static_cast<float>(tex->params.h)};
  return frame;
}

class PlaceboSourceGrader final : public SourceGrader {
 public:
  PlaceboSourceGrader(pl_gpu gpu, pl_log log, std::shared_ptr<SourceGradeShare> share, bool external,
                      std::uint32_t generation)
      : gpu_(gpu), log_(log), share_(std::move(share)), external_(external), generation_(generation) {}
  PlaceboSourceGrader(const PlaceboSourceGrader&) = delete;
  PlaceboSourceGrader& operator=(const PlaceboSourceGrader&) = delete;
  PlaceboSourceGrader(PlaceboSourceGrader&&) = delete;
  PlaceboSourceGrader& operator=(PlaceboSourceGrader&&) = delete;
  ~PlaceboSourceGrader() override {
    // Also without any graded frame: the measurement then says why the screen graded everything.
    if (graded_ > 0 || left_ > 0) {
      log_channel("app")->info(
          "grade before the warp: {} source frames graded, GPU mean {:.3f} ms, expected input {:.2f} ms "
          "({} too late); {} left to the screen{}",  // i18n-ok: log
          graded_, timed_ > 0 ? static_cast<double>(gpu_ns_) / 1e6 / static_cast<double>(timed_) : 0.0,
          graded_ > 0 ? static_cast<double>(wait_ns_) / 1e6 / static_cast<double>(graded_) : 0.0,
          late_inputs_, left_, left_ > 0 ? std::format(" ({})", left_why_) : std::string());
    }
    ring_.clear(gpu_);
    pl_renderer_destroy(&renderer_);
    pl_dispatch_destroy(&dispatch_);
    grade_.reset();
  }

  std::expected<std::uint32_t, Refusal> grade(gpu::KernelOps& ops, const gpu::Tensor& rgb, bool debanded,
                                              const GradedSource& /*source*/) override {
    const SourceGradeState state = share_->get();
    if (!state.params) {
      ++left_;
      left_why_ = state.off;
      return 0U;
    }
    if (rgb.shape.dims.size() != 4) return refuse(RefusalCode::ShapeInvalid, "grade before the warp: tensor");
    const int width = static_cast<int>(rgb.shape.dims[3]);
    const int height = static_cast<int>(rgb.shape.dims[2]);
    if (auto ok = open(width, height); !ok) return std::unexpected(std::move(ok.error()));
    if (auto ok = follow(state); !ok) return std::unexpected(std::move(ok.error()));

    // Input: the backend writes (waiting for its release, odd signal), libplacebo reads it then returns it.
    const std::uint64_t in_ready = in_ready_ == 0 ? 1 : in_ready_ + 2;
    if (auto ok = ops.write_ring(rgb, slots_[kIn], {.wait_value = in_ready - 1, .signal_value = in_ready});
        !ok)
      return std::unexpected(std::move(ok.error()));
    in_ready_ = in_ready;
    const RingFrame in{.slot = kIn, .generation = ring_generation_, .ready_value = in_ready};
    const RingFrame out{.slot = kOut, .generation = ring_generation_, .ready_value = out_free_};
    wait_input(in);
    auto in_tex = ring_.acquire(gpu_, in);
    if (!in_tex) return std::unexpected(std::move(in_tex.error()));
    auto out_tex = ring_.acquire(gpu_, out);
    if (!out_tex) {
      ring_.retire(gpu_, in);
      return std::unexpected(std::move(out_tex.error()));
    }
    const bool drawn = render(*in_tex, *out_tex, state, state.deband && !debanded);
    // Returned to the backend even after a failure: the semaphores' values stay increasing.
    const SlotFree in_back = ring_.retire(gpu_, in);
    const SlotFree out_back = ring_.retire(gpu_, out);
    const std::uint64_t out_ready = out_free_ + 1;
    out_free_ = out_ready + 1;
    // A refused handover leaves a semaphore below the value the next write waits for: the stage would freeze.
    // Refused instead, the grade goes back to the screen (upscale_span.cpp).
    if (in_back.generation == UINT32_MAX || out_back.generation == UINT32_MAX || ring_.lost())
      return refuse(RefusalCode::VendorCallFailed,
                    "grade before the warp: an image could not be handed back");
    if (!drawn) return refuse(RefusalCode::VendorCallFailed, "grade before the warp: render refused");
    // Output: libplacebo has written it (odd signal), the backend reads it back into the tensor then releases
    // it.
    if (auto ok = ops.read_ring(slots_[kOut], {.wait_value = out_ready, .signal_value = out_free_}, rgb); !ok)
      return std::unexpected(std::move(ok.error()));
    ++graded_;
    return state.output;
  }

  std::uint64_t revision() const override { return share_->revision(); }

 private:
  // The input waited for on the host before submitting the grade. Submitted at once, the grade waits for CUDA
  // in libplacebo's only VkQueue, the screen's, and each composition submitted meanwhile stays behind it: 133
  // images a second instead of 155 (TemporalFix + SPAN + RIFE 4.25 to 165 Hz, HDR). This thread has nothing
  // else to submit before: the rest of the CUDA queue waits for the grade's output anyway. Beyond the delay,
  // the grade goes out as before.
  void wait_input(const RingFrame& in) {
    // Facing Vulkan too: its ring write signals a semaphore from elsewhere, so its batch goes out at once
    // (BackendQueue::submit). Submitted without waiting, the grade froze presentation under Vulkan: GPU at 0
    // % and swap_buffers blocked for 4 s, on 8 runs out of 22 in HDR10 (DistilDRBA ×2 + SPAN b8f64 +
    // TemporalFix, RTX 4070 Ti, driver 620.85.02), none in SDR, without the grade before the warp.
    constexpr std::uint64_t kInputWaitNs = 250'000'000;
    const auto start = std::chrono::steady_clock::now();
    if (!ring_.wait_ready(in, kInputWaitNs)) ++late_inputs_;
    wait_ns_ += static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start)
            .count());
  }

  // The two images at the size of the screen's ring slots; rebuilt if it changes.
  std::expected<void, Refusal> open(int width, int height) {
    if (!slots_.empty() && slots_[kIn].width == width && slots_[kIn].height == height) return {};
    // The output may be pl_render_image's target: without renderable, libplacebo refuses it.
    auto slots = ring_.create(gpu_, width, height, 2, external_, RingFormat::Rgba16Unorm, true);
    if (!slots) return std::unexpected(std::move(slots.error()));
    ring_generation_ = slots->front().generation;
    // The backend has only one ring generation at a time (the most recent one removes the others' views):
    // these two images carry that of the screen's ring.
    for (RingSlotDesc& slot : *slots) {
      slot.generation = generation_;
      slot.index += kBackendIndex;
    }
    slots_ = std::move(*slots);
    in_ready_ = 0;
    out_free_ = 0;
    if (dispatch_ == nullptr) dispatch_ = pl_dispatch_create(log_, gpu_);
    if (dispatch_ == nullptr) return refuse(RefusalCode::VendorCallFailed, "pl_dispatch_create");
    pl_dispatch_callback(dispatch_, this, [](void* priv, const pl_dispatch_info* pass) {
      static_cast<PlaceboSourceGrader*>(priv)->gpu_ns_ += pass->last;
    });
    return {};
  }

  // The separate grade follows the screen's: its LUTs (by identity), its parameters, the output pass.
  std::expected<void, Refusal> follow(const SourceGradeState& state) {
    if (!state.params) return {};  // without a grade, nothing to follow (the caller has already set it aside)
    const render::GradeParams& wanted = *state.params;
    if (!grade_) {
      auto made = render::Grade::create(gpu_);
      if (!made) return std::unexpected(std::move(made.error()));
      grade_.emplace(std::move(*made));
      looks_.reset();
    }
    render::Grade& grade = *grade_;
    if (!looks_ || *looks_ != state.looks) {
      if (auto ok = grade.set_looks(state.looks); !ok) return ok;
      looks_ = state.looks;
    }
    if (grade.params() != wanted) grade.set_params(wanted);
    grade.set_kwin_match(state.kwin);
    return {};
  }

  bool render(pl_tex in, pl_tex out, const SourceGradeState& state, bool deband) {
    if (!grade_) return false;  // follow() applies the grade before any render
    render::Grade& grade = *grade_;
    ++timed_;
    if (!deband && grade.takes(state.source, state.target)) {
      pl_dispatch_reset_frame(dispatch_);
      return grade.draw(dispatch_, in, out);
    }
    return render_converted(grade, in, out, state, deband);
  }

  // The same through a renderer, which converts and debands before the grade's hooks.
  bool render_converted(render::Grade& grade, pl_tex in, pl_tex out, const SourceGradeState& state,
                        bool deband) {
    if (renderer_ == nullptr) renderer_ = pl_renderer_create(log_, gpu_);
    if (renderer_ == nullptr) return false;
    static const pl_deband_params kQuietDeband = [] {
      pl_deband_params quiet = pl_deband_default_params;
      quiet.grain = 0.0F;
      return quiet;
    }();
    pl_render_params params = pl_render_default_params;
    params.dither_params = nullptr;  // RGBA16: the screen will dither to its output
    if (deband) params.deband_params = &kQuietDeband;
    const std::span<const pl_hook* const> hooks = grade.hooks();
    params.hooks = hooks.data();
    params.num_hooks = static_cast<int>(hooks.size());
    params.info_priv = this;
    params.info_callback = [](void* priv, const pl_render_info* info) {
      if (info->stage != PL_RENDER_STAGE_FRAME || info->pass == nullptr) return;
      static_cast<PlaceboSourceGrader*>(priv)->gpu_ns_ += info->pass->last;
    };
    const pl_frame image = frame_of(in, state.source);
    const pl_frame target = frame_of(out, state.target);
    // A step left out after a failure (the grade itself) still returns true: the frame would be taken for a
    // graded one.
    return pl_render_image(renderer_, &image, &target, &params) &&
           pl_renderer_get_errors(renderer_).errors == PL_RENDER_ERR_NONE;
  }

  pl_gpu gpu_;
  pl_log log_;
  std::shared_ptr<SourceGradeShare> share_;  // read at each source, and the effects mask is noted there
  bool external_;
  std::uint32_t generation_;
  PlaceboRing ring_;
  std::uint32_t ring_generation_ = 0;
  std::vector<RingSlotDesc> slots_;
  std::uint64_t in_ready_ = 0;  // last ready value of the input (odd), 0 before the first
  std::uint64_t out_free_ = 0;  // value at which the output is free (even), 0 before the first render
  pl_dispatch dispatch_ = nullptr;
  pl_renderer renderer_ = nullptr;  // made at the first source the grade cannot take itself
  std::optional<render::Grade> grade_;
  std::optional<std::array<std::shared_ptr<const render::CubeLut>, render::kLookSlots>> looks_;
  std::uint64_t graded_ = 0;
  std::uint64_t gpu_ns_ = 0;
  std::uint64_t timed_ = 0;
  std::uint64_t left_ = 0;     // frames left to the screen: nothing published to grade
                               // (SourceGradeState::off)
  std::uint64_t wait_ns_ = 0;  // waiting for the input on the host (wait_input)
  std::uint64_t late_inputs_ = 0;
  std::string_view left_why_;  // the last reason
};

}  // namespace

std::shared_ptr<SourceGrader> PlaceboScreen::source_grader(bool external, std::uint32_t generation) {
  // The chain that opens starts before its first presentation: until then, what was published is the grade of
  // the video before it (its source, its output). The screen grades these first sources itself.
  impl_->source_grade_share->put({.off = "nothing presented yet"});
  return std::make_shared<PlaceboSourceGrader>(impl_->vk->gpu, impl_->log, impl_->source_grade_share,
                                               external, generation);
}

}  // namespace kirari::app::play
