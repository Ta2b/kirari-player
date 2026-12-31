// Details of PlaceboScreen, shared by its files: the ring exported to CUDA, the layers (subtitles, OSD) and
// the screen's state (PlaceboScreen::Impl). Internal to placebo_*.cpp.
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <libplacebo/cache.h>
#include <libplacebo/dispatch.h>
#include <libplacebo/log.h>
#include <libplacebo/renderer.h>
#include <libplacebo/swapchain.h>
#include <libplacebo/vulkan.h>
#include <spdlog/logger.h>

#include "app/play/player/links.h"
#include "app/play/screen/graded_outputs.h"
#include "app/play/screen/placebo_feedback.h"
#include "app/play/screen/placebo_imgui.h"
#include "app/play/screen/placebo_peak.h"
#include "app/play/screen/placebo_screen.h"
#include "app/play/screen/render_faults.h"
#include "app/play/screen/ring_watcher.h"
#include "app/play/screen/vulkan_share.h"
#include "app/play/session/compose_key.h"
#include "app/play/session/osd_text.h"
#include "app/play/session/present_level.h"
#include "app/play/session/present_watch.h"
#include "chain/run/live_settings.h"
#include "chain/run/pair_marks.h"
#include "chain/run/source_grade.h"
#include "core/gpu_device.h"
#include "core/ring.h"
#include "core/sample_reservoir.h"
#include "core/shown_area.h"
#include "render/anime4k.h"
#include "render/film_grain.h"
#include "render/flash_dim.h"
#include "render/grade.h"
#include "render/grade_curve.h"
#include "render/graded_scale.h"
#include "render/sharpen.h"
#include "subs/subtitle_frame.h"

namespace kirari::app::play {

// --- Output ring ---

// The ring's slots: exported RGBA16 textures and their timeline semaphores. A slot is either held by CUDA
// (gpu), or returned to libplacebo while main reads it (core/ring.h).
class PlaceboRing {
 public:
  // external: the consumer is another API (CUDA), to which the slots are handed over through
  // VK_QUEUE_FAMILY_EXTERNAL; otherwise the backend writes on the same VkDevice, without a queue transfer.
  // wanted: RGB10A2 if the device lists it and renders it as VK_FORMAT_A2B10G10R10_UNORM_PACK32, RGBA16
  // otherwise; the format taken is in each RingSlotDesc. renderable: the slots also serve as targets for
  // pl_render_image (the grade before the warp, placebo_source_grade.cpp), the format must then be
  // renderable.
  std::expected<std::vector<RingSlotDesc>, Refusal> create(pl_gpu gpu, int width, int height,
                                                           std::uint32_t count, bool external,
                                                           RingFormat wanted = RingFormat::Rgba16Unorm,
                                                           bool renderable = false);
  // The texture of a RingFrame: returned to libplacebo, which waits for ready_value, on its first read.
  std::expected<pl_tex, Refusal> acquire(pl_gpu gpu, const RingFrame& frame);
  // Hands the slot over to CUDA after the last render that read it (signal of ready_value + 1).
  SlotFree retire(pl_gpu gpu, const RingFrame& frame);
  // The slot's semaphore has reached ready_value: the frame is written. Read without waiting. A device lost
  // when reading the semaphore returns false (the frame is not taken) and remembers it.
  bool ready(const RingFrame& frame) const;
  // Waits on the host, timeout_ns at most, for frame to be written; true if it is. Without a way to wait
  // (vkWaitSemaphores missing), returns ready().
  bool wait_ready(const RingFrame& frame, std::uint64_t timeout_ns) const;
  bool lost() const { return lost_; }
  void clear(pl_gpu gpu);
  // The semaphore of the slot of a RingFrame of the current ring, otherwise VK_NULL_HANDLE.
  VkSemaphore semaphore_of(const RingFrame& frame) const;
  // The write watcher (ring_watcher.h) that waits on these semaphores: forgotten before their destruction.
  void set_watcher(RingWatcher* watcher) { watcher_ = watcher; }
  VkDevice device() const { return device_; }

 private:
  struct Slot {
    pl_tex tex = nullptr;
    VkSemaphore semaphore = VK_NULL_HANDLE;
    // Exported handle of the semaphore (descriptor, or HANDLE under Windows); closed with the ring.
    std::optional<std::uintptr_t> semaphore_export;
    std::uint64_t placebo_value = 0;  // ready_value libplacebo waits for; 0: held by CUDA
    std::uint64_t signaled = 0;       // the last value a libplacebo submission signals; 0: none
    // The highest value read from the semaphore: a counting semaphore only goes up, a frame seen ready stays
    // so without calling the driver again.
    mutable std::uint64_t seen_value = 0;
  };
  std::expected<pl_tex, Refusal> slot_of(const RingFrame& frame);
  std::uint32_t family() const;

  std::vector<Slot> slots_;
  std::uint32_t generation_ = 0;
  bool external_ = true;
  VkDevice device_ = VK_NULL_HANDLE;
  PFN_vkGetSemaphoreCounterValue counter_ = nullptr;
  PFN_vkWaitSemaphores wait_ = nullptr;
  RingWatcher* watcher_ = nullptr;
  // vkGetSemaphoreCounterValue returned VK_ERROR_DEVICE_LOST, or the ring has lost kMaxRefusedSlots slots
  // (retire): playback restarts as on a GPU loss.
  mutable bool lost_ = false;
  std::uint32_t refused_ = 0;  // slots of this ring lost on a refused handover
};

// --- Layers ---

// Subtitles and OSD as monochrome layers, above the frame, in output pixels.
class Overlays {
 public:
  explicit Overlays(pl_gpu gpu) : gpu_(gpu) {}
  ~Overlays();
  Overlays(const Overlays&) = delete;
  Overlays& operator=(const Overlays&) = delete;

  // The layers of a presentation: all of them, then the subtitles (in the kept composed image) and the OSD
  // (applied at each presentation) separately.
  struct Built {
    std::span<const pl_overlay> all;
    std::span<const pl_overlay> subtitles;
    std::span<const pl_overlay> osd;
  };
  // ui_bottom, ui_top: pixels taken at the bottom and top by the interface; the bottom subtitles move up
  // above, the OSD moves down below. ui_scale: the size of the OSD. tint: pair debugging (pair_marks.h), a
  // veil and a frame applied with the OSD.
  std::expected<Built, Refusal> build(const subs::SubtitleFrame* subtitles,
                                      const std::span<const OsdLine>* osd, OsdText& text, OutputSize out,
                                      int ui_bottom, int ui_top, float ui_scale,
                                      const std::optional<PairTint>& tint = {});

 private:
  struct Layer {
    pl_tex tex = nullptr;
    const subs::SubtitleAtlas* atlas = nullptr;  // the one tex contains
    std::uint64_t generation = 0;
    std::vector<pl_overlay_part> parts;
  };
  std::expected<bool, Refusal> add(Layer& layer, const subs::SubtitleFrame& frame, OutputSize out,
                                   int ui_bottom = 0);

  std::expected<void, Refusal> add_tint(const PairTint& tint, OutputSize out);

  pl_gpu gpu_;
  Layer subtitles_;
  Layer osd_;
  Layer tint_;  // a full 1 × 1 texture, which each part colours
  std::array<pl_overlay, 3> overlays_{};
  int count_ = 0;
};

// --- Ring handles and screen state ---

// The ring's handles the CUDA backend imports: NT HANDLE under Windows, descriptors elsewhere
// (placebo_ring.cpp exports them, placebo_open.cpp checks that the device offers them).
#ifdef _WIN32
inline constexpr pl_handle_type kRingHandle = PL_HANDLE_WIN32;
#else
inline constexpr pl_handle_type kRingHandle = PL_HANDLE_FD;
#endif

struct PlaceboScreen::Impl {
  ~Impl();
  void open_shader_cache(const std::filesystem::path& file);
  void keep_shader_cache(std::int64_t now_us);  // during the session, on a separate thread
  void save_shader_cache();
  // profiled: the render counts in the GPU profiles and the stats; not an offscreen render (snapshot,
  // screenshot), which would add a sample to them.
  std::expected<void, Refusal> compose(const pl_frame* image, const pl_frame& target, bool profiled = true);
  // The video frame's hooks, in their order (Anime4K, enlargement, sharpening, grade), for a target; their
  // number.
  std::size_t video_hooks(std::array<const pl_hook*, 16>& hooks, const pl_frame* image,
                          const pl_frame& target, bool graded_now);
  // The curve of the HDR10 grade the shown frame received before the warp; nothing for a frame without it, in
  // SDR (that grade is close to the identity), or just after a switch to SDR.
  std::optional<render::GradeCurve> carried_curve(const pl_frame& image) const;
  // A rendered pass (libplacebo callback): its GPU time, counted for display, grade or Anime4K.
  void note_pass(const pl_dispatch_info& pass) const;
  // The times of the last composition of a video frame, kept for the end-of-session profile.
  void keep_pass_times(bool graded_now) const;
  ComposeState compose_state(const pl_frame& target) const;
  // The kept composition (ShowRequest::redraws_expected): video and subtitles composed into `composed` when
  // the key changes, then copied to the target. false: the target does not lend itself to copying, nothing is
  // drawn and direct composition is required.
  std::expected<bool, Refusal> compose_kept(const pl_frame* image, const pl_frame& target,
                                            const ComposeKey& key, std::span<const pl_overlay> subtitles);
  // After the renders of a presentation: a step libplacebo gave up on is told, then tried again.
  void follow_render_faults(std::int64_t now_us);
  RenderFaults render_faults;
  // Only the layers (the OSD) on the target, without the frame (renderer.h: NULL image).
  std::expected<void, Refusal> draw_overlays(const pl_frame& target,
                                             std::span<const pl_overlay> layers) const;
  pl_tex composed = nullptr;
  std::optional<ComposeKey> composed_key;
  std::uint64_t recompositions = 0;  // kept compositions redone, then copies without recomposition
  std::uint64_t reuses = 0;
  // The interface on top of the composition; a refusal is written to the log once, playback goes on without
  // it.
  // picture: the composition in a texture that can be read, for the panes of glass; null: none.
  void draw_ui(const ImDrawData* ui, const pl_frame& target, pl_tex picture, std::uint64_t serial = 0);
  // The composition rendered once more into an offscreen texture (rgba8, or rgba16 in PQ), read back.
  std::expected<std::vector<std::uint8_t>, Refusal> render_offscreen(const pl_frame* image,
                                                                     const pl_frame& target, OutputSize out,
                                                                     const ImDrawData* ui, bool pq);
  std::expected<void, Refusal> save_snapshot(const pl_frame* image, const pl_frame& target, OutputSize out,
                                             const ImDrawData* ui, const std::filesystem::path& path);
  // The requested screenshot (screenshot_next), or its refusal, kept for PlaceboScreen::take_capture.
  void take_capture(const pl_frame* image, const pl_frame& target, OutputSize out,
                    std::span<const pl_overlay> subtitles);
  // The requested snapshot (--snapshot), numbered if there are several; a refusal is written to the log.
  void take_snapshot(const pl_frame* image, const pl_frame& target, OutputSize out,
                     const ImDrawData* drawn_ui);
  // What the effects mask applied to the snapshot's frame (map there or not, kept share).
  void note_snapshot_frame(const std::string& name) const;
  std::string device_choice;  // the card preferred at opening, read by libplacebo
  std::shared_ptr<spdlog::logger> channel;
  SDL_Window* window = nullptr;
  pl_log log = nullptr;
  pl_vk_inst inst = nullptr;
  VkSurfaceKHR surface = VK_NULL_HANDLE;
  pl_vulkan vk = nullptr;
  std::unique_ptr<VulkanShare> share;  // vk lent to FFmpeg; destroyed before it
  pl_swapchain swapchain = nullptr;
  pl_renderer renderer = nullptr;
  pl_cache shader_cache = nullptr;       // ScreenOptions::shader_cache (placebo_cache.cpp)
  std::uint64_t shader_cache_saved = 0;  // pl_cache_signature of the cache on disk: unchanged, not rewritten
  std::int64_t shader_cache_checked_us = 0;  // last reading of keep_shader_cache
  std::jthread shader_cache_writer;          // the write during the session, joined by save_shader_cache
  std::atomic<bool> shader_cache_writing{false};
  PresentLevel present_level = PresentLevel::Open;  // ScreenOptions::present (present_level.h)
  PresentCaps present_caps;
  std::unique_ptr<PresentWatch> present_watch;      // the guard of the swapchain calls (present_watch.h)
  std::unique_ptr<PresentFeedback> feedback;        // Timing and Wait levels (placebo_feedback.h); null
                                                    // otherwise
  std::optional<render::DisplayContract> contract;  // the screen contract read again
  // The write watcher (ring_watcher.h), for the duration of a chain; stopped at the top of ~Impl, before the
  // device.
  std::unique_ptr<RingWatcher> watcher;
  std::filesystem::path shader_cache_file;
  GpuDevice device;
  PlaceboRing ring;
  std::unique_ptr<Overlays> overlays;
  std::unique_ptr<OsdText> osd;
  std::unique_ptr<ImGuiLayer> ui;
  static constexpr int kMaxUiFailures = 5;
  int ui_failures = 0;     // consecutive failures to draw the interface
  bool ui_failed = false;  // given up after kMaxUiFailures consecutive failures
  pl_color_space source{};
  double sample_aspect = 1.0;    // the video's SAR, for the frame's shape on screen
  ShownArea area;                // the part of the frame shown (ShowRequest::area)
  OutputSize swapchain_size;     // the last size requested from pl_swapchain_resize
  AcquireStreak acquire_streak;  // consecutive images not shown (present_level.h)
  // Slow presentations (Radeon 860M laptop under Windows: full screen in slow motion, even without a video):
  // the swapchain resize measured separately, and the log says which step took the time
  // (slow_present_logged).
  std::int64_t resize_us = 0;  // pl_swapchain_resize of this presentation (0: size unchanged)
  int resizes = 0;             // swapchain rebuilt at another size
  std::int64_t resize_total_us = 0;
  std::int64_t resize_max_us = 0;
  int slow_presents = 0;                 // beyond kSlowPresentUs
  std::int64_t suboptimal_since_us = 0;  // suboptimal_settled (present_level.h); 0: optimal swapchain
  int suboptimal_rebuilds = 0;           // swapchain rebuilt at the same size, suboptimal for a long time
  std::uint64_t recreations = 0;         // swapchain creations seen by libplacebo, at acquisition
  std::uint64_t recreated_now = 0;       // those of this presentation (resize, OUT_OF_DATE)
  std::int64_t feedback_us = 0;          // feedback->prepare of this presentation
  // The offscreen rendering of the bench runs (ScreenOptions::offscreen): two frames queued, the screen's
  // frame rate simulated.
  bool offscreen = false;
  bool hdr_allowed = true;     // not --sdr (ScreenOptions::sdr): HDR10 can be requested
  bool hdr_wanted = true;      // the output asked for (request_output)
  bool hdr10_offered = false;  // the surface has an HDR10 format: asked for, HDR10 is what comes out
  // Asks the swapchain for this output, which it takes at the next presentation.
  void request_output(bool hdr);
  // The swapchain's color space and metadata. libplacebo holds the swapchain's lock from start_frame to
  // submit, and the hint takes it again: asked for in between, it leaves after submit.
  void announce(const pl_color_space& space);
  std::optional<pl_color_space> announcement;  // waiting for submit
  OutputSize offscreen_size;
  std::array<pl_tex, 2> offscreen_tex{};
  std::size_t offscreen_index = 0;
  std::int64_t period_us = 16'667;
  std::int64_t next_tick_us = 0;
  // The offscreen rendering target (returns a free frame from the queue), then waiting for the next period.
  std::expected<pl_frame, Refusal> offscreen_target();
  std::int64_t offscreen_present();
  bool hdr_output = false;  // PlaceboScreen::hdr_output
  std::optional<std::filesystem::path> snapshot;
  int snapshot_count = 1;  // presentations to write, numbered if there are several
  int snapshot_index = 0;
  std::optional<bool> capture_wanted;  // true: with the subtitles
  bool capture_sdr_noted = false;      // a screenshot of an HDR10 output said once to come out SDR
  std::optional<std::expected<ScreenCapture, Refusal>> captured;
  std::optional<render::Grade> grade;  // absent if the hooks do not read (said in the log)
  render::GradeChoice grade_choice;    // set by set_grade
  // Set by set_grade_after: the grade waiting for the end of a frame (its content_us), and since when.
  std::optional<render::GradeChoice> grade_next;
  std::int64_t grade_next_us = 0;
  std::uint32_t grade_next_epoch = 0;
  std::int64_t grade_next_shot_us = kNoPts;
  std::int64_t grade_next_since_us = 0;
  // --hdr-metadata (ScreenOptions::kde_sdr_nits): the maximum announced to the swapchain (0: plain HDR10).
  std::optional<double> kde_sdr_nits;
  bool kde_sdr_auto = false;
  double hinted_max_nits = 0.0;
  double hinted_max_fall = 0.0;
  // KWin's compression in the grade and the output's metadata, according to the target and the grade.
  bool kwin_metadata() const;    // the "kwin" pass and the HDR10 metadata at play
  double sdr_reference() const;  // the SDR brightness the "kwin" pass imitates (--hdr-metadata)
  // PlaceboScreen::device_lost.
  std::optional<Refusal> device_lost() const;
  // The acquired image submitted: the driver's answer, VK_SUCCESS when it takes the image.
  std::expected<VkResult, Refusal> submit(const pl_vulkan_present* present);
  std::expected<VkResult, Refusal> present_frame(std::int64_t target_us);  // feedback, then submit
  void swap_buffers() const;  // pl_swapchain_swap_buffers guarded
  // An image that did not reach the screen (unshown_refusal); false: this one alone.
  std::expected<bool, Refusal> not_shown(VkResult refused);
  // A presentation longer than kSlowPresentUs, in the log with its steps.
  struct PresentSteps {
    std::int64_t total_us = 0;
    std::int64_t acquire_us = 0;  // resizing included
    std::int64_t render_us = 0;
    std::int64_t submit_us = 0;  // presentation feedback included
    std::int64_t swap_us = 0;
  };
  void note_slow_present(OutputSize out, const PresentSteps& steps);
  // The swapchain image acquired by start_frame and not yet submitted. An exit from show on an error
  // (texture, overlays, render) leaves it acquired; on the next round send_pending submits it before
  // anything else is asked of the swapchain, which would end up without a free image; cleared to black
  // first, its content being that of an old presentation, or undefined.
  void send_pending();
  bool start_frame(pl_swapchain_frame* frame);
  bool frame_pending = false;
  pl_tex pending_fbo = nullptr;  // the acquired image, as long as frame_pending
  void match_kwin();             // HDR10 metadata and "kwin" pass, depending on the grade and the target
  // Announced MaxFALL: the screen contract's full screen, otherwise an all-white frame rendered by the
  // last pass, in content units, bounded to the announced maximum.
  double announced_fall(double max_nits);
  FinalScaler final_scaler = FinalScaler::Default;  // set by set_finish
  bool deband = false;
  bool frame_debanded = false;         // the shown frame was debanded before SPAN (RingFrame::debanded)
  bool frame_graded = false;           // the shown frame was graded before the warp (RingFrame::graded)
  std::uint32_t frame_graded_for = 0;  // and the output it was graded for (graded_outputs.h)
  // The AV1 grain of the shown frame (RingFrame::grain), resynthesized before the grade
  // (render/film_grain.h).
  std::shared_ptr<const Av1Grain> frame_grain;
  std::uint64_t frame_grain_salt = 0;
  std::unique_ptr<render::FilmGrain> film_grain = std::make_unique<render::FilmGrain>();
  mutable bool grain_noted = false;  // the resynthesis said once in the log
  // Dangerous flashes dimmed at display time (set_flash_dims), said once in the log.
  FlashDims flash_dims;
  std::unique_ptr<render::FlashDimHook> flash_dim = std::make_unique<render::FlashDimHook>();
  bool flash_dim_noted = false;
  bool flash_dim_failed_noted = false;
  std::optional<media::FlashDim> flash_gain() const;  // that of the shown frame, or nothing
  // That of the shown frame, or nullptr. `carried`: the grade it received before the warp; `graded_now`:
  // the screen grades it.
  const pl_hook* flash_dim_hook(const pl_frame* image, const std::optional<render::GradeCurve>& carried,
                                bool graded_now);
  // The enlargement of a frame graded before the warp (render/graded_scale.h).
  render::GradedScaleHook graded_scale;
  // The grade the screen applies, published at each presentation for the grade before the warp
  // (source_grade.h).
  std::shared_ptr<SourceGradeShare> source_grade_share = std::make_shared<SourceGradeShare>();
  GradedOutputs graded_outputs;  // the outputs published to it, by serial
  void publish_source_grade(const pl_color_space& target);
  // Before each presentation, on target_color: the pending grade, the PQ or SDR choice, KWin. Before the
  // acquisition of its image: the metadata announced after it would only leave with the next one, which never
  // comes in a pause.
  void announce_grade(const RingFrame* frame);
  // The same on the output the image really has, then publishing to the grade before the warp.
  void ready_grade();
  bool grade_failed_noted = false;  // the pass the GPU refused, said once in the log
  void take_frame_marks(const RingFrame* frame) {
    frame_debanded = frame != nullptr && frame->debanded;
    frame_graded_for = frame != nullptr ? frame->graded : 0;
    frame_graded = frame_graded_for != 0;
    frame_grain = frame != nullptr ? frame->grain : nullptr;
    frame_grain_salt = frame != nullptr ? frame->grain_salt : 0;
    shown_us = frame != nullptr ? content_us(*frame) : kNoPts;
    shown_shot_us = frame != nullptr ? shot_us(*frame) : kNoPts;
    shown_source = frame != nullptr && frame->t_num == 0;
    frame_peak_source = frame != nullptr ? peak_source(*frame) : PeakSource{};
  }
  PeakSource frame_peak_source;
  PeakReads peak_reads;
  std::int64_t shown_us = kNoPts;       // what the frame shows, for the flash limiter and a snapshot's log
  std::int64_t shown_shot_us = kNoPts;  // the same among the shots
  bool shown_source = false;            // a source, not an interpolated instant
  // Graded before the warp, the frame is in the space of the output it was graded for: the current one,
  // neither conversion nor compression; another one after an HDR/SDR switch, which libplacebo converts.
  pl_color_space frame_color() const {
    return frame_graded ? graded_outputs.color_of(frame_graded_for, target_color) : source;
  }
  int sharpness = 0;                       // set by set_finish, 0 to 100 %
  std::optional<render::Sharpen> sharpen;  // absent if the hook does not read (said in the log)
  // The open chain's Anime4K (set_anime4k): its shaders go before sharpening and the grade.
  std::optional<render::Anime4k> anime4k;
  mutable bool anime4k_hdr_noted = false;  // an HDR source leaves Anime4K aside, said once
  // Anime4K's composition key: 0 without it, otherwise 1 + its choice.
  int anime4k_key() const {
    if (!anime4k) return 0;
    const render::Anime4kChoice c = anime4k->choice();
    return 1 + (static_cast<int>(c.size) * 3) + static_cast<int>(c.mode);
  }
  // Increased at each change of what the grade applies (app/play/session/compose_key.h): parameters, looks,
  // KWin, source colour, new scene.
  std::uint64_t grade_serial = 0;
  std::optional<render::Grade::KwinMatch> kwin_applied;
  // What the grade carries: nothing, the PQ grade (true) or the SDR grade (false) of grade_choice.
  std::optional<bool> grade_loaded_pq;
  // set_grade_after: the pending grade goes into grade_choice if the frame to present comes after its own.
  void take_next_grade(const RingFrame* frame);
  // Loads into the grade the choice that goes with this target; graded() says whether it applies to a target.
  void select_grade(const pl_color_space& target);
  bool graded(const pl_color_space& target) const;
  // That of the last presentation; the one expected from an output just asked for (request_output).
  pl_color_space target_color{};
  // Measuring the true black ramp: a separate renderer and grade, so as to touch neither the peak detection
  // nor the temporal state of the playback's grade.
  pl_renderer ramp_renderer = nullptr;
  std::optional<render::Grade> ramp_grade;
  // The last measured ramp: same parameters, same steps, same output, the measurement (a synchronous render
  // and readback) is not redone.
  struct RampMeasure {
    render::GradeParams params;
    std::vector<float> levels;
    bool hdr = false;
    std::vector<double> nits;
    // The LUT stack measured with the ramp, shared with the screen and compared by identity.
    std::array<std::shared_ptr<const render::CubeLut>, render::kLookSlots> looks;
  };
  std::optional<RampMeasure> last_ramp;
  // The stack applied to ramp_grade: the screen's, shared.
  std::array<std::shared_ptr<const render::CubeLut>, render::kLookSlots> ramp_looks;
  // GPU time of the grade's passes (libplacebo timers), per frame composed with it; the summary goes to the
  // log when the screen closes.
  mutable std::uint64_t grade_frame_ns = 0;
  // The time of each grade pass (by its description) over the whole playback: the "HDR grade" line says the
  // sum, this one says which pass makes it.
  struct PassTime {
    std::string what;
    std::uint64_t ns = 0;
    std::uint64_t count = 0;
  };
  mutable std::vector<PassTime> grade_passes;
  mutable std::uint64_t anime4k_frame_ns = 0;  // the Anime4K passes of the last composition
  mutable core::SampleReservoir<std::uint32_t> anime4k_gpu_us{std::size_t{1} << 20};
  mutable std::uint64_t display_frame_ns = 0;  // all the display passes of the last composition
  // The grade's GPU profile: a uniform sample over the whole playback beyond 2^20 frames.
  mutable core::SampleReservoir<std::uint32_t> grade_gpu_us{std::size_t{1} << 20};
};

}  // namespace kirari::app::play
