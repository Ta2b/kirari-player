// PlaceboScreen's presentation (interface in placebo_screen.h): composition (hooks, debanding, final filter),
// kept composition and layers, acquiring and submitting the swapchain image. Opening in placebo_open.cpp,
// grade in placebo_grade.cpp.
#include "app/play/screen/placebo_screen.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <format>
#include <mutex>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_filesystem.h>
#include <SDL3/SDL_video.h>
#include <SDL3/SDL_vulkan.h>
#include <libplacebo/log.h>
#include <libplacebo/renderer.h>
#include <libplacebo/shaders/colorspace.h>
#include <libplacebo/swapchain.h>
#include <libplacebo/vulkan.h>

#include "app/play/i18n/i18n.h"
#include "app/play/player/loop_watch.h"
#include "app/play/screen/glass_plan.h"
#include "app/play/screen/placebo_impl.h"
#include "app/play/screen/placebo_peak.h"
#include "app/play/screen/placebo_present.h"
#include "app/play/session/osd_text.h"
#include "app/play/session/present_watch.h"
#include "app/play/ui/visible_error.h"
#include "core/clock.h"
#include "core/log.h"
#include "core/trace.h"
#include "core/utf8_path.h"
#include "render/fit_picture.h"

namespace kirari::app::play {
namespace {
// Observations of the vblank grid before trusting it for sync (≈ 0.7 s at 165 Hz).
constexpr std::size_t kGridSamples = 120;

// The interface's white in an HDR output: the reference white (BT.2408), like SDR.
constexpr float kUiWhiteNits = 203.0F;

}  // namespace

// --- Accessors and settings ---

PlaceboScreen::PlaceboScreen(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

PlaceboScreen::~PlaceboScreen() = default;

const GpuDevice& PlaceboScreen::device() const {
  return impl_->device;
}

const media::HwDeviceSource* PlaceboScreen::shared_devices() const {
  return impl_->share.get();
}

AVBufferRef* PlaceboScreen::vulkan_device() const {
  return impl_->share ? impl_->share->vulkan() : nullptr;
}

SDL_Window* PlaceboScreen::window() const {
  return impl_->window;
}

std::string PlaceboScreen::output_description() const {
  return impl_->hdr_output ? i18n::tr("HDR10 output (PQ BT.2020)") : i18n::tr("SDR output");
}

bool PlaceboScreen::has_grade() const {
  return impl_->grade.has_value();
}

std::expected<std::vector<RingSlotDesc>, Refusal> PlaceboScreen::create_ring(int width, int height,
                                                                             std::uint32_t count,
                                                                             bool external,
                                                                             RingFormat format) {
  return impl_->ring.create(impl_->vk->gpu, width, height, count, external, format);
}

void PlaceboScreen::release_ring() {
  Impl& s = *impl_;
  s.ring.clear(s.vk->gpu);
  pl_tex_destroy(s.vk->gpu, &s.composed);
  s.composed_key.reset();
  if (s.renderer != nullptr) pl_renderer_flush_cache(s.renderer);
  s.peak_reads.forget();
}

bool PlaceboScreen::hdr_output() const {
  return impl_->hdr_output;
}

void PlaceboScreen::set_sdr_output(bool sdr) {
  Impl& s = *impl_;
  const bool hdr = s.hdr_allowed && !sdr;
  if (hdr != s.hdr_wanted) s.request_output(hdr);
}

void PlaceboScreen::Impl::request_output(bool hdr) {
  hdr_wanted = hdr;
  // Known at once for what describes the output before the next presentation (statistics, log, menu), which
  // notes the space it really gets.
  hdr_output = hdr && (offscreen || hdr10_offered);
  target_color = hdr_output ? pl_color_space_hdr10 : pl_color_space_srgb;
  peak_reads.forget();
  channel->info("output requested: {}", hdr ? "HDR10" : "SDR");  // i18n-ok: log
  if (swapchain == nullptr) return;
  // The announced metadata start from zero again: on returning to HDR, match_kwin sets them again.
  hinted_max_nits = 0.0;
  hinted_max_fall = 0.0;
  announce(hdr ? pl_color_space_hdr10 : pl_color_space_srgb);
  composed_key.reset();
}

void PlaceboScreen::Impl::announce(const pl_color_space& space) {
  if (swapchain == nullptr) return;
  if (frame_pending) {
    announcement = space;
    return;
  }
  announcement.reset();
  pl_swapchain_colorspace_hint(swapchain, &space);
}

void PlaceboScreen::new_scene() {
  if (impl_->renderer != nullptr) pl_renderer_flush_cache(impl_->renderer);
  impl_->peak_reads.forget();
  ++impl_->grade_serial;
}

void PlaceboScreen::flush() {
  pl_gpu_flush(impl_->vk->gpu);
}

void PlaceboScreen::screenshot_next(bool subtitles) {
  impl_->capture_wanted = subtitles;
}

std::optional<std::expected<ScreenCapture, Refusal>> PlaceboScreen::take_capture() {
  return std::exchange(impl_->captured, std::nullopt);
}

void PlaceboScreen::snapshot_next(std::filesystem::path path, int count) {
  impl_->snapshot = std::move(path);
  impl_->snapshot_count = std::max(count, 1);
  impl_->snapshot_index = 0;
}

void PlaceboScreen::release_ui(ImGuiPlatformIO& platform) {
  if (impl_->ui) impl_->ui->release_textures(platform);
}

// --- Composition ---

void PlaceboScreen::Impl::draw_ui(const ImDrawData* data, const pl_frame& target, pl_tex picture,
                                  std::uint64_t serial) {
  if (data == nullptr && ui) ui->drop_cache();  // interface hidden: its kept texture is returned
  if (data == nullptr || ui_failed) return;
  if (auto drawn = ui->draw(*data, target, kUiWhiteNits, serial, picture); !drawn) {
    // An isolated failure (texture or buffer of a resize) does not remove the interface: it is only given up
    // after consecutive failures.
    ++ui_failures;
    ui_failed = ui_failures >= kMaxUiFailures;
    if (ui_failures == 1 || ui_failed)
      channel->warn("interface: {} {}{}", name(drawn.error().code), drawn.error().detail,
                    ui_failed ? " (abandoned)" : "");
  } else {
    ui_failures = 0;
  }
}

// Anime4K on MAIN first (upscaling, render/anime4k.h), sharpening on SCALED next, then the grade's passes on
// OUTPUT. An SDR source reaches sharpening in linear light, an HDR source encoded. A frame graded before the
// warp has its grade already: the flash limiter, the enlargement and sharpening read its source back through
// the grade's curve (render/grade_curve.h), so that they give what they give before the screen's grade.
std::size_t PlaceboScreen::Impl::video_hooks(std::array<const pl_hook*, 16>& hooks, const pl_frame* image,
                                             const pl_frame& target, bool graded_now) {
  std::size_t count = 0;
  const auto add = [&](std::span<const pl_hook* const> some) {
    for (const pl_hook* hook : some) {
      if (hook != nullptr && count < hooks.size()) hooks[count++] = hook;
    }
  };
  // AV1 grain first, on the clean frame as it comes out of the chain, before Anime4K, sharpening and the
  // grade: the one the decoder would have applied (render/film_grain.h).
  if (image != nullptr && film_grain && frame_grain && !frame_graded) {
    if (const pl_hook* grain = film_grain->hook_for(frame_grain.get(), frame_grain_salt); grain != nullptr) {
      add(std::array{grain});
      if (!std::exchange(grain_noted, true))
        channel->info("AV1 grain: resynthesized at display, at the source size ({}x{})", frame_grain->width,
                      frame_grain->height);
    }
  }
  const std::optional<render::GradeCurve> carried = image != nullptr ? carried_curve(*image) : std::nullopt;
  // Dangerous flashes next, the whole frame, in linear light (render/flash_dim.h): before the grade, whose
  // stretch of dark grays the gain makes up for.
  add(std::array{flash_dim_hook(image, carried, graded_now)});
  const bool sdr_source = image == nullptr || !pl_color_space_is_hdr(&image->color);
  // Anime4K on an SDR source only: its networks learned on gamma SDR, and an HDR source would reach them
  // PQ-encoded (halos, wrong contrast, Clamp_Highlights off target). It then goes through the display's
  // upscaling, and the menu says so.
  if (anime4k && image != nullptr) {
    if (sdr_source) {
      add(std::array{anime4k->hook()});
    } else if (!anime4k_hdr_noted) {
      anime4k_hdr_noted = true;
      channel->warn("Anime4K: HDR source, upscaled by the display (Anime4K only applies to SDR)");
    }
  }
  if (carried && render::enlarged(image->crop, target.crop)) add(std::array{graded_scale.hook_for(*carried)});
  // On another output than the grade's (an SDR snapshot of the HDR10 output), the graded variant would not
  // receive the codes of its curve.
  const bool as_graded = carried.has_value() && graded(target.color);
  const pl_hook* sharp = !sharpen    ? nullptr
                         : as_graded ? sharpen->hook_for_graded(*carried)
                                     : sharpen->hook_for(sdr_source);
  add(std::array{sharp});
  if (graded_now && grade) {
    add(grade->hooks());
    if (grade->failed() && !std::exchange(grade_failed_noted, true))
      channel->warn("HDR grade: the GPU refused its pass, the picture goes through without it");
  }
  return count;
}

std::optional<media::FlashDim> PlaceboScreen::Impl::flash_gain() const {
  if (!flash_dims || shown_us == kNoPts) return std::nullopt;
  return flash_dims(shown_us, shown_shot_us);
}

std::optional<render::GradeCurve> PlaceboScreen::Impl::carried_curve(const pl_frame& image) const {
  if (!frame_graded || !grade || image.color.transfer != PL_COLOR_TRC_PQ) return std::nullopt;
  return grade->curve();
}

const pl_hook* PlaceboScreen::Impl::flash_dim_hook(const pl_frame* image,
                                                   const std::optional<render::GradeCurve>& carried,
                                                   bool graded_now) {
  const pl_hook* dim = nullptr;
  if (image != nullptr && flash_dim) {
    if (const std::optional<media::FlashDim> shown = flash_gain()) {
      constexpr render::FlashStep kStep{.source = media::kDimStepNits,
                                        .darkest = media::kDimSceneFloor * media::kFlashDarkNits,
                                        .floor = media::kDimSceneFloor,
                                        .shown = media::kFlashStepNits};
      // The HDR10 grade the frame is shown through: the screen's, or the one it received before the warp.
      const std::optional<render::GradeCurve> through = graded_now && grade ? grade->curve() : carried;
      dim = flash_dim->hook_for(
          through ? render::graded_flash_gain(shown->gain, *through, kStep) : shown->gain, carried);
    }
  }
  // Once in the log: the sequence itself is reported by the chain (chain_hdr.cpp), and a black frame in the
  // middle of the flashes has nothing to dim.
  if (dim != nullptr && !std::exchange(flash_dim_noted, true)) channel->info("flashes: dimming at display");
  if (flash_dim && flash_dim->failed() > 0 && !std::exchange(flash_dim_failed_noted, true))
    channel->warn("flashes: a dimming pass failed, the picture goes through without it");
  return dim;
}

void PlaceboScreen::Impl::note_pass(const pl_dispatch_info& pass) const {
  display_frame_ns += pass.last;
  const char* what = pass.shader->description;
  if (what == nullptr) return;
  if (std::string_view(what).find("Kirari HDR") != std::string_view::npos) {
    grade_frame_ns += pass.last;
    auto kept = std::ranges::find(grade_passes, std::string_view(what), &PassTime::what);
    if (kept == grade_passes.end()) kept = grade_passes.insert(kept, PassTime{.what = what});
    kept->ns += pass.last;
    ++kept->count;
  }
  if (render::is_anime4k_pass(what)) anime4k_frame_ns += pass.last;
}

void PlaceboScreen::Impl::keep_pass_times(bool graded_now) const {
  if (graded_now && grade_frame_ns > 0) grade_gpu_us.add(static_cast<std::uint32_t>(grade_frame_ns / 1000));
  if (anime4k && anime4k_frame_ns > 0)
    anime4k_gpu_us.add(static_cast<std::uint32_t>(anime4k_frame_ns / 1000));
}

std::expected<void, Refusal> PlaceboScreen::Impl::compose(const pl_frame* image, const pl_frame& target,
                                                          bool profiled) {
  KIRARI_TRACE("composition");
  pl_render_params params = pl_render_default_params;
  // The peak measurement: only where it changes the output, and waited for only where the shot can have
  // changed (placebo_peak.h).
  pl_peak_detect_params measured = pl_peak_detect_default_params;
  if (image != nullptr && !peak_detection_needed(image->color, target.color, frame_graded)) {
    params.peak_detect_params = nullptr;
    peak_reads.forget();
  } else if (image != nullptr && profiled) {
    measured.allow_delayed = !peak_reads.waits(frame_peak_source);
    params.peak_detect_params = &measured;
  }
  switch (final_scaler) {
    case FinalScaler::Default:
      break;
    // The same filter for downscaling: otherwise a chain larger than the window would keep the default one.
    case FinalScaler::EwaLanczos:
      params.upscaler = params.downscaler = &pl_filter_ewa_lanczos;
      break;
    case FinalScaler::EwaLanczosSharp:
      params.upscaler = params.downscaler = &pl_filter_ewa_lanczossharp;
      break;
  }
  // The loaded grade is the PQ or the SDR one: on another target (SDR snapshot of an HDR10 output), it is
  // skipped.
  const bool graded_now = grade.has_value() && graded(target.color) && !frame_graded;
  // The Debanding box decides on all engines: a frame already debanded before SPAN (CUDA) is not debanded
  // twice; otherwise libplacebo debands here. Under the grade, its grain would create noise in the dark flat
  // areas the grade stretches (16x16 standard deviation of 1.0 against 0.0): it debands there without grain.
  static const pl_deband_params kQuietDeband = [] {
    pl_deband_params quiet = pl_deband_default_params;
    quiet.grain = 0.0F;
    return quiet;
  }();
  if (deband && !frame_debanded && !frame_graded)
    params.deband_params = graded_now ? &kQuietDeband : &pl_deband_default_params;
  std::array<const pl_hook*, 16> hooks{};
  if (const std::size_t count = video_hooks(hooks, image, target, graded_now); count > 0) {
    params.hooks = hooks.data();
    params.num_hooks = static_cast<int>(count);
  }
  // The GPU time of each pass, always recorded (libplacebo returns it one or two frames late): all passes for
  // the display, the grade's and Anime4K's separately.
  if (profiled) {
    params.info_callback = [](void* priv, const pl_render_info* info) {
      static_cast<Impl*>(priv)->note_pass(*info->pass);
    };
    params.info_priv = const_cast<Impl*>(this);
    grade_frame_ns = 0;
    anime4k_frame_ns = 0;
    display_frame_ns = 0;
  }
  // Without an image, pl_render_image clears the target by itself (border, black): a separate clear would be
  // one full-screen write too many per presentation.
  if (!pl_render_image(renderer, image, &target, &params)) {
    peak_reads.forget();
    return std::unexpected(Refusal{RefusalCode::VendorCallFailed, "pl_render_image failed"});
  }
  if (image != nullptr && profiled) keep_pass_times(graded_now);
  return {};
}

// --- Window, ring and VRR ---

OutputSize PlaceboScreen::size() const {
  if (impl_->offscreen) return impl_->offscreen_size;
  int w = 0;
  int h = 0;
  SDL_GetWindowSizeInPixels(impl_->window, &w, &h);
  return {w, h};
}

int PlaceboScreen::max_texture_side() const {
  return static_cast<int>(impl_->vk->gpu->limits.max_tex_2d_dim);
}

void PlaceboScreen::set_fullscreen(bool on) {
  (void)SDL_SetWindowFullscreen(impl_->window, on);
}

bool PlaceboScreen::fullscreen() const {
  // Read from SDL: the window manager can leave or enter fullscreen behind our back (title bar, shortcut).
  return (SDL_GetWindowFlags(impl_->window) & SDL_WINDOW_FULLSCREEN) != 0;
}

SlotFree PlaceboScreen::retire(const RingFrame& frame) {
  return impl_->ring.retire(impl_->vk->gpu, frame);
}

bool PlaceboScreen::ready(const RingFrame& frame) const {
  return impl_->ring.ready(frame);
}

std::optional<Refusal> PlaceboScreen::device_lost() const {
  return impl_->device_lost();
}

std::optional<Refusal> PlaceboScreen::Impl::device_lost() const {
  if (ring.lost() || (vk != nullptr && pl_gpu_is_failed(vk->gpu)))
    return Refusal{RefusalCode::DeviceLost, "screen Vulkan device lost (TDR, driver reloaded)"};
  return std::nullopt;
}

void PlaceboScreen::watch_writes(void (*waker)(void*), void* context) {
  Impl& s = *impl_;
  s.ring.set_watcher(nullptr);
  s.watcher.reset();
  if (waker == nullptr || s.vk == nullptr) return;
  const auto device_proc =
      reinterpret_cast<PFN_vkGetDeviceProcAddr>(s.vk->get_proc_addr(s.vk->instance, "vkGetDeviceProcAddr"));
  s.watcher = RingWatcher::start(s.vk->device, device_proc, waker, context);
  if (!s.watcher) s.channel->warn("write watcher unavailable: main polls the ring as before");
  s.ring.set_watcher(s.watcher.get());
}

void PlaceboScreen::watch(const RingFrame& frame) {
  if (impl_->watcher) impl_->watcher->watch(impl_->ring.semaphore_of(frame), frame.ready_value);
}

std::optional<std::int64_t> PlaceboScreen::written_at(const RingFrame& frame) {
  if (!impl_->watcher) return std::nullopt;
  return impl_->watcher->take(impl_->ring.semaphore_of(frame), frame.ready_value);
}

bool PlaceboScreen::wakes_on_write() const {
  return impl_->watcher != nullptr && impl_->watcher->alive();
}

std::optional<bool> PlaceboScreen::vrr_armed() const {
  if (!impl_->feedback) return std::nullopt;
  switch (impl_->feedback->refresh_state()) {
    case RefreshState::Variable:
      return true;
    case RefreshState::Fixed:
      return impl_->present_level == PresentLevel::Wayland ? std::nullopt : std::optional<bool>(false);
    case RefreshState::Unknown:
      break;
  }
  return std::nullopt;
}

bool PlaceboScreen::vrr_changed() {
  return impl_->feedback && impl_->feedback->take_refresh_change();
}

void PlaceboScreen::set_contract(const render::DisplayContract& contract) {
  impl_->contract = contract;
}

const std::optional<render::DisplayContract>& PlaceboScreen::contract() const {
  return impl_->contract;
}

std::optional<core::VblankGrid> PlaceboScreen::vblank_grid() const {
  const PresentFeedback* feedback = impl_->feedback.get();
  if (feedback == nullptr || !feedback->dated() || !feedback->fixed_refresh()) return std::nullopt;
  if (feedback->clock().samples() < kGridSamples) return std::nullopt;
  return feedback->clock().grid();
}

// --- Kept composition and layers ---

// What the composition depends on besides the frame: a change draws it again.
ComposeState PlaceboScreen::Impl::compose_state(const pl_frame& target) const {
  return ComposeState{.crop = {target.crop.x0, target.crop.y0, target.crop.x1, target.crop.y1},
                      .grade_serial = grade_serial,
                      .final_scaler = final_scaler,
                      .deband = deband,
                      .sharpness = sharpness,
                      .anime4k = anime4k_key(),
                      .sar = sample_aspect,
                      .area = area,
                      .transfer = static_cast<int>(target.color.transfer),
                      .primaries = static_cast<int>(target.color.primaries),
                      .max_luma = target.color.hdr.max_luma,
                      .grain = frame_grain && film_grain ? film_grain->strength() : 0.0,
                      .flash = flash_gain()};
}

std::expected<bool, Refusal> PlaceboScreen::Impl::compose_kept(const pl_frame* image, const pl_frame& target,
                                                               const ComposeKey& key,
                                                               std::span<const pl_overlay> subtitles) {
  const pl_gpu gpu = vk->gpu;
  if (target.num_planes != 1 || target.planes[0].texture == nullptr) return false;
  const pl_tex out = target.planes[0].texture;
  const pl_fmt format = out->params.format;
  constexpr auto kNeeded = static_cast<pl_fmt_caps>(PL_FMT_CAP_RENDERABLE | PL_FMT_CAP_BLITTABLE);
  if (!out->params.blit_dst || (format->caps & kNeeded) != kNeeded) {
    composed_key.reset();
    return false;
  }
  const bool same_tex = composed != nullptr && composed->params.w == out->params.w &&
                        composed->params.h == out->params.h && composed->params.format == format;
  if (!same_tex || !reusable(composed_key, key)) {
    composed_key.reset();
    pl_tex_params params{};
    params.w = out->params.w;
    params.h = out->params.h;
    params.format = format;
    params.renderable = true;
    params.blit_src = true;
    params.sampleable = (format->caps & PL_FMT_CAP_SAMPLEABLE) != 0;  // for the panes of glass
    params.blit_dst = true;  // the black background of a presentation without an image is written by a clear
    if (!pl_tex_recreate(gpu, &composed, &params)) return false;  // direct composition stays
    pl_frame into = target;
    into.planes[0].texture = composed;
    into.overlays = subtitles.data();
    into.num_overlays = static_cast<int>(subtitles.size());
    if (auto drawn = compose(image, into); !drawn) return std::unexpected(std::move(drawn.error()));
    composed_key = key;
    ++recompositions;
  } else {
    // Nothing recomposed: this presentation's passes are only the copy and the OSD.
    display_frame_ns = 0;
    ++reuses;
  }
  pl_tex_blit_params blit{};
  blit.src = composed;
  blit.dst = out;
  pl_tex_blit(gpu, &blit);
  return true;
}

std::expected<void, Refusal> PlaceboScreen::Impl::draw_overlays(const pl_frame& target,
                                                                std::span<const pl_overlay> layers) const {
  if (layers.empty()) return {};
  pl_frame on = target;
  on.overlays = layers.data();
  on.num_overlays = static_cast<int>(layers.size());
  // Without an image, libplacebo clears the target before drawing: here it already carries the copied
  // composition.
  pl_render_params params = pl_render_default_params;
  params.border = PL_CLEAR_SKIP;
  if (!pl_render_image(renderer, nullptr, &on, &params))
    return std::unexpected(Refusal{RefusalCode::VendorCallFailed, "pl_render_image (OSD) failed"});
  return {};
}

void PlaceboScreen::Impl::follow_render_faults(std::int64_t now_us) {
  const pl_render_errors faults = pl_renderer_get_errors(renderer);
  const RenderFaults::Action action = render_faults.seen(static_cast<std::uint32_t>(faults.errors), now_us);
  if (action.tell)
    channel->warn("display: a render step failed and is left out (errors {:#x}, {} passes), tried again",
                  static_cast<std::uint32_t>(faults.errors), faults.num_disabled_hooks);
  if (!action.retry) return;
  pl_renderer_reset_errors(renderer, nullptr);
  peak_reads.forget();
  composed_key.reset();  // the kept composition lacks that step
}

// --- Presentation ---

void PlaceboScreen::Impl::note_slow_present(OutputSize out, const PresentSteps& steps) {
  if (steps.total_us < kSlowPresentUs) return;
  ++slow_presents;
  if (!slow_present_logged(slow_presents)) return;
  const auto ms = [](std::int64_t us) { return static_cast<double>(us) / 1000.0; };
  channel->warn(
      "slow presentation #{}: {:.1f} ms at {}x{} (resize {:.1f} ms, acquire {:.1f} ms, "
      "swapchain created {} times, render {:.1f} ms, presentation feedback {:.1f} ms, submit {:.1f} ms, "
      "swap_buffers {:.1f} ms{})",
      slow_presents, ms(steps.total_us), out.width, out.height, ms(resize_us),
      ms(steps.acquire_us - resize_us), recreated_now, ms(steps.render_us), ms(feedback_us),
      ms(steps.submit_us - feedback_us), ms(steps.swap_us),
      pl_vulkan_swapchain_suboptimal(swapchain) ? ", suboptimal" : "");
}

namespace {

// The acquisition (from asked to acquired) waited for the screen: in FIFO, an image has just been returned at
// a vsync, its feedback timestamps it. Otherwise 0: this presentation says nothing about the screen's phase.
std::int64_t blocked_vsync(std::int64_t asked, std::int64_t acquired) {
  return acquired - asked >= kAcquireBlockedUs ? acquired : 0;
}

// What show() returns when nothing reached the screen: the refusal that ends playback, or this image alone.
std::expected<ScreenTiming, Refusal> nothing_shown(std::expected<bool, Refusal> tried) {
  if (!tried) return std::unexpected(std::move(tried.error()));
  return ScreenTiming{.presented = false};
}

// The presentation feedback read before this one, and its identifier.
void note_feedback(ScreenTiming& timing, const PresentFeedback& feedback) {
  const FeedbackRead& read = feedback.last_read();
  timing.present_id = feedback.last_id();
  timing.level = feedback.level();
  timing.feedback_id = read.id;
  timing.target_us = read.target_us;
  timing.visible_us = read.visible_us;
  timing.vsync_k = read.vsync_k;
}

}  // namespace

// The presentation goes out. The gpu thread may record on the same pl_gpu meanwhile (the grade before the
// warp, placebo_source_grade.cpp): libplacebo serializes each call's recording under its pl_gpu lock
// (pl_gpu_limits.thread_safe under Vulkan; _begin_cmd and _end_cmd in its vulkan/gpu.c), and the swapchain
// and its image are only touched by this thread, between start_frame and this submission.
std::expected<VkResult, Refusal> PlaceboScreen::Impl::submit(const pl_vulkan_present* present) {
  VkResult result = VK_SUCCESS;
  const bool ok = pl_vulkan_swapchain_submit(swapchain, present, &result);
  frame_pending = false;
  if (present != nullptr) feedback->submitted(result);
  if (const auto waiting = std::exchange(announcement, std::nullopt)) announce(*waiting);
  if (ok) {  // also suboptimal, or out of date: libplacebo makes the swapchain again
    acquire_streak.reset();
    return VK_SUCCESS;
  }
  // Refused before the presentation itself: the commands did not leave.
  if (result == VK_SUCCESS) return refuse(RefusalCode::VendorCallFailed, "pl_vulkan_swapchain_submit");
  return result;
}

// The presentation feedback prepared (placebo_feedback.h), then the image submitted, under the guard
// (present_watch.h).
std::expected<VkResult, Refusal> PlaceboScreen::Impl::present_frame(std::int64_t target_us) {
  const PresentWatch::Scope watched(present_watch.get(), "presentation");
  const std::int64_t asked = host_now_us();
  const pl_vulkan_present* present = feedback ? feedback->prepare(swapchain, asked, target_us) : nullptr;
  feedback_us = host_now_us() - asked;
  return submit(present);
}

void PlaceboScreen::Impl::swap_buffers() const {
  const PresentWatch::Scope watched(present_watch.get(), "end of presentation (swap_buffers)");
  pl_swapchain_swap_buffers(swapchain);
}

void PlaceboScreen::Impl::send_pending() {
  if (!frame_pending) return;
  channel->warn(
      "presentation: the image acquired on the previous loop had not been submitted, it goes first, in "
      "black");
  // Nothing was rendered into it (show exited on an error): without a clear, it would show an old image.
  if (pending_fbo != nullptr && pending_fbo->params.blit_dst)
    pl_tex_clear(vk->gpu, pending_fbo, std::array<float, 4>{0.0F, 0.0F, 0.0F, 1.0F}.data());
  if (auto sent = submit(nullptr); !sent) channel->warn("presentation: {}", sent.error().detail);
  swap_buffers();
}

// A failure on a failing device is a GPU loss, not a hidden window. On a healthy device, failures that last
// are a lost surface; the relaunch recreates it.
std::expected<bool, Refusal> PlaceboScreen::Impl::not_shown(VkResult refused) {
  if (auto lost = device_lost()) return std::unexpected(std::move(*lost));
  if (driver_lost_device(vk->instance, vk->device, vk->get_proc_addr))
    return refuse(RefusalCode::DeviceLost, "screen Vulkan device lost (no image to present)");
  const bool lasting = acquire_streak.failed(host_now_us());
  if (lasting)
    channel->error("presentation: no image shown for {} s on a visible window (VkResult {})",
                   kLostSurfaceUs / 1'000'000, static_cast<int>(refused));
  if (auto refusal = unshown_refusal(refused, lasting)) return std::unexpected(std::move(*refusal));
  return false;
}

bool PlaceboScreen::Impl::start_frame(pl_swapchain_frame* frame) {
  {
    const PresentWatch::Scope watched(present_watch.get(), "acquiring a swapchain image");
    frame_pending = pl_swapchain_start_frame(swapchain, frame);
  }
  pending_fbo = frame_pending ? frame->fbo : nullptr;
  return frame_pending;
}

// The swapchain image to present into, and the size it really has; false: nothing is presented (window
// hidden, swapchain to rebuild).
std::expected<bool, Refusal> PlaceboScreen::acquire(OutputSize& out, pl_frame& target) {
  Impl& s = *impl_;
  // A window minimized or no longer shown by the compositor (Wayland "suspended", macOS): nothing is
  // presented. In FIFO, the presentation would wait there for a refresh callback that does not come, and the
  // window's thread would stay blocked. The wait is returned at the first event, 50 ms at most.
  if ((SDL_GetWindowFlags(s.window) & (SDL_WINDOW_OCCLUDED | SDL_WINDOW_MINIMIZED)) != 0) {
    constexpr Sint32 kHiddenWaitMs = 50;
    (void)SDL_WaitEventTimeout(nullptr, kHiddenWaitMs);
    s.acquire_streak.reset();
    return false;
  }
  s.send_pending();  // before a resize, which would destroy its swapchain
  s.resize_us = 0;
  const std::int64_t now = host_now_us();
  // Suboptimal (present_level.h, suboptimal_settled): rebuilt at the same size only when the state lasts.
  if (!pl_vulkan_swapchain_suboptimal(s.swapchain)) {
    s.suboptimal_since_us = 0;
  } else if (s.suboptimal_since_us == 0) {
    s.suboptimal_since_us = now;
  }
  const bool settled = suboptimal_settled(s.suboptimal_since_us, now);
  if (out != s.swapchain_size || settled) {
    if (out == s.swapchain_size) ++s.suboptimal_rebuilds;
    int w = out.width;
    int h = out.height;
    // Suboptimal, libplacebo rebuilds it even at the same size.
    const bool resized = pl_swapchain_resize(s.swapchain, &w, &h);
    s.resize_us = std::max<std::int64_t>(host_now_us() - now, 1);
    ++s.resizes;
    s.resize_total_us += s.resize_us;
    s.resize_max_us = std::max(s.resize_max_us, s.resize_us);
    s.suboptimal_since_us = 0;
    if (!resized) return s.not_shown(VK_SUCCESS);
    s.swapchain_size = out;
  }
  pl_swapchain_frame swframe{};
  if (!s.start_frame(&swframe)) return s.not_shown(VK_SUCCESS);  // window hidden, surface lost or GPU lost
  std::uint64_t made = 0;
  (void)pl_vulkan_swapchain_current(s.swapchain, &made);
  s.recreated_now = made - std::min(made, s.recreations);
  s.recreations = made;
  pl_frame_from_swapchain(&target, &swframe);
  // The size the swapchain really took (currentExtent imposed by the surface during a resize or a scale
  // change), not the requested one: subtitles, OSD and interface are placed in this presentation's target.
  if (swframe.fbo != nullptr) out = OutputSize{swframe.fbo->params.w, swframe.fbo->params.h};
  return true;
}

std::expected<ScreenTiming, Refusal> PlaceboScreen::show(const ShowRequest& request) {
  loop_turned();
  Impl& s = *impl_;
  const std::int64_t start = host_now_us();
  OutputSize out = size();
  std::int64_t acquired = start;  // end of acquiring the swapchain image
  pl_frame target{};
  s.announce_grade(request.frame);
  if (s.offscreen) {
    auto drawn = s.offscreen_target();
    if (!drawn) return std::unexpected(std::move(drawn.error()));
    target = *drawn;
  } else {
    auto shown = acquire(out, target);
    if (!shown || !*shown) return nothing_shown(std::move(shown));
    acquired = host_now_us();
  }
  s.hdr_output = target.color.transfer == PL_COLOR_TRC_PQ;
  s.target_color = target.color;
  const RingFrame* frame = request.frame;
  s.sample_aspect = request.sample_aspect;
  s.area = request.area;
  // The marks of the frame about to be shown first: the grade before the warp is published from its grain.
  s.take_frame_marks(frame);
  s.ready_grade();

  pl_frame image{};
  if (frame != nullptr) {
    auto tex = s.ring.acquire(s.vk->gpu, *frame);
    if (!tex) return std::unexpected(std::move(tex.error()));
    image.num_planes = 1;
    image.planes[0].texture = *tex;
    image.planes[0].components = 3;
    image.planes[0].component_mapping[0] = 0;
    image.planes[0].component_mapping[1] = 1;
    image.planes[0].component_mapping[2] = 2;
    image.repr = pl_color_repr_rgb;
    image.color = s.frame_color();
    const auto [x0, y0, x1, y1] = pixels_of(s.area, (*tex)->params.w, (*tex)->params.h);
    image.crop = {x0, y0, x1, y1};
    target.crop = render::fit_picture(image.crop, target.crop, static_cast<float>(s.sample_aspect));
  }

  auto overlays = s.overlays->build(request.subtitles, request.osd.empty() ? nullptr : &request.osd, *s.osd,
                                    out, request.ui != nullptr ? request.ui_bottom : 0,
                                    request.ui != nullptr ? request.ui_top : 0, request.tint);
  if (!overlays) return std::unexpected(std::move(overlays.error()));
  target.overlays = overlays->all.data();
  target.num_overlays = static_cast<int>(overlays->all.size());

  const pl_frame* shown = frame != nullptr ? &image : nullptr;  // nothing on screen without a decoded frame
  // The kept composition: if other presentations of the same frame follow, or if the interface has panes of
  // glass, which read the picture behind them: the swapchain's own image cannot be read.
  bool kept = false;
  if (request.redraws_expected || has_glass(request.ui)) {
    const ComposeKey key =
        compose_key(frame, request.subtitles, out.width, out.height,
                    request.ui != nullptr ? request.ui_bottom : 0, s.compose_state(target));
    auto done = s.compose_kept(shown, target, key, overlays->subtitles);
    if (!done) return std::unexpected(std::move(done.error()));
    kept = *done;
    if (kept) {
      if (auto drawn = s.draw_overlays(target, overlays->osd); !drawn)
        return std::unexpected(std::move(drawn.error()));
    }
  } else {
    s.composed_key.reset();
  }
  if (!kept) {
    if (auto drawn = s.compose(shown, target); !drawn) return std::unexpected(std::move(drawn.error()));
  }
  s.draw_ui(request.ui, target, kept ? s.composed : nullptr, request.ui_serial);
  s.take_snapshot(shown, target, out, request.ui);
  s.take_capture(shown, target, out, overlays->subtitles);
  s.follow_render_faults(start);
  if (s.offscreen) {
    pl_gpu_flush(s.vk->gpu);
    const std::int64_t submitted = host_now_us();
    const std::int64_t presented = s.offscreen_present();
    return ScreenTiming{.acquire_us = acquired - start,
                        .render_us = submitted - acquired,
                        .present_us = presented,
                        .queue_wait_us = presented - submitted,
                        .display_gpu_us = static_cast<std::int64_t>(s.display_frame_ns / 1000),
                        .presented = true};
  }
  // Presentation feedback (placebo_feedback.h): what has returned is read back, the presentation goes out
  // with its identifier and its time request.
  const std::int64_t rendered = host_now_us();
  const auto sent = s.present_frame(request.target_us);
  if (!sent) return std::unexpected(sent.error());
  const std::int64_t submitted = host_now_us();
  s.swap_buffers();  // waits for the commands of the frames in flight, not for the screen
  if (*sent != VK_SUCCESS) return nothing_shown(s.not_shown(*sent));
  const std::int64_t presented = host_now_us();
  ScreenTiming timing{.acquire_us = acquired - start,
                      .render_us = submitted - acquired,
                      .present_us = presented,
                      .queue_wait_us = presented - submitted,
                      .vsync_us = blocked_vsync(start, acquired),
                      .display_gpu_us = static_cast<std::int64_t>(s.display_frame_ns / 1000),
                      .presented = true};
  if (s.feedback) note_feedback(timing, *s.feedback);
  s.note_slow_present(out, {.total_us = presented - start,
                            .acquire_us = acquired - start,
                            .render_us = rendered - acquired,
                            .submit_us = submitted - rendered,
                            .swap_us = presented - submitted});
  s.keep_shader_cache(presented);
  return timing;
}

}  // namespace kirari::app::play
