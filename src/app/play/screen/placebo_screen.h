// The player's screen: SDL3 window, Vulkan device and libplacebo swapchain, output ring exported to CUDA,
// composition of the slots with subtitles and OSD. The contract it holds is that of Screen (links.h) and of
// the ring (core/ring.h).
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "app/play/player/links.h"
#include "app/play/screen/final_scaler.h"
#include "app/play/session/cadence_watch.h"
#include "app/play/session/present_level.h"
#include "chain/plan/chain_settings.h"
#include "core/frame.h"
#include "core/gpu_device.h"
#include "core/ring.h"
#include "core/types.h"
#include "media/flash_dimmer.h"
#include "media/hw_api.h"
#include "render/anime4k.h"
#include "render/cube_lut.h"
#include "render/display_model.h"
#include "render/grade_params.h"

struct SDL_Window;
struct ImGuiPlatformIO;
struct AVBufferRef;
struct pl_frame;

namespace kirari::app::play {

// Images the screen's queue (FIFO) keeps at most: two are enough not to miss a vsync when rendering fits in
// the period, and each one more delays the frame by a period.
inline constexpr int kSwapchainDepth = 2;

class LiveSettings;
class SourceGrader;

// A screenshot read back from the card: 8-bit sRGB RGBA, row by row without padding.
struct ScreenCapture {
  int width = 0;
  int height = 0;
  std::vector<std::uint8_t> rgba;
};

struct ScreenOptions {
  std::string title = "kirari";
  int width = 1280;
  int height = 720;
  // PlaySettings::ui_scale: the window follows the interface it holds (default_window_scale). Nothing: a size
  // asked with --window, which only follows the desktop's scale.
  std::optional<int> interface_size;
  bool fullscreen = false;
  bool hidden = false;  // tiny window without border or focus (--window for evaluation without --hidden)
  // The bench runs (--hidden): no visible window. Each frame is rendered whole into an offscreen image of
  // offscreen_width × offscreen_height (the screen's size), at the screen's frame rate, with two images
  // queued like the swapchain: the same GPU load as playback, without showing anything.
  bool offscreen = false;
  int offscreen_width = 1920;
  int offscreen_height = 1080;
  // The first output (opening_hdr): HDR10 (PQ, BT.2020) if the setting and the system want it and the screen
  // offers it. sdr: --sdr, which refuses HDR10 for the whole session.
  HdrMode hdr_mode = HdrMode::Auto;
  bool sdr = false;
  // --hdr-metadata: KDE's SDR brightness (nits). The HDR10 output then announces its true maximum, and the
  // grade itself does the compression KWin would do without metadata (render::Grade::set_kwin_match).
  std::optional<double> kde_sdr_nits;
  bool kde_sdr_auto = false;    // the screen contract's SDR brightness (KDE), kde_sdr_nits as a fallback
  bool allow_software = false;  // software Vulkan device (lavapipe) accepted: runs without a GPU
  std::string
      device_name;  // the requested card (play.toml, engines.gpu); absent or empty: libplacebo chooses
  // --present: the presentation feedback (present_level.h). The player always passes the options' one (wait
  // by default, options.h, player.cpp): the value below is never taken.
  PresentWanted present = PresentWanted::Open;
  // --swap-mode: the swapchain's present mode (cadence_watch.h); libplacebo falls back to FIFO if the surface
  // does not offer it.
  SwapMode swap_mode = SwapMode::Fifo;
  // The cache of libplacebo's shaders and pipelines (the grade, its passes, the LUTs): read at opening, kept
  // at closing. Without it, everything recompiles at each launch. Empty: no cache.
  std::filesystem::path shader_cache;
  // --stats with the wp_presentation feedback (--present, Wayland level): <stats>.screen.tsv, the
  // compositor's timestamps. Empty: nothing.
  std::filesystem::path screen_stamps;
};

class PlaceboScreen final : public Screen {
 public:
  // SDL must be initialized (video). Refusals: window, instance, device or swapchain impossible
  // (DeviceMismatch, LibraryUnavailable).
  static std::expected<std::unique_ptr<PlaceboScreen>, Refusal> open(const ScreenOptions& options);
  ~PlaceboScreen() override;
  PlaceboScreen(const PlaceboScreen&) = delete;
  PlaceboScreen& operator=(const PlaceboScreen&) = delete;

  // The rendering device: its UUID chooses the GPU of CUDA and NVDEC.
  const GpuDevice& device() const;
  // The Vulkan device lent to FFmpeg (vulkan_share.h): the Vulkan Video decoder decodes there frames the
  // Vulkan backend reads in place; nullptr if FFmpeg did not accept it.
  const media::HwDeviceSource* shared_devices() const;
  // The same, as a borrowed AVHWDeviceContext, for the export's encoder; nullptr without sharing.
  AVBufferRef* vulkan_device() const;
  // What Vulkan says about the device for the welcome screen: its local memory (the largest DEVICE_LOCAL
  // heap) and cooperative matrices (an RTX's Tensor cores).
  struct DeviceFacts {
    std::string name;              // VkPhysicalDeviceProperties::deviceName
    std::uint32_t pci_vendor = 0;  // vendorID
    std::string driver;            // driverVersion, in decimal
    std::uint64_t vram_bytes = 0;
    // The largest host-visible heap among the VRAM ones: ~256 MiB without Resizable BAR, the whole VRAM with
    // it; 0 if there is no DEVICE_LOCAL | HOST_VISIBLE type.
    std::uint64_t host_visible_vram_bytes = 0;
    // VK_KHR_cooperative_matrix offers the 16 × 16 × 16 float16 tile with float sums, the only one the
    // backend's kernels tile by default (matrix_units_of).
    bool matrix_tile16 = false;
    // NVK, Mesa's open driver (VK_DRIVER_ID_MESA_NVK); its version does not have NVIDIA's encoding.
    bool mesa_nvk = false;
    bool integrated = false;  // VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
  };
  DeviceFacts device_facts() const;
  // The card's memory at this moment (gpu/heap_use.h), used then total; it answers without any open chain.
  // Nothing without VK_EXT_memory_budget.
  std::optional<std::pair<std::uint64_t, std::uint64_t>> video_memory() const;
  // The names of all Vulkan cards in the system, for choosing the card (laptops with two cards).
  std::vector<std::string> device_names() const;
  SDL_Window* window() const;
  int swapchain_depth() const;
  // What the screen presents: its output (sRGB or PQ) and its type, for the OSD.
  std::string output_description() const;
  // False when the grade could not be created on this GPU (its hooks refused): the frame goes through without
  // it.
  bool has_grade() const;

  // Creates the ring: count RGBA16 slots (or RGB10A2, if format requests it and the device takes it) of width
  // × height, exported (memory and timeline semaphore) and handed over to CUDA in the GENERAL layout, ready
  // for the first write.
  std::expected<std::vector<RingSlotDesc>, Refusal> create_ring(int width, int height, std::uint32_t count,
                                                                bool external = true,
                                                                RingFormat format = RingFormat::Rgba16Unorm);
  // The grade before the warp (source_grade.h) for the upscaling stage: its two images on the ring protocol
  // (external: handed over to CUDA), the current ring's generation.
  std::shared_ptr<SourceGrader> source_grader(bool external, std::uint32_t generation);
  // Destroys the ring and the kept composed image: when a chain closes, after the backend that imported the
  // ring, so that the home screen and the calibration get the video memory back.
  void release_ring();
  // Colour of the ring's frames: the source's (upscaling does not change it).
  void set_source_color(const ColorInfo& color);
  // Grade (render/grade.h) applied on OUTPUT: the PQ one on an HDR10 output, the SDR one on an SDR BT.709
  // output (sRGB, gamma 2.2 or 2.4); nothing: without a grade.
  void set_grade(const render::GradeChoice& choice);
  // The same, from the first frame presented that shows the video past after (the last frame received from
  // the GPU): the grade changes with the shot of the frame the GPU has just processed, and the frames already
  // ready ahead of it, still from the previous scene, keep the old grade. shot_start_us: the start of the
  // shot the grade changes with, if it opens on a cut; after may already show it (takes_change). Fallback
  // after 250 ms (pause, seek).
  void set_grade_after(const render::GradeChoice& choice, const RingFrame& after,
                       std::int64_t shot_start_us = kNoPts);
  // The look's LUTs (render/grade.h: set_looks); nullptr: none. Refusal if libplacebo does not read the
  // texture.
  std::expected<void, Refusal> set_looks(const std::array<const render::CubeLut*, render::kLookSlots>& luts);
  bool has_looks() const;
  // Final composition: filter that stretches to the window, debanding, sharpening (0 to 100 %,
  // render/sharpen.h). The export applies its own debanding and sharpening (placebo_export.h).
  void set_finish(FinalScaler scaler, bool deband, int sharpness);
  // Resynthesized AV1 grain (render/film_grain.h), from 0 to 100 %; set when the chain opens.
  void set_grain(int percent);
  // The flash limiter (media/flash_dimmer.h): for the shown frame's instants (content_us, shot_us), its
  // gain, applied before Anime4K, sharpening and the grade (render/flash_dim.h). Empty: none.
  using FlashDims = std::function<std::optional<media::FlashDim>(std::int64_t pts_us, std::int64_t at_us)>;
  void set_flash_dims(FlashDims dims);
  // Anime4K (render/anime4k.h) applied on MAIN before sharpening and the grade, for the chain that opens;
  // nothing: removed. Its shaders are read here: a refusal (VendorCallFailed) leaves the frame without it.
  std::expected<void, Refusal> set_anime4k(const std::optional<render::Anime4kChoice>& choice);
  // The applied Anime4K hook, for the export that renders the ring itself (nullptr without Anime4K).
  const pl_hook* anime4k_hook() const;
  // The output is in PQ: that of the last presentation, or the one just asked for since.
  bool hdr_output() const;
  // SDR output even on an HDR screen (system HDR absent or too dark, system_hdr): the swapchain changes
  // colour space at the next presentation, without reopening. False: HDR10 if the screen accepts it and --sdr
  // has not turned it off.
  void set_sdr_output(bool sdr);
  // OLED true black: these levels (0 to 1, in the colour of the ring's frames: SDR, or PQ after TrueHDR) go
  // through libplacebo and the current grade without true black; returns their nits at the output (PQ, or SDR
  // at its white). Rendered separately (own renderer and grade), read back at once.
  std::expected<std::vector<double>, Refusal> grade_ramp(std::span<const float> levels);
  // Submits the pending work (renders, slot handovers) without waiting for it.
  void flush();
  // The next presentation is also rendered in SDR offscreen and written as PPM (P6): what the window shows,
  // to check it without a screenshot. count > 1: as many presentations in a row, "name-001.pq.ppm",
  // "name-002.pq.ppm"…
  void snapshot_next(std::filesystem::path path, int count = 1);
  // Screenshot (mpv's s and Shift+S keys): the next presentation is rendered once more, in SDR, without the
  // interface or the messages, with or without the subtitles; take_capture then returns it, or why there is
  // none (nothing on screen, the render or its readback refused by the card).
  void screenshot_next(bool subtitles);
  std::optional<std::expected<ScreenCapture, Refusal>> take_capture();
  // Destroys the interface's textures (placebo_imgui.h): before the screen, with the ImGui context alive.
  void release_ui(ImGuiPlatformIO& platform);

  OutputSize size() const override;
  int max_texture_side() const override;
  std::expected<ScreenTiming, Refusal> show(const ShowRequest& request) override;
  SlotFree retire(const RingFrame& frame) override;
  bool ready(const RingFrame& frame) const override;
  std::optional<Refusal> device_lost() const override;
  void watch(const RingFrame& frame) override;
  std::optional<std::int64_t> written_at(const RingFrame& frame) override;
  bool wakes_on_write() const override;
  std::optional<core::VblankGrid> vblank_grid() const override;
  // VRR as present timing says it: armed, not armed, or nothing (a level without this reading).
  std::optional<bool> vrr_armed() const;
  // True once when this state has just changed: main reads it again without waiting its turn.
  bool vrr_changed();
  // The write watcher for the duration of a chain: waker wakes main; nullptr stops it.
  void watch_writes(void (*waker)(void*), void* context);
  // The screen contract read again (display_contract.h): kept for the grade.
  void set_contract(const render::DisplayContract& contract);
  const std::optional<render::DisplayContract>& contract() const;
  void new_scene() override;
  void set_fullscreen(bool on) override;
  bool fullscreen() const override;

 private:
  friend class FrameExport;  // the export renders the ring's slots with the screen's device
  struct Impl;
  std::expected<bool, Refusal> acquire(OutputSize& out, pl_frame& target);
  explicit PlaceboScreen(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// release_ring on leaving the scope: declared before a chain's backend, it runs after it.
class RingRelease {
 public:
  explicit RingRelease(PlaceboScreen& screen) : screen_(screen) {}
  RingRelease(const RingRelease&) = delete;
  RingRelease& operator=(const RingRelease&) = delete;
  RingRelease(RingRelease&&) = delete;
  RingRelease& operator=(RingRelease&&) = delete;
  ~RingRelease() { screen_.release_ring(); }

 private:
  PlaceboScreen& screen_;
};

// The write watcher for the duration of a scope (run_chain): null waker, no watcher.
class WriteWatch {
 public:
  WriteWatch(PlaceboScreen& screen, void (*waker)(void*), void* context) : screen_(screen) {
    screen_.watch_writes(waker, context);
  }
  ~WriteWatch() { screen_.watch_writes(nullptr, nullptr); }
  WriteWatch(const WriteWatch&) = delete;
  WriteWatch& operator=(const WriteWatch&) = delete;

 private:
  PlaceboScreen& screen_;
};

}  // namespace kirari::app::play
