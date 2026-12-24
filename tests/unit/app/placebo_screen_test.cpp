// The screen on a software Vulkan device, offscreen: the output it opens in, and what it says of it before
// the next presentation. Skipped without a display server or a Vulkan device.
#include "app/play/screen/placebo_screen.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include <SDL3/SDL_error.h>
#include <SDL3/SDL_init.h>
#include <SDL3/SDL_video.h>
#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/live/chain.h"
#include "app/play/live/stage_fallback.h"
#include "app/play/player/pipeline.h"
#include "app/play/screen/display_edid.h"
#include "app/play/screen/host_facts.h"
#include "app/play/screen/placebo_present.h"
#include "app/play/session/session.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/ui.h"
#include "app/play/ui/visible_error.h"
#include "captured_log.h"
#include "chain/run/live_settings.h"
#include "chain/run/source_grade.h"
#include "clip_writer.h"
#include "core/types.h"
#include "doubles.h"

namespace kirari::app::play {
namespace {

struct Video {
  bool ready = SDL_InitSubSystem(SDL_INIT_VIDEO);
  Video() = default;
  Video(const Video&) = delete;
  Video& operator=(const Video&) = delete;
  Video(Video&&) = delete;
  Video& operator=(Video&&) = delete;
  ~Video() {
    if (ready) SDL_QuitSubSystem(SDL_INIT_VIDEO);
  }
};

std::unique_ptr<PlaceboScreen> open(HdrMode mode, bool metadata = false, bool offscreen = true) {
  auto opened = PlaceboScreen::open(ScreenOptions{.width = 64,
                                                  .height = 64,
                                                  .offscreen = offscreen,
                                                  .offscreen_width = 64,
                                                  .offscreen_height = 64,
                                                  .hdr_mode = mode,
                                                  .kde_sdr_auto = metadata,
                                                  .allow_software = true});
  if (opened) return std::move(*opened);
  if (opened.error().code != RefusalCode::DeviceMismatch &&
      opened.error().code != RefusalCode::LibraryUnavailable)
    FAIL(opened.error().detail);
  SKIP("no screen: " << opened.error().detail);
  return nullptr;
}

// A driver that creates semaphores and answers `read` to a reading and `waited` to a wait.
struct FakeDriver {
  static inline VkResult read = VK_SUCCESS;
  static inline VkResult waited = VK_SUCCESS;
  static inline int alive = 0;  // semaphores created and not destroyed

  static PFN_vkVoidFunction VKAPI_CALL instance_proc(VkInstance, const char* name) {
    return std::string_view(name) == "vkGetDeviceProcAddr"
               ? reinterpret_cast<PFN_vkVoidFunction>(&FakeDriver::device_proc)
               : nullptr;
  }
  static PFN_vkVoidFunction VKAPI_CALL device_proc(VkDevice, const char* name) {
    const std::string_view asked(name);
    if (asked == "vkCreateSemaphore") return reinterpret_cast<PFN_vkVoidFunction>(&FakeDriver::create);
    if (asked == "vkDestroySemaphore") return reinterpret_cast<PFN_vkVoidFunction>(&FakeDriver::destroy);
    if (asked == "vkGetSemaphoreCounterValue")
      return reinterpret_cast<PFN_vkVoidFunction>(&FakeDriver::counter);
    if (asked == "vkWaitSemaphores") return reinterpret_cast<PFN_vkVoidFunction>(&FakeDriver::wait);
    return nullptr;
  }
  static VkResult VKAPI_CALL create(VkDevice, const VkSemaphoreCreateInfo*, const VkAllocationCallbacks*,
                                    VkSemaphore* out) {
    static int made = 0;
    *out = reinterpret_cast<VkSemaphore>(&made);
    ++alive;
    return VK_SUCCESS;
  }
  static void VKAPI_CALL destroy(VkDevice, VkSemaphore, const VkAllocationCallbacks*) { --alive; }
  static VkResult VKAPI_CALL counter(VkDevice, VkSemaphore, std::uint64_t* value) {
    *value = 0;
    return read;
  }
  static VkResult VKAPI_CALL wait(VkDevice, const VkSemaphoreWaitInfo*, std::uint64_t timeout) {
    CHECK(timeout == 0);  // never held on the thread that presents
    return waited;
  }

  static bool lost(VkResult reading, VkResult waiting) {
    static int device = 0;
    read = reading;
    waited = waiting;
    const bool said =
        driver_lost_device(VK_NULL_HANDLE, reinterpret_cast<VkDevice>(&device), &FakeDriver::instance_proc);
    CHECK(alive == 0);
    return said;
  }
};

}  // namespace

TEST_CASE("screen: a lost device is asked of the driver when no image is shown", "[app][screen]") {
  // The home screen submits nothing between two refused acquisitions: without this question, the loss would
  // pass for a screen turned off.
  CHECK_FALSE(FakeDriver::lost(VK_SUCCESS, VK_SUCCESS));
  CHECK(FakeDriver::lost(VK_ERROR_DEVICE_LOST, VK_SUCCESS));
  CHECK(FakeDriver::lost(VK_SUCCESS, VK_ERROR_DEVICE_LOST));
  // No memory for the answer says nothing of the device; nor does a driver without these calls.
  CHECK_FALSE(FakeDriver::lost(VK_ERROR_OUT_OF_HOST_MEMORY, VK_TIMEOUT));
  CHECK_FALSE(driver_lost_device(VK_NULL_HANDLE, VK_NULL_HANDLE, &FakeDriver::instance_proc));
  CHECK_FALSE(driver_lost_device(VK_NULL_HANDLE, VK_NULL_HANDLE, nullptr));
}

TEST_CASE("screen: a presentation the driver refuses only costs its image", "[app][screen]") {
  // One refusal, whatever the driver answers, neither lightens the chain nor stops the video.
  for (const VkResult refused :
       {VK_ERROR_SURFACE_LOST_KHR, VK_ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT, VK_ERROR_OUT_OF_HOST_MEMORY,
        VK_ERROR_OUT_OF_DEVICE_MEMORY, VK_ERROR_UNKNOWN, VK_SUCCESS /* never acquired */}) {
    CAPTURE(static_cast<int>(refused));
    CHECK_FALSE(unshown_refusal(refused, false));
  }
  // A lost device does not come back: it is not waited for, nor taken for the window's surface.
  for (const bool lasting : {false, true}) {
    const auto lost = unshown_refusal(VK_ERROR_DEVICE_LOST, lasting);
    REQUIRE(lost);
    CHECK(lost->code == RefusalCode::DeviceLost);
    CHECK(lost->key.empty());
  }
  // A surface lost for good, said by the presentation or by the acquisition: the relaunch, not a lighter
  // chain.
  for (const VkResult refused :
       {VK_ERROR_SURFACE_LOST_KHR, VK_ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT, VK_SUCCESS}) {
    CAPTURE(static_cast<int>(refused));
    const auto lost = unshown_refusal(refused, true);
    REQUIRE(lost);
    CHECK(lost->code == RefusalCode::DeviceLost);
    CHECK(lost->key == kSurfaceLostKey);
    CHECK_FALSE(display_retreats(*lost));
  }
  // The driver's own refusals that last keep lightening the chain.
  for (const VkResult refused : {VK_ERROR_OUT_OF_DEVICE_MEMORY, VK_ERROR_UNKNOWN}) {
    CAPTURE(static_cast<int>(refused));
    const auto kept = unshown_refusal(refused, true);
    REQUIRE(kept);
    CHECK(display_retreats(*kept));
  }
}

TEST_CASE("screen: without HDR in the system, it opens in SDR", "[app][screen][gpu]") {
  const Video video;
  if (!video.ready) SKIP("no display server: " << SDL_GetError());
  for (const HdrMode mode : {HdrMode::Auto, HdrMode::On, HdrMode::Off}) {
    CAPTURE(static_cast<int>(mode));
    const std::unique_ptr<PlaceboScreen> screen = open(mode);
    if (content_peak_nits(screen->window())) SKIP("HDR is on in this system");
    CHECK_FALSE(screen->hdr_output());
    REQUIRE(screen->show(ShowRequest{}));
    CHECK_FALSE(screen->hdr_output());
  }
}

TEST_CASE("screen: the output asked for is known before the next presentation", "[app][screen][gpu]") {
  const Video video;
  if (!video.ready) SKIP("no display server: " << SDL_GetError());
  const std::unique_ptr<PlaceboScreen> screen = open(HdrMode::Auto);
  screen->set_sdr_output(true);  // whatever the system's HDR
  REQUIRE(screen->show(ShowRequest{}));
  const std::string sdr = screen->output_description();
  for (const bool hdr : {true, false}) {
    CAPTURE(hdr);
    screen->set_sdr_output(!hdr);
    CHECK(screen->hdr_output() == hdr);
    CHECK((screen->output_description() == sdr) == !hdr);
    REQUIRE(screen->show(ShowRequest{}));
    CHECK(screen->hdr_output() == hdr);
  }
}

namespace {

// A chain on a real screen, without an engine.
struct OpenChain {
  static std::unique_ptr<Pipeline> read(const std::filesystem::path& file) {
    auto opened =
        Pipeline::open(PipelineConfig{.file = file, .decoder = {.attempts = {media::HwApi::Software}}},
                       [](VideoStageInit init) { return test::PassthroughStage::start(std::move(init), 4); });
    REQUIRE(opened);
    return std::move(*opened);
  }

  std::optional<DisplayFacts> display;
  std::unique_ptr<PlaceboScreen> screen = open(HdrMode::Off);
  FontSearch fonts;
  std::unique_ptr<PlayerUi> ui = PlayerUi::create(screen->window(), "ui", fonts).value();
  std::unique_ptr<Pipeline> pipeline =
      read(media::test::write_clip({.name = "follow-display.mkv", .frames = 25}).value());
  test::FakeStages stages;
  test::FakeScreen shown;
  test::FakeClock clock;
  Session session{SessionConfig{}, stages, shown, clock};
  LiveSettings live;
  PlaySettings settings{.grade = true};
  media::TrackInfo video;
  Chain chain{.session = session,
              .screen = *screen,
              .ui = *ui,
              .pipeline = *pipeline,
              .live = live,
              .running = settings,
              .auto_peak = 1000,
              .video = video,
              .display = display};

  explicit OpenChain(std::optional<DisplayFacts> seen) : display(std::move(seen)) {
    apply_oled_care(chain, settings);
    refresh_black(chain);
  }
  // The bar leaves an OLED screen while paused.
  bool oled_care() {
    ui->controls().activity(0);
    return ui->controls().oled_rest(3'600'000'000, true);
  }
};

}  // namespace

TEST_CASE("Chain: OLED care and true black follow the screen, read late or lost", "[app][screen][gpu]") {
  const Video video;
  if (!video.ready) SKIP("no display server: " << SDL_GetError());
  const DisplayFacts oled{.connector = "card1-DP-1", .oled = true};
  SECTION("the same screen") {
    OpenChain at(oled);
    CHECK(at.oled_care());
    CHECK(at.chain.black);
    follow_display(at.chain, 1000);
    CHECK_FALSE(at.chain.black_dirty);
    follow_display(at.chain, 800);  // its peak, set in the system
    CHECK(at.chain.black_dirty);
    CHECK(at.chain.auto_peak == 800);
  }
  SECTION("an EDID that reads during playback") {
    OpenChain at(std::nullopt);
    CHECK_FALSE(at.oled_care());
    CHECK_FALSE(at.chain.black);
    follow_display(at.chain, 1000);  // still nothing
    CHECK_FALSE(at.chain.black_dirty);
    at.display = oled;
    follow_display(at.chain, 1000);
    CHECK(at.oled_care());
    REQUIRE(at.chain.black_dirty);
    refresh_black(at.chain);
    CHECK(at.chain.black);
  }
  SECTION("a screen that no longer reads, then comes back") {
    OpenChain at(oled);
    at.display.reset();
    follow_display(at.chain, 1000);
    CHECK_FALSE(at.oled_care());
    REQUIRE(at.chain.black_dirty);
    refresh_black(at.chain);
    CHECK_FALSE(at.chain.black);
    at.display = oled;
    follow_display(at.chain, 1000);
    CHECK(at.oled_care());
    CHECK(at.chain.black_dirty);
  }
}

// What the output announces leaves with the image compressed for it: in a pause, no other one follows. The
// grade before the warp is published on the output of each image, metadata included.
TEST_CASE("screen: the first image of an HDR10 output has its metadata", "[app][screen][gpu]") {
  const Video video;
  if (!video.ready) SKIP("no display server: " << SDL_GetError());
  const std::unique_ptr<PlaceboScreen> screen = open(HdrMode::Off, true);
  const std::shared_ptr<SourceGrader> grader = screen->source_grader(false, 0);
  PlaySettings s;
  s.grade = true;
  // An image, then another of the same picture: true if the second goes out on the same output.
  const auto settled_at_once = [&] {
    REQUIRE(screen->show(ShowRequest{}));
    const std::uint64_t first = grader->revision();
    REQUIRE(screen->show(ShowRequest{}));
    return grader->revision() == first;
  };
  screen->set_grade(grade_of(s, 1000));
  CHECK(settled_at_once());
  s.hdr_native = true;
  screen->set_grade(grade_of(s, 1000));
  screen->set_sdr_output(false);
  CHECK(settled_at_once());
  screen->set_grade(grade_of(s, 600));  // the peak changed in the system
  CHECK(settled_at_once());
  s.hdr_native = false;
  screen->set_grade(grade_of(s, 600));
  screen->set_sdr_output(true);
  CHECK(settled_at_once());
}

TEST_CASE("screen: the look's LUTs are read once, for an HDR output only", "[app][screen][gpu][look]") {
  const Video video;
  if (!video.ready) SKIP("no display server: " << SDL_GetError());
  const std::unique_ptr<PlaceboScreen> screen = open(HdrMode::Auto);
  REQUIRE(screen->has_grade());
  const std::filesystem::path luts = std::filesystem::path(KIRARI_APP_SOURCE_DIR) / "../../data/luts";
  const kirari::test::ScratchDir empty("look-once");
  const test::CapturedLog log;
  PlaySettings s;
  s.hdr_native = false;
  apply_looks(*screen, s, luts);
  CHECK_FALSE(screen->has_looks());
  CHECK(log.line("look: ").empty());
  // HDR, without the files: nothing to keep, the next opening reads them again.
  s.hdr_native = true;
  apply_looks(*screen, s, empty.path());
  CHECK_FALSE(screen->has_looks());
  apply_looks(*screen, s, luts);
  CHECK(screen->has_looks());
  const std::size_t read = log.lines.size();
  apply_looks(*screen, s, luts);
  CHECK(screen->has_looks());
  CHECK(log.lines.size() == read);
}

// The refused image stays acquired: the swapchain's new size waits until it has gone.
TEST_CASE("screen: an image refused before a resize does not stop the player", "[app][screen][gpu]") {
  const Video video;
  if (!video.ready) SKIP("no display server: " << SDL_GetError());
  const std::unique_ptr<PlaceboScreen> screen = open(HdrMode::Off, false, false);
  const auto shown = screen->show(ShowRequest{});
  REQUIRE(shown);
  if (!shown->presented) SKIP("no image presented in this window");
  const RingFrame unknown{.slot = 99, .generation = 7};
  for (const int side : {96, 200}) {
    CAPTURE(side);
    CHECK_FALSE(screen->show(ShowRequest{.frame = &unknown}));
    REQUIRE(SDL_SetWindowSize(screen->window(), side, side));
    REQUIRE(SDL_SyncWindow(screen->window()));
    const auto resized = screen->show(ShowRequest{});
    REQUIRE(resized);
    CHECK(resized->presented);
  }
}

}  // namespace kirari::app::play
