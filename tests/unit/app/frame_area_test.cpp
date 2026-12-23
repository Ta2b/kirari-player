// Where a frame whose pixel shape is not the exported file's goes (frame_area.h): whole, at its proportions,
// between black bars. The bars are rendered on a real Vulkan device (lavapipe is enough).
#include "app/play/export/frame_area.h"

#include <cstddef>
#include <cstdint>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <libplacebo/log.h>
#include <libplacebo/renderer.h>
#include <libplacebo/vulkan.h>

#include "../../support/vulkan_loader.h"
#include "app/play/export/placebo_export.h"

namespace kirari::app::play {
namespace {

struct Device {
  pl_log log = pl_log_create(PL_API_VER, nullptr);
  pl_vk_inst inst = nullptr;
  pl_vulkan vk = nullptr;
  pl_renderer renderer = nullptr;
  Device() {
    pl_vk_inst_params inst_params{};
    inst_params.get_proc_addr = kirari::test::vulkan_loader();  // Windows' libplacebo needs it given
    inst = pl_vk_inst_create(log, &inst_params);
    if (inst == nullptr) return;
    pl_vulkan_params params = pl_vulkan_default_params;
    params.instance = inst->instance;
    params.get_proc_addr = inst->get_proc_addr;
    params.allow_software = true;
    vk = pl_vulkan_create(log, &params);
    if (vk != nullptr) renderer = pl_renderer_create(log, vk->gpu);
  }
  ~Device() {
    pl_renderer_destroy(&renderer);
    pl_vulkan_destroy(&vk);
    pl_vk_inst_destroy(&inst);
    pl_log_destroy(&log);
  }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
};

pl_frame grey_frame(pl_tex tex) {
  pl_frame frame{};
  frame.num_planes = 1;
  frame.planes[0].texture = tex;
  frame.planes[0].components = 1;
  frame.repr = pl_color_repr_sdtv;
  frame.repr.sys = PL_COLOR_SYSTEM_BT_709;
  frame.color = pl_color_space_bt709;
  frame.crop = {0, 0, static_cast<float>(tex->params.w), static_cast<float>(tex->params.h)};
  return frame;
}

}  // namespace

// A broadcast in 720x480 that goes from 4:3 to 16:9: the file says 4:3 for its whole length.
TEST_CASE("Export: a frame of another pixel shape is placed whole in the file's", "[app][export]") {
  constexpr ExportSize kDisc{.width = 720, .height = 480};
  constexpr double kFull = 8.0 / 9.0, kWide = 32.0 / 27.0, kPicture = 720.0 / 480.0;
  PixelShape shape(kFull, kFull);
  shape.follow(kFull);
  CHECK(frame_area(kPicture * shape.shown(), kPicture * kFull, kDisc) ==
        FrameArea{.x0 = 0, .y0 = 0, .x1 = 720, .y1 = 480});
  shape.follow(kWide);  // the whole width, three quarters of the height
  CHECK(frame_area(kPicture * shape.shown(), kPicture * kFull, kDisc) ==
        FrameArea{.x0 = 0, .y0 = 60, .x1 = 720, .y1 = 420});
  // The other way round, in a 16:9 file: the whole height, three quarters of the width.
  CHECK(frame_area(kPicture * kFull, kPicture * kWide, kDisc) ==
        FrameArea{.x0 = 90, .y0 = 0, .x1 = 630, .y1 = 480});
}

TEST_CASE("Export: a frame of the same proportions keeps the whole picture", "[app][export]") {
  // The two widths of a 4:3 disc, and an output rounded to even dimensions.
  CHECK(frame_area(1.5 * 10.0 / 11.0, 1.5 * 8.0 / 9.0, {.width = 720, .height = 480}) ==
        FrameArea{.x0 = 0, .y0 = 0, .x1 = 720, .y1 = 480});
  CHECK(frame_area(1920.0 / 1080.0, 854.0 / 480.0, {.width = 854, .height = 480}) ==
        FrameArea{.x0 = 0, .y0 = 0, .x1 = 854, .y1 = 480});
  // 1440x1080 in 4:3 pixels, then 1920x1080 in square ones: 16:9 on both sides.
  CHECK(frame_area(1920.0 / 1080.0, 1440.0 / 1080.0 * 4.0 / 3.0, {.width = 1440, .height = 1080}) ==
        FrameArea{.x0 = 0, .y0 = 0, .x1 = 1440, .y1 = 1080});
}

// The planes go from one frame to the next: what a full frame left there must not stay around a placed one.
TEST_CASE("Export: the bars are black over the frame before", "[app][export]") {
  const Device device;
  if (device.vk == nullptr) SKIP("no Vulkan device");
  const pl_gpu gpu = device.vk->gpu;
  constexpr int kWidth = 72, kHeight = 48;
  constexpr std::uint8_t kWhite = 235;
  constexpr int kBlack = 16;
  std::vector<std::uint8_t> luma(std::size_t{kWidth} * kHeight, kWhite);
  pl_tex_params params{};
  params.w = kWidth;
  params.h = kHeight;
  params.format = pl_find_named_fmt(gpu, "r8");
  params.sampleable = true;
  params.host_writable = true;
  params.initial_data = luma.data();
  pl_tex source = pl_tex_create(gpu, &params);
  // An export plane: rendered and read back, closed to transfers.
  params = {.w = kWidth, .h = kHeight, .format = params.format, .renderable = true, .host_readable = true};
  pl_tex plane = pl_tex_create(gpu, &params);
  REQUIRE(source != nullptr);
  REQUIRE(plane != nullptr);

  const pl_frame image = grey_frame(source);
  pl_frame target = grey_frame(plane);
  const pl_render_params render = export_render_params();
  CHECK(pl_render_image(device.renderer, &image, &target, &render));
  const FrameArea area = frame_area(2.0, 1.5, {.width = kWidth, .height = kHeight});
  target.crop = {static_cast<float>(area.x0), static_cast<float>(area.y0), static_cast<float>(area.x1),
                 static_cast<float>(area.y1)};
  CHECK(pl_render_image(device.renderer, &image, &target, &render));
  pl_tex_transfer_params download{};
  download.tex = plane;
  download.ptr = luma.data();
  CHECK(pl_tex_download(gpu, &download));
  const auto row = [&](int y) { return int{luma[static_cast<std::size_t>(y) * kWidth + kWidth / 2]}; };
  CHECK(area.y0 == 6);
  CHECK(row(0) == kBlack);
  CHECK(row(area.y0 - 1) == kBlack);
  CHECK(row(area.y0) > 230);  // the debanding's grain
  CHECK(row(area.y1 - 1) > 230);
  CHECK(row(area.y1) == kBlack);
  CHECK(row(kHeight - 1) == kBlack);
  pl_tex_destroy(gpu, &source);
  pl_tex_destroy(gpu, &plane);
}

// 4:2:0 chroma: a bar of an odd number of pixels would share a chroma sample with the picture.
TEST_CASE("Export: the black bars take an even number of pixels", "[app][export]") {
  const FrameArea odd = frame_area(2.35, 16.0 / 9.0, {.width = 1920, .height = 1080});
  CHECK(odd.y0 == 132);  // 131.4 on each side
  CHECK(odd.y1 == 1080 - 132);
  // A meaningless shape still leaves a picture.
  const FrameArea thin = frame_area(1000.0, 1.0, {.width = 64, .height = 64});
  CHECK(thin.y0 % 2 == 0);
  CHECK(thin.y1 - thin.y0 >= 2);
}

}  // namespace kirari::app::play
