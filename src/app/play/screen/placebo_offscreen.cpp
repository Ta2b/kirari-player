// The offscreen rendering of bench runs (ScreenOptions::offscreen): the whole composition (grade, subtitles,
// scaling to the screen's size) into two images that stand in for a swapchain, and the screen's frame rate
// simulated. The GPU load is that of playback; only sending to the compositor is missing, and no window
// shows.
#include <thread>

#include "app/play/screen/placebo_impl.h"
#include "app/play/screen/placebo_peak.h"
#include "core/clock.h"

namespace kirari::app::play {

std::expected<pl_frame, Refusal> PlaceboScreen::Impl::offscreen_target() {
  const pl_gpu gpu = vk->gpu;
  pl_tex& tex = offscreen_tex[offscreen_index];
  offscreen_index = (offscreen_index + 1) % offscreen_tex.size();
  // Two images queued, like the swapchain (kSwapchainDepth): the image from two rounds ago must be finished
  // before being rewritten, otherwise the GPU would fall behind without anything saying so.
  // Bounded: a hung GPU fails the bench run instead of spinning forever (200 × 50 ms, 10 s).
  constexpr int kMaxPolls = 200;
  if (tex != nullptr) {
    int polls = 0;
    while (pl_tex_poll(gpu, tex, 50'000'000)) {
      if (++polls >= kMaxPolls)
        return std::unexpected(
            Refusal{RefusalCode::DeviceLost, "offscreen image still busy after 10 s"});  // i18n-ok: log
    }
  }
  pl_tex_params params{};
  params.w = offscreen_size.width;
  params.h = offscreen_size.height;
  params.format = pl_find_named_fmt(gpu, "rgb10a2");
  if (params.format == nullptr) params.format = pl_find_named_fmt(gpu, "rgba16");
  params.renderable = true;
  params.blit_dst = true;
  if (!pl_tex_recreate(gpu, &tex, &params))
    return std::unexpected(
        Refusal{RefusalCode::VendorCallFailed, "pl_tex_recreate (offscreen)"});  // i18n-ok: log
  pl_frame target{};
  target.num_planes = 1;
  target.planes[0].texture = tex;
  target.planes[0].components = 4;
  for (int c = 0; c < 4; ++c) target.planes[0].component_mapping[c] = c;
  target.repr = pl_color_repr_rgb;
  // The output playback would have: HDR10 when the screen is in HDR (without --sdr), with the metadata
  // match_kwin announces to the swapchain (otherwise the peak detection, which waits, would run at each
  // source where playback skips it), sRGB otherwise.
  target.color = hdr_wanted ? hinted_hdr10(hinted_max_nits, hinted_max_fall) : pl_color_space_monitor;
  target.crop = {0, 0, static_cast<float>(params.w), static_cast<float>(params.h)};
  return target;
}

std::int64_t PlaceboScreen::Impl::offscreen_present() {
  // The next simulated vertical sync: one period after the previous one, or the first one after now if the
  // render missed it.
  const std::int64_t now = host_now_us();
  if (next_tick_us == 0) next_tick_us = now;
  next_tick_us += period_us;
  if (next_tick_us < now) next_tick_us += ((now - next_tick_us) / period_us + 1) * period_us;
  std::this_thread::sleep_for(std::chrono::microseconds(next_tick_us - now));
  return next_tick_us;
}

}  // namespace kirari::app::play
