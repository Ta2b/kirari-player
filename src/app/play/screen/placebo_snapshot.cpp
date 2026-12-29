// PlaceboScreen's snapshot: the window's composition rendered once more, in the window's SDR space (sRGB if
// it is in HDR), into an offscreen texture read back on the host and written as PPM. A verification tool
// (--snapshot), off the playback path. A ".pq.ppm" file keeps the HDR output as the screen receives it (PQ
// BT.2020, grade included), as 16-bit PPM.
#include <algorithm>
#include <array>
#include <cstdint>
#include <format>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "app/play/screen/placebo_impl.h"
#include "core/utf8_path.h"

namespace kirari::app::play {

// --- Offscreen rendering ---

std::expected<std::vector<std::uint8_t>, Refusal> PlaceboScreen::Impl::render_offscreen(
    const pl_frame* image, const pl_frame& target, OutputSize out, const ImDrawData* ui_data, bool pq) {
  const pl_gpu gpu = vk->gpu;
  pl_tex_params params{};
  params.w = out.width;
  params.h = out.height;
  params.format = pl_find_named_fmt(gpu, pq ? "rgba16" : "rgba8");
  params.renderable = true;
  params.sampleable = true;  // the panes of glass read it
  params.blit_dst = true;
  params.host_readable = true;
  pl_tex tex = pl_tex_create(gpu, &params);
  if (tex == nullptr)
    return std::unexpected(Refusal{RefusalCode::VendorCallFailed, "pl_tex_create (snapshot)"});
  pl_frame sdr = target;
  sdr.num_planes = 1;
  sdr.planes[0] = {};
  sdr.planes[0].texture = tex;
  sdr.planes[0].components = 4;
  for (int c = 0; c < 4; ++c) sdr.planes[0].component_mapping[c] = c;
  sdr.repr = pl_color_repr_rgb;
  // An SDR window gives the snapshot in its own space (the surface's primaries and curve), what the screen
  // receives, even when the surface is not sRGB. An HDR window without ".pq.ppm" stays rendered in sRGB.
  sdr.color = snapshot_keeps_target(pq, pl_color_transfer_is_hdr(target.color.transfer))
                  ? target.color
                  : pl_color_space_srgb;
  sdr.crop = {0, 0, static_cast<float>(out.width), static_cast<float>(out.height)};
  if (image != nullptr)
    pl_rect2df_aspect_set(&sdr.crop, pl_rect2df_aspect(&image->crop) * static_cast<float>(sample_aspect),
                          0.0F);
  const std::size_t bytes = pq ? 2 : 1;
  std::vector<std::uint8_t> pixels(static_cast<std::size_t>(out.width) *
                                   static_cast<std::size_t>(out.height) * 4 * bytes);
  auto rendered = compose(image, sdr, false);
  // Without an interface to draw (a capture), draw_ui is not called: with nullptr it frees the kept one.
  if (rendered && ui_data != nullptr) draw_ui(ui_data, sdr, tex);
  pl_tex_transfer_params download{};
  download.tex = tex;
  download.ptr = pixels.data();
  const bool read = rendered && pl_tex_download(gpu, &download);
  pl_tex_destroy(gpu, &tex);
  if (!rendered) return std::unexpected(std::move(rendered.error()));
  if (!read) return std::unexpected(Refusal{RefusalCode::VendorCallFailed, "pl_tex_download (snapshot)"});
  return pixels;
}

// --- Verification snapshot (--snapshot) ---

std::expected<void, Refusal> PlaceboScreen::Impl::save_snapshot(const pl_frame* image, const pl_frame& target,
                                                                OutputSize out, const ImDrawData* ui_data,
                                                                const std::filesystem::path& path) {
  // PQ only if the screen receives it; otherwise the snapshot stays in SDR.
  const bool pq = core::to_utf8(path).ends_with(".pq.ppm") && target.color.transfer == PL_COLOR_TRC_PQ;
  // The loaded grade is the PQ one; rendered in sRGB by the screen, the snapshot comes out without it. A
  // frame graded before the warp is already graded PQ, which libplacebo brings down to sRGB: no warning then.
  // Only .pq.ppm is the picture the screen receives.
  if (!pq && target.color.transfer == PL_COLOR_TRC_PQ && grade && !frame_graded && channel)
    channel->warn(
        "snapshot {}: HDR10 output, the SDR picture has no grade; a .pq.ppm name keeps "
        "the graded picture as the screen receives it",
        core::to_utf8(path.filename()));
  auto rendered = render_offscreen(image, target, out, ui_data, pq);
  if (!rendered) return std::unexpected(std::move(rendered.error()));
  const std::vector<std::uint8_t>& pixels = *rendered;
  const std::size_t bytes = pq ? 2 : 1;
  std::ofstream file(path, std::ios::binary);
  file << std::format("P6\n{} {}\n{}\n", out.width, out.height, pq ? 65535 : 255);
  for (std::size_t i = 0; i < pixels.size(); i += 4 * bytes) {
    if (!pq) {
      file.write(reinterpret_cast<const char*>(&pixels[i]), 3);
      continue;
    }
    for (std::size_t c = 0; c < 3; ++c) {  // 16-bit PPM: most significant byte first
      const std::array<char, 2> sample{static_cast<char>(pixels[i + 2 * c + 1]),
                                       static_cast<char>(pixels[i + 2 * c])};
      file.write(sample.data(), 2);
    }
  }
  if (!file) return std::unexpected(Refusal{RefusalCode::IoFailed, "writing the snapshot"});
  channel->info("snapshot written: {}", core::to_utf8(path.filename()));
  return {};
}

void PlaceboScreen::Impl::take_snapshot(const pl_frame* image, const pl_frame& target, OutputSize out,
                                        const ImDrawData* drawn_ui) {
  if (!snapshot) return;
  std::filesystem::path path = *snapshot;
  if (snapshot_count > 1) {
    // "name.pq.ppm" → "name-001.pq.ppm", "name.ppm" → "name-001.ppm".
    const std::string file = core::to_utf8(path.filename());
    const std::size_t dot = file.ends_with(".pq.ppm") ? file.size() - 7 : file.rfind('.');
    path.replace_filename(
        core::path_from_utf8(std::format("{}-{:03}{}", file.substr(0, dot), snapshot_index + 1,
                                         dot == std::string::npos ? std::string() : file.substr(dot))));
  }
  if (++snapshot_index >= snapshot_count) snapshot.reset();
  if (auto saved = save_snapshot(image, target, out, drawn_ui, path); !saved) {
    channel->warn("snapshot {}: {}", core::to_utf8(path.filename()), saved.error().detail);
    return;
  }
  note_snapshot_frame(core::to_utf8(path.filename()));
}

// --- Screenshot (s key) ---

void PlaceboScreen::Impl::take_capture(const pl_frame* image, const pl_frame& target, OutputSize out,
                                       std::span<const pl_overlay> subtitles) {
  if (!capture_wanted) return;
  const bool with_subtitles = *capture_wanted;
  capture_wanted.reset();
  if (image == nullptr) {
    captured = refuse(RefusalCode::FieldMissing, "no picture on screen");
    return;
  }
  // What the window shows, without the interface or the messages: the video, and its subtitles for "s".
  pl_frame shown = target;
  shown.overlays = with_subtitles ? subtitles.data() : nullptr;
  shown.num_overlays = with_subtitles ? static_cast<int>(subtitles.size()) : 0;
  // The offscreen render and its readback (pl_tex_download) hold this presentation for one more render and a
  // 33 MB copy in 4K, once per key press: an asynchronous readback (pl_buf, returned on a later round) would
  // avoid it. Key presses are rare, and ScreenshotSaver bounds what waits in memory.
  // On an HDR10 output the loaded grade is the PQ one: the sRGB screenshot comes out without it (with it,
  // tone-mapped by libplacebo, when the frame was graded before the warp). Said once, as --snapshot does.
  if (target.color.transfer == PL_COLOR_TRC_PQ && grade && !frame_graded &&
      !std::exchange(capture_sdr_noted, true))
    channel->warn("screenshot: HDR10 output, the screenshot is saved in SDR without the anime grade");
  auto pixels = render_offscreen(image, shown, out, nullptr, false);
  if (!pixels) {
    captured = std::unexpected(std::move(pixels.error()));
    return;
  }
  captured = ScreenCapture{.width = out.width, .height = out.height, .rgba = std::move(*pixels)};
}

namespace {

// "16:20,042": a frame's pts to the millisecond, to recognize the same frame from one screenshot to another.
std::string clock_ms(std::int64_t pts_us) {
  if (pts_us == kNoPts) return "?";
  const std::int64_t ms = std::max<std::int64_t>(pts_us, 0) / 1000;
  return std::format("{}:{:02},{:03}", ms / 60'000, (ms / 1000) % 60, ms % 1000);
}

}  // namespace

// The log always identifies the frame's real PTS and type, for visual comparisons.
void PlaceboScreen::Impl::note_snapshot_frame(const std::string& name) const {
  channel->info("snapshot {} (frame {} at {}): {}", name, shown_source ? "source" : "interpolated",
                clock_ms(shown_us), frame_graded ? "grade before the warp" : "screen");
}

}  // namespace kirari::app::play
