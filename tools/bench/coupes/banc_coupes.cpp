// Bench of the shot cutting (media/shot_cutter.h), outside the player: 256 × 144 RGB24 on standard input
// (ffmpeg), measured like the pre-analysis (the grid of kernels/spec/frame_stats.h, 128 × 72, by 2 × 2
// averaging), pushed into ShotCutter. Writes the number of the first frame of each shot, one per line, except
// the first.
//   banc_coupes [frames per second, 24000/1001 by default] [sans-flux]
// Built with KIRARI_BANC_FLUX (a version of shot_cutter.h that reads ShotFrame::motion), each frame also goes
// through NVIDIA's optical flow on its luma (media/probe_flow.h), as in the pre-analysis; "sans-flux" turns
// it off, to check that nothing changes without it. banc_coupes.sh builds it for two versions of
// shot_cutter.cpp and compares their cuts.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

#include "kernels/ref/frame_stats.h"
#include "media/shot_cutter.h"
#ifdef KIRARI_BANC_FLUX
#include "media/probe_flow.h"
#endif

int main(int argc, char** argv) {
  using namespace kirari;
#ifdef _WIN32
  _setmode(_fileno(stdin), _O_BINARY);  // in text mode, reading stopped at the first 0x1A byte
#endif
  const double fps = argc > 1 ? std::atof(argv[1]) : 24000.0 / 1001.0;
  constexpr int kW = kernels::frame_stats::kGridW;
  constexpr int kH = kernels::frame_stats::kGridH;
  constexpr int kInW = 2 * kW;
  constexpr int kInH = 2 * kH;
  static_assert(kInW == 256 && kInH == 144);
  std::vector<unsigned char> pixels(static_cast<std::size_t>(kInW * kInH * 3));
  media::ShotCutter cutter;
#ifdef KIRARI_BANC_FLUX
  std::unique_ptr<media::ProbeFlow> flow;
  if (!(argc > 2 && std::strcmp(argv[2], "sans-flux") == 0)) {
    auto opened = media::ProbeFlow::open();
    if (!opened) {
      std::fprintf(stderr, "flux optique refusé : %s\n", opened.error().c_str());
      return 2;
    }
    flow = std::move(*opened);
  }
  long long judged = 0;
#endif
  const auto print = [&](const std::optional<media::Shot>& shot) {
    if (shot && shot->start_us > 0)
      std::printf("%lld\n", std::llround(static_cast<double>(shot->start_us) * fps / 1e6));
  };
  const auto at = [&](int x, int y, int c) {
    return static_cast<float>(pixels.at(static_cast<std::size_t>(((y * kInW) + x) * 3 + c)));
  };
  long long count = 0;
  while (std::fread(pixels.data(), 1, pixels.size(), stdin) == pixels.size()) {
    kernels::RgbImage rgb(kW, kH);
    for (int y = 0; y < kH; ++y)
      for (int x = 0; x < kW; ++x)
        for (int c = 0; c < 3; ++c) {
          const float sum = at(2 * x, 2 * y, c) + at(2 * x + 1, 2 * y, c) + at(2 * x, 2 * y + 1, c) +
                            at(2 * x + 1, 2 * y + 1, c);
          rgb.planes.at(static_cast<std::size_t>(c)).at(x, y) = sum / (4.0F * 255.0F);
        }
    auto counts = kernels::ref::frame_counts(rgb, kernels::FrameTransfer::Sdr);
    if (!counts) return 1;
    const auto pts = std::llround(static_cast<double>(count) * 1e6 / fps);
    media::ShotFrame frame = media::shot_frame_of(pts, kernels::ref::frame_stats_of(*counts));
#ifdef KIRARI_BANC_FLUX
    if (flow) {
      media::ProbeLuma luma(static_cast<std::size_t>(kInW * kInH));
      for (int y = 0; y < kInH; ++y)
        for (int x = 0; x < kInW; ++x)  // the signal's BT.709 luma, like the source's Y
          luma[static_cast<std::size_t>(y * kInW + x)] = static_cast<std::uint8_t>(
              std::lround((0.2126F * at(x, y, 0)) + (0.7152F * at(x, y, 1)) + (0.0722F * at(x, y, 2))));
      frame.motion = flow->push(std::move(luma));
      if (auto failure = flow->take_failure()) {
        std::fprintf(stderr, "flux optique arrêté : %s\n", failure->c_str());
        return 2;
      }
      if (frame.motion) {
        ++judged;
        // The per-frame detail, to tune the thresholds: frame, unmatched share, textured share.
        std::fprintf(stderr, "flux %lld %.3f %.3f\n", count, frame.motion->unmatched, frame.motion->textured);
      }
    }
#endif
    print(cutter.push(frame));
    ++count;
  }
  for (const media::Shot& shot : cutter.finish(std::llround(static_cast<double>(count) * 1e6 / fps)))
    print(shot);
#ifdef KIRARI_BANC_FLUX
  std::fprintf(stderr, "%lld images, %lld jugées par le flux\n", count, judged);
#else
  std::fprintf(stderr, "%lld images\n", count);
#endif
  return 0;
}
