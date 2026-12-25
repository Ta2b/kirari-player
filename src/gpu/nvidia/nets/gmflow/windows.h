// The window attention of GMFlow's transformer cut for the card, without CUDA (docs/cuda-kernels.md).
//
// The tokens of a region (kernels/spec/gmflow_windows.h) are laid out side by side, padded to whole tiles of
// 32: the queries of a warp, or the keys a block brings at once. The queries go eight tiles at a time, a
// pass, from two regions at most; its steps are the tiles of keys of these regions, shared between the SMs by
// nets/gmflow/shares.h.
//
// tests/unit/gpu/gmflow_windows_test.cpp replays the launches on the host.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "gpu/nvidia/nets/gmflow/shares.h"
#include "kernels/spec/gmflow_windows.h"

namespace kirari::gpu::cuda::gmflow {

using kernels::gmflow::Cut;
using kernels::gmflow::cut;
using kernels::gmflow::kTile;
using kernels::gmflow::Region;

inline constexpr int kStreams = 2;
inline constexpr std::uint32_t kTileBytes = kTile * 256;  // of 128 channels in FP16

// A tile of queries or of keys in 8 bits, then the scales of its tokens, in f32; in memory:
// - the queries as the A fragments of the products: [16 rows][32 channels][32 lanes of 16 bytes]; the scales
//   of the rows g, g + 8, g + 16 and g + 24 follow one another;
// - the keys by sixteen channels: [16 channels][32 rows of 16 bytes]; the scales by the lanes that have their
//   products, each with what is added to the scaled product: [4 lanes][8 keys at a time][scale, offset][2].
inline constexpr std::uint32_t kPackedBytes = kTile * 128 + kTile * 8;
inline constexpr unsigned kPackedScales = kTile * 128 / 16;  // where the scales start, in 16 bytes

// --- Waves ---

// The regions [first, last) of every image, whose queries, keys and values are in memory together.
struct Wave {
  int first = 0, last = 0;
};

// As few waves as possible of `most` tiles or fewer, all images included, and about as long as one another.
inline std::vector<Wave> waves(const Cut& cut, int images, std::int64_t most) {
  const std::int64_t all = std::int64_t{cut.tiles()} * images;
  const std::int64_t count = std::clamp<std::int64_t>((all + most - 1) / std::max<std::int64_t>(most, 1), 1,
                                                      static_cast<std::int64_t>(cut.regions.size()));
  std::vector<Wave> out;
  for (int first = 0, i = 1; first < static_cast<int>(cut.regions.size()); ++i) {
    int last = first + 1;
    while (last < static_cast<int>(cut.regions.size()) &&
           std::int64_t{cut.regions[static_cast<std::size_t>(last)].first} * count <
               cut.tiles() * std::int64_t{i})
      ++last;
    out.push_back({first, last});
    first = last;
  }
  return out;
}

// --- Passes ---

// What the kernel reads: a pass, or a part of it. The tiles are those of the wave, image after image.
struct Job {
  int query[kStreams] = {-1, -1};  // of the first warp of each region
  int keys[kStreams] = {};         // the first tile of keys of each region; the others follow
  int split = 0, count = 0;        // the warps of the first region, of both
  int steps = 0;
  int lengths = 0;  // for each region, its steps that have keys, 16 bits each: the first ones
};
struct Launch {
  std::vector<Block> blocks;  // first and last: jobs
  std::vector<Job> jobs;
};

// The queries of a pass, eight tiles or fewer, and all the keys of their regions.
struct Pass {
  Job job;
  int keys[kStreams] = {}, tiles[kStreams] = {};
  int steps() const { return std::max(tiles[0], tiles[1]); }
};

inline std::vector<Pass> passes(const Cut& cut, Wave wave, int images, bool cross) {
  const auto region = [&](int r) { return cut.regions[static_cast<std::size_t>(r)]; };
  const int first = region(wave.first).first;
  const int tiles = region(wave.last - 1).first + region(wave.last - 1).tiles() - first;
  std::vector<Pass> out;
  int streams = kStreams;
  for (int r = wave.first; r < wave.last; ++r)
    for (int image = 0; image < images; ++image) {
      const Region from = region(r);
      const int keys = cross ? (image + images / 2) % images : image;
      for (int done = 0; done < from.tiles();) {
        if (streams == kStreams || out.back().job.count == kWarps) {
          out.emplace_back();
          streams = 0;
        }
        Pass& pass = out.back();
        const int warps = std::min(kWarps - pass.job.count, from.tiles() - done);
        const auto s = static_cast<std::size_t>(streams++);
        pass.job.query[s] = image * tiles + from.first - first + done;
        pass.keys[s] = keys * tiles + from.first - first;
        pass.tiles[s] = from.tiles();
        pass.job.count += warps;
        if (s == 0) pass.job.split = warps;
        done += warps;
      }
    }
  return out;
}

// The end of a pass (the norm) and its start, in tiles of keys: measured on an L4. The self-attention ends
// with the queries of the cross-attention.
constexpr Costs pass_costs(bool cross) {
  return {.finish = cross ? 1.5 : 4., .cut = .5, .least = 1};
}

// The steps [from, to) of a pass.
inline Job job(const Pass& pass, int from, int to) {
  Job out = pass.job;
  out.steps = to - from;
  for (std::size_t s = 0; s < kStreams; ++s) {
    out.keys[s] = pass.keys[s] + from;
    out.lengths |= std::clamp(pass.tiles[s] - from, 0, to - from) << (16 * s);
  }
  return out;
}

// One block per SM, sms at most. cross: the keys and the values are those of the other half of the images.
inline Launch launch(const Cut& cut, Wave wave, int images, bool cross, int sms) {
  const std::vector<Pass> all = passes(cut, wave, images, cross);
  std::vector<int> steps;
  for (const Pass& p : all) steps.push_back(p.steps());
  Shares shares = share(steps, pass_costs(cross), sms);
  Launch out{.blocks = std::move(shares.blocks), .jobs = {}};
  for (const Part& part : shares.parts)
    out.jobs.push_back(job(all[static_cast<std::size_t>(part.pass)], part.from, part.to));
  return out;
}

}  // namespace kirari::gpu::cuda::gmflow
