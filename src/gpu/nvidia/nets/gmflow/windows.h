// The window attention of GMFlow's transformer cut for the card, without CUDA (docs/engines.md).
//
// A token attends to those of its window; in the shifted layers, to those of its window that were beside it
// before the shift. Each of these parts is an attention of its own, a region, so that nothing is masked. Its
// tokens are laid out side by side, padded to whole tiles of 32: the queries of a warp, or the keys a block
// brings at once. The queries go eight tiles at a time, a pass, from two regions at most; its steps are the
// tiles of keys of these regions, shared between the SMs by nets/gmflow/shares.h.
//
// tests/unit/gpu/gmflow_windows_test.cpp replays the launches on the host.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "gpu/nvidia/nets/gmflow/shares.h"

namespace kirari::gpu::cuda::gmflow {

inline constexpr int kTile = 32, kStreams = 2;
inline constexpr std::uint32_t kTileBytes = kTile * 256;  // of 128 channels in FP16

// --- Regions ---

struct Region {
  int first = 0;  // its first tile
  int tokens = 0;
  constexpr int tiles() const { return (tokens + kTile - 1) / kTile; }
};

// The tokens of an image in the order of their regions, longest first. order: for each place of a tile, the
// token, row by row in the image; in the padding, the complement of the last token of the region.
struct Cut {
  std::vector<int> order;
  std::vector<Region> regions;
  int tiles() const { return static_cast<int>(order.size()) / kTile; }
};

// The extents of the regions along an axis: the windows, and the last one cut where the image was joined to
// its other end.
inline std::vector<std::array<int, 2>> extents(int length, int splits, int shift) {
  const int window = length / splits;
  std::vector<std::array<int, 2>> parts;
  for (int i = 0; i + 1 < splits; ++i) parts.push_back({i * window, (i + 1) * window});
  parts.push_back({length - window, length - shift});
  if (shift > 0) parts.push_back({length - shift, length});
  return parts;
}

// height × width tokens, splits × splits windows, shifted by half a window or not.
inline Cut cut(int height, int width, int splits, bool shifted) {
  const int down = shifted ? height / splits / 2 : 0, right = shifted ? width / splits / 2 : 0;
  std::vector<std::vector<int>> parts;
  for (const auto& [top, bottom] : extents(height, splits, down))
    for (const auto& [left, end] : extents(width, splits, right)) {
      std::vector<int>& part = parts.emplace_back();
      for (int y = top; y < bottom; ++y)
        for (int x = left; x < end; ++x) part.push_back((y + down) % height * width + (x + right) % width);
    }
  std::ranges::stable_sort(parts, [](const auto& a, const auto& b) { return a.size() > b.size(); });
  Cut out;
  for (const std::vector<int>& part : parts) {
    Region& region =
        out.regions.emplace_back(Region{.first = out.tiles(), .tokens = static_cast<int>(part.size())});
    out.order.insert(out.order.end(), part.begin(), part.end());
    out.order.resize(static_cast<std::size_t>(region.first + region.tiles()) * kTile, ~part.back());
  }
  return out;
}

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

// What the kernel reads. The tiles are those of the wave, image after image.
struct Job {
  int query[kStreams] = {-1, -1};  // of the first warp of each region
  int split = 0, count = 0;        // the warps of the first region, of both
  int steps = 0;
  int lengths = 0;  // for each region, its steps that have keys, 16 bits each: the first ones
  int last = 0;     // for each region, the keys of the last of them that are not padding, 8 bits each
  int unused = 0;
};
struct Step {
  int keys[kStreams] = {-1, -1};  // a tile of each region; −1: none
  int job = 0;
  int unused = 0;
};
// After the steps of a block, that many empty ones, which it reads ahead.
inline constexpr int kAhead = 2;
struct Launch {
  std::vector<Block> blocks;  // first and last: steps
  std::vector<Job> jobs;
  std::vector<Step> steps;
};

// The queries of a pass, eight tiles or fewer, and all the keys of their regions.
struct Pass {
  Job job;
  int keys[kStreams] = {}, tiles[kStreams] = {}, tokens[kStreams] = {};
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
        pass.tokens[s] = from.tokens;
        pass.job.count += warps;
        if (s == 0) pass.job.split = warps;
        done += warps;
      }
    }
  return out;
}

// The end of a pass (the merge, the norm) and its start, in tiles of keys: measured on an L4.
inline constexpr Costs kPassCosts{.finish = 2.5, .cut = .5, .least = 1};

// The steps [from, to) of a pass.
inline Job job(const Pass& pass, int from, int to) {
  Job out = pass.job;
  out.steps = to - from;
  for (std::size_t s = 0; s < kStreams; ++s) {
    const int length = std::clamp(pass.tiles[s] - from, 0, to - from);
    const bool whole = from + length == pass.tiles[s];
    out.lengths |= length << (16 * s);
    out.last |= (whole ? pass.tokens[s] - (pass.tiles[s] - 1) * kTile : kTile) << (8 * s);
  }
  return out;
}

// One block per SM, sms at most. cross: the keys and the values are those of the other half of the images.
inline Launch launch(const Cut& cut, Wave wave, int images, bool cross, int sms) {
  const std::vector<Pass> all = passes(cut, wave, images, cross);
  std::vector<int> steps;
  for (const Pass& p : all) steps.push_back(p.steps());
  Shares shares = share(steps, kPassCosts, sms);
  Launch out;
  out.blocks = std::move(shares.blocks);
  for (Block& block : out.blocks) {
    const auto first = static_cast<int>(out.steps.size());
    for (int part = block.first; part < block.last; ++part) {
      const auto [pass, from, to, unused] = shares.parts[static_cast<std::size_t>(part)];
      const Pass& p = all[static_cast<std::size_t>(pass)];
      for (int i = from; i < to; ++i) {
        Step& step = out.steps.emplace_back(Step{.job = static_cast<int>(out.jobs.size())});
        for (std::size_t s = 0; s < kStreams; ++s)
          if (i < p.tiles[s]) step.keys[s] = p.keys[s] + i;
      }
      out.jobs.push_back(job(p, from, to));
    }
    block.first = first;
    block.last = static_cast<int>(out.steps.size());
    out.steps.resize(out.steps.size() + kAhead);
  }
  return out;
}

}  // namespace kirari::gpu::cuda::gmflow
