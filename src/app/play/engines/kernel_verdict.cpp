// The verdict of the native CUDA kernels: frames, measurement and cache (kernel_verdict.h).
#include "app/play/engines/kernel_verdict.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <numeric>
#include <ranges>
#include <sstream>
#include <string_view>
#include <system_error>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "core/file_sync.h"
#include "core/thread.h"
#include "core/utf8_path.h"
#include "kernels/ref/half.h"
#include "onnx/key_lock.h"

namespace kirari::app::play {

// --- Frames ---

namespace {

// A number of a cell's own in [0, 1), the same at each call.
float cell_number(int column, int row) {
  std::uint32_t v =
      static_cast<std::uint32_t>(column) * 0x9E3779B1U ^ static_cast<std::uint32_t>(row) * 0x85EBCA77U;
  v = (v ^ (v >> 15U)) * 0x2C1B3C6DU;
  v = (v ^ (v >> 12U)) * 0x297A2D39U;
  return static_cast<float>((v ^ (v >> 15U)) >> 8U) * 0x1p-24F;
}

}  // namespace

kernels::RgbImage verdict_image(int width, int height, VerdictCells cells) {
  kernels::RgbImage image(width, height);
  // A palette of anime flat areas: skin, sky, hair, shadow, off-white.
  constexpr std::array<std::array<float, 3>, 5> kPalette{{{0.96F, 0.82F, 0.72F},
                                                          {0.45F, 0.68F, 0.92F},
                                                          {0.32F, 0.20F, 0.38F},
                                                          {0.18F, 0.22F, 0.30F},
                                                          {0.94F, 0.93F, 0.90F}}};
  // Titles and effects: saturated primaries, pure white and pure black, where a network's FP16 sums overflow
  // or its output clamps (the C48 Performance package amplifies rounding near saturated colours).
  constexpr std::array<std::array<float, 3>, 6> kSaturated{{{1.0F, 0.0F, 0.0F},
                                                            {0.0F, 1.0F, 0.0F},
                                                            {0.0F, 0.0F, 1.0F},
                                                            {1.0F, 1.0F, 1.0F},
                                                            {0.0F, 0.0F, 0.0F},
                                                            {1.0F, 0.85F, 0.0F}}};
  constexpr int kCell = 48;
  const int band = height - std::max(1, height / 8);  // the saturated band: the last eighth of the rows
  std::uint32_t noise = 0x9E3779B9U;
  constexpr std::array<float, 3> kDark{0.06F, 0.05F, 0.08F};
  for (int y = 0; y < height; ++y) {
    const bool saturated = y >= band && height >= 16;
    std::array<float, 3> cell{};  // the colour of the cell on this row
    for (int x = 0; x < width; ++x) {
      if (x % kCell == 0) {
        auto flat = static_cast<std::size_t>((x / kCell) * 3 + (y / kCell) * 7) % kPalette.size();
        auto pure = static_cast<std::size_t>(x / kCell) % kSaturated.size();
        float shade = 0.0F;
        if (cells == VerdictCells::kApart) {
          const float own = cell_number(x / kCell, y / kCell);
          const float place = own * static_cast<float>(kPalette.size());
          flat = static_cast<std::size_t>(place);
          pure = static_cast<std::size_t>(own * static_cast<float>(kSaturated.size()));
          shade = 0.2F * (place - static_cast<float>(flat));
        }
        cell = kPalette[flat];
        // A sky gradient over the first third, like a painted background.
        if (y < height / 3) {
          const float t = static_cast<float>(y) / static_cast<float>(std::max(1, height / 3));
          cell = {0.35F + 0.4F * t, 0.55F + 0.3F * t, 0.90F};
        }
        // A light cell is darker by its shade, a dark one lighter.
        for (const float by = cell[1] < 0.5F ? shade : -shade; float& c : cell) c += by;
        if (saturated) cell = kSaturated[pure];
      }
      // A one-pixel dark line at the edge of the flat areas, and thin diagonals.
      const bool line = x % kCell == 0 || y % kCell == 0 || (x + y) % 97 == 0;
      noise = noise * 1664525U + 1013904223U;
      // The saturated flats stay pure: no grain lifts them off 0 or 1.
      const float grain = saturated ? 0.0F : (static_cast<float>(noise >> 24U) / 255.0F - 0.5F) * 0.02F;
      for (std::size_t c = 0; c < 3; ++c)
        image.planes[c].at(x, y) = std::clamp((line ? kDark : cell)[c] + grain, 0.0F, 1.0F);
    }
  }
  return image;
}

void draw_disc(kernels::RgbImage& image, const Disc& disc) {
  constexpr std::array<float, 3> kSkin{0.97F, 0.80F, 0.70F};
  constexpr float kLine = 2.0F;
  // The pixels of the disc's box: a square root for each of the image's would take most of a frame's time.
  const auto first = [&](float centre) { return std::max(0, static_cast<int>(centre - disc.radius)); };
  const auto end = [&](float centre, int size) {
    return std::min(size, static_cast<int>(centre + disc.radius) + 2);
  };
  for (int y = first(disc.cy); y < end(disc.cy, image.height()); ++y) {
    for (int x = first(disc.cx); x < end(disc.cx, image.width()); ++x) {
      const float d = std::hypot(static_cast<float>(x) - disc.cx, static_cast<float>(y) - disc.cy);
      if (d >= disc.radius) continue;
      for (std::size_t c = 0; c < 3; ++c)
        image.planes[c].at(x, y) = d < disc.radius - kLine ? kSkin[c] : 0.05F;
    }
  }
}

namespace {

constexpr int kSlideX = 5;  // the background slides 5 pixels right and 2 down per frame
constexpr int kSlideY = 2;
constexpr int kSceneMargin = 8 * kSlideX;

// Frame index of the scene over its background (verdict_image of the size plus the margin).
kernels::RgbImage scene_over(const kernels::RgbImage& back, int index, int width, int height) {
  kernels::RgbImage image(width, height);
  // Read a little to the left of the margin's middle at each frame, never outside the background.
  std::vector<std::size_t> from(static_cast<std::size_t>(width));
  for (int x = 0; x < width; ++x)
    from[static_cast<std::size_t>(x)] = static_cast<std::size_t>(
        std::clamp(x + kSceneMargin / 2 - kSlideX * index, 0, width + kSceneMargin - 1));
  for (std::size_t c = 0; c < 3; ++c) {
    for (int y = 0; y < height; ++y) {
      const int by = std::clamp(y + kSceneMargin / 2 - kSlideY * index, 0, height + kSceneMargin - 1);
      const float* const row = &back.planes[c].data[back.planes[c].index(0, by)];
      float* const to = &image.planes[c].data[image.planes[c].index(0, y)];
      for (std::size_t x = 0; x < from.size(); ++x) to[x] = row[from[x]];
    }
  }
  // The shape crosses from right to left, 11 pixels per frame.
  draw_disc(image, {.cx = static_cast<float>(width) * 0.6F - 11.0F * static_cast<float>(index),
                    .cy = static_cast<float>(height) * 0.55F,
                    .radius = static_cast<float>(height) / 6.0F});
  return image;
}

}  // namespace

kernels::RgbImage verdict_scene_frame(int index, int width, int height, VerdictCells cells) {
  return scene_over(verdict_image(width + kSceneMargin, height + kSceneMargin, cells), index, width, height);
}

std::vector<kernels::RgbImage> verdict_scene_frames(int first, int count, int width, int height,
                                                    VerdictCells cells) {
  std::vector<kernels::RgbImage> frames;
  if (count <= 0) return frames;
  const kernels::RgbImage back = verdict_image(width + kSceneMargin, height + kSceneMargin, cells);
  frames.reserve(static_cast<std::size_t>(count));
  for (int i = first; i < first + count; ++i) frames.push_back(scene_over(back, i, width, height));
  return frames;
}

kernels::RgbImage verdict_slow_pan(const kernels::RgbImage& next) {
  kernels::RgbImage slow(next.width(), next.height());
  const std::ptrdiff_t right = std::min(kSlideX - 1, next.width() - 1);
  for (std::size_t c = 0; c < 3; ++c) {
    for (int y = 0; y < next.height(); ++y) {
      const int below = std::min(y + kSlideY - 1, next.height() - 1);
      const float* const row = &next.planes[c].data[next.planes[c].index(0, below)];
      const float* const end = row + next.width();
      float* const rest = std::copy(row + right, end, &slow.planes[c].at(0, y));
      std::fill_n(rest, right, end[-1]);
    }
  }
  return slow;
}

// --- Images of tensors ---

namespace {

// count values of type from bytes, as floats; and the reverse.
void read_values(const std::byte* bytes, gpu::TensorType type, float* values, std::size_t count) {
  if (type == gpu::TensorType::F16)
    kernels::ref::halves_to_floats({reinterpret_cast<const std::uint16_t*>(bytes), count}, {values, count});
  else
    std::memcpy(values, bytes, count * sizeof(float));
}
void write_values(const float* values, gpu::TensorType type, std::byte* bytes, std::size_t count) {
  if (type == gpu::TensorType::F16)
    kernels::ref::floats_to_halves({values, count}, {reinterpret_cast<std::uint16_t*>(bytes), count});
  else
    std::memcpy(bytes, values, count * sizeof(float));
}

// The rows of a plane as floats, limited to [0, 1] if clamped. The last two read stay in place, for those who
// read a row and the next one.
class Rows {
 public:
  Rows(const TensorImage& image, std::size_t plane, bool clamped)
      : plane_(std::span(image.bytes).subspan(plane * image.plane_bytes(), image.plane_bytes())),
        type_(image.type),
        clamped_(clamped),
        stride_(image.plane_bytes() / static_cast<std::size_t>(image.height)) {
    kept_.fill(std::vector<float>(static_cast<std::size_t>(image.width)));
  }
  const float* read(int y) {
    std::vector<float>& row = kept_[static_cast<std::size_t>(y % 2)];
    read_values(&plane_[static_cast<std::size_t>(y) * stride_], type_, row.data(), row.size());
    if (clamped_)
      for (float& v : row) v = std::clamp(v, 0.0F, 1.0F);
    return row.data();
  }

 private:
  std::span<const std::byte> plane_;
  gpu::TensorType type_;
  bool clamped_;
  std::size_t stride_;
  std::array<std::vector<float>, 2> kept_;
};

}  // namespace

TensorImage tensor_image(const kernels::RgbImage& image, gpu::TensorType type) {
  TensorImage out{.width = image.width(), .height = image.height(), .type = type};
  out.bytes.resize(3 * out.plane_bytes());
  for (std::size_t c = 0; c < 3; ++c)
    write_values(image.planes[c].data.data(), type, out.bytes.data() + c * out.plane_bytes(),
                 image.planes[c].area());
  return out;
}

kernels::RgbImage float_image(const TensorImage& image) {
  if (!image.sound()) return {};
  kernels::RgbImage out(image.width, image.height);
  for (std::size_t c = 0; c < 3; ++c)
    read_values(image.bytes.data() + c * image.plane_bytes(), image.type, out.planes[c].data.data(),
                out.planes[c].area());
  return out;
}

TensorImage doubled_image(const TensorImage& image) {
  TensorImage out{.width = 2 * image.width, .height = 2 * image.height, .type = image.type};
  if (!image.sound()) return out;
  out.bytes.resize(3 * out.plane_bytes());
  const auto width = static_cast<std::size_t>(image.width);
  const std::size_t stride = out.plane_bytes() / static_cast<std::size_t>(out.height);
  // The two rows of the image, already wide, between which a row of the output lies.
  std::array<std::vector<float>, 2> wide;
  wide.fill(std::vector<float>(2 * width));
  std::vector<float> mixed(2 * width);
  std::byte* to = out.bytes.data();
  for (std::size_t c = 0; c < 3; ++c) {
    Rows rows(image, c, false);
    std::array<int, 2> held{-2, -2};
    // Row y; past an edge, the edge's.
    const auto widened = [&](int y) -> const std::vector<float>& {
      const auto place = static_cast<std::size_t>(y & 1);
      std::vector<float>& into = wide[place];
      if (std::exchange(held[place], y) == y) return into;
      const float* const row = rows.read(std::clamp(y, 0, image.height - 1));
      into.front() = row[0];
      into.back() = row[width - 1];
      for (std::size_t x = 0; x + 1 < width; ++x) {
        into[2 * x + 1] = 0.75F * row[x] + 0.25F * row[x + 1];
        into[2 * x + 2] = 0.25F * row[x] + 0.75F * row[x + 1];
      }
      return into;
    };
    for (int y = 0; y < out.height; ++y, to += stride) {
      const std::vector<float>& above = widened((y + 1) / 2 - 1);
      const std::vector<float>& below = widened((y + 1) / 2);
      const float share = y % 2 == 0 ? 0.25F : 0.75F;
      for (std::size_t x = 0; x < mixed.size(); ++x) mixed[x] = share * above[x] + (1.0F - share) * below[x];
      write_values(mixed.data(), out.type, to, mixed.size());
    }
  }
  return out;
}

// --- Measurement ---

namespace {

double psnr_of(double sum, std::size_t count) {
  if (sum == 0.0) return std::numeric_limits<double>::infinity();
  return 10.0 * std::log10(static_cast<double>(count) / sum);
}

// The tiles of an image, each pixel in one of them. A strip narrower than half a tile, at the right or at the
// bottom, joins its neighbour: alone, two rows of pixels were judged as strictly as a whole tile.
class Tiles {
 public:
  Tiles(int width, int height, int size)
      : width_(width),
        height_(height),
        size_(size),
        across_(along(width, size)),
        down_(along(height, size)) {}
  std::size_t count() const { return static_cast<std::size_t>(across_) * static_cast<std::size_t>(down_); }
  std::size_t of(int x, int y) const {
    return static_cast<std::size_t>(std::min(y / size_, down_ - 1)) * static_cast<std::size_t>(across_) +
           static_cast<std::size_t>(std::min(x / size_, across_ - 1));
  }
  // The pixels of one of them.
  std::size_t area(std::size_t tile) const {
    const int column = static_cast<int>(tile % static_cast<std::size_t>(across_));
    const int row = static_cast<int>(tile / static_cast<std::size_t>(across_));
    const int width = column + 1 < across_ ? size_ : width_ - column * size_;
    const int height = row + 1 < down_ ? size_ : height_ - row * size_;
    return static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
  }

 private:
  static int along(int length, int size) { return std::max(1, (length + size / 2) / size); }

  int width_;
  int height_;
  int size_;
  int across_;
  int down_;
};

// The walk over a plane adds in single precision, with a sum for each place in a run of kRun pixels: a
// compiler does not reorder the additions of one sum of floats, and would make no vectors of it.
constexpr std::size_t kRun = 32;
using Run = std::array<float, kRun>;

double total(const Run& sums) {
  return std::accumulate(sums.begin(), sums.end(), 0.0);
}

// part(x, n) for each run of count pixels, n a constant but for the last one.
template <class Part>
void by_runs(std::size_t count, const Part& part) {
  std::size_t x = 0;
  for (; x + kRun <= count; x += kRun) part(x, std::integral_constant<std::size_t, kRun>{});
  if (x < count) part(x, count - x);
}

// a − b. kFinite: the values of the two images are known to be finite; otherwise instead, for a NaN or an
// infinity.
template <bool kFinite>
float difference(float a, float b, float instead) {
  const float d = a - b;
  if constexpr (kFinite)
    return d;
  else
    return std::isfinite(d) ? d : instead;
}

// The energy of the differences between neighbours, a row against the same one shifted or the next one; those
// that are not finite left out (the PSNR counts them).
template <bool kFinite>
double detail_energy(const float* row, const float* next, std::size_t count) {
  Run sums{};
  by_runs(count, [&](std::size_t x, auto n) {
    Run d;
    for (std::size_t k = 0; k < n; ++k) d[k] = difference<kFinite>(next[x + k], row[x + k], 0.0F);
    for (std::size_t k = 0; k < n; ++k) sums[k] += d[k] * d[k];
  });
  return total(sums);
}

// The 10-bit levels that a plane holds. The last place is that of the values that are not finite, which count
// for nothing.
constexpr int kLevels = 1024;
using Levels = std::array<bool, kLevels + 1>;

template <bool kFinite>
void mark_levels(const float* row, std::size_t count, Levels& seen) {
  by_runs(count, [&](std::size_t x, auto n) {
    Run code;
    for (std::size_t k = 0; k < n; ++k) {
      const float low = row[x + k] > 0.0F ? row[x + k] : 0.0F;
      code[k] = (low < 1.0F ? low : 1.0F) * (kLevels - 1) + 0.5F;  // cut, the nearest level
    }
    std::array<int, kRun> level;
    for (std::size_t k = 0; k < n; ++k) {
      level[k] = static_cast<int>(code[k]);
      if constexpr (!kFinite) level[k] = std::isfinite(row[x + k]) ? level[k] : kLevels;
    }
    for (std::size_t k = 0; k < n; ++k) seen[static_cast<std::size_t>(level[k])] = true;
  });
}

int level_count(const Levels& seen) {
  return static_cast<int>(std::count(seen.begin(), seen.end() - 1, true));
}

// What the walk over one plane of the two images adds up.
struct PlaneSums {
  std::vector<double> rows;     // squared deviations of each row,
  std::vector<double> columns;  // of each column,
  std::vector<double> squares;  // and of each tile
  std::vector<double> shifts;   // signed deviations of each tile
  double detail_want = 0.0;
  double detail_got = 0.0;
  Levels levels_want{};  // over the top third of the rows
  Levels levels_got{};

  double squared() const { return std::accumulate(rows.begin(), rows.end(), 0.0); }
};

// One walk over a plane, a row of the two images at a time. A NaN or an infinity in the output is a whole
// error of sign +1, not a difference that disappears from the sums.
template <bool kFinite>
PlaneSums walk_plane(Rows wants, Rows gots, int width, int height, const Tiles& tiles) {
  const auto count = static_cast<std::size_t>(width);
  PlaneSums sums;
  sums.rows.resize(static_cast<std::size_t>(height));
  sums.columns.resize(count);
  sums.squares.resize(tiles.count());
  sums.shifts.resize(tiles.count());
  // By column, over a row of tiles.
  std::vector<float> squares(count);
  std::vector<float> shifts(count);
  const float* want = wants.read(0);
  const float* got = gots.read(0);
  for (int y = 0; y < height; ++y) {
    Run row{};
    by_runs(count, [&](std::size_t x, auto n) {
      Run d;
      Run square;
      for (std::size_t k = 0; k < n; ++k) d[k] = difference<kFinite>(got[x + k], want[x + k], 1.0F);
      for (std::size_t k = 0; k < n; ++k) square[k] = d[k] * d[k];
      for (std::size_t k = 0; k < n; ++k) row[k] += square[k];
      for (std::size_t k = 0; k < n; ++k) squares[x + k] += square[k];
      for (std::size_t k = 0; k < n; ++k) shifts[x + k] += d[k];
    });
    sums.rows[static_cast<std::size_t>(y)] = total(row);
    sums.detail_want += detail_energy<kFinite>(want, want + 1, count - 1);
    sums.detail_got += detail_energy<kFinite>(got, got + 1, count - 1);
    if (y < std::max(1, height / 3)) {
      mark_levels<kFinite>(want, count, sums.levels_want);
      mark_levels<kFinite>(got, count, sums.levels_got);
    }
    const bool last = y + 1 == height;
    if (last || tiles.of(0, y + 1) != tiles.of(0, y)) {
      for (int x = 0; x < width; ++x) {
        const auto column = static_cast<std::size_t>(x);
        sums.columns[column] += squares[column];
        sums.squares[tiles.of(x, y)] += std::exchange(squares[column], 0.0F);
        sums.shifts[tiles.of(x, y)] += std::exchange(shifts[column], 0.0F);
      }
    }
    if (last) break;
    const float* const want_below = wants.read(y + 1);
    const float* const got_below = gots.read(y + 1);
    sums.detail_want += detail_energy<kFinite>(want, want_below, count);
    sums.detail_got += detail_energy<kFinite>(got, got_below, count);
    want = want_below;
    got = got_below;
  }
  return sums;
}

}  // namespace

VerdictMeasure measure_verdict(const TensorImage& reference, const TensorImage& output, bool clamped) {
  VerdictMeasure m;
  const int width = reference.width;
  const int height = reference.height;
  m.same_size = reference.sound() && output.sound() && output.width == width && output.height == height;
  if (!m.same_size) return m;
  const Tiles tiles(width, height, kKernelVerdictTile);
  const std::size_t area = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
  PlaneSums all;
  int levels_want = 0;
  int levels_got = 0;
  const auto compared = [&](std::size_t c) {
    const Rows wants(reference, c, clamped);
    const Rows gots(output, c, false);
    PlaneSums plane = walk_plane<true>(wants, gots, width, height, tiles);
    if (std::isfinite(plane.squared() + plane.detail_want + plane.detail_got)) return plane;
    return walk_plane<false>(wants, gots, width, height, tiles);
  };
  // Each plane on its thread; here, if the system refuses it one.
  std::array<std::shared_ptr<std::future<std::expected<PlaneSums, Refusal>>>, 3> walks;
  for (std::size_t c = 0; c < walks.size(); ++c)
    walks[c] = start_task<PlaneSums>("verdict-plane", [&compared, c] { return compared(c); });
  for (std::size_t c = 0; c < walks.size(); ++c) {
    auto walked = walks[c] ? walks[c]->get() : refuse(RefusalCode::ThreadUnavailable, {});
    PlaneSums plane = walked ? std::move(*walked) : compared(c);
    const double shift = std::accumulate(plane.shifts.begin(), plane.shifts.end(), 0.0);
    m.plane_bias = std::max(m.plane_bias, std::abs(shift / static_cast<double>(area)));
    for (std::size_t tile = 0; tile < tiles.count(); ++tile)
      m.tile_bias =
          std::max(m.tile_bias, std::abs(plane.shifts[tile] / static_cast<double>(tiles.area(tile))));
    levels_want += level_count(plane.levels_want);
    levels_got += level_count(plane.levels_got);
    if (c == 0) {
      all = std::move(plane);
      continue;
    }
    std::ranges::transform(all.rows, plane.rows, all.rows.begin(), std::plus{});
    std::ranges::transform(all.columns, plane.columns, all.columns.begin(), std::plus{});
    std::ranges::transform(all.squares, plane.squares, all.squares.begin(), std::plus{});
    all.detail_want += plane.detail_want;
    all.detail_got += plane.detail_got;
  }
  m.psnr_db = psnr_of(all.squared(), 3 * area);
  m.tile_db = std::numeric_limits<double>::infinity();
  for (std::size_t tile = 0; tile < tiles.count(); ++tile)
    m.tile_db = std::min(m.tile_db, psnr_of(all.squares[tile], 3 * tiles.area(tile)));
  m.line_db = std::min(psnr_of(std::ranges::max(all.rows), 3 * all.columns.size()),
                       psnr_of(std::ranges::max(all.columns), 3 * all.rows.size()));
  // A flat reference has no detail to lose: only a noisy output, which the PSNR already sees, raises it.
  m.detail = all.detail_want > 0.0 ? all.detail_got / all.detail_want
                                   : (all.detail_got > 0.0 ? kKernelVerdictMaxDetail * 2 : 1.0);
  // Too few levels in the reference (a flat frame, a small crop) to tell banding: not judged.
  if (levels_want >= 3 * kKernelVerdictLevelsFrom)
    m.levels = static_cast<double>(levels_got) / static_cast<double>(levels_want);
  return m;
}

std::string verdict_failure(const VerdictMeasure& m, const VerdictFloors& floors) {
  if (!m.same_size) return "output of another size";
  if (!(m.psnr_db >= floors.image_db))
    return std::format("PSNR {:.1f} dB under {:.0f}", m.psnr_db, floors.image_db);
  if (!(m.tile_db >= floors.tile_db))
    return std::format("worst tile {:.1f} dB under {:.0f}", m.tile_db, floors.tile_db);
  if (!(m.line_db >= floors.line_db))
    return std::format("worst row or column {:.1f} dB under {:.0f}", m.line_db, floors.line_db);
  if (!(m.plane_bias <= kKernelVerdictPlaneBias))
    return std::format("level shift or colour cast {:.4f} over {:.4f}", m.plane_bias,
                       kKernelVerdictPlaneBias);
  if (!(m.tile_bias <= kKernelVerdictTileBias))
    return std::format("local shift {:.4f} over {:.4f}", m.tile_bias, kKernelVerdictTileBias);
  if (!(m.detail >= kKernelVerdictMinDetail))
    return std::format("detail {:.3f} of the reference, under {:.2f} (blur)", m.detail,
                       kKernelVerdictMinDetail);
  if (!(m.detail <= kKernelVerdictMaxDetail))
    return std::format("detail {:.3f} of the reference, over {:.2f} (noise)", m.detail,
                       kKernelVerdictMaxDetail);
  if (!(m.levels >= kKernelVerdictMinLevels))
    return std::format("levels {:.3f} of the reference, under {:.2f} (banding)", m.levels,
                       kKernelVerdictMinLevels);
  return {};
}

double verdict_score_db(const VerdictMeasure& m) {
  if (!m.same_size) return 0.0;
  return std::min({m.psnr_db, m.tile_db, m.line_db});
}

std::string verdict_measure_text(const VerdictMeasure& m) {
  // Equal outputs give an infinite PSNR: written as a large number.
  const auto shown = [](double value) { return std::isfinite(value) ? value : 999.0; };
  return std::format("{:.1f} dB, tile {:.1f}, line {:.1f}, bias {:.4f}/{:.4f}, detail {:.3f}, levels {:.3f}",
                     shown(m.psnr_db), shown(m.tile_db), shown(m.line_db), m.plane_bias, m.tile_bias,
                     m.detail, m.levels);
}

// --- Cache ---

namespace {

std::string clean(std::string text) {
  std::ranges::replace(text, '\t', ' ');
  std::ranges::replace(text, '\n', ' ');
  std::ranges::replace(text, '\r', ' ');
  return text;
}

// Each driver or module update adds a key: the file keeps the latest ones, and one too large to be ours is
// not read at each opening.
constexpr std::size_t kKeptVerdicts = 64;
constexpr std::uintmax_t kLargestFile = std::uintmax_t{1} << 20U;

// The file's lines; none for a missing file or one too large to be ours. Refusal: the file is there but does
// not open (held without sharing by an antivirus or a backup under Windows), which a rewrite would empty.
std::expected<std::vector<std::string>, Refusal> read_lines(const std::filesystem::path& file) {
  std::vector<std::string> lines;
  std::error_code error;
  if (!std::filesystem::exists(file, error) && !error) return lines;
  const std::uintmax_t size = std::filesystem::file_size(file, error);
  if (!error && size > kLargestFile) return lines;
  std::ifstream in(file, std::ios::binary);
  if (error || !in)
    return refuse(RefusalCode::IoFailed, std::format("{}: unreadable", core::to_utf8(file.filename())));
  for (std::string line; std::getline(in, line);)
    if (!line.empty()) lines.push_back(std::move(line));
  return lines;
}

std::vector<std::string> lines_of(const std::filesystem::path& file) {
  return read_lines(file).value_or(std::vector<std::string>{});
}

// The bits that only the Vulkan backend reads: switching a Vulkan tool does not replay a CUDA verdict.
constexpr std::uint32_t kVulkanOnlyTrials = gpu::kStrictPrecision | gpu::kTrialVkNoMatrix |
                                            gpu::kTrialVkAutotune | gpu::kReferenceKernels |
                                            gpu::kTrialVkWeightsColumns | gpu::kTrialVkCoopmatM8;
// The bits that SPAN's CUDA kernels read and the other networks' do not. A bit missing from these two lists
// stays in every key: a new trial replays every verdict until it is placed here.
constexpr std::uint32_t kSpanTrials = gpu::kDisableSharp1Winograd;

bool interpolates(std::string_view network) {
  return network.starts_with("rife") || network.starts_with("drba") || network.starts_with("gmfss");
}

// The revision of the network's verdict pass (verdict_probes.h) and of its thresholds (kernel_verdict.h): a
// verdict kept by an earlier pass or under other thresholds did not judge what the verdict judges now. 2
// for RIFE, DistilDRBA and GMFSS: playback's warps (global motion, law from the middle, poses, frames at
// twice the size, ring), DistilDRBA's call that only changes the instant, GMFSS's next pair. 3 for them: the
// floors of their own. One more for every network: the 40 dB floor and the banding criterion. One more: the
// tiles of the border, GMFSS's scene, the frames that RIFE and DistilDRBA warp at twice the size, the global
// motion judged apart from them, and the floors of the three.
int pass_revision(std::string_view network) {
  return (interpolates(network) ? 3 : 1) + 2;
}

std::uint32_t judged_trials(const KernelVerdictKey& key) {
  const std::string_view network = key.network;
  const bool not_span =
      interpolates(network) || network.starts_with("temporalfix") || network.starts_with("ingest");
  return key.trials & ~kVulkanOnlyTrials & ~(not_span ? kSpanTrials : 0U);
}

// The first three fields of a key text: card, driver, module.
struct KeyHead {
  std::string_view card;
  std::string_view driver;
  std::string_view module;
};
std::optional<KeyHead> head_of(std::string_view text) {
  const std::size_t first = text.find('|');
  if (first == std::string_view::npos) return std::nullopt;
  const std::size_t second = text.find('|', first + 1);
  if (second == std::string_view::npos) return std::nullopt;
  const std::size_t third = text.find('|', second + 1);
  if (third == std::string_view::npos) return std::nullopt;
  return KeyHead{text.substr(0, first), text.substr(first + 1, second - first - 1),
                 text.substr(second + 1, third - second - 1)};
}

std::string_view state_text(VerdictState state) {
  switch (state) {
    case VerdictState::Passed:
      return "ok";
    case VerdictState::Refused:
      return "refus";
    case VerdictState::NoReference:
      return "noref";
    case VerdictState::Crashed:
      return "crash";
    case VerdictState::LostTwice:
      return "lost";
    case VerdictState::LossSeen:
      return "strike";
  }
  return "refus";
}

std::optional<VerdictState> state_of(std::string_view text) {
  for (const VerdictState state : {VerdictState::Passed, VerdictState::Refused, VerdictState::NoReference,
                                   VerdictState::Crashed, VerdictState::LostTwice, VerdictState::LossSeen})
    if (text == state_text(state)) return state;
  return std::nullopt;
}

// The state field of a file line ("ok", "refus"…); empty for a damaged line.
std::string_view state_field(std::string_view line) {
  const std::size_t tab = line.find('\t');
  if (tab == std::string_view::npos) return {};
  const std::size_t next = line.find('\t', tab + 1);
  return line.substr(tab + 1, next == std::string_view::npos ? std::string_view::npos : next - tab - 1);
}

// A line of the file: its key and its verdict; nothing for a damaged line, which is no verdict: the
// comparison runs again rather than trust it.
struct KeptLine {
  std::string_view key;
  KernelVerdictRecord record;
};
std::optional<KeptLine> kept_line(std::string_view line) {
  const std::size_t first = line.find('\t');
  const std::size_t second = first == std::string_view::npos ? first : line.find('\t', first + 1);
  if (second == std::string_view::npos) return std::nullopt;
  const std::optional<VerdictState> state = state_of(state_field(line));
  if (!state) return std::nullopt;
  KeptLine kept{.key = line.substr(0, first), .record = {.state = *state}};
  const std::string_view rest = line.substr(second + 1);
  const char* const rest_end = std::to_address(rest.end());
  const auto parsed = std::from_chars(std::to_address(rest.begin()), rest_end, kept.record.psnr_db);
  if (parsed.ec != std::errc{} || !std::isfinite(kept.record.psnr_db)) return std::nullopt;
  if (parsed.ptr != rest_end) {
    if (*parsed.ptr != '\t') return std::nullopt;
    long long time = 0;
    const auto time_parsed = std::from_chars(parsed.ptr + 1, rest_end, time);
    if (time_parsed.ec != std::errc{} || time_parsed.ptr != rest_end) return std::nullopt;
    kept.record.kept = static_cast<std::time_t>(time);
  }
  return kept;
}

bool expired(const KernelVerdictRecord& record, std::time_t now) {
  const std::optional<std::time_t> life = verdict_life_s(record.state);
  return life && (record.kept <= 0 || now - record.kept > *life);
}

// Under the lock shared with the other processes (player and export): the lines read, changed by edit, then
// written atomically.
template <class Edit>
std::expected<void, Refusal> edit_verdicts(const std::filesystem::path& file, const Edit& edit) {
  std::error_code error;
  std::filesystem::create_directories(file.parent_path(), error);
  std::filesystem::path lock_file = file;
  lock_file += ".lock";
  auto lock = onnx::KeyLock::acquire(lock_file, {}, onnx::LockWait::Block, std::chrono::seconds(5));
  if (!lock) return std::unexpected(std::move(lock.error()));
  // A file held for a moment by another program is read again a few times before giving up the write.
  constexpr int kReads = 5;
  auto read = read_lines(file);
  for (int attempt = 1; !read && attempt < kReads; ++attempt) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    read = read_lines(file);
  }
  if (!read) return std::unexpected(std::move(read.error()));
  std::vector<std::string> lines = std::move(*read);
  edit(lines);
  std::ostringstream out;
  for (const std::string& line : lines) out << line << '\n';
  return core::write_text_atomically(file, out.str());
}

}  // namespace

std::string verdict_file_stamp(const std::filesystem::path& file) {
  std::error_code error;
  const std::uintmax_t size = std::filesystem::file_size(file, error);
  if (error) return core::to_utf8(file.filename()) + ":?";
  const auto time = std::filesystem::last_write_time(file, error);
  return module_stamp(file, size, error ? std::filesystem::file_time_type{} : time);
}

std::string module_stamp(const std::filesystem::path& file, std::uintmax_t size,
                         std::filesystem::file_time_type time) {
  return std::format("{}:{}:{}", core::to_utf8(file.filename()), size, time.time_since_epoch().count());
}

std::string verdict_key_text(const KernelVerdictKey& key) {
  // The card, driver and module come first: keep_verdict drops the lines of another driver or module by
  // them. A line written before the network entered the key matches nothing: its verdict is redone once.
  std::string text = std::format("{}|{}|{}|{}|{}x{}|v{}|t{:08x}|{}", key.card, key.driver, key.module,
                                 verdict_file_stamp(key.model), key.width, key.height, key.variant,
                                 judged_trials(key), key.network);
  if (const int revision = pass_revision(key.network); revision > 1) text += std::format("|p{}", revision);
  if (!key.bench.empty()) text += "|ab:" + key.bench;
  return clean(std::move(text));
}

std::optional<KernelVerdictRecord> cached_verdict(const std::filesystem::path& file,
                                                  const KernelVerdictKey& key, std::time_t now) {
  const std::string wanted = verdict_key_text(key);
  for (const std::string& line : lines_of(file)) {
    const std::optional<KeptLine> kept = kept_line(line);
    if (!kept || kept->key != wanted) continue;
    // A line of the future is not read either: the clock went back.
    if (expired(kept->record, now) || (verdict_life_s(kept->record.state) && now < kept->record.kept))
      return std::nullopt;
    return kept->record;
  }
  return std::nullopt;
}

std::optional<std::time_t> verdict_life_s(VerdictState state) {
  constexpr std::time_t kDay = std::time_t{24} * 3600;
  switch (state) {
    case VerdictState::Passed:
    case VerdictState::Refused:
      return std::nullopt;
    case VerdictState::NoReference:
      return kVerdictNoReferenceDays * kDay;
    case VerdictState::Crashed:
      return kVerdictCrashDays * kDay;
    case VerdictState::LostTwice:
      return kVerdictLostTwiceDays * kDay;
    case VerdictState::LossSeen:
      return kVerdictLossWindowS;
  }
  return std::nullopt;
}

std::expected<void, Refusal> keep_verdict(const std::filesystem::path& file, const KernelVerdictKey& key,
                                          KernelVerdictRecord record) {
  // The player and the export can write at the same time: the read, the change and the write go under one
  // lock between processes, otherwise one of the two lines was lost and its verdict redone.
  const std::string text = verdict_key_text(key);
  const std::optional<KeyHead> mine = head_of(text);
  const std::time_t now = record.kept != 0 ? record.kept : std::time(nullptr);
  return edit_verdicts(file, [&](std::vector<std::string>& lines) {
    std::erase_if(lines, [&](const std::string& line) {
      if (line.starts_with(text + '\t')) return true;
      if (const std::optional<KeptLine> kept = kept_line(line); kept && expired(kept->record, now))
        return true;
      const std::optional<KeyHead> other = head_of(std::string_view(line).substr(0, line.find('\t')));
      // A verdict of the old driver or module on this card: nothing reads it again.
      return mine && other && other->card == mine->card &&
             (other->driver != mine->driver || other->module != mine->module);
    });
    // Full: the passed verdicts and missing references go first, the least recently opened first
    // (refresh_verdicts); a refusal or a crash only goes when nothing else is left, since losing it replays a
    // chain known to fail.
    while (lines.size() >= kKeptVerdicts) {
      const auto cheap = std::ranges::find_if(lines, [](const std::string& line) {
        const std::string_view state = state_field(line);
        return state == state_text(VerdictState::Passed) || state == state_text(VerdictState::NoReference);
      });
      lines.erase(cheap != lines.end() ? cheap : lines.begin());
    }
    // An infinite PSNR (equal outputs) is written as a large number, read back without an error.
    const double db = std::isfinite(record.psnr_db) ? record.psnr_db : 999.0;
    lines.push_back(
        std::format("{}\t{}\t{:.2f}\t{}", text, state_text(record.state), db, static_cast<long long>(now)));
  });
}

std::expected<void, Refusal> refresh_verdicts(const std::filesystem::path& file,
                                              std::span<const KernelVerdictKey> keys) {
  std::vector<std::string> texts;
  texts.reserve(keys.size());
  for (const KernelVerdictKey& key : keys) texts.push_back(verdict_key_text(key));
  const auto opened = [&](const std::string& line) {
    const std::size_t tab = line.find('\t');
    return tab != std::string::npos && std::ranges::contains(texts, std::string_view(line).substr(0, tab));
  };
  const std::vector<std::string> now = lines_of(file);
  constexpr std::size_t kLatest = kKeptVerdicts / 2;
  const std::size_t old = now.size() > kLatest ? now.size() - kLatest : 0;
  if (std::ranges::none_of(now | std::views::take(old), opened)) return {};
  return edit_verdicts(file, [&](std::vector<std::string>& lines) {
    std::ranges::stable_partition(lines, std::not_fn(opened));
  });
}

std::expected<void, Refusal> forget_refusals(const std::filesystem::path& file) {
  std::error_code error;
  if (!std::filesystem::exists(file, error)) return {};
  return edit_verdicts(file, [](std::vector<std::string>& lines) {
    std::erase_if(
        lines, [](const std::string& line) { return state_field(line) != state_text(VerdictState::Passed); });
  });
}

}  // namespace kirari::app::play
