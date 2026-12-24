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
#include <limits>
#include <memory>
#include <ranges>
#include <sstream>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

#include "core/file_sync.h"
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
  for (int y = 0; y < height; ++y) {
    std::size_t flat = 0;  // the colours of the cell
    std::size_t pure = 0;
    float shade = 0.0F;
    for (int x = 0; x < width; ++x) {
      if (x % kCell == 0) {
        flat = static_cast<std::size_t>((x / kCell) * 3 + (y / kCell) * 7) % kPalette.size();
        pure = static_cast<std::size_t>(x / kCell) % kSaturated.size();
        if (cells == VerdictCells::kApart) {
          const float own = cell_number(x / kCell, y / kCell);
          const float place = own * static_cast<float>(kPalette.size());
          flat = static_cast<std::size_t>(place);
          pure = static_cast<std::size_t>(own * static_cast<float>(kSaturated.size()));
          shade = 0.2F * (place - static_cast<float>(flat));
        }
      }
      std::array<float, 3> rgb = kPalette[flat];
      // A sky gradient over the first third, like a painted background.
      if (y < height / 3) {
        const float t = static_cast<float>(y) / static_cast<float>(std::max(1, height / 3));
        rgb = {0.35F + 0.4F * t, 0.55F + 0.3F * t, 0.90F};
      }
      // A light cell is darker by its shade, a dark one lighter.
      for (const float by = rgb[1] < 0.5F ? shade : -shade; float& c : rgb) c += by;
      const bool saturated = y >= band && height >= 16;
      if (saturated) rgb = kSaturated[pure];
      // A one-pixel dark line at the edge of the flat areas, and thin diagonals.
      if (x % kCell == 0 || y % kCell == 0 || (x + y) % 97 == 0) rgb = {0.06F, 0.05F, 0.08F};
      noise = noise * 1664525U + 1013904223U;
      // The saturated flats stay pure: no grain lifts them off 0 or 1.
      const float grain = saturated ? 0.0F : (static_cast<float>(noise >> 24U) / 255.0F - 0.5F) * 0.02F;
      for (std::size_t c = 0; c < 3; ++c)
        image.planes[c].data[image.planes[c].index(x, y)] = std::clamp(rgb[c] + grain, 0.0F, 1.0F);
    }
  }
  return image;
}

namespace {

constexpr int kSlideX = 5;  // the background slides 5 pixels right and 2 down per frame
constexpr int kSlideY = 2;
constexpr int kSceneMargin = 8 * kSlideX;

// Frame index of the scene over its background (verdict_image of the size plus the margin).
kernels::RgbImage scene_over(const kernels::RgbImage& back, int index, int width, int height) {
  kernels::RgbImage image(width, height);
  // The shape: a bright disc ringed with black, which crosses from right to left, 11 pixels per frame.
  const float radius = static_cast<float>(height) / 6.0F;
  const float cx = static_cast<float>(width) * 0.6F - 11.0F * static_cast<float>(index);
  const float cy = static_cast<float>(height) * 0.55F;
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const int bx = std::clamp(x + kSceneMargin / 2 - kSlideX * index, 0, width + kSceneMargin - 1);
      const int by = std::clamp(y + kSceneMargin / 2 - kSlideY * index, 0, height + kSceneMargin - 1);
      const float d = std::hypot(static_cast<float>(x) - cx, static_cast<float>(y) - cy);
      for (std::size_t c = 0; c < 3; ++c) {
        float v = back.planes[c].at(bx, by);
        if (d < radius - 2.0F) {
          constexpr std::array<float, 3> kSkin{0.97F, 0.80F, 0.70F};
          v = kSkin[c];
        } else if (d < radius) {
          v = 0.05F;  // the line
        }
        image.planes[c].at(x, y) = v;
      }
    }
  }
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
  const int width = next.width();
  const int height = next.height();
  kernels::RgbImage slow(width, height);
  for (std::size_t c = 0; c < 3; ++c) {
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x)
        slow.planes[c].at(x, y) =
            next.planes[c].at(std::min(x + kSlideX - 1, width - 1), std::min(y + kSlideY - 1, height - 1));
    }
  }
  return slow;
}

// --- Measurement ---

namespace {

bool same_shape(const kernels::RgbImage& a, const kernels::RgbImage& b) {
  return a.width() == b.width() && a.height() == b.height() && a.width() > 0 && a.height() > 0;
}

// A NaN or an infinity in the output is a whole error, not a difference that disappears from the sum.
double squared(double d) {
  return std::isfinite(d) ? d * d : 1.0;
}

double psnr_of(double sum, std::size_t count) {
  if (sum == 0.0) return std::numeric_limits<double>::infinity();
  return 10.0 * std::log10(static_cast<double>(count) / sum);
}

// The energy of the differences between horizontal and vertical neighbours of one plane, the non-finite
// values left out (the PSNR counts them).
double detail_energy(const kernels::PlaneF& plane) {
  double sum = 0.0;
  for (int y = 0; y < plane.height; ++y) {
    for (int x = 0; x < plane.width; ++x) {
      const double v = plane.at(x, y);
      if (x + 1 < plane.width) {
        const double d = static_cast<double>(plane.at(x + 1, y)) - v;
        if (std::isfinite(d)) sum += d * d;
      }
      if (y + 1 < plane.height) {
        const double d = static_cast<double>(plane.at(x, y + 1)) - v;
        if (std::isfinite(d)) sum += d * d;
      }
    }
  }
  return sum;
}

// The tiles of an image, each pixel in one of them. A strip narrower than half a tile, at the right or at the
// bottom, joins its neighbour: alone, two rows of pixels were judged as strictly as a whole tile.
class Tiles {
 public:
  Tiles(int width, int height, int size)
      : size_(size), across_(along(width, size)), down_(along(height, size)) {}
  std::size_t count() const { return static_cast<std::size_t>(across_) * static_cast<std::size_t>(down_); }
  std::size_t of(int x, int y) const {
    return static_cast<std::size_t>(std::min(y / size_, down_ - 1)) * static_cast<std::size_t>(across_) +
           static_cast<std::size_t>(std::min(x / size_, across_ - 1));
  }

 private:
  static int along(int length, int size) { return std::max(1, (length + size / 2) / size); }

  int size_;
  int across_;
  int down_;
};

// The distinct 10-bit levels of each plane over the top third of the rows, summed over the planes; a
// non-finite value counts for nothing.
int top_levels(const kernels::RgbImage& image) {
  constexpr int kLevels = 1024;
  int total = 0;
  const int rows = std::max(1, image.height() / 3);
  for (const kernels::PlaneF& plane : image.planes) {
    std::array<bool, kLevels> seen{};
    for (int y = 0; y < rows && y < plane.height; ++y) {
      for (int x = 0; x < plane.width; ++x) {
        const float v = plane.at(x, y);
        if (!std::isfinite(v)) continue;
        const auto level = static_cast<std::size_t>(std::lround(std::clamp(v, 0.0F, 1.0F) * (kLevels - 1)));
        seen[level] = true;
      }
    }
    total += static_cast<int>(std::ranges::count(seen, true));
  }
  return total;
}

}  // namespace

double verdict_psnr(const kernels::RgbImage& a, const kernels::RgbImage& b) {
  if (!same_shape(a, b)) return 0.0;
  double sum = 0.0;
  std::size_t count = 0;
  for (std::size_t c = 0; c < 3; ++c) {
    const auto& pa = a.planes[c].data;
    const auto& pb = b.planes[c].data;
    for (std::size_t i = 0; i < pa.size(); ++i)
      sum += squared(static_cast<double>(pa[i]) - static_cast<double>(pb[i]));
    count += pa.size();
  }
  return psnr_of(sum, count);
}

double verdict_worst_tile_psnr(const kernels::RgbImage& a, const kernels::RgbImage& b, int tile) {
  if (!same_shape(a, b) || tile <= 0) return 0.0;
  const Tiles tiles(a.width(), a.height(), tile);
  std::vector<double> sums(tiles.count(), 0.0);
  std::vector<std::size_t> counts(sums.size(), 0);
  for (std::size_t c = 0; c < 3; ++c) {
    for (int y = 0; y < a.height(); ++y) {
      for (int x = 0; x < a.width(); ++x) {
        const std::size_t i = a.planes[c].index(x, y);
        const double d = static_cast<double>(a.planes[c].data[i]) - static_cast<double>(b.planes[c].data[i]);
        const std::size_t cell = tiles.of(x, y);
        sums[cell] += squared(d);
        ++counts[cell];
      }
    }
  }
  double worst = std::numeric_limits<double>::infinity();
  for (std::size_t cell = 0; cell < sums.size(); ++cell) {
    if (sums[cell] == 0.0) continue;
    worst = std::min(worst, psnr_of(sums[cell], counts[cell]));
  }
  return worst;
}

VerdictMeasure measure_verdict(const kernels::RgbImage& reference, const kernels::RgbImage& output) {
  VerdictMeasure m;
  if (!same_shape(reference, output)) return m;
  m.same_size = true;
  m.psnr_db = verdict_psnr(reference, output);
  m.tile_db = verdict_worst_tile_psnr(reference, output);
  const int width = reference.width();
  const int height = reference.height();
  const Tiles tiles(width, height, kKernelVerdictTile);
  std::vector<double> rows(static_cast<std::size_t>(height), 0.0);
  std::vector<double> columns(static_cast<std::size_t>(width), 0.0);
  double detail_ref = 0.0;
  double detail_out = 0.0;
  for (std::size_t c = 0; c < 3; ++c) {
    const kernels::PlaneF& want = reference.planes[c];
    const kernels::PlaneF& got = output.planes[c];
    std::vector<double> tile_sums(tiles.count(), 0.0);
    std::vector<std::size_t> tile_counts(tile_sums.size(), 0);
    double plane_sum = 0.0;
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        const double d = static_cast<double>(got.at(x, y)) - static_cast<double>(want.at(x, y));
        const double sq = squared(d);
        rows[static_cast<std::size_t>(y)] += sq;
        columns[static_cast<std::size_t>(x)] += sq;
        // A non-finite value is a whole error of sign +1 in the bias too.
        const double signed_d = std::isfinite(d) ? d : 1.0;
        plane_sum += signed_d;
        const std::size_t cell = tiles.of(x, y);
        tile_sums[cell] += signed_d;
        ++tile_counts[cell];
      }
    }
    m.plane_bias = std::max(m.plane_bias, std::abs(plane_sum / static_cast<double>(want.area())));
    for (std::size_t cell = 0; cell < tile_sums.size(); ++cell)
      m.tile_bias = std::max(
          m.tile_bias,
          std::abs(tile_sums[cell] / static_cast<double>(std::max<std::size_t>(1, tile_counts[cell]))));
    detail_ref += detail_energy(want);
    detail_out += detail_energy(got);
  }
  double worst_line = std::numeric_limits<double>::infinity();
  for (const double sum : rows)
    worst_line = std::min(worst_line, psnr_of(sum, 3 * static_cast<std::size_t>(width)));
  for (const double sum : columns)
    worst_line = std::min(worst_line, psnr_of(sum, 3 * static_cast<std::size_t>(height)));
  m.line_db = worst_line;
  // A flat reference has no detail to lose: only a noisy output, which the PSNR already sees, raises it.
  m.detail =
      detail_ref > 0.0 ? detail_out / detail_ref : (detail_out > 0.0 ? kKernelVerdictMaxDetail * 2 : 1.0);
  // Too few levels in the reference (a flat frame, a small crop) to tell banding: not judged.
  if (const int want = top_levels(reference); want >= 3 * kKernelVerdictLevelsFrom)
    m.levels = static_cast<double>(top_levels(output)) / static_cast<double>(want);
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

// --- Tensor bytes ---

std::vector<std::byte> tensor_bytes(const kernels::RgbImage& image, gpu::TensorType type) {
  const std::size_t area = image.planes[0].area();
  const std::size_t size = type == gpu::TensorType::F16 ? 2U : 4U;
  std::vector<std::byte> out(3 * area * size);
  std::byte* at = out.data();
  for (const kernels::PlaneF& plane : image.planes) {
    for (const float value : plane.data) {
      if (type == gpu::TensorType::F16) {
        const std::uint16_t half = kernels::ref::float_to_half(value);
        std::memcpy(at, &half, sizeof half);
      } else {
        std::memcpy(at, &value, sizeof value);
      }
      at += size;
    }
  }
  return out;
}

kernels::RgbImage image_from_bytes(std::span<const std::byte> bytes, int width, int height,
                                   gpu::TensorType type) {
  kernels::RgbImage image(width, height);
  const std::size_t size = type == gpu::TensorType::F16 ? 2U : 4U;
  if (bytes.size() != 3 * image.planes[0].area() * size) return {};
  const std::byte* at = bytes.data();
  for (kernels::PlaneF& plane : image.planes) {
    for (float& value : plane.data) {
      if (type == gpu::TensorType::F16) {
        std::uint16_t half = 0;
        std::memcpy(&half, at, sizeof half);
        value = kernels::ref::half_to_float(half);
      } else {
        std::memcpy(&value, at, sizeof value);
      }
      at += size;
    }
  }
  return image;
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
