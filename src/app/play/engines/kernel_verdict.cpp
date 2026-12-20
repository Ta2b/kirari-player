// The verdict of the native CUDA kernels: image, measurement, cache and passing of an engine
// (kernel_verdict.h).
#include "app/play/engines/kernel_verdict.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <sstream>
#include <string_view>
#include <system_error>
#include <vector>

#include "core/file_sync.h"
#include "core/utf8_path.h"
#include "gpu/gmfss_trials.h"
#include "gpu/rife_trials.h"
#include "kernels/ref/half.h"

namespace kirari::app::play {

// --- Image and measurement ---

kernels::RgbImage verdict_image(int width, int height) {
  kernels::RgbImage image(width, height);
  // A palette of anime flat areas: skin, sky, hair, shadow, off-white.
  constexpr std::array<std::array<float, 3>, 5> kPalette{{{0.96F, 0.82F, 0.72F},
                                                          {0.45F, 0.68F, 0.92F},
                                                          {0.32F, 0.20F, 0.38F},
                                                          {0.18F, 0.22F, 0.30F},
                                                          {0.94F, 0.93F, 0.90F}}};
  constexpr int kCell = 48;
  std::uint32_t noise = 0x9E3779B9U;
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const int cell = ((x / kCell) * 3 + (y / kCell) * 7) % static_cast<int>(kPalette.size());
      std::array<float, 3> rgb = kPalette[static_cast<std::size_t>(cell)];
      // A sky gradient over the first third, like a painted background.
      if (y < height / 3) {
        const float t = static_cast<float>(y) / static_cast<float>(std::max(1, height / 3));
        rgb = {0.35F + 0.4F * t, 0.55F + 0.3F * t, 0.90F};
      }
      // A one-pixel dark line at the edge of the flat areas, and thin diagonals.
      if (x % kCell == 0 || y % kCell == 0 || (x + y) % 97 == 0) rgb = {0.06F, 0.05F, 0.08F};
      noise = noise * 1664525U + 1013904223U;
      const float grain = (static_cast<float>(noise >> 24U) / 255.0F - 0.5F) * 0.02F;
      for (std::size_t c = 0; c < 3; ++c)
        image.planes[c].data[image.planes[c].index(x, y)] = std::clamp(rgb[c] + grain, 0.0F, 1.0F);
    }
  }
  return image;
}

double verdict_psnr(const kernels::RgbImage& a, const kernels::RgbImage& b) {
  if (a.width() != b.width() || a.height() != b.height() || a.width() <= 0 || a.height() <= 0) return 0.0;
  double sum = 0.0;
  std::size_t count = 0;
  for (std::size_t c = 0; c < 3; ++c) {
    const auto& pa = a.planes[c].data;
    const auto& pb = b.planes[c].data;
    for (std::size_t i = 0; i < pa.size(); ++i) {
      const double d = static_cast<double>(pa[i]) - static_cast<double>(pb[i]);
      // A NaN or an infinity in the output is a whole error, not a difference that disappears from the sum.
      sum += std::isfinite(d) ? d * d : 1.0;
    }
    count += pa.size();
  }
  if (sum == 0.0) return std::numeric_limits<double>::infinity();
  return 10.0 * std::log10(static_cast<double>(count) / sum);
}

double verdict_worst_tile_psnr(const kernels::RgbImage& a, const kernels::RgbImage& b, int tile) {
  if (a.width() != b.width() || a.height() != b.height() || a.width() <= 0 || a.height() <= 0 || tile <= 0)
    return 0.0;
  const int across = (a.width() + tile - 1) / tile;
  const int down = (a.height() + tile - 1) / tile;
  std::vector<double> sums(static_cast<std::size_t>(across) * static_cast<std::size_t>(down), 0.0);
  std::vector<std::size_t> counts(sums.size(), 0);
  for (std::size_t c = 0; c < 3; ++c) {
    for (int y = 0; y < a.height(); ++y) {
      for (int x = 0; x < a.width(); ++x) {
        const std::size_t i = a.planes[c].index(x, y);
        const double d = static_cast<double>(a.planes[c].data[i]) - static_cast<double>(b.planes[c].data[i]);
        const std::size_t cell = (static_cast<std::size_t>(y / tile) * static_cast<std::size_t>(across)) +
                                 static_cast<std::size_t>(x / tile);
        sums[cell] += std::isfinite(d) ? d * d : 1.0;
        ++counts[cell];
      }
    }
  }
  double worst = std::numeric_limits<double>::infinity();
  for (std::size_t cell = 0; cell < sums.size(); ++cell) {
    if (sums[cell] == 0.0) continue;
    worst = std::min(worst, 10.0 * std::log10(static_cast<double>(counts[cell]) / sums[cell]));
  }
  return worst;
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

// A file's size and date: a replaced module or model changes the key.
std::string file_stamp(const std::filesystem::path& file) {
  std::error_code error;
  const std::uintmax_t size = std::filesystem::file_size(file, error);
  if (error) return core::to_utf8(file.filename()) + ":?";
  const auto time = std::filesystem::last_write_time(file, error);
  const auto ticks = error ? 0 : time.time_since_epoch().count();
  return std::format("{}:{}:{}", core::to_utf8(file.filename()), size, ticks);
}

std::string clean(std::string text) {
  std::ranges::replace(text, '\t', ' ');
  std::ranges::replace(text, '\n', ' ');
  return text;
}

// Each driver or module update adds a key: the file keeps the latest ones, and one too large to be ours is
// not read at each opening.
constexpr std::size_t kKeptVerdicts = 64;
constexpr std::uintmax_t kLargestFile = std::uintmax_t{1} << 20U;

std::vector<std::string> lines_of(const std::filesystem::path& file) {
  std::vector<std::string> lines;
  std::error_code error;
  const std::uintmax_t size = std::filesystem::file_size(file, error);
  if (error || size > kLargestFile) return lines;
  std::ifstream in(file, std::ios::binary);
  for (std::string line; std::getline(in, line);)
    if (!line.empty()) lines.push_back(std::move(line));
  return lines;
}

}  // namespace

std::string verdict_key_text(const KernelVerdictKey& key) {
  constexpr std::uint32_t kInterpolationTrials = gpu::kTrialPackedWarp | gpu::kTrialPoseField |
                                                 gpu::kTrialGmfssFeatureReuse | gpu::kTrialGmfssDirectSplats;
  return clean(std::format("{}|{}|{}|{}|{}x{}|v{}|t{:08x}", key.card, key.driver, file_stamp(key.module),
                           file_stamp(key.model), key.width, key.height, key.variant,
                           key.trials & ~kInterpolationTrials));
}

std::optional<KernelVerdictRecord> cached_verdict(const std::filesystem::path& file,
                                                  const KernelVerdictKey& key) {
  const std::string wanted = verdict_key_text(key);
  for (const std::string& line : lines_of(file)) {
    const std::size_t first = line.find('\t');
    const std::size_t second = first == std::string::npos ? first : line.find('\t', first + 1);
    if (second == std::string::npos || std::string_view(line).substr(0, first) != wanted) continue;
    const std::string_view state = std::string_view(line).substr(first + 1, second - first - 1);
    if (state != "ok" && state != "refus") continue;
    double db = 0.0;
    const std::string_view number = std::string_view(line).substr(second + 1);
    // A damaged line is no verdict: the comparison runs again rather than trust it.
    const auto [end, parsed] = std::from_chars(number.data(), number.data() + number.size(), db);
    if (parsed != std::errc{} || end != number.data() + number.size() || !std::isfinite(db)) continue;
    return KernelVerdictRecord{.passed = state == "ok", .psnr_db = db};
  }
  return std::nullopt;
}

std::expected<void, Refusal> keep_verdict(const std::filesystem::path& file, const KernelVerdictKey& key,
                                          KernelVerdictRecord record) {
  const std::string text = verdict_key_text(key);
  std::vector<std::string> kept;
  for (std::string& line : lines_of(file))
    if (!line.starts_with(text + '\t')) kept.push_back(std::move(line));
  if (kept.size() >= kKeptVerdicts) kept.erase(kept.begin(), kept.end() - (kKeptVerdicts - 1));
  std::ostringstream out;
  for (const std::string& line : kept) out << line << '\n';
  // An infinite PSNR (equal outputs) is written as a large number, read back without an error.
  const double db = std::isfinite(record.psnr_db) ? record.psnr_db : 999.0;
  out << text << '\t' << (record.passed ? "ok" : "refus") << '\t' << std::format("{:.2f}", db) << '\n';
  std::error_code error;
  std::filesystem::create_directories(file.parent_path(), error);
  return core::write_text_atomically(file, out.str());
}

// --- Passing an engine ---

std::expected<kernels::RgbImage, Refusal> run_for_verdict(gpu::Backend& backend, gpu::Engine& engine,
                                                          const kernels::RgbImage& input, int out_width,
                                                          int out_height, gpu::TensorType type) {
  gpu::KernelOps* ops = backend.kernels();
  if (ops == nullptr)
    return std::unexpected(Refusal{RefusalCode::FeatureUnavailable, "verdict: no KernelOps"});
  backend.use_lane(gpu::Lane::Upscale);
  auto in = backend.alloc_tensor(type, gpu::Shape{.dims = {1, 3, input.height(), input.width()}});
  if (!in) return std::unexpected(std::move(in.error()));
  auto out = backend.alloc_tensor(type, gpu::Shape{.dims = {1, 3, out_height, out_width}});
  if (!out) return std::unexpected(std::move(out.error()));
  if (auto written = ops->write_tensor((*in)->tensor(), tensor_bytes(input, type)); !written)
    return std::unexpected(std::move(written.error()));
  const std::array inputs{(*in)->tensor()};
  std::array outputs{(*out)->tensor()};
  if (auto ran = backend.enqueue(engine, inputs, outputs); !ran)
    return std::unexpected(std::move(ran.error()));
  const std::size_t size = type == gpu::TensorType::F16 ? 2U : 4U;
  std::vector<std::byte> bytes(3 * static_cast<std::size_t>(out_width) *
                               static_cast<std::size_t>(out_height) * size);
  if (auto read = ops->read_tensor((*out)->tensor(), bytes); !read)
    return std::unexpected(std::move(read.error()));
  return image_from_bytes(bytes, out_width, out_height, type);
}

}  // namespace kirari::app::play
