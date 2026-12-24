// GMFlow's matchings on the card (nets/gmflow/kernels.h), global and local, and the propagations of the flow
// that follow them, against the softmax written out in double, token by token. The tokens and the flows lie
// between NaNs: a kernel that reads outside the image it is given shows it in its output.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_fixture.h"
#include "conv_reference.h"
#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/nets/gmflow/kernels.h"
#include "node_parity.h"

namespace kirari::test {
namespace {

using gpu::cuda::DeviceBuffer;

constexpr int kModel = 128, kDirections = 2;

struct Size {
  int height, width;
  std::size_t area() const { return static_cast<std::size_t>(height) * static_cast<std::size_t>(width); }
};

std::string named(const char* what, Size size) {
  return std::string(what) + "." + std::to_string(size.height) + "x" + std::to_string(size.width);
}

// Values on the card between two pages of NaN.
template <typename T>
class Fenced {
 public:
  Fenced(std::span<const float> values, T nan) : count_(values.size()) {
    std::vector<T> all(count_ + 2 * kFence, nan);
    std::ranges::transform(values, all.begin() + kFence, [](float v) {
      if constexpr (sizeof(T) == 2)
        return kernels::ref::float_to_half(v);
      else
        return v;
    });
    REQUIRE(buffer_.upload(all.data(), all.size() * sizeof(T)) == cudaSuccess);
  }
  T* get() const { return buffer_.template as<T>() + kFence; }
  std::vector<T> read() const {
    std::vector<T> out(count_);
    REQUIRE(cudaMemcpy(out.data(), get(), count_ * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess);
    return out;
  }

 private:
  static constexpr std::size_t kFence = 4096;
  std::size_t count_;
  DeviceBuffer buffer_;
};
Fenced<std::uint16_t> halves(std::span<const float> values) {
  return {values, std::uint16_t{0x7e00}};
}
Fenced<float> floats(std::span<const float> values) {
  return {values, std::numeric_limits<float>::quiet_NaN()};
}

// The softmax of the products of a token with others, and the mean of their values it weighs.
class Mean {
 public:
  explicit Mean(const float* query) : query_(query) {}
  // key null: zero, whose value is zero too.
  void add(const float* key, double x, double y) {
    double sum = 0.;
    if (key != nullptr)
      for (int c = 0; c < kModel; ++c) sum += static_cast<double>(query_[c]) * static_cast<double>(key[c]);
    seen_.push_back({sum / std::sqrt(kModel), x, y});
  }
  std::pair<double, double> value() const {
    const double top = std::ranges::max_element(seen_, {}, &One::score)->score;
    double total = 0., x = 0., y = 0.;
    for (const One& one : seen_) {
      const double weight = std::exp(one.score - top);
      total += weight, x += weight * one.x, y += weight * one.y;
    }
    return {x / total, y / total};
  }

 private:
  struct One {
    double score, x, y;
  };
  const float* query_;
  std::vector<One> seen_;
};

// The neighbours of each token, up to `radius` away: matching keeps those of the image, propagation counts
// those outside as zero.
std::vector<double> among_neighbours(Size size, const std::vector<float>& query,
                                     const std::vector<float>& keys, const std::vector<float>& flow,
                                     int radius, bool propagation) {
  std::vector<double> out;
  for (int direction = 0; direction < kDirections; ++direction) {
    const std::size_t base = static_cast<std::size_t>(direction) * size.area();
    const auto at = [&](int y, int x) {
      return base + static_cast<std::size_t>(y) * static_cast<std::size_t>(size.width) +
             static_cast<std::size_t>(x);
    };
    for (int y = 0; y < size.height; ++y)
      for (int x = 0; x < size.width; ++x) {
        Mean mean(query.data() + at(y, x) * kModel);
        for (int dy = -radius; dy <= radius; ++dy)
          for (int dx = -radius; dx <= radius; ++dx) {
            const int ny = y + dy, nx = x + dx;
            const bool inside = ny >= 0 && ny < size.height && nx >= 0 && nx < size.width;
            if (!propagation) {
              if (inside) mean.add(keys.data() + at(ny, nx) * kModel, dx, dy);
            } else if (inside) {
              const float* const v = flow.data() + 2 * at(ny, nx);
              mean.add(keys.data() + at(ny, nx) * kModel, static_cast<double>(v[0]),
                       static_cast<double>(v[1]));
            } else {
              mean.add(nullptr, 0., 0.);
            }
          }
        const auto [fx, fy] = mean.value();
        const float* const initial = flow.data() + 2 * at(y, x);
        out.push_back(fx + (propagation ? 0. : static_cast<double>(initial[0])));
        out.push_back(fy + (propagation ? 0. : static_cast<double>(initial[1])));
      }
  }
  return out;
}

// All the tokens of the other image (matching: the mean of their places, less one's own) or of the same one
// (propagation: the mean of their flows).
std::vector<double> among_all(Size size, const std::vector<float>& query, const std::vector<float>& keys,
                              const std::vector<float>& flow, bool propagation) {
  std::vector<double> out;
  const auto width = static_cast<std::size_t>(size.width);
  for (std::size_t direction = 0; direction < kDirections; ++direction) {
    const std::size_t base = direction * size.area();
    const std::size_t from = propagation ? base : (1 - direction) * size.area();
    for (std::size_t token = 0; token < size.area(); ++token) {
      Mean mean(query.data() + (base + token) * kModel);
      for (std::size_t other = 0; other < size.area(); ++other) {
        const float* const v = propagation ? flow.data() + 2 * (from + other) : nullptr;
        mean.add(keys.data() + (from + other) * kModel,
                 propagation ? static_cast<double>(v[0]) : static_cast<double>(other % width),
                 propagation ? static_cast<double>(v[1]) : static_cast<double>(other / width));
      }
      const auto [x, y] = mean.value();
      out.push_back(x - (propagation ? 0. : static_cast<double>(token % width)));
      out.push_back(y - (propagation ? 0. : static_cast<double>(token / width)));
    }
  }
  return out;
}

struct Inputs {
  std::vector<float> query, keys, flow;
  Inputs(Size size, int images, float reach) {
    Draw draw(41);
    const std::size_t area = size.area();
    query = draw.numbers(static_cast<std::size_t>(images) * area * kModel, reach);
    keys = draw.numbers(kDirections * area * kModel, reach);
    flow = draw.numbers(kDirections * area * 2, 20.F);
  }
};

}  // namespace

// 0.8 and 5 e of spread between the scores: a flat softmax, then one that a few neighbours share.
TEST_CASE("Native GMFlow: local matching and propagation against the softmax in double",
          "[backend_cuda][cuda][gmfss][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  for (const Size size : {Size{1, 1}, Size{5, 7}, Size{9, 33}, Size{40, 48}, Size{144, 240}})
    for (const float reach : {1.5F, 4.F}) {
      const Inputs in(size, 2 * kDirections, reach);
      const auto tokens = halves(in.query), queries = halves(std::span(in.query).first(in.keys.size())),
                 keys = halves(in.keys);
      const auto flow = floats(in.flow), out = floats(std::vector<float>(in.flow.size()));
      REQUIRE(gpu::cuda::launch_gmflow_local_match(nullptr, tokens.get(), flow.get(), size.height, size.width,
                                                   out.get()) == cudaSuccess);
      const std::vector<float> targets(
          in.query.begin() + static_cast<std::ptrdiff_t>(kDirections * size.area() * kModel), in.query.end());
      check_node(named("gmflow.local_match", size), out.read(),
                 among_neighbours(size, in.query, targets, in.flow, 4, false), 1e-10);
      REQUIRE(gpu::cuda::launch_gmflow_local_propagate(nullptr, queries.get(), keys.get(), flow.get(),
                                                       size.height, size.width, out.get()) == cudaSuccess);
      check_node(named("gmflow.local_propagate", size), out.read(),
                 among_neighbours(size, in.query, in.keys, in.flow, 1, true), 1e-10);
    }
}

TEST_CASE("Native GMFlow: global matching and propagation against the softmax in double",
          "[backend_cuda][cuda][gmfss][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  for (const Size size : {Size{1, 1}, Size{5, 7}, Size{17, 31}, Size{36, 60}})
    for (const float reach : {1.5F, 4.F}) {
      const Inputs in(size, kDirections, reach);
      const auto tokens = halves(in.query), keys = halves(in.keys);
      const auto flow = floats(in.flow), out = floats(std::vector<float>(in.flow.size()));
      REQUIRE(gpu::cuda::launch_gmflow_global_match(nullptr, tokens.get(), size.height, size.width,
                                                    out.get()) == cudaSuccess);
      check_node(named("gmflow.global_match", size), out.read(),
                 among_all(size, in.query, in.query, in.flow, false), 1e-9);
      REQUIRE(gpu::cuda::launch_gmflow_global_propagate(nullptr, tokens.get(), keys.get(), flow.get(),
                                                        size.height, size.width, out.get()) == cudaSuccess);
      check_node(named("gmflow.global_propagate", size), out.read(),
                 among_all(size, in.query, in.keys, in.flow, true), 1e-9);
    }
}

}  // namespace kirari::test
