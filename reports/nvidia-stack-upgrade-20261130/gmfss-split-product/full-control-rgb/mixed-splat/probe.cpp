#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cuda_fp16.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "gpu/cuda/backend/gmfss_kernels.h"
#include "kernels/ref/gmfss.h"

namespace {
namespace gpu = kirari::gpu::cuda;
namespace ref = kirari::kernels::ref;
using kirari::kernels::MotionGrid;
using kirari::kernels::PlaneF;

constexpr int kWidth = 31;
constexpr int kHeight = 9;
constexpr int kPlane = kWidth * kHeight;
constexpr int kChannels = 2;
constexpr int kEdge = kWidth * 3;
constexpr int kJobs = 3;

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Buffer {
  void* ptr = nullptr;
  explicit Buffer(std::size_t bytes) { check(cudaMalloc(&ptr, bytes)); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() { cudaFree(ptr); }
};

template <typename T>
void upload(const Buffer& target, const std::vector<T>& values) {
  check(cudaMemcpy(target.ptr, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice));
}

std::vector<__half> half(const std::vector<float>& values) {
  std::vector<__half> output(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) output[i] = __float2half_rn(values[i]);
  return output;
}

struct Fixture {
  std::vector<float> source = std::vector<float>(kChannels * kPlane);
  std::vector<float> metric = std::vector<float>(kPlane);
  std::vector<float> xy_a = std::vector<float>(2 * kPlane);
  std::vector<float> xy_b;
  std::vector<__half> legacy;
  std::array<std::vector<float>, kJobs> oracle;

  Fixture() {
    std::fill_n(xy_a.begin(), kPlane, 64.0F);
    for (int i = 0; i < kPlane; ++i) {
      source[i] = static_cast<float>(i % 7 + 1) / 8.0F;
      source[kPlane + i] = 0.5F;
      metric[i] = static_cast<float>(i % 5 - 2) / 8.0F;
    }
    source[kEdge] = 1.0F;
    xy_a[kEdge] = -0.9999F;
    xy_a[kEdge + 4] = 0.5F;
    xy_a[kEdge + 5] = -0.5F;
    xy_a[kEdge + 6] = std::numeric_limits<float>::quiet_NaN();
    xy_a[kEdge + 7] = std::numeric_limits<float>::infinity();
    xy_a[kPlane + kEdge + 4] = 0.5F;
    xy_a[kPlane + kEdge + 5] = 0.5F;
    xy_b = xy_a;
    xy_b[kEdge] = -1.0001F;
    legacy = half(xy_a);
    const auto z = half(metric);
    legacy.insert(legacy.end(), z.begin(), z.end());

    auto xy_rounded = xy_a;
    for (std::size_t i = 0; i < xy_rounded.size(); ++i) xy_rounded[i] = __half2float(legacy[i]);
    oracle = {expected(xy_rounded), expected(xy_a), expected(xy_b)};
    require(oracle[0][kEdge] == 0.0F && oracle[1][kEdge] > 0.99F && oracle[2][kEdge] == 0.0F,
            "la mire ne distingue pas la précision ni les deux projections");
    require(oracle[0][kChannels * kPlane + kEdge] == 0.0F && oracle[1][kChannels * kPlane + kEdge] > 0.99F &&
                oracle[2][kChannels * kPlane + kEdge] == 0.0F,
            "la couverture de bord ne distingue pas les projections");
  }

  std::vector<float> expected(const std::vector<float>& xy) const {
    std::vector<PlaneF> input(kChannels, PlaneF(kWidth, kHeight));
    ref::SplatMotion motion{{PlaneF(kWidth, kHeight), PlaneF(kWidth, kHeight), PlaneF(kWidth, kHeight)}};
    for (int c = 0; c < kChannels; ++c)
      std::copy_n(source.begin() + c * kPlane, kPlane, input[c].data.begin());
    std::copy_n(xy.begin(), kPlane, motion.planes[0].data.begin());
    std::copy_n(xy.begin() + kPlane, kPlane, motion.planes[1].data.begin());
    motion.planes[2].data = metric;
    auto result = ref::soft_splat_at(input, motion, 1.0F, MotionGrid{});
    require(result.has_value(), "échec de l’oracle indépendant");
    std::vector<float> values;
    for (const PlaneF& plane : result->planes)
      values.insert(values.end(), plane.data.begin(), plane.data.end());
    values.insert(values.end(), result->coverage.data.begin(), result->coverage.data.end());
    return values;
  }
};

void qualify(const Fixture& fixture, bool indexed) {
  constexpr std::size_t kElements = (kChannels + 1) * kPlane;
  const std::size_t sum_stride = (gpu::soft_splat_sums_bytes(kWidth, kHeight, kChannels) + 255U) & ~255U;
  const std::size_t bytes = indexed ? gpu::indexed_splat_bytes(kWidth, kHeight) : kJobs * sum_stride;
  Buffer source(fixture.source.size() * sizeof(__half));
  Buffer motion(fixture.legacy.size() * sizeof(__half));
  Buffer metric(fixture.metric.size() * sizeof(__half));
  Buffer xy_a(fixture.xy_a.size() * sizeof(float));
  Buffer xy_b(fixture.xy_b.size() * sizeof(float));
  Buffer out(kJobs * kElements * sizeof(__half));
  Buffer scratch(bytes);
  upload(source, half(fixture.source));
  upload(motion, fixture.legacy);
  upload(metric, half(fixture.metric));
  upload(xy_a, fixture.xy_a);
  upload(xy_b, fixture.xy_b);
  gpu::SoftSplatBatch batch{};
  batch.count = kJobs;
  for (int i = 0; i < kJobs; ++i) {
    batch.jobs[i] = {.source = source.ptr,
                     .motion = i == 0 ? motion.ptr : metric.ptr,
                     .width = kWidth,
                     .height = kHeight,
                     .channels = kChannels,
                     .s = 1.0F,
                     .sums = indexed
                                 ? nullptr
                                 : reinterpret_cast<float*>(static_cast<char*>(scratch.ptr) + i * sum_stride),
                     .out = static_cast<__half*>(out.ptr) + i * kElements,
                     .coverage = 1,
                     .flow_xy = static_cast<const float*>(i == 0   ? nullptr
                                                          : i == 1 ? xy_a.ptr
                                                                   : xy_b.ptr)};
  }
  if (indexed)
    check(gpu::launch_indexed_splats(batch, scratch.ptr, bytes, nullptr));
  else
    check(gpu::launch_soft_splat_all(batch, scratch.ptr, bytes, nullptr));
  std::vector<__half> result(kJobs * kElements);
  check(cudaMemcpy(result.data(), out.ptr, result.size() * sizeof(__half), cudaMemcpyDeviceToHost));
  for (int i = 0; i < kJobs; ++i) {
    float error = 0.0F;
    for (std::size_t j = 0; j < kElements; ++j) {
      const float actual = __half2float(result[i * kElements + j]);
      require(std::isfinite(actual), "valeur CUDA non finie");
      error = std::max(error, std::abs(actual - fixture.oracle[i][j]));
    }
    const float edge = __half2float(result[i * kElements + kEdge]);
    require(i == 1 ? edge > 0.99F : edge == 0.0F, "flot arrondi ou projection indexée réutilisée");
    require(error < 0.001F, "erreur face au splat CPU indépendant");
    std::printf("%s travail %d : max %.8g, bord %.8g\n", indexed ? "indexé" : "atomique", i, error, edge);
  }
}
}  // namespace

int main(int argc, char** argv) {
  try {
    const Fixture fixture;
    if (argc == 1) {
      std::puts("Oracle CPU : le bord distingue FP16, FP32 A et FP32 B.");
      return 0;
    }
    require(argc == 2 && std::string_view(argv[1]) == "--local-authorized", "argument inattendu");
    qualify(fixture, false);
    qualify(fixture, true);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
