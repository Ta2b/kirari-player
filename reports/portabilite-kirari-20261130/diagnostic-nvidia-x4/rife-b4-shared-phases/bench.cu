#include "gpu/cuda/backend/rife_fused_kernels.h"
#include "gpu/cuda/backend/rife_native_kernels.cuh"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace kirari::gpu::cuda::rife_native {
cudaError_t probe_finish_four(bool share_horizontal, const Params&, const FusedFinishParams&, cudaStream_t);
}

namespace {

namespace fs = std::filesystem;
namespace rn = kirari::gpu::cuda::rife_native;
using kirari::gpu::cuda::FusedFinishParams;

constexpr int kWidth = 1920;
constexpr int kHeight = 1088;
constexpr int kInputWidth = kWidth / 4;
constexpr int kInputHeight = kHeight / 4;
constexpr int kPlane = kWidth * kHeight;

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

void cuda(cudaError_t result) {
  if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

template <typename T>
std::vector<T> load(const fs::path& path, std::size_t count) {
  require(fs::file_size(path) == count * sizeof(T), "Taille de fixture inattendue");
  std::ifstream in(path, std::ios::binary);
  std::vector<T> result(count);
  require(static_cast<bool>(in.read(reinterpret_cast<char*>(result.data()),
                                    static_cast<std::streamsize>(count * sizeof(T)))),
          "Lecture incomplète");
  return result;
}

template <typename T>
class DeviceBuffer {
 public:
  explicit DeviceBuffer(std::size_t count) { cuda(cudaMalloc(&data_, count * sizeof(T))); }
  ~DeviceBuffer() { cudaFree(data_); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  T* get() const { return data_; }
  void upload(std::span<const T> data) { cuda(cudaMemcpy(data_, data.data(), data.size_bytes(), cudaMemcpyHostToDevice)); }
  void download(std::span<T> data) { cuda(cudaMemcpy(data.data(), data_, data.size_bytes(), cudaMemcpyDeviceToHost)); }

 private:
  T* data_ = nullptr;
};

class Event {
 public:
  Event() { cuda(cudaEventCreate(&event)); }
  ~Event() { cudaEventDestroy(event); }
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;
  cudaEvent_t event = nullptr;
};

struct Job {
  DeviceBuffer<__half> activation{std::size_t{kInputHeight} * kInputWidth * 32};
  DeviceBuffer<__half> accumulated{4U * kPlane};
  DeviceBuffer<uint4> weights{4096};
  DeviceBuffer<float> bias{4U * 64};
  DeviceBuffer<std::uint16_t> flow{4U * kPlane};
  DeviceBuffer<std::uint16_t> mask{kPlane};
  rn::Params p;
  FusedFinishParams f;

  explicit Job(const fs::path& base) {
    activation.upload(load<__half>(base / "activation.f16", std::size_t{kInputHeight} * kInputWidth * 32));
    accumulated.upload(load<__half>(base / "accumulated.f16", 4U * kPlane));
    weights.upload(load<uint4>(base / "cuda_weights.u32", 4096));
    bias.upload(load<float>(base / "bias.f32", 4U * 64));
    p.in = activation.get();
    p.in_ld = p.cin = 32;
    p.iw = p.ow = kInputWidth;
    p.ih = p.oh = kInputHeight;
    p.w = weights.get();
    p.bias = bias.get();
    p.tiles = 2;
    f.x_last = accumulated.get();
    f.x_pitch = 4;
    f.width = kWidth;
    f.height = kHeight;
    f.y_width = kWidth / 2;
    f.y_height = kHeight / 2;
    f.flow = flow.get();
    f.mask = mask.get();
  }

  void run(bool candidate) const { cuda(rn::probe_finish_four(candidate, p, f, nullptr)); }

  void verify(bool candidate, std::span<const std::uint16_t> flow_reference,
              std::span<const std::uint16_t> mask_reference) {
    cuda(cudaMemset(flow.get(), 0x7f, flow_reference.size_bytes()));
    cuda(cudaMemset(mask.get(), 0x7f, mask_reference.size_bytes()));
    run(candidate);
    std::vector<std::uint16_t> f32(flow_reference.size()), m(mask_reference.size());
    flow.download(f32);
    mask.download(m);
    require(std::ranges::equal(f32, flow_reference) && std::ranges::equal(m, mask_reference),
            candidate ? "Parité de la variante groupée refusée" : "Parité du témoin compilé refusée");
  }

  float measure(bool candidate, int iterations) const {
    Event before, after;
    cuda(cudaEventRecord(before.event));
    for (int i = 0; i < iterations; ++i) run(candidate);
    cuda(cudaEventRecord(after.event));
    cuda(cudaEventSynchronize(after.event));
    float elapsed = 0.0F;
    cuda(cudaEventElapsedTime(&elapsed, before.event, after.event));
    return elapsed * 1000.0F / static_cast<float>(iterations);
  }
};

}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc >= 2 && argc <= 3, "usage : bench FIXTURE_CUDA [itérations]");
    int iterations = 0;
    if (argc == 3) {
      const std::string_view text = argv[2];
      const auto parsed = std::from_chars(text.data(), text.data() + text.size(), iterations);
      require(parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size() &&
                  iterations > 0 && iterations <= 512,
              "Itérations hors bornes");
    }
    cudaDeviceProp property{};
    cuda(cudaGetDeviceProperties(&property, 0));
    require(property.major == 8 && property.minor == 9, "La sonde exige SM89");
    const fs::path base = argv[1];
    auto expected_flow = load<std::uint16_t>(base / "expected-flow.f16", 4U * kPlane);
    auto expected_mask = load<std::uint16_t>(base / "expected-mask.f16", kPlane);
    Job job(base);
    job.verify(false, expected_flow, expected_mask);
    job.verify(true, expected_flow, expected_mask);
    std::cout << "SM89, témoin et candidat, mots_capture_exacts=" << 5U * kPlane << '\n';
    if (iterations == 0) return 0;
    for (int i = 0; i < 8; ++i) {
      job.run(false);
      job.run(true);
    }
    cuda(cudaDeviceSynchronize());
    for (int round = 0; round < 4; ++round) {
      const std::array schedule{false, true, true, false};
      for (bool candidate : schedule) {
        std::cout << "round=" << round << " arm=" << (candidate ? "B" : "A")
                  << " mean_us=" << job.measure(candidate, iterations) << '\n';
      }
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
