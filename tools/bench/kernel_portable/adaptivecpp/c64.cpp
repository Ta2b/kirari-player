// SPAN C64 sur mémoire GPU résidente, convolution SYCL à tuiles de 16 pixels et 32 canaux.
#include <sycl/sycl.hpp>

#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Half = sycl::half;
constexpr int channels = 64;
constexpr int filter_size = 9 * channels * channels;
constexpr int tile_pixels = 16;
constexpr int tile_channels = 32;
constexpr int threads = 64;

void read(std::istream& source, void* dest, std::size_t bytes) {
  if (!source.read(static_cast<char*>(dest), static_cast<std::streamsize>(bytes)))
    throw std::runtime_error("capture de couche tronquée");
}

std::vector<std::uint16_t> read_image(const char* path, int width, int height) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (input.tellg() != 960 * 540 * channels * 2) throw std::runtime_error("activation HWC 960×540×64 attendue");
  std::vector<std::uint16_t> data(width * height * channels);
  for (int y = 0; y < height; ++y) {
    input.seekg(y * 960 * channels * 2);
    read(input, data.data() + y * width * channels, width * channels * 2);
  }
  return data;
}

template <typename T>
struct DeviceArray {
  sycl::queue& queue;
  T* ptr;
  DeviceArray(sycl::queue& q, std::size_t count) : queue(q), ptr(sycl::malloc_device<T>(count, q)) {
    if (!ptr) throw std::bad_alloc();
  }
  DeviceArray(const DeviceArray&) = delete;
  ~DeviceArray() { sycl::free(ptr, queue); }
};

sycl::event convolution(sycl::queue& q, const Half* image, const Half* filter, const float* bias,
                        Half* result, int width, int height) {
  const int blocks_x = (width + tile_pixels - 1) / tile_pixels;
  const int blocks = height * blocks_x * (channels / tile_channels);
  return q.submit([&](sycl::handler& h) {
    sycl::local_accessor<Half, 1> pixels(tile_pixels * channels, h);
    sycl::local_accessor<Half, 1> coeffs(channels * (tile_channels + 1), h);
    h.parallel_for(sycl::nd_range<1>(blocks * threads, threads), [=](sycl::nd_item<1> item) {
      const int lane = item.get_local_linear_id();
      const int block = item.get_group_linear_id();
      const int c0 = block % (channels / tile_channels) * tile_channels;
      const int x0 = block / (channels / tile_channels) % blocks_x * tile_pixels;
      const int y = block / (channels / tile_channels) / blocks_x;
      const int pixel = 2 * (lane / 8);
      const int co = 4 * (lane % 8);
      float sum[2][4] = {};
      for (int tap = 0; tap < 9; ++tap) {
        const int iy = y + tap / 3 - 1;
        for (int p = 0; p < tile_pixels; ++p) {
          const int ix = x0 + p + tap % 3 - 1;
          pixels[p * channels + lane] = static_cast<unsigned>(ix) < static_cast<unsigned>(width) &&
                                                static_cast<unsigned>(iy) < static_cast<unsigned>(height)
                                            ? image[(iy * width + ix) * channels + lane]
                                            : Half(0.f);
        }
        for (int c = 0; c < tile_channels; ++c)
          coeffs[lane * (tile_channels + 1) + c] = filter[((c0 + c) * 9 + tap) * channels + lane];
        item.barrier(sycl::access::fence_space::local_space);
        for (int group = 0; group < channels; group += 16) {
          for (int k = group; k < group + 16; ++k) {
            float w[4];
            for (int c = 0; c < 4; ++c) w[c] = float(coeffs[k * (tile_channels + 1) + co + c]);
            for (int p = 0; p < 2; ++p) {
              const float a = float(pixels[(pixel + p) * channels + k]);
              for (int c = 0; c < 4; ++c) sum[p][c] = sycl::fma(a, w[c], sum[p][c]);
            }
          }
          for (int p = 0; p < 2; ++p)
            for (int c = 0; c < 4; ++c) sum[p][c] = float(Half(sum[p][c]));
        }
        item.barrier(sycl::access::fence_space::local_space);
      }
      for (int p = 0; p < 2; ++p) {
        const int x = x0 + pixel + p;
        if (x >= width) continue;
        for (int c = 0; c < 4; ++c) {
          const float v = sum[p][c];
          const float bounded = sycl::isnan(v) ? 0.f : sycl::clamp(v, -65504.f, 65504.f);
          result[(y * width + x) * channels + c0 + co + c] =
              Half(sycl::clamp(bounded + bias[c0 + co + c], 0.f, 65504.f));
        }
      }
    });
  });
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc != 7) throw std::runtime_error("c64-sycl ACTIVATION POIDS SORTIE LARGEUR HAUTEUR REPETITIONS");
  const int width = std::stoi(argv[4]), height = std::stoi(argv[5]), count = std::stoi(argv[6]);
  if (width <= 0 || width > 960 || height <= 0 || height > 540 || count <= 0 || count > 1000)
    throw std::runtime_error("dimensions ou répétitions invalides");
  auto pixels = read_image(argv[1], width, height);
  std::ifstream weights(argv[2], std::ios::binary | std::ios::ate);
  if (weights.tellg() != filter_size * 2 + channels * 4) throw std::runtime_error("poids KRSC/biais incompatibles");
  weights.seekg(0);
  std::vector<std::uint16_t> filter(filter_size);
  std::vector<float> bias(channels);
  read(weights, filter.data(), filter.size() * 2);
  read(weights, bias.data(), channels * 4);
  sycl::queue q(sycl::gpu_selector_v, [](sycl::exception_list errors) {
    for (auto error : errors) std::rethrow_exception(error);
  }, {sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
  std::cout << "device\t" << q.get_device().get_info<sycl::info::device::name>() << std::endl;
  DeviceArray<Half> a(q, pixels.size()), w(q, filter.size()), out(q, pixels.size());
  DeviceArray<float> b(q, channels);
  q.memcpy(a.ptr, pixels.data(), pixels.size() * 2);
  q.memcpy(w.ptr, filter.data(), filter.size() * 2);
  q.memcpy(b.ptr, bias.data(), channels * 4);
  auto run = [&] { return convolution(q, a.ptr, w.ptr, b.ptr, out.ptr, width, height); };
  run().wait_and_throw();
  std::vector<sycl::event> events;
  for (int i = 0; i < count; ++i) events.push_back(run());
  q.wait_and_throw();
  for (auto& event : events) {
    const auto start = event.get_profiling_info<sycl::info::event_profiling::command_start>();
    const auto end = event.get_profiling_info<sycl::info::event_profiling::command_end>();
    if (start >= end) throw std::runtime_error("événement GPU invalide");
    std::cout << "gpu_us\t" << double(end - start) / 1000 << '\n';
  }
  q.memcpy(pixels.data(), out.ptr, pixels.size() * 2).wait_and_throw();
  if (!std::ofstream(argv[3], std::ios::binary).write(reinterpret_cast<const char*>(pixels.data()), pixels.size() * 2))
    throw std::runtime_error("écriture de la sortie impossible");
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
