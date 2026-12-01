// Harnais hôte du vrai résultat SYCLomatic, sans modification du noyau traduit.
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>
#include <sycl/sycl.hpp>
#include POOL_SOURCE

namespace fs = std::filesystem;
using Bytes = std::vector<std::byte>;
void need(bool x, const char* why) { if (!x) throw std::runtime_error(why); }
Bytes read(const fs::path& path) {
  Bytes b(fs::file_size(path));
  std::ifstream f(path, std::ios::binary);
  need(bool(f.read(reinterpret_cast<char*>(b.data()), static_cast<std::streamsize>(b.size()))), "lecture");
  return b;
}
void write(const fs::path& path, const Bytes& b) {
  need(!fs::exists(path), "sortie déjà présente");
  std::ofstream f(path, std::ios::binary);
  f.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
  f.close();
  need(f.good(), "écriture");
}
struct Usm {
  sycl::queue& q;
  sycl::half* p;
  Usm(sycl::queue& queue, std::size_t n) : q(queue), p(sycl::malloc_device<sycl::half>(n, q)) {
    need(p != nullptr, "allocation USM");
  }
  ~Usm() { try { q.wait(); sycl::free(p, q); } catch (...) {} }
  Usm(const Usm&) = delete;
  Usm& operator=(const Usm&) = delete;
};

int main(int argc, char** argv) try {
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    std::cout << "adaptive-vulkan-pool FIXTURE OUTPUT quality|bench\n";
    return 0;
  }
  need(argc == 4, "arguments");
  const fs::path fixture = argv[1];
  const std::string_view mode = argv[3];
  need(mode == "quality" || mode == "bench", "mode");
  auto shape = read(fixture / "shape.u32");
  need(shape.size() == 32, "shape");
  std::array<std::uint32_t, 8> dims{};
  std::memcpy(dims.data(), shape.data(), shape.size());
  const auto plane = static_cast<std::size_t>(dims[0]) * dims[1];
  auto input = read(fixture / "input.f16");
  auto ref = read(fixture / "pool.ref.f16");
  need(dims[0] && dims[1] && input.size() >= 24 * plane && ref.size() == 6 * plane, "contrat pool");
  std::vector<sycl::device> devices;
  for (const auto& device : sycl::device::get_devices(sycl::info::device_type::gpu))
    if (device.get_backend() == sycl::backend::vk) devices.push_back(device);
  need(devices.size() == 1, "un GPU Vulkan exact, aucun repli");
  const auto device = devices.front();
  const auto name = device.get_info<sycl::info::device::name>();
  need(name.find("NVIDIA GeForce RTX 4070 Ti") != std::string::npos, "GPU attendu");
  std::cout << "DEVICE " << name << " fp16=" << device.has(sycl::aspect::fp16) << '\n';
  auto handler = [](sycl::exception_list errors) { for (const auto& e : errors) std::rethrow_exception(e); };
  const auto props = sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}};
  sycl::queue q(device, handler, props);
  dpct::queue_adapter bridge{.queue = q, .last = std::nullopt};
  Usm x(q, input.size() / 2), y(q, ref.size() / 2);
  Bytes poison(ref.size(), std::byte{0x7e}), actual(ref.size());
  q.memcpy(x.p, input.data(), input.size()).wait_and_throw();
  q.memcpy(y.p, poison.data(), poison.size()).wait_and_throw();
  const auto submit = [&]() {
    need(launch_pool(x.p, y.p, static_cast<int>(dims[1]), static_cast<int>(dims[0]), &bridge) == 0,
         "lanceur traduit");
    need(bridge.last.has_value(), "événement traduit absent");
    return *bridge.last;
  };
  submit().wait_and_throw();
  q.wait_and_throw();
  q.memcpy(actual.data(), y.p, actual.size()).wait_and_throw();
  write(argv[2], actual);
  need(actual == ref, "oracle bit à bit");
  std::cout << "QUALITY exact " << actual.size() / 2 << " codes\n";
  if (mode == "bench") {
    for (unsigned j = 0; j < 5; ++j) submit().wait_and_throw();
    for (unsigned j = 0; j < 32; ++j) {
      const auto a = std::chrono::steady_clock::now();
      auto event = submit();
      event.wait_and_throw();
      const auto b = std::chrono::steady_clock::now();
      const auto start = event.get_profiling_info<sycl::info::event_profiling::command_start>();
      const auto end = event.get_profiling_info<sycl::info::event_profiling::command_end>();
      need(end > start, "horodatage GPU");
      std::cout << "SAMPLE\t" << double(end - start) / 1000.0 << '\t'
                << std::chrono::duration<double, std::micro>(b - a).count() << '\n';
    }
    q.memcpy(actual.data(), y.p, actual.size()).wait_and_throw();
    need(actual == ref, "oracle après chrono");
  }
  return 0;
} catch (const std::exception& e) { std::cerr << "REFUS " << e.what() << '\n'; return 1; }
