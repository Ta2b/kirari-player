#include <bit>
#include <charconv>
#include <cstdint>
#include <iostream>
#include <span>
#include <stdexcept>
#include <stdfloat>
#include <string_view>
#include <vector>

#include <spdlog/sinks/stdout_sinks.h>

#include "core/log.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/sync.h"
#include "native_device.h"
#include "production_screen.h"

namespace {

using namespace kirari;
using bake::ProductionScreenProbe;
namespace vk = gpu::vk;
namespace fs = std::filesystem;

template <typename T>
T checked(std::expected<T, Refusal> value) {
  if (!value) throw std::runtime_error(value.error().detail);
  if constexpr (!std::is_void_v<T>) return std::move(*value);
}

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

std::vector<std::uint16_t> gradient(int width, int height) {
  const auto w = static_cast<std::size_t>(width);
  const auto h = static_cast<std::size_t>(height);
  const auto plane = w * h;
  std::vector<std::uint16_t> rgb(3 * plane);
  const auto half = [](float value) {
    return std::bit_cast<std::uint16_t>(static_cast<std::float16_t>(value));
  };
  for (std::size_t y = 0; y < h; ++y) {
    for (std::size_t x = 0; x < w; ++x) {
      const auto red = static_cast<float>(x) / static_cast<float>(width - 1);
      const auto green = static_cast<float>(y) / static_cast<float>(height - 1);
      const auto i = y * w + x;
      rgb[i] = half(red);
      rgb[plane + i] = half(green);
      rgb[2 * plane + i] = half((red + green) / 2);
    }
  }
  return rgb;
}

void run(const fs::path& shader, const fs::path& snapshot, const fs::path& timestamps, int frames) {
  require(snapshot.filename().string().ends_with(".pq.ppm"), "extension d'instantané HDR .pq.ppm requise");
  install_module_log_sinks({std::make_shared<spdlog::sinks::stderr_sink_mt>()}, spdlog::level::info);
  constexpr int width = 640, height = 360;
  const ProductionScreenProbe::Options options{.video_width = width,
                                               .video_height = height,
                                               .screen = {.title = "Kirari – sonde Wayland HDR",
                                                          .width = width,
                                                          .height = height,
                                                          .screen_stamps = timestamps},
                                               .color = {.range = ColorRange::Full},
                                               .grade = bake::default_anime_grade()};
  ProductionScreenProbe screen(options, shader);
  auto context = checked(vk::VkContext::adopt(bake::detail::borrowed_compute(screen.render())));
  auto memory = checked(vk::MemoryAllocator::create(*context));
  const auto pattern = gradient(width, height);
  const auto bytes = std::as_bytes(std::span(pattern));
  auto buffer = checked(vk::Buffer::create(*context, *memory, bytes.size(), vk::MemoryUse::Device));
  checked(vk::upload(*context, *memory, buffer, 0, bytes));
  auto uploaded = checked(vk::TimelineSemaphore::create(*context, 1));
  const ProductionScreenProbe::RgbBufferView view{reinterpret_cast<std::uintptr_t>(buffer.handle()),
                                                  0,
                                                  bytes.size(),
                                                  {reinterpret_cast<std::uintptr_t>(uploaded.handle()), 1}};
  ProductionScreenProbe::ReadyPoint last;
  bool snapshot_taken = false;
  for (int i = 0; i < frames && screen.pump_events(); ++i) {
    const auto cadence = screen.cadence();
    const bool copy = !snapshot_taken && cadence.submitted > 1;
    const auto receipt = screen.present(view, RingFrame{.pts_us = i * 41'667LL, .repeated = i != 0},
                                        copy ? snapshot : fs::path{});
    last = receipt.input_done;
    snapshot_taken = snapshot_taken || (copy && receipt.timing.presented);
  }
  if (last.value) screen.wait(last);
  const auto cadence = screen.cadence();
  require(snapshot_taken && fs::is_regular_file(snapshot), "instantané de la cible HDR manquant");
  require(cadence.confirmed > 1, "aucune série de présentations Wayland confirmées");
  std::cout << "output=" << screen.output_description() << " submits=" << cadence.submitted
            << " confirmed_observed=" << cadence.confirmed << " submit_fps=" << cadence.submitted_fps
            << " confirmed_observed_fps=" << cadence.confirmed_fps << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string_view(argv[1]) == "--cpu-self-test") {
      const auto grade = kirari::bake::default_anime_grade();
      const auto rgb = gradient(3, 3);
      require(grade.pq.has_value() && grade.sdr_anime.has_value() && rgb.size() == 27 && rgb[1] == 0x3800 &&
                  rgb[11] == 0 && rgb[19] == 0x3400,
              "grade HDR Anime ou préparation RVB indisponible");
      std::cout << "GradeChoice PQ/SDR et préparation RVB vérifiés sans fenêtre\n";
      return 0;
    }
    require(argc == 4 || argc == 5, "usage : screen_smoke RING_SPV SNAPSHOT.pq.ppm STAMPS.tsv [IMAGES]");
    int frames = 90;
    if (argc == 5) {
      const std::string_view value(argv[4]);
      const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), frames);
      require(error == std::errc{} && end == value.data() + value.size() && frames >= 6,
              "nombre d'images invalide");
    }
    run(argv[1], argv[2], argv[3], frames);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
