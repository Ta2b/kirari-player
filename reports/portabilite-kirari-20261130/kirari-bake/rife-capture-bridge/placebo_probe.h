#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>

#include "core/gpu_device.h"

namespace kirari::media {
class HwDeviceSource;
}

namespace kirari::bake {

// Pont natif, compilé séparément des en-têtes SimpleVK de NCNN.
class PlaceboProbe {
 public:
  struct ReadyPoint {
    std::uintptr_t semaphore;
    std::uint64_t value;
  };

  PlaceboProbe(int width, int height, const std::filesystem::path& ring_shader, bool enable_decode = false,
               bool enable_matrix = false);
  ~PlaceboProbe();

  const GpuDevice& render() const;
  const GpuDevice& engine_render() const;
  const media::HwDeviceSource& decode_device() const;
  ReadyPoint join_decoded(ReadyPoint first, ReadyPoint second);
  std::uintptr_t completion() const;
  std::uint64_t ncnn_submissions() const;
  void render_slot(std::uintptr_t buffer, std::size_t offset, std::size_t bytes,
                   std::uint64_t completion_value, const std::filesystem::path& result);

 private:
  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace kirari::bake
