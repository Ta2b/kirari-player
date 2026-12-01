#pragma once

#include <array>
#include <cstdint>
#include <span>

namespace kirari::ncnn_portable {

class KirariContextProbe;

struct TimestampBinding {
  void* buffer;
  std::uint64_t offset;
  std::uint64_t range;
};

void measure_dispatch(const KirariContextProbe& host, void* pipeline, void* layout, void* descriptor_layout,
                      std::span<const TimestampBinding> bindings, std::array<std::uint32_t, 3> groups);

}  // namespace kirari::ncnn_portable
