#include <iostream>
#include <limits>
#include <string_view>

#include "shared_contract.h"

namespace {
using namespace kirari::bake::span_native;
using namespace kirari::bake::span_native::detail;

constexpr std::size_t kAlignment = 256;
constexpr BufferRange input{1, kAlignment, kRgbInputBytes};
constexpr BufferRange output{2, 2 * kAlignment, kRgbOutputBytes};
static_assert(kRgbInputBytes == 12'441'600 && kRgbOutputBytes == 49'766'400);
static_assert(valid_io(input, output, kAlignment));
static_assert(valid_io(input, {input.buffer, kAlignment + kRgbInputBytes, kRgbOutputBytes}, kAlignment));
static_assert(!valid_io(input, {input.buffer, input.offset, kRgbOutputBytes}, kAlignment));
static_assert(!valid_io(input, {output.buffer, output.offset + 4, output.bytes}, kAlignment));
static_assert(!valid_io(input, {output.buffer, output.offset, output.bytes - 2}, kAlignment));
static_assert(!valid_io(input, {output.buffer, std::numeric_limits<std::size_t>::max() - 3, output.bytes},
                        4));
static_assert(!valid_io({0, input.offset, input.bytes}, output, kAlignment));
static_assert(!valid_io(input, output, 0));
static_assert(valid_points({3, 10}, {4, 1}));
static_assert(valid_points({3, 10}, {3, 11}));
static_assert(!valid_points({3, 10}, {3, 10}) && !valid_points({3, 10}, {3, 9}));
static_assert(!valid_points({3, 0}, {4, 1}) && !valid_points({0, 10}, {4, 1}));
static_assert(!valid_points({3, 10}, {4, 0}) && !valid_points({3, 10}, {0, 1}));
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage : check_shared PAQUET_CAPTURE\n";
    return 2;
  }
  try {
    const kirari::GpuDevice missing_device{};
    const kirari::bake::span_native::SharedSpan graph(argv[1], missing_device);
  } catch (const std::exception& error) {
    if (std::string_view(error.what()) == "le lecteur ne fournit pas de VkDevice") {
      std::cout << "contrats_cpu=1 recette_1080p=1 app_sans_device_refuse=1 tailles=12441600,49766400\n";
      return 0;
    }
    std::cerr << error.what() << '\n';
  }
  return 1;
}
