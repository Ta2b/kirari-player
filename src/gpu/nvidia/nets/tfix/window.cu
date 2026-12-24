// The places of a window, and the kernel that lays its middle frame out (window.h).
#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/conv/plan.h"
#include "gpu/nvidia/kernels/texel.cuh"
#include "gpu/nvidia/nets/tfix/window.h"

namespace kirari::gpu::cuda::tfix {
namespace {

using conv_native::align256;

// --- The middle frame ---

constexpr int kThreads = 256;

struct CentreParams {
  const Table* table = nullptr;
  Centre levels[2];  // NOLINT(modernize-avoid-c-arrays): read in the kernel
  int before = 0;    // the blocks of the first one
};

int blocks_of(const Centre& c) {
  return (c.height * (c.width + 2) + kThreads - 1) / kThreads;
}

__global__ void __launch_bounds__(kThreads) centre(const CentreParams p) {
  const bool second = static_cast<int>(blockIdx.x) >= p.before;
  const auto of = [&](auto Centre::* field) { return second ? p.levels[1].*field : p.levels[0].*field; };
  const Level* const level = p.table->frames[kernels::kTfixCenter].levels + (second ? 1 : 0);
  const int i =
      (static_cast<int>(blockIdx.x) - (second ? p.before : 0)) * kThreads + static_cast<int>(threadIdx.x);
  const int columns = of(&Centre::width) + 2, y = i / columns, x = i - y * columns;
  if (y >= of(&Centre::height)) return;
  // The textures give zeros outside the image.
  const float px = static_cast<float>(x) - .5F, py = static_cast<float>(y) + .5F;
  const Texel colours = texel(__ldg(&level->colours), px, py),
              first = texel(__ldg(&level->traits[0]), px, py),
              second_traits = texel(__ldg(&level->traits[1]), px, py);
  *reinterpret_cast<uint4*>(of(&Centre::points) + (static_cast<long>(y) * of(&Centre::row) + x * 16)) =
      make_uint4(colours.pair(0), colours.pair(1) & 0xffffU, first.pair(0), second_traits.pair(0));
}

}  // namespace

// --- The places ---

Places places_at(void* zone, int height, int width) {
  Places p;
  const auto take = [&](std::int64_t bytes) {
    char* const at = reinterpret_cast<char*>(reinterpret_cast<std::uintptr_t>(zone) + p.bytes);
    p.bytes += static_cast<std::size_t>(align256(bytes));
    return at;
  };
  p.table = reinterpret_cast<Table*>(take(sizeof(Table)));
  for (int b = 0; b < kernels::kTfixLevels; ++b) {
    const auto at = static_cast<std::size_t>(b);
    const kernels::TfixDims x = kernels::tfix_block_x(b, height, width),
                            y = kernels::tfix_block_y(b, height, width);
    BlockFlow& f = p.flows[at];
    f.point = b + 1 < kernels::kTfixLevels ? BlockFlow::kPoint : BlockFlow::kPoint / 2;
    f.table_height = y.height;
    f.table_width = y.width;
    f.height = x.height;
    f.width = x.width;
    f.down = static_cast<float>(y.height) / static_cast<float>(x.height);
    f.across = static_cast<float>(y.width) / static_cast<float>(x.width);
    f.table = take(kernels::kTfixSupports * f.next_table());
    if (b == 0) continue;
    f.given = take(kernels::kTfixSupports * f.next_given());
    const auto row = static_cast<int>(align256((x.width + 2) * std::int64_t{16}));
    p.centre[at - 1] = {
        .points = take(std::int64_t{x.height} * row), .height = x.height, .width = x.width, .row = row};
  }
  p.confidence = take(kernels::kTfixSupports * p.flows.back().next_given() / 2);
  return p;
}

cudaError_t launch_centre(const Places& places, cudaStream_t stream) {
  CentreParams p;
  p.table = places.table;
  p.levels[0] = places.centre[0];
  p.levels[1] = places.centre[1];
  p.before = blocks_of(p.levels[0]);
  const int blocks = p.before + blocks_of(p.levels[1]);
  centre<<<static_cast<unsigned>(blocks), kThreads, 0, stream>>>(p);
  return cudaGetLastError();
}

}  // namespace kirari::gpu::cuda::tfix
