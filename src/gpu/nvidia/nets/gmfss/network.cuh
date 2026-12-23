// GMFSS's small native networks (docs/engines.md), lists of onnx/gmfss_grid.h convolutions: the GridNet of
// the fusion (nets/gmfss/native_net.cu), the FeatureNet and the MetricNet of the pair
// (nets/gmfss/pair_native_net.cu). Two versions plan and launch them. From the RTX 30 on, the resident
// kernels (nets/gmfss/resident.cu), whose layers go down the image by bands. On the RTX 20, which have
// neither their instructions nor their shared memory, the convolutions of kernels/conv/conv.cuh
// (nets/gmfss/plan.cuh). Read by nvcc only (C++20).
#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "onnx/gmfss_grid.h"

namespace kirari::gpu::cuda::gmfss_plan {

inline unsigned blocks_for(long count) {
  return static_cast<unsigned>((count + 255) / 256);
}

// A tensor of a network, and where it starts in the zone.
struct Placed {
  int height = 0;
  int width = 0;
  int channels = 0;
  std::int64_t offset = 0;
};

// What the network takes and returns outside its convolutions. external: the tensors whose memory is given at
// launch (in the order of bound); image: one of them, three FP16 planes (-1: none); written: those of the
// zone filled before the first convolution; kept: those read after the last, the network's outputs.
struct Io {
  std::vector<int> external;
  int image = -1;
  std::vector<int> written;
  std::vector<int> kept;
  int rgb = -1;       // optional final image, in kept
  bool grid = false;  // the GridNet: its three feature inputs come in C8 groups
};

// A network planned for a size: height × width at level 0 (kGmfssFullLevel at twice that).
class Network {
 public:
  virtual ~Network() = default;
  // The placed tensors, then each convolution planned. False and error filled if a convolution goes beyond
  // what the kernels do, or on a CUDA error (weight upload). The weights go through stream.
  virtual bool plan(const onnx::GmfssGrid& grid, const Io& io, cudaStream_t stream, std::string& error) = 0;

  // Bytes of the tensor zone. It is given at launch: two networks can share it.
  virtual std::int64_t zone_bytes() const = 0;
  // Its offset only stands for a tensor written before the first convolution or read after the last.
  virtual Placed tensor(int id) const = 0;
  // A tensor of the zone that starts at zone.
  static __half* at(void* zone, const Placed& t) {
    return reinterpret_cast<__half*>(static_cast<std::uint8_t*>(zone) + t.offset);
  }

  // The last two convolutions run as one, or by bands.
  virtual bool tail() const = 0;

  // The convolutions on stream; bound: the memory of the external tensors, in the order of Io::external. With
  // rgb, tries to write directly into three planes. Returns true if these planes were written.
  virtual bool run(cudaStream_t stream, void* zone, std::span<const void* const> bound,
                   __half* rgb = nullptr) const = 0;
};

// By the kernels the current card runs.
std::unique_ptr<Network> make_network(int height, int width);
std::unique_ptr<Network> make_resident_network(int height, int width);

}  // namespace kirari::gpu::cuda::gmfss_plan
