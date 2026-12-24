// What the kernels of GMFlow that keep one block per SM read, laid out on the host
// (nets/gmflow/resident_transformer.cu, nets/gmflow/resident_global.cu): the weights as the fragments of the
// products, the tables of the launches in one buffer.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <vector>

#include "gpu/nvidia/device_buffer.h"

namespace kirari::gpu::cuda::gmflow {

using Words = std::vector<std::uint32_t>;

constexpr std::size_t at(int i) {
  return static_cast<std::size_t>(i);
}

inline std::uint32_t halves(float low, float high) {
  const auto bits = [](float v) { return std::uint32_t{__half_as_ushort(__float2half_rn(v))}; };
  return bits(low) | bits(high) << 16U;
}

// The four words of each lane for the outputs 16n to 16n + 15 and the inputs 16k to 16k + 15 of a product:
// b0 and b1 of the first n8 tile, then of the second. weight(output, input).
template <typename Weight>
void put(Words& out, int n, int k, const Weight& weight) {
  for (int lane = 0; lane < 32; ++lane)
    for (const int tile : {0, 8})
      for (const int half : {0, 8}) {
        const int to = 16 * n + tile + lane / 4, from = 16 * k + half + 2 * (lane % 4);
        out.push_back(halves(weight(to, from), weight(to, from + 1)));
      }
}

// a · b, of rows × inner by inner × columns.
inline std::vector<float> product(const float* a, const float* b, int rows, int inner, int columns) {
  std::vector<double> sums(at(rows) * at(columns), 0.);
  for (int row = 0; row < rows; ++row)
    for (int i = 0; i < inner; ++i) {
      const auto by = static_cast<double>(a[at(row) * at(inner) + at(i)]);
      for (int column = 0; column < columns; ++column)
        sums[at(row) * at(columns) + at(column)] +=
            by * static_cast<double>(b[at(i) * at(columns) + at(column)]);
    }
  return {sums.begin(), sums.end()};
}

// The tables of the launches, placed in one buffer.
class Book {
 public:
  // Where they start in it.
  template <typename T>
  std::size_t add(const std::vector<T>& values) {
    const std::size_t from = bytes_.size();
    const auto* const data = reinterpret_cast<const std::byte*>(values.data());
    bytes_.insert(bytes_.end(), data, data + values.size() * sizeof(T));
    bytes_.resize((bytes_.size() + 15) / 16 * 16);
    return from;
  }
  cudaError_t send(DeviceBuffer& to) const { return to.upload(bytes_.data(), bytes_.size()); }

 private:
  std::vector<std::byte> bytes_;
};

}  // namespace kirari::gpu::cuda::gmflow
