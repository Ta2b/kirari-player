// The images that a kernel under test reads or writes, on the card: one after the other, halves by pixel,
// with what a tensor may have between its rows and between its images (cuda::Gaps), and around them all. What
// is not a pixel holds a NaN: a kernel may read it where its header says so, but it changes nothing, and no
// kernel writes there.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "conv_reference.h"
#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/conv/layer.h"

namespace kirari::test {

class CardImages {
 public:
  struct Shape {
    int images = 1, height = 0, width = 0, channels = 0;
    gpu::cuda::Gaps gaps;
    std::size_t around = 0;  // bytes before the first image, and after the last one
  };
  // For a kernel to write: NaN everywhere.
  explicit CardImages(const Shape& shape) : CardImages(shape, {}) {}
  // For a kernel to read: zeros in the channels that the images do not have.
  CardImages(const Shape& shape, const std::vector<Values>& images);

  void* first() const { return card_.as<std::byte>() + shape_.around; }
  // Once the device is done: each image against the one expected (node_parity.h), and the rest untouched.
  void check(const std::string& name, const std::vector<Values>& expected, double tolerance) const;

 private:
  std::size_t row() const { return static_cast<std::size_t>(shape_.width * shape_.channels); }
  // The first half of a row, then their number.
  std::size_t place(int image, int y) const;
  std::size_t size() const { return place(shape_.images, 0) + shape_.around / sizeof(std::uint16_t); }

  Shape shape_;
  gpu::cuda::DeviceBuffer card_;
};

}  // namespace kirari::test
