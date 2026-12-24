#include "card_images.h"

#include <algorithm>
#include <cuda_runtime_api.h>
#include <format>

#include <catch2/catch_test_macros.hpp>

#include "node_parity.h"

namespace kirari::test {
namespace {

constexpr std::uint16_t kNan = 0x7e01;

}  // namespace

CardImages::CardImages(const Shape& shape, const std::vector<Values>& images) : shape_(shape) {
  std::vector<std::uint16_t> halves(size(), kNan);
  for (std::size_t i = 0; i < images.size(); ++i) {
    const std::vector<std::uint16_t> pixels = packed(images[i], Layout::kPixels, shape_.channels);
    for (int y = 0; y < shape_.height; ++y)
      std::copy_n(pixels.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(y) * row()), row(),
                  halves.begin() + static_cast<std::ptrdiff_t>(place(static_cast<int>(i), y)));
  }
  REQUIRE(card_.upload(halves.data(), halves.size() * sizeof(std::uint16_t)) == cudaSuccess);
}

std::size_t CardImages::place(int image, int y) const {
  const auto rows = static_cast<std::size_t>(image * (shape_.height + shape_.gaps.rows) + y);
  const auto channels = static_cast<std::size_t>(shape_.channels);
  return shape_.around / sizeof(std::uint16_t) +
         rows * (row() + static_cast<std::size_t>(shape_.gaps.pixels) * channels);
}

void CardImages::check(const std::string& name, const std::vector<Values>& expected, double tolerance) const {
  std::vector<std::uint16_t> halves(size());
  REQUIRE(cudaMemcpy(halves.data(), card_.as<void>(), halves.size() * sizeof(std::uint16_t),
                     cudaMemcpyDeviceToHost) == cudaSuccess);
  for (int i = 0; i < shape_.images; ++i) {
    std::vector<std::uint16_t> pixels;
    for (int y = 0; y < shape_.height; ++y) {
      const auto from = halves.begin() + static_cast<std::ptrdiff_t>(place(i, y));
      const auto to = from + static_cast<std::ptrdiff_t>(row());
      pixels.insert(pixels.end(), from, to);
      std::fill(from, to, kNan);
    }
    check_node(std::format("{}.{}x{}.{}", name, shape_.width, shape_.height, i),
               unpacked(pixels, Layout::kPixels, shape_.height, shape_.width, shape_.channels).v,
               expected[static_cast<std::size_t>(i)].v, tolerance);
  }
  CHECK(std::ranges::all_of(halves, [](std::uint16_t v) { return v == kNan; }));
}

}  // namespace kirari::test
