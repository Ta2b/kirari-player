// SPDX-License-Identifier: MPL-2.0
#include "convolution.acpp.cpp"

#include <array>
#include <bit>
#include <climits>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

static_assert(CHAR_BIT == 8 && sizeof(int) == 4 && sizeof(float) == 4);
static_assert(std::endian::native == std::endian::little && std::numeric_limits<float>::is_iec559);
static_assert(sizeof(Parameters) == 19 * sizeof(int));

template <class T>
void read(T* data, int count) {
  if (count != 0 && !std::cin.read(reinterpret_cast<char*>(data), sizeof(T) * count))
    throw std::runtime_error("Entrée de sonde tronquée");
}

float* allocate(int count, sycl::queue& queue) {
  if (count == 0)
    return nullptr;
  float* data = sycl::malloc_shared<float>(count, queue);
  if (!data)
    throw std::bad_alloc();
  return data;
}

int main() try {
  sycl::queue queue{sycl::cpu_selector_v, sycl::property::queue::in_order{}};
  if (!queue.get_device().is_cpu())
    throw std::runtime_error("La sonde exige un périphérique CPU");
  std::cerr << "Périphérique SYCL CPU : "
            << queue.get_device().get_info<sycl::info::device::name>() << '\n';
  std::cout.write("CPU\n", 4).flush();
  while (std::cin.peek() != std::char_traits<char>::eof()) {
    Parameters parameters;
    std::array<int, 4> sizes;
    read(&parameters, 1);
    read(sizes.data(), sizes.size());
    const auto [weight_count, bias_count, pixel_count, segment_count] = sizes;
    if (weight_count < 1 || bias_count < 0 || pixel_count < 0 || segment_count < 1)
      throw std::runtime_error("Taille de sonde invalide");

    std::vector<std::array<int, 2>> segments(segment_count);
    int output_count = 0;
    for (auto& segment : segments) {
      read(segment.data(), segment.size());
      const auto [start, count] = segment;
      if (start < 0 || count < 1 || count > INT_MAX - output_count)
        throw std::runtime_error("Intervalle de sortie invalide");
      output_count += count;
    }

    auto* weights = allocate(weight_count, queue);
    auto* biases = allocate(bias_count, queue);
    auto* pixels = allocate(pixel_count, queue);
    auto* output = allocate(output_count, queue);
    read(weights, weight_count);
    read(biases, bias_count);
    read(pixels, pixel_count);
    int offset = 0;
    for (auto [start, count] : segments) {
      launch_convolution(pixels, weights, biases, output + offset, parameters, start, count, &queue);
      offset += count;
    }
    queue.wait_and_throw();
    std::cout.write(reinterpret_cast<const char*>(output), sizeof(float) * output_count).flush();
    sycl::free(output, queue);
    if (pixels)
      sycl::free(pixels, queue);
    if (biases)
      sycl::free(biases, queue);
    sycl::free(weights, queue);
  }
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
