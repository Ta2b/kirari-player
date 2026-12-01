// SPDX-License-Identifier: MPL-2.0
#include <iostream>
#include <stdexcept>

#include "reorder.acpp.cpp"

template <class Word>
void verify(sycl::queue& queue) {
  constexpr unsigned size = 48;
  auto* source = sycl::malloc_shared<Word>(size, queue);
  auto* destination = sycl::malloc_shared<Word>(size, queue);
  if (!source || !destination) throw std::bad_alloc();
  for (unsigned i = 0; i < size; ++i) source[i] = static_cast<Word>(0x7fc17e19U + 17 * i);
  constexpr CopyArguments copy{{1, 2, 2, 3, 0, 0},
                               {1, 2, 3, 2, 0, 0},
                               {1, 2, 3, 2},
                               {0, 0, 0, 0},
                               {0, 0, 2, 0},
                               {1, 1, -1, 1},
                               0 | (1 << 2) | (3 << 4) | (2 << 6)};
  queue.fill(destination, Word{}, size).wait_and_throw();
  launch_rife_copy(source, destination, copy, 1, 1, &queue);
  queue.wait_and_throw();
  for (unsigned c = 0; c < 2; ++c)
    for (unsigned y = 0; y < 3; ++y)
      for (unsigned x = 0; x < 2; ++x)
        if (destination[c * 6 + y * 2 + x] != source[c * 6 + 3 * x + 2 - y])
          throw std::runtime_error("copie RIFE différente de l'oracle");
  for (unsigned i = 12; i < size; ++i)
    if (destination[i] != 0) throw std::runtime_error("copie RIFE hors plage");
  constexpr DepthArguments depth{{1, 8, 2, 3, 0, 0}, {1, 2, 4, 6, 0, 0}, 2};
  launch_rife_depth(source, destination, depth, 1, 1, &queue);
  queue.wait_and_throw();
  for (unsigned position = 0; position < 6; ++position)
    for (unsigned channel = 0; channel < 8; ++channel) {
      const auto top_left = (position / 3 * 6 + position % 3) * 2;
      const auto cell = channel / 2;
      const auto out = (channel % 2) * 24 + top_left + (cell / 2) * 6 + (cell % 2);
      if (destination[out] != source[channel * 6 + position])
        throw std::runtime_error("DepthToSpace RIFE différent de l'oracle");
    }
  sycl::free(source, queue);
  sycl::free(destination, queue);
}

int main() try {
  sycl::queue queue{sycl::cpu_selector_v, sycl::property::queue::in_order{}};
  if (!queue.get_device().is_cpu()) throw std::runtime_error("périphérique CPU requis");
  verify<std::uint16_t>(queue);
  verify<std::uint32_t>(queue);
  std::cout << "CPU OpenMP : 4 dispatchs, 120 mots identiques et 72 mots de garde intacts\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
