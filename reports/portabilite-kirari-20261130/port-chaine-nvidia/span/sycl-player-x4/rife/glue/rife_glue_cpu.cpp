// SPDX-License-Identifier: MPL-2.0
#include <algorithm>
#include <bit>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

#include "rife_glue.acpp.cpp"

namespace {
template <class T>
struct Memory {
  sycl::queue& queue;
  T* data;
  Memory(sycl::queue& q, unsigned n) : queue(q), data(sycl::malloc_shared<T>(n, q)) {
    if (!data) throw std::bad_alloc();
    std::fill_n(data, n, T{});
  }
  ~Memory() { sycl::free(data, queue); }
};

constexpr unsigned side = 4, plane = side * side, small_side = 2, small_plane = small_side * small_side;

std::uint16_t oracle_half(float value) {
  return std::bit_cast<std::uint16_t>(sycl::half(value));
}

template <class T>
void check_plane(const T* plane_data, unsigned n, T expect, const char* stage) {
  if (!std::all_of(plane_data, plane_data + n, [expect](T value) { return value == expect; }))
    throw std::runtime_error(stage);
}

float encoded(unsigned c) {
  return 7.0F + c;
}
float rgb(unsigned c) {
  return static_cast<float>(c) + 1;
}
float t_plane(unsigned c) {
  return c < 6 ? rgb(c) : (c < 14 ? encoded(c - 6) : rgb(6));
}
float y_value(unsigned stage, unsigned c) {
  return static_cast<float>((stage + 1) * (c + 1)) / 8.0F;
}

void verify(sycl::queue& queue) {
  Memory<HalfBits> input(queue, 11 * plane), y3(queue, 52 * small_plane), full(queue, 28 * plane);
  Memory<HalfBits> flow(queue, 4 * plane), mask(queue, plane);
  Memory<float> encode(queue, 8 * plane), cast_output(queue, 6 * plane),
      entry_output(queue, 15 * small_plane);
  Memory<float> early(queue, 28 * small_plane), y0(queue, 52 * small_plane), y1(queue, 52 * small_plane);
  Memory<float> y2(queue, 52 * small_plane);
  for (unsigned c = 0; c < 7; ++c) std::fill_n(input.data + c * plane, plane, oracle_half(rgb(c)));
  for (unsigned c = 0; c < 8; ++c) std::fill_n(encode.data + c * plane, plane, encoded(c));
  for (unsigned c = 0; c < 52; ++c) {
    std::fill_n(y0.data + c * small_plane, small_plane, y_value(0, c / 4));
    std::fill_n(y1.data + c * small_plane, small_plane, y_value(1, c / 4));
    std::fill_n(y2.data + c * small_plane, small_plane, y_value(2, c / 4));
    std::fill_n(y3.data + c * small_plane, small_plane, oracle_half(y_value(3, c / 4)));
  }

  launch_cast(input.data, cast_output.data, 6 * plane, &queue);
  launch_entry(input.data, encode.data, entry_output.data, {side, side, 2, small_side, small_side}, &queue);
  constexpr Glue initial{side,
                         side,
                         2,
                         small_side,
                         small_side,
                         2,
                         {0, 0},
                         {small_side, small_side, small_side, small_side},
                         {small_side, small_side, small_side, small_side},
                         {1, 2, 4, 8}};
  launch_early(input.data, encode.data, early.data, y0.data, y1.data, y1.data, y1.data, initial, &queue);
  Glue later = initial;
  later.reduce = 1;
  later.out_height = later.out_width = side;
  later.flows = 4;
  launch_late(input.data, encode.data, full.data, y0.data, y1.data, y2.data, y3.data, later, &queue);
  launch_finish(full.data, y3.data, flow.data, mask.data, {side, side, small_side, small_side}, &queue);
  queue.wait_and_throw();

  for (unsigned c = 0; c < 6; ++c) check_plane(cast_output.data + c * plane, plane, rgb(c), "cast");
  for (unsigned c = 0; c < 15; ++c)
    check_plane(entry_output.data + c * small_plane, small_plane, t_plane(c), "entrée");
  for (unsigned c = 0; c < 28; ++c) {
    const unsigned k = c >= 24 ? c - 24 : 0;
    const auto early_expected = c < 15   ? t_plane(c)
                                : c < 24 ? y_value(1, 4 + c - 15)
                                         : (y_value(0, k) + 2 * y_value(1, k)) / 2;
    const auto late_expected =
        c < 15   ? t_plane(c)
        : c < 24 ? y_value(3, 4 + c - 15)
                 : y_value(0, k) + 2 * y_value(1, k) + 4 * y_value(2, k) + 8 * y_value(3, k);
    check_plane(early.data + c * small_plane, small_plane, early_expected, "colle précoce");
    check_plane(full.data + c * plane, plane, oracle_half(late_expected), "colle tardive");
    if (c >= 24)
      check_plane(flow.data + k * plane, plane, oracle_half(late_expected + y_value(3, k)), "flot final");
  }
  check_plane(mask.data, plane,
              oracle_half(static_cast<float>(1.0 / (1.0 + std::exp(-double(y_value(3, 4)))))),
              "masque final");
  std::cout << "CPU OpenMP : 796 valeurs identiques après cast, entrée, deux colles et fin mouvement\n";
}
}  // namespace

int main() try {
  sycl::queue queue{sycl::cpu_selector_v, sycl::property::queue::in_order{}};
  if (!queue.get_device().is_cpu()) throw std::runtime_error("périphérique CPU requis");
  verify(queue);
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
