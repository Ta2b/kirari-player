// SPDX-License-Identifier: MPL-2.0
#include <algorithm>
#include <bit>
#include <iostream>
#include <stdexcept>
#include <string>

#include "rife_convolution.acpp.cpp"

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

constexpr unsigned cin = 20, cout = 8, h = 2, w = 4, elements = cout * h * w;
constexpr unsigned direct_lanes = 16, matrix_cin = 32, matrix_cout = 16;
constexpr Shape nhwc_input{cin, h, w, 1, matrix_cin}, nchw_input{cin, h, w, 0, cin};
constexpr Shape nchw_output{cout, h, w, 0, cout}, nhwc_output{cout, h, w, 1, matrix_cout};
constexpr Shape nchw_residual{cout, h, w, 0, cout}, nhwc_residual{cout, h, w, 1, matrix_cout};
constexpr Conv direct{nchw_input, nhwc_output, nchw_residual, 3, 3, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0.2F};

float input_at(unsigned c, unsigned y, unsigned x) {
  return static_cast<float>(static_cast<int>((c * 19 + y * 7 + x * 3) % 17) - 8) / 16;
}
float weight_at(unsigned co, unsigned ci, unsigned ky, unsigned kx) {
  return static_cast<float>(static_cast<int>((co * 13 + ci * 5 + ky * 3 + kx) % 19) - 9) / 16;
}
float bias_at(unsigned c) {
  return static_cast<float>(static_cast<int>(c) - 4) / 8;
}
float residual_at(unsigned c, unsigned y, unsigned x) {
  return static_cast<float>((c + y + x) % 7) / 8;
}

float expected(unsigned co, unsigned y, unsigned x, bool residual) {
  double sum = bias_at(co) + (residual ? residual_at(co, y, x) : 0);
  for (unsigned ci = 0; ci < cin; ++ci)
    for (unsigned iy = 0; iy < h; ++iy)
      for (unsigned ix = 0; ix < w; ++ix) {
        const int ky = static_cast<int>(iy) + 1 - static_cast<int>(y);
        const int kx = static_cast<int>(ix) + 1 - static_cast<int>(x);
        if (ky >= 0 && ky < 3 && kx >= 0 && kx < 3)
          sum += static_cast<double>(input_at(ci, iy, ix)) * weight_at(co, ci, ky, kx);
      }
  const auto rounded = static_cast<float>(sum);
  return rounded < 0 ? rounded * 0.2F : rounded;
}

std::uint16_t oracle_half(float value) {
  return std::bit_cast<std::uint16_t>(sycl::half(value));
}

template <class A, class B>
void check(A actual, B reference, std::string where) {
  if (actual != reference) throw std::runtime_error(std::move(where));
}

void verify(sycl::queue& queue) {
  Memory<float> x32(queue, cin * h * w), w32(queue, 9 * cin * direct_lanes), b32(queue, cout);
  Memory<float> residual(queue, elements), y32(queue, h * w * matrix_cout), partial(queue, elements * 4);
  Memory<std::uint16_t> x16(queue, h * w * matrix_cin), x16_nchw(queue, cin * h * w);
  Memory<std::uint16_t> w16(queue, 9 * matrix_cin * matrix_cout);
  Memory<std::uint16_t> r16(queue, h * w * matrix_cout), y16(queue, h * w * matrix_cout);
  for (unsigned y = 0; y < h; ++y)
    for (unsigned x = 0; x < w; ++x) {
      for (unsigned c = 0; c < cin; ++c) {
        const auto value = input_at(c, y, x);
        x32.data[(c * h + y) * w + x] = value;
        x16_nchw.data[(c * h + y) * w + x] = oracle_half(value);
        x16.data[(y * w + x) * matrix_cin + c] = oracle_half(value);
      }
      for (unsigned c = 0; c < cout; ++c) {
        const auto value = residual_at(c, y, x);
        residual.data[(c * h + y) * w + x] = value;
        r16.data[(y * w + x) * matrix_cout + c] = oracle_half(value);
      }
    }
  for (unsigned co = 0; co < cout; ++co) {
    b32.data[co] = bias_at(co);
    for (unsigned ci = 0; ci < cin; ++ci)
      for (unsigned ky = 0; ky < 3; ++ky)
        for (unsigned kx = 0; kx < 3; ++kx) {
          const auto value = weight_at(co, ci, ky, kx);
          w32.data[((ky * 3 + kx) * cin + ci) * direct_lanes + co] = value;
          w16.data[((ky * 3 + kx) * matrix_cin + ci) * matrix_cout + co] = oracle_half(value);
        }
  }
  launch_conv32(x32.data, w32.data, b32.data, residual.data, y32.data, direct, &queue);
  queue.wait_and_throw();
  for (unsigned y = 0; y < h; ++y)
    for (unsigned x = 0; x < w; ++x)
      for (unsigned c = 0; c < cout; ++c)
        check(y32.data[(y * w + x) * matrix_cout + c], expected(c, y, x, true), "direct FP32");
  auto split = direct;
  split.output = nchw_output;
  split.split = 4;
  split.shuffle = 2;
  launch_conv32(x32.data, w32.data, b32.data, residual.data, partial.data, split, &queue);
  const Reduce reduce{nchw_output, nchw_residual, 4, 1, 2, 0.2F};
  launch_reduce32(partial.data, b32.data, residual.data, y32.data, reduce, 1, 1, &queue);
  queue.wait_and_throw();
  for (unsigned y = 0; y < h; ++y)
    for (unsigned x = 0; x < w; ++x)
      for (unsigned c = 0; c < cout; ++c) {
        const auto cell = c / 2;
        const auto dst = ((c % 2 * h * 2 + y * 2 + cell / 2) * w * 2) + x * 2 + cell % 2;
        check(y32.data[dst], expected(c, y, x, true), "réduction FP32 avec réarrangement");
      }
  auto half = direct;
  half.residual_active = 0;
  launch_conv16(x16_nchw.data, w32.data, b32.data, y16.data, half, &queue);
  queue.wait_and_throw();
  for (unsigned y = 0; y < h; ++y)
    for (unsigned x = 0; x < w; ++x)
      for (unsigned c = 0; c < cout; ++c)
        check(y16.data[(y * w + x) * matrix_cout + c], oracle_half(expected(c, y, x, false)), "direct FP16");
  auto matrix = direct;
  matrix.input = nhwc_input;
  matrix.residual = nhwc_residual;
  matrix.matrix_chunk = 16;
  for (unsigned halo : {0U, 1U}) {
    matrix.matrix_halo = halo;
    matrix.bias_first = halo;
    launch_matrix16(x16.data, w16.data, b32.data, r16.data, y16.data, matrix, &queue);
    queue.wait_and_throw();
    for (unsigned y = 0; y < h; ++y)
      for (unsigned x = 0; x < w; ++x)
        for (unsigned c = 0; c < cout; ++c)
          check(y16.data[(y * w + x) * matrix_cout + c], oracle_half(expected(c, y, x, true)),
                "poids matrice FP16");
  }
  std::cout << "CPU OpenMP : 320 valeurs identiques à un oracle indépendant en coordonnées\n";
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
