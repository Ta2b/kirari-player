// SPDX-License-Identifier: MPL-2.0
#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

using HalfBits = std::uint16_t;
struct UInt4 {
  std::uint32_t x, y, z, w;
};
struct Params {
  const HalfBits* in;
  int in_ld;
  long in_plane;
  int ih, iw;
};

struct Collectives {
  sycl::nd_item<1> item;
  std::uint32_t* words;

  int local_id() const { return static_cast<int>(item.get_local_linear_id()); }
  void barrier() const { item.barrier(sycl::access::fence_space::local_space); }
};

// Copie synchrone équivalente à la valeur de cp.async.cg 16, avec mise à zéro du halo.
inline void copy16(HalfBits* dst, const HalfBits* src, bool valid) {
  for (int i = 0; i < 8; ++i)
    dst[i] = valid ? src[i] : HalfBits{0};
}

inline std::uint32_t combine(HalfBits low, HalfBits high) {
  return static_cast<std::uint32_t>(low) | (static_cast<std::uint32_t>(high) << 16);
}

// Distribution de ldmatrix.x4 sans adresse CUDA ni dépendance à la taille du sous-groupe physique.
inline void ldmatrix4(std::uint32_t (&a)[4], const HalfBits* tile, int row_stride, int lane) {
  for (int reg = 0; reg < 4; ++reg) {
    const int row = (lane >> 2) + 8 * (reg & 1);
    const int col = 2 * (lane & 3) + 8 * (reg >> 1);
    const auto* data = tile + row * row_stride + col;
    a[reg] = combine(data[0], data[1]);
  }
}

inline float component(std::uint32_t packed, int index) {
  return static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<HalfBits>(packed >> (16 * index))));
}

enum class Acc { kF32 };
template <Acc A>
struct Frag;
template <>
struct Frag<Acc::kF32> {
  float r[4]{};
  void promote() {}

  // Même ABI des fragments que le mma.sync m16n8k16 FP32, avec calcul scalaire.
  void mma(const Collectives& ctx, const std::uint32_t (&a)[4], std::uint32_t b0,
           std::uint32_t b1) {
    const int lane = ctx.local_id() % 32;
    auto* warp = ctx.words + (ctx.local_id() / 32) * 32 * 6;
    auto* dst = warp + lane * 6;
    for (int reg = 0; reg < 4; ++reg)
      dst[reg] = a[reg];
    dst[4] = b0;
    dst[5] = b1;
    ctx.barrier();
    for (int value = 0; value < 4; ++value) {
      const int row_pair = value >> 1;
      const int column = 2 * (lane & 3) + (value & 1);
      const int a_row = lane >> 2;
      for (int k = 0; k < 16; ++k) {
        const int half_k = k >> 3;
        const int index = (k & 7) >> 1;
        const auto left = warp[6 * (a_row * 4 + index) + row_pair + 2 * half_k];
        const auto right = warp[6 * (column * 4 + index) + 4 + half_k];
        r[value] += component(left, k & 1) * component(right, k & 1);
      }
    }
    ctx.barrier();
  }
};

#include "portable-fragments.hpp"

HalfBits bits(float value) {
  return sycl::bit_cast<HalfBits>(sycl::half(value));
}

template <class T>
T* alloc(std::size_t count, sycl::queue& queue) {
  auto* p = sycl::malloc_shared<T>(count, queue);
  if (!p)
    throw std::bad_alloc();
  return p;
}

template <int S, bool Blocked8, bool Ahead>
bool verify(sycl::queue& queue) {
  constexpr int kh = 3;
  constexpr int kc = 16;
  constexpr int cin = 32;
  constexpr int ct = 16;
  constexpr int rows = 1;
  constexpr int ih = 8;
  constexpr int iw = 60;
  constexpr int y0 = -1;
  constexpr int x0 = -1;
  constexpr int kcs = cin / kc;
  constexpr int taps = kh * kh;
  using G = Geometry<kh, S, rows>;
  constexpr int output_count = G::kTH * kTW * ct;
  constexpr int input_count = ih * iw * cin;

  auto* input = alloc<HalfBits>(input_count, queue);
  auto* weights = alloc<UInt4>(taps * kcs * 32, queue);
  auto* output = alloc<float>(output_count, queue);
  std::vector<float> dense_input(input_count);
  std::vector<float> dense_weights(ct * taps * cin);
  for (int pixel = 0; pixel < ih * iw; ++pixel)
    for (int c = 0; c < cin; ++c) {
      const int dense = pixel * cin + c;
      const int stored = Blocked8 ? ((c / 8) * ih * iw + pixel) * 8 + c % 8 : dense;
      dense_input[dense] = static_cast<float>((dense * 9 + pixel * 7) % 31 - 15) / 32.F;
      input[stored] = bits(dense_input[dense]);
    }
  for (int i = 0; i < ct * taps * cin; ++i)
    dense_weights[i] = static_cast<float>((i * 13 + (i / cin) * 11) % 37 - 18) / 64.F;
  // Même ordre de paquet que pack_weights de RIFE, réservé au test.
  for (int ks = 0; ks < taps * kcs; ++ks)
    for (int lane = 0; lane < 32; ++lane) {
      const int tap = ks / kcs, lane_group = lane >> 2;
      const int k0 = (ks % kcs) * 16 + 2 * (lane & 3);
      const auto pair = [&](int n, int k) {
        const auto* w = dense_weights.data() + (n * taps + tap) * cin + k;
        return combine(bits(w[0]), bits(w[1]));
      };
      weights[ks * 32 + lane] = {
          pair(lane_group, k0), pair(lane_group, k0 + 8),
          pair(lane_group + 8, k0), pair(lane_group + 8, k0 + 8)};
    }

  queue.submit([&](sycl::handler& handler) {
    sycl::local_accessor<HalfBits, 1> tile(G::kIR * G::kIC * (kc + 8), handler);
    sycl::local_accessor<std::uint32_t, 1> words(kThreads * 6, handler);
    handler.parallel_for(sycl::nd_range<1>{kThreads, kThreads}, [=](sycl::nd_item<1> item) {
      auto* staged = tile.template get_multi_ptr<sycl::access::decorated::no>().get();
      Collectives ctx{item, words.template get_multi_ptr<sycl::access::decorated::no>().get()};
      const int lane = ctx.local_id() % 32, warp = ctx.local_id() / 32;
      const Params params{input, cin, ih * iw, ih, iw};
      Frag<Acc::kF32> result[rows * 2][ct / 8];
      for (int q = 0; q < kcs; ++q) {
        load_nhwc<kc, S, G::kIR, G::kIC, Blocked8>(staged, params, q * kc, y0, x0, ctx);
        ctx.barrier();
        accumulate<kc, ct, kh, S, rows, Acc::kF32, Ahead>(
            result, staged, weights, q, kcs, 0, taps, warp, lane, ctx);
        ctx.barrier();
      }
      for (int f = 0; f < rows * 2; ++f)
        for (int nt = 0; nt < ct / 8; ++nt)
          for (int v = 0; v < 4; ++v) {
            const int y = warp * rows + (f >> 1);
            const int x = 16 * (f & 1) + (lane >> 2) + 8 * (v >> 1);
            const int c = nt * 8 + 2 * (lane & 3) + (v & 1);
            output[(y * kTW + x) * ct + c] = result[f][nt].r[v];
          }
    });
  });
  queue.wait_and_throw();

  int mismatches = 0;
  float max_abs = 0;
  for (int y = 0; y < G::kTH; ++y)
    for (int x = 0; x < kTW; ++x)
      for (int o = 0; o < ct; ++o) {
        double expected = 0;
        for (int dy = 0; dy < kh; ++dy)
          for (int dx = 0; dx < kh; ++dx) {
            const int iy = y * S + y0 + dy, ix = x * S + x0 + dx;
            if (iy < 0 || iy >= ih || ix < 0 || ix >= iw)
              continue;
            for (int c = 0; c < cin; ++c)
              expected += static_cast<double>(dense_input[(iy * iw + ix) * cin + c]) *
                          dense_weights[(o * taps + dy * kh + dx) * cin + c];
          }
        const float got = output[(y * kTW + x) * ct + o];
        mismatches += !std::isfinite(got) || got != static_cast<float>(expected);
        max_abs = std::max(max_abs, std::abs(got - static_cast<float>(expected)));
      }

  std::cout << "S=" << S << " Blocked8=" << Blocked8 << " Ahead=" << Ahead
            << " valeurs=" << output_count << " écarts=" << mismatches
            << " erreur_abs_max=" << max_abs << '\n';
  sycl::free(output, queue);
  sycl::free(weights, queue);
  sycl::free(input, queue);
  return mismatches == 0;
}

int main() try {
  sycl::queue queue{sycl::cpu_selector_v};
  if (!queue.get_device().is_cpu())
    throw std::runtime_error("La sonde exige un périphérique CPU");
  std::cout << "Périphérique : "
            << queue.get_device().get_info<sycl::info::device::name>() << '\n';
  bool correct = verify<1, false, false>(queue);
  correct &= verify<2, false, true>(queue);
  correct &= verify<2, true, false>(queue);
  return correct ? 0 : 1;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
