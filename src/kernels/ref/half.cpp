#include "kernels/ref/half.h"

#include <algorithm>
#include <bit>
#include <cstddef>

#if defined(__x86_64__) || defined(_M_X64)
#define KIRARI_F16C 1
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#define KIRARI_TARGET(features)
#else
#include <cpuid.h>
#define KIRARI_TARGET(features) __attribute__((target(features)))
#endif
#endif

namespace kirari::kernels::ref {
namespace {

constexpr std::uint32_t kSignMask = 0x8000'0000U;
constexpr std::uint32_t kInfinity32 = 0x7F80'0000U;
constexpr std::uint32_t kFirstOverflow32 = 0x477F'F000U;   // 65520: rounds to infinity
constexpr std::uint32_t kSmallestNormal32 = 0x3880'0000U;  // 2^−14, smallest normal fp16
constexpr std::uint32_t kInfinity16 = 0x7C00U;
constexpr std::uint32_t kQuietNan16 = 0x7E00U;

// q + 1 if the remainder exceeds half, or equals it with q odd.
constexpr std::uint32_t round_even(std::uint32_t q, std::uint32_t rest, std::uint32_t half) {
  return rest > half || (rest == half && (q & 1U) != 0) ? q + 1 : q;
}

#ifdef KIRARI_F16C
// Intel since Ivy Bridge, AMD since Piledriver. The instructions are encoded like AVX's: the system must save
// the YMM registers (XCR0), even for these, which only use their lower halves.
KIRARI_TARGET("xsave") bool cpu_has_f16c() {
  constexpr unsigned kOsxsaveAvxF16c = 0x3800'0000U;
#ifdef _MSC_VER
  std::array<int, 4> r{};
  __cpuid(r.data(), 1);
  const auto c = static_cast<unsigned>(r[2]);
#else
  unsigned a = 0, b = 0, c = 0, d = 0;
  if (__get_cpuid(1, &a, &b, &c, &d) == 0) return false;
#endif
  return (c & kOsxsaveAvxF16c) == kOsxsaveAvxF16c && (_xgetbv(0) & 6) == 6;
}
bool f16c() {
  static const bool has = cpu_has_f16c();
  return has;
}

// By groups of kLanes; the values converted. Eight at a time gain nothing: memory takes the time.
constexpr std::size_t kLanes = 4;
KIRARI_TARGET("avx,f16c")
std::size_t narrow_f16c(std::span<const float> values, std::span<std::uint16_t> halves) {
  std::size_t i = 0;
  for (; i + kLanes <= values.size(); i += kLanes)
    _mm_storel_epi64(reinterpret_cast<__m128i*>(&halves[i]),
                     _mm_cvtps_ph(_mm_loadu_ps(&values[i]), _MM_FROUND_TO_NEAREST_INT));
  return i;
}
KIRARI_TARGET("avx,f16c")
std::size_t widen_f16c(std::span<const std::uint16_t> halves, std::span<float> values) {
  std::size_t i = 0;
  for (; i + kLanes <= halves.size(); i += kLanes)
    _mm_storeu_ps(&values[i], _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(&halves[i]))));
  return i;
}
#endif

}  // namespace

std::uint16_t float_to_half(float value) {
  const auto bits = std::bit_cast<std::uint32_t>(value);
  const std::uint32_t sign = (bits & kSignMask) >> 16;
  const std::uint32_t magnitude = bits & ~kSignMask;
  std::uint32_t half = 0;
  if (magnitude > kInfinity32) {
    half = kQuietNan16;
  } else if (magnitude >= kFirstOverflow32) {
    half = kInfinity16;
  } else if (magnitude >= kSmallestNormal32) {
    // Exponent rebiased from 127 to 15, mantissa from 23 to 10 bits; a carry passes into the exponent.
    const std::uint32_t q = (((magnitude >> 23) - 112U) << 10) | ((magnitude >> 13) & 0x3FFU);
    half = round_even(q, magnitude & 0x1FFFU, 0x1000U);
  } else {
    // fp16 subnormal: units of 2^−24, i.e. the full mantissa shifted by 126 − exponent.
    const std::uint32_t exponent = magnitude >> 23;
    const std::uint32_t shift = 126U - exponent;
    if (shift < 25U) {
      const std::uint32_t mantissa = (magnitude & 0x7F'FFFFU) | 0x80'0000U;
      half = round_even(mantissa >> shift, mantissa & ((1U << shift) - 1U), 1U << (shift - 1U));
    }
  }
  return static_cast<std::uint16_t>(sign | half);
}

float half_to_float(std::uint16_t bits) {
  const std::uint32_t sign = (std::uint32_t{bits} & 0x8000U) << 16;
  const std::uint32_t exponent = (bits >> 10) & 0x1FU;
  const std::uint32_t mantissa = bits & 0x3FFU;
  if (exponent == 0x1FU) return std::bit_cast<float>(sign | kInfinity32 | (mantissa << 13));
  if (exponent != 0) return std::bit_cast<float>(sign | ((exponent + 112U) << 23) | (mantissa << 13));
  // Zero or subnormal: mantissa × 2^−24, exact in float.
  const float magnitude = static_cast<float>(mantissa) * 0x1p-24F;
  return sign != 0 ? -magnitude : magnitude;
}

void floats_to_halves(std::span<const float> values, std::span<std::uint16_t> halves) {
  std::size_t done = 0;
#ifdef KIRARI_F16C
  if (f16c()) done = narrow_f16c(values, halves);
#endif
  std::ranges::transform(values.subspan(done), halves.subspan(done).begin(), float_to_half);
}

void halves_to_floats(std::span<const std::uint16_t> halves, std::span<float> values) {
  std::size_t done = 0;
#ifdef KIRARI_F16C
  if (f16c()) done = widen_f16c(halves, values);
#endif
  std::ranges::transform(halves.subspan(done), values.subspan(done).begin(), half_to_float);
}

float round_to_half(float value) {
  return half_to_float(float_to_half(value));
}

RgbImage round_to_half(const RgbImage& image) {
  RgbImage out = image;
  for (PlaneF& p : out.planes) {
    for (float& v : p.data) v = round_to_half(v);
  }
  return out;
}

}  // namespace kirari::kernels::ref
