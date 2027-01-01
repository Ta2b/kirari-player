// The end of the GridNet as one convolution (docs/cuda-kernels.md). Nothing separates its last two layers but
// a PixelShuffle: 64 inputs to 256 outputs, then 64 inputs to the three colours at twice the size. Together
// they are linear: each colour of the four pixels of an input is a sum over the 64 channels of four rows and
// five columns around it, 26 times fewer products than the two layers. The weights are joined at load time,
// in f64; the sums are in f32, since what comes out is the image.
//
// A block goes down strips of the input like those of kernels/conv/strip.cuh: half of its warps make the even
// rows of the output, half the odd ones. The outermost pixels of the image are apart: the last layer reads
// zeros beyond the image there, where the joined weights would add what the first one makes of its own zeros.
// They have weights of their own, and each block makes its share of them after its strips.
#pragma once

#include <array>
#include <cstdint>
#include <cuda_fp16.h>
#include <vector>

#include "gpu/nvidia/kernels/conv/resident.cuh"
#include "gpu/nvidia/kernels/conv/strip.cuh"

namespace kirari::gpu::cuda::gmfss_tail {

using resident::Ring;
using resident::within;

// --- Geometry ---

inline constexpr int kC = 64, kIn = kC / 16, kColours = 3;
inline constexpr int kWarps = 8, kThreads = kWarps * 32;
inline constexpr int kFrags = kWarps / 2, kSpan = 16 * kFrags;  // of a parity, side by side
inline constexpr int kRowTaps = 4, kColTaps = 5, kTaps = kRowTaps * kColTaps;
inline constexpr int kPieces = kC / 8, kLine = kC * 2, kColumns = kSpan + kColTaps - 1,
                     kSlot = kColumns * kLine;
inline constexpr int kAhead = 2, kSlots = kAhead + 1;
// The even row 2y reads the rows y − 2 to y + 1 of the input, the odd one the rows y − 1 to y + 2.
using Way = strip::Descent<kSpan, 2, 2>;
inline constexpr int kShared = kSlots * kSlot + Way::kBytes;
inline constexpr int kWords = kTaps * kIn * 2, kFours = kWords / 4;
// The rows of the output, then its columns: even or odd inside the image, first, last.
inline constexpr int kPlaces = 4;
// After the packed weights, those of the outermost pixels: [row][column][colour][tap][input].
inline constexpr int kPacked = 2 * kFours * 32;  // uint4

struct Params {
  const char* in = nullptr;  // by pixels, 64 halves
  Ring in_ring;
  int in_row = 0;               // bytes
  __half* out = nullptr;        // three planes of 2·fh × 2·fw
  const uint4* w = nullptr;     // Joined::weights
  const float* bias = nullptr;  // Joined::bias, [row][column][colour, 4]
  int fh = 0, fw = 0;
  int y0 = 0, y1 = 0;  // the rows of the input whose two rows of the output are to be written
};

// --- Kernel ---

struct Frag {
  float r[4];
  __device__ __forceinline__ void mma(const std::uint32_t (&a)[4], const std::uint32_t (&b)[2]) {
    ptx::mma_f32(r, a, b[0], b[1]);
  }
};
// Where a slot keeps the piece c of a column: the eight rows an ldmatrix reads on distinct banks.
__host__ __device__ constexpr int at(int column, int c) {
  return column * kLine + ((c ^ (column & 7)) << 4);
}

struct Worker {
  const Params& p;
  const std::uint32_t base;
  const int tid, lane, odd, frag;  // odd: the parity of the rows of the warp

  __device__ __forceinline__ void call(int slot, strip::Spot s) const {
    constexpr int kCalls = kColumns * kPieces;
    const char* const row =
        p.in + static_cast<unsigned long>(p.in_ring.at(s.y)) * static_cast<unsigned>(p.in_row);
#pragma unroll
    for (int i = 0; i < (kCalls + kThreads - 1) / kThreads; ++i) {
      const int rank = i * kThreads + tid;
      if (rank >= kCalls) break;
      const int c = rank / kPieces, piece = rank % kPieces, x = s.x - 2 + c;
      ptx::cp_async16(base + static_cast<std::uint32_t>(slot * kSlot + at(c, piece)),
                      row + x * kLine + 16 * piece, within(s.y, p.fh) && within(x, p.fw));
    }
    ptx::cp_async_commit();
  }

  // The row in v goes to four rows of the output of the warp's parity: it finishes one of them.
  __device__ __forceinline__ void sums(Frag& done, Frag (&late)[kRowTaps - 1],
                                       const std::uint32_t (&w)[kRowTaps][kColTaps][kIn][2],
                                       std::uint32_t v) const {
    Frag sum[kRowTaps] = {{{0.F, 0.F, 0.F, 0.F}}, late[2], late[1], late[0]};
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#pragma unroll
    for (int c = 0; c < kColTaps; ++c) {
      std::uint32_t a[kIn][4];
#pragma unroll
      for (int k = 0; k < kIn; ++k)
        ptx::ldmatrix4(a[k],
                       v + static_cast<std::uint32_t>(at(16 * frag + (lane & 15) + c, 2 * k + (lane >> 4))));
#pragma unroll
      for (int r = 0; r < kRowTaps; ++r) {
        std::uint32_t acc[2] = {0U, 0U};
#pragma unroll
        for (int k = 0; k < kIn; ++k) ptx::mma_f16(acc, a[k], w[r][c][k][0], w[r][c][k][1]);
        const float2 lo = ptx::unpack_half2(acc[0]), hi = ptx::unpack_half2(acc[1]);
        sum[r].r[0] += lo.x;
        sum[r].r[1] += lo.y;
        sum[r].r[2] += hi.x;
        sum[r].r[3] += hi.y;
      }
    }
#else
#pragma unroll
    for (int k = 0; k < kIn; ++k)
#pragma unroll
      for (int c = 0; c < kColTaps; ++c) {
        std::uint32_t a[4];
        ptx::ldmatrix4(a,
                       v + static_cast<std::uint32_t>(at(16 * frag + (lane & 15) + c, 2 * k + (lane >> 4))));
#pragma unroll
        for (int r = 0; r < kRowTaps; ++r) sum[r].mma(a, w[r][c][k]);
      }
#endif
    done = sum[3];
    late[0] = sum[2];
    late[1] = sum[1];
    late[2] = sum[0];
  }

  // The two columns of a lane: its colour, at 2x and 2x + 1. Not those of the outermost pixels.
  __device__ __forceinline__ void store(const Frag& done, const float (&b)[2], strip::Spot s) const {
    const int colour = lane & 3, row = 2 * (s.y - 1 - odd) + odd;
    if (colour >= kColours || row == 0 || row == 2 * p.fh - 1) return;
    __half* const to = p.out + (static_cast<long>(colour) * (2 * p.fh) + row) * (2 * p.fw);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int x = s.x + 16 * frag + (lane >> 2) + 8 * h;
      if (x >= p.fw) continue;
      const __half2 v =
          __floats2half2_rn(__saturatef(done.r[2 * h] + b[0]), __saturatef(done.r[2 * h + 1] + b[1]));
      if (x > 0 && x < p.fw - 1)
        *reinterpret_cast<__half2*>(to + 2 * x) = v;
      else if (x == 0 && p.fw > 1)
        to[1] = __high2half(v);
      else if (x > 0)
        to[2 * x] = __low2half(v);
    }
  }

  // The outermost pixels of the rows of the launch, one per warp: the first and the last row of the image,
  // then the first and the last pixel of the other rows.
  __device__ __forceinline__ void border() const {
    const int across = 2 * p.fw, high = 2 * p.fh, top = p.y0 == 0 ? 1 : 0, bottom = p.y1 == p.fh ? 1 : 0;
    const int whole = (top + bottom) * across, rows = 2 * (p.y1 - p.y0) - top - bottom;
    const resident::Share mine = resident::share(whole + 2 * rows);
    const auto* const weights = reinterpret_cast<const float2*>(p.w + kPacked);
#pragma unroll 1
    for (int i = tid >> 5; i < static_cast<int>(mine.count); i += kWarps) {
      const int rank = static_cast<int>(mine.first) + i, side = rank - whole;
      const int y = side >= 0 ? 2 * p.y0 + top + side / 2 : rank < across && top ? 0 : high - 1;
      const int x = side >= 0 ? (side & 1) * (across - 1) : rank % across;
      const int of_row = y == 0          ? 2
                         : y == high - 1 ? 3
                                         : y & 1,
                of_column = x == 0            ? 2
                            : x == across - 1 ? 3
                                              : x & 1;
      const int place = of_row * kPlaces + of_column;
      float sum[kColours] = {0.F, 0.F, 0.F};
#pragma unroll 1
      for (int tap = 0; tap < kTaps; ++tap) {
        const int from_y = (y >> 1) - 2 + (y & 1) + tap / kColTaps, from_x = (x >> 1) - 2 + tap % kColTaps;
        if (!within(from_y, p.fh) || !within(from_x, p.fw)) continue;
        const float2 v = ptx::unpack_half2(__ldg(reinterpret_cast<const std::uint32_t*>(
            p.in + static_cast<unsigned long>(p.in_ring.at(from_y)) * static_cast<unsigned>(p.in_row) +
            from_x * kLine + 4 * lane)));
#pragma unroll
        for (int o = 0; o < kColours; ++o) {
          const float2 w = __ldg(weights + ((place * kColours + o) * kTaps + tap) * (kC / 2) + lane);
          sum[o] = fmaf(w.y, v.y, fmaf(w.x, v.x, sum[o]));
        }
      }
#pragma unroll
      for (int o = 0; o < kColours; ++o) sum[o] = ptx::warp_sum(sum[o]);
      if (lane >= kColours) continue;
      const float value = lane == 0 ? sum[0] : lane == 1 ? sum[1] : sum[2];
      p.out[(static_cast<long>(lane) * high + y) * across + x] =
          __float2half_rn(__saturatef(value + __ldg(p.bias + place * 4 + lane)));
    }
  }
};

__global__ void __launch_bounds__(kThreads, 1) convolution(Params p) {
  extern __shared__ __align__(128) unsigned char raw[];
  auto* const table = reinterpret_cast<std::uint32_t*>(raw + kSlots * kSlot);
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, odd = tid >> 7;
  const Worker worker{p, ptx::smem_u32(raw), tid, lane, odd, tid >> 5 & 3};
  const int stages = Way::write(table, p.fw, p.y0, p.y1);
  if (stages == 0) return;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < kAhead; ++i) worker.call(i, Way::at(table, i));  // at least five stages
  std::uint32_t w[kRowTaps][kColTaps][kIn][2];
#pragma unroll
  for (int i = 0; i < kFours; ++i) {
    std::uint32_t* const to = &w[0][0][0][0] + 4 * i;
    const uint4 v = __ldg(p.w + (odd * kFours + i) * 32 + lane);
    to[0] = v.x;
    to[1] = v.y;
    to[2] = v.z;
    to[3] = v.w;
  }
  const float* const bias = p.bias + odd * kPlaces * 4 + (lane & 3);
  const float b[2] = {__ldg(bias), __ldg(bias + 4)};
  Frag late[kRowTaps - 1];
#pragma unroll
  for (Frag& f : late) f.r[0] = f.r[1] = f.r[2] = f.r[3] = 0.F;
  ptx::cp_async_wait<kAhead - 1>();
  __syncthreads();

  int slot = 0;
#pragma unroll 1
  for (int s = 0; s < stages; ++s) {
    // The slot read in the stage before takes the row two stages ahead.
    const bool more = s + kAhead < stages;
    if (more) worker.call(slot == 0 ? kSlots - 1 : slot - 1, Way::at(table, s + kAhead));
    const strip::Spot now = Way::at(table, s);
    Frag done;
    worker.sums(done, late, w, worker.base + static_cast<std::uint32_t>(slot * kSlot));
    // The even row of an input is finished one stage before its odd row.
    if (odd != 0 ? now.gives : s + 1 < stages && Way::at(table, s + 1).gives) worker.store(done, b, now);
    if (more)
      ptx::cp_async_wait<kAhead - 1>();
    else
      ptx::cp_async_wait<0>();
    __syncthreads();
    slot = slot == kSlots - 1 ? 0 : slot + 1;
  }
  worker.border();
}

// --- Weights ---

// The two layers, by pixels: first[256][9][64], whose output 4·z + phase is the channel z of a phase of the
// shuffle, and last[3][9][64].
struct Layers {
  const float *first = nullptr, *first_bias = nullptr, *last = nullptr, *last_bias = nullptr;
};
struct Joined {
  std::vector<std::uint32_t> weights;
  std::vector<float> bias;
};

// A colour of a pixel of the output, at a place of its row and of its column: the weights of its 4 × 5 taps
// and its bias. At the edges of the image, without the taps of the last layer that fall beyond.
struct Pixel {
  std::array<double, kTaps * kC> w{};
  double bias = 0.;
};
inline Pixel pixel(const Layers& l, int row, int column, int colour) {
  const auto parity = [](int place) { return place == 0 || place == 2 ? 0 : 1; };
  const auto beyond = [](int place, int tap) { return (place == 2 && tap == 0) || (place == 3 && tap == 2); };
  const int py = parity(row), px = parity(column);
  Pixel made;
  made.bias = l.last_bias[colour];
  for (int tap = 0; tap < 9; ++tap) {
    if (beyond(row, tap / 3) || beyond(column, tap % 3)) continue;
    // What it reads of the shuffled output: a phase of the pixel (dy, dx) of the input.
    const int v = py + tap / 3 + 1, u = px + tap % 3 + 1, dy = v / 2 - 1, dx = u / 2 - 1;
    for (int z = 0; z < kC; ++z) {
      const double last = l.last[static_cast<std::size_t>((colour * 9 + tap) * kC + z)];
      const int output = 4 * z + v % 2 * 2 + u % 2;
      made.bias += last * l.first_bias[output];
      for (int t = 0; t < 9; ++t) {
        const int from =
            (dy + t / 3 + 1 - py) * kColTaps + dx + t % 3 + 1;  // of rows y − 2 + py…, columns x − 2…
        const float* const first = l.first + static_cast<std::size_t>(output * 9 + t) * kC;
        for (int i = 0; i < kC; ++i) made.w[static_cast<std::size_t>(from * kC + i)] += last * first[i];
      }
    }
  }
  return made;
}

inline Joined join(const Layers& layers) {
  constexpr std::size_t kEdge = std::size_t{kPlaces} * kPlaces * kColours * kTaps * kC;
  Joined joined{std::vector<std::uint32_t>(kPacked * 4 + kEdge, 0U),
                std::vector<float>(kPlaces * kPlaces * 4, 0.F)};
  auto* const edge = reinterpret_cast<float*>(joined.weights.data() + kPacked * 4);
  for (int row = 0; row < kPlaces; ++row)
    for (int column = 0; column < kPlaces; ++column)
      for (int colour = 0; colour < kColours; ++colour) {
        const Pixel made = pixel(layers, row, column, colour);
        const int place = row * kPlaces + column;
        joined.bias[static_cast<std::size_t>(place * 4 + colour)] = static_cast<float>(made.bias);
        float* const to = edge + static_cast<std::size_t>(place * kColours + colour) * kTaps * kC;
        for (std::size_t i = 0; i < made.w.size(); ++i) to[i] = static_cast<float>(made.w[i]);
      }
  // The columns of a product: two per colour, the even pixel then the odd one; the fourth colour is empty.
  for (int row = 0; row < 2; ++row)
    for (int lane = 0; lane < 32; ++lane)
      for (int word = 0; word < kWords; ++word) {
        const int n = lane >> 2, colour = n >> 1;
        if (colour >= kColours) continue;
        const int tap = word / (2 * kIn), k = word / 2 % kIn,
                  input = 16 * k + 2 * (lane & 3) + 8 * (word % 2);
        const float* const from =
            edge +
            (static_cast<std::size_t>((row * kPlaces + (n & 1)) * kColours + colour) * kTaps + tap) * kC +
            input;
        const std::uint32_t low = __half_as_ushort(__float2half_rn(from[0]));
        const std::uint32_t high = __half_as_ushort(__float2half_rn(from[1]));
        joined.weights[static_cast<std::size_t>(((row * kFours + word / 4) * 32 + lane) * 4 + word % 4)] =
            low | high << 16U;
      }
  return joined;
}

}  // namespace kirari::gpu::cuda::gmfss_tail
