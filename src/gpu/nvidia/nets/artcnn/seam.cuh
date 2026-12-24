// The columns that a block of ArtCNN's kernel keeps from a strip for the one on its right
// (nets/artcnn/stream.cuh, plan.h).
#pragma once

#include <cstdint>

#include "gpu/nvidia/kernels/discard.cuh"
#include "gpu/nvidia/nets/artcnn/block.cuh"
#include "gpu/nvidia/nets/artcnn/rows.cuh"

namespace kirari::gpu::cuda::artcnn {

// For a warp that makes an activation, half of its channels: the last pair of columns of its rows, or the
// last two pairs of the last activation. They wait in the memory of the card, by row of stages, a line of the
// L2 for each pair.
template <class S, int kActivation>
class Seam {
 public:
  __device__ __forceinline__ Seam(const Block<S>& b, int half)
      : kept_(b.p.kept + static_cast<long>(blockIdx.x * static_cast<unsigned>(b.p.keep)) * S::kKept +
              S::kept(kActivation, half)),
        keep_(b.p.keep - 1),
        lane_(b.lane),
        to_(b.base + static_cast<unsigned>(shared(b.lane, half))) {}

  // What the left unit of a stage will lack, before it is needed: the memory of the card is far. And before
  // the stage above it, `above`, replaces what the strip on the left has kept of the same rows.
  __device__ __forceinline__ void ask(std::uint32_t above, std::uint32_t stage) {
    if constexpr (!S::kKeeps) return;
    row_ = above_ = make_uint2(0U, 0U);
    if ((stage & kFollows) == 0U) return;
    row_ = *place(stage, kLast ? lane_ >> 4 : point() == 3 ? 1 : 0);
    if (!kLast && (above & kDry) == 0U) above_ = *place(above, point() == 0 ? 0 : 1);
  }
  // With the rows of a unit, before they are counted. A left one gets what it lacks, at the points of the
  // rows as in Giver::rows: far - one, near + one, one - near, two - near.
  __device__ __forceinline__ void pass(std::uint32_t stage, int side, const Row (&rows)[kRows]) const {
    if constexpr (!S::kKeeps) return;
    if (side == 0) {
      const std::uint32_t minus = 0x80008000U, a = !kLast && point() > 1 ? minus : 0U,
                          b = !kLast && point() == 0 ? minus : 0U;
      resident::sts64(to_, plus(above_.x ^ a, row_.x ^ b), plus(above_.y ^ a, row_.y ^ b));
      return;
    }
    if ((stage & (kFollows | kLeaves)) == 0U) return;
    __syncwarp();  // the lanes have asked for what was there
    if ((stage & kLeaves) == 0U) {
      if (lane_ < S::needed(kActivation)) discard_line(at(stage, lane_, 0, 0, 0));
      return;
    }
    const int pair = (lane_ >> 2) + S::needed(kActivation) - 8;
    if (pair < 0) return;
#pragma unroll
    for (int i = 0; i < 2 * kRows; ++i) {
      const Four& v = rows[i >> 1].e[i & 1].h[1];
      *at(stage, pair, lane_ & 3, i >> 1, i & 1) = make_uint2(as_word(v.a), as_word(v.b));
    }
  }

 private:
  static constexpr bool kLast = kActivation == kWide;
  // Eight bytes for each lane, on the left of a strip: a point of the rows, or a row and one of the last two
  // pairs; then a column of the pair, four channels.
  __device__ __forceinline__ static int shared(int lane, int half) {
    const int rows = kLast ? S::kLastFirst + (lane >> 4) * S::kLastPlane : S::plane(lane >> 3);
    return S::before(kActivation, kLast ? 2 - (lane >> 3 & 1) : 1) + rows +
           ((lane >> 2 & 1) * S::kEights + 2 * half + (lane >> 1 & 1)) * S::kRun + 8 * (lane & 1);
  }
  __device__ __forceinline__ int point() const { return lane_ >> 3; }
  // The same in the memory of the card: four channels of a pixel.
  __device__ __forceinline__ uint2* at(std::uint32_t stage, int pair, int four, int row, int column) const {
    return reinterpret_cast<uint2*>(kept_ +
                                    static_cast<long>(static_cast<int>(stage >> kRowAt) & keep_) * S::kKept +
                                    pair * S::kKeptPair + four * 32 + row * 16 + column * 8);
  }
  __device__ __forceinline__ const uint2* place(std::uint32_t stage, int row) const {
    return at(stage, kLast ? lane_ >> 3 & 1 : 0, lane_ & 3, row, lane_ >> 2 & 1);
  }

  char* kept_;
  int keep_, lane_;
  std::uint32_t to_;  // in shared memory
  uint2 row_{0U, 0U}, above_{0U, 0U};
};

}  // namespace kirari::gpu::cuda::artcnn
