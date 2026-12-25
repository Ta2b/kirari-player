// The whole of ArtCNN in one launch, in f16 (docs/cuda-kernels.md, "ArtCNN"). One block per SM goes down
// strips of the image, two rows at a stage, and keeps the weights in its registers: the activations stay in
// its shared memory. The memory of the card only sees the frame come in, the enlarged one go out and, with 32
// channels on an RTX 30 or 40, the last columns of a strip for the next one.
//
// The network is folded first (onnx/artcnn_fold.h): its linear layers go two by two into 5×5 ones. What is
// left is a 5×5 of the luma, three 3×3 of C channels, and a last 5×5 that gives the four phases of the
// enlarged luma. An activation follows the first four.
//
// Two warps make a layer, each of them half of its products, and two others bring the image in and out. A
// wide layer has every point of its Winograd transforms in the registers of the same lanes: the sums of a
// pixel never leave them with 16 channels, only for other warps to finish them with 32. A layer is one row
// and one column behind the one before it, so that it only needs what is already there: the last two rows of
// the stage above, and the last pair of columns of the unit on its left.
//
// plan.h: which stages a block goes through. block.cuh: the places in shared memory, the counts by which the
// warps wait for each other. rows.cuh: rows from a layer to the next one. seam.cuh: columns from a strip to
// the next one. wide.cuh, points.cuh: the wide layers with 16 and 32 channels. luma.cuh, first.cuh, last.cuh:
// both ends of the network. image.cuh: the image in and out.
#pragma once

#include <cstdint>

#include "gpu/nvidia/nets/artcnn/block.cuh"
#include "gpu/nvidia/nets/artcnn/first.cuh"
#include "gpu/nvidia/nets/artcnn/image.cuh"
#include "gpu/nvidia/nets/artcnn/last.cuh"
#include "gpu/nvidia/nets/artcnn/points.cuh"
#include "gpu/nvidia/nets/artcnn/wide.cuh"

namespace kirari::gpu::cuda::artcnn {

// The units of a warp, in the order of the strips. inside: its code where no border is near; an RTX 20 has
// the other one everywhere.
template <class S, class Worker>
__device__ __forceinline__ void every_unit(const Block<S>& b, Worker& work) {
  std::uint32_t before = 0U, word = b.word(0);
#pragma unroll 1
  for (int n = 0;; ++n) {
    const Stage s(word);
    if (s.over) break;
    const Words stages{before, word, b.word(n + 1)};
    before = word;
    word = stages.after;
    if (s.dry) {
      work.skip(n, stages);
      continue;
    }
#pragma unroll(kUnits)
    for (int side = 0; side < 2; ++side) work.unit(n, side, s.inside(side), stages);
  }
}

template <class S>
__global__ void __launch_bounds__(kThreads, 1) stream(const Params p) {
  // Each card has its shape (net.cu): the others are not worth the time to compile them.
  if constexpr (S::kRoomy == resident::kTuring) return;
  if constexpr (S::kFollowed && S::kRoomy && S::kKeeps != keeps_columns(kMajor)) return;
  extern __shared__ __align__(256) unsigned char raw[];
  const int warp = warp_number();
  Block<S> b{p, ptx::smem_u32(raw), static_cast<int>(threadIdx.x) & 31};
  // All from zeros: the counts, what is on the left of the strips, and rows that only serve pixels that
  // nobody needs, but would spread if they were not numbers.
#pragma unroll 1
  for (int at = 16 * static_cast<int>(threadIdx.x); at < S::kStagesAt; at += 16 * kThreads)
    ptx::sts128(b.base + at, make_uint4(0U, 0U, 0U, 0U));
  b.cut();
  __syncthreads();
  // Three warps to a scheduler: halves of the two first wide layers and, with 16 channels, of the first one,
  // or of the image with 32; of the last wide layer, of the last one and of what is left. About as many
  // products each.
  const int half = warp & 1, role = warp >> 1;
  switch (role) {
    case 0:
    case 1:
    case 2:
      if constexpr (S::kFollowed) {
        PointsWorker<S>(b, role == 1 ? 2 : role >> 1, half).run();
      } else if (kShort || role != 1) {
        WideWorker<S, false> work(b, kShort ? role * 5 % 3 : role >> 1, half);
        every_unit(b, work);
      } else {
        WideWorker<S, true> work(b, 2, half);
        every_unit(b, work);
      }
      break;
    case 3:
      if constexpr (S::kFollowed) {
        FirstAndFollower<S> work(b, half);
        every_unit(b, work);
      } else {
        image<S>(b, half);
      }
      break;
    case 4:
      if constexpr (S::kFollowed) {
        image<S>(b, half);
      } else {
        FirstWorker<S> work(b, half);
        every_unit(b, work);
      }
      break;
    default: {
      LastWorker<S> work(b, half);
      every_unit(b, work);
      break;
    }
  }
}

}  // namespace kirari::gpu::cuda::artcnn
