// Which stages each block of ArtCNN's kernel goes through (nets/artcnn/stream.cuh). Worked out on the
// processor when the network opens.
//
// A strip computes columns that its neighbours have too: a layer lacks what is beyond those that the strip
// itself computed. Unless a block makes the same rows of both, one after the other: it then keeps the last
// columns of the first strip for the second one (nets/artcnn/seam.cuh). For that, the strips make groups,
// whose rows are cut between blocks. Wide groups compute fewer columns twice, but have shorter pieces, each
// of which begins with stages that only serve the rows below: the plan weighs one against the other.
#pragma once

#include <cstdint>
#include <vector>

namespace kirari::gpu::cuda::artcnn {

struct Plan {
  int blocks = 0;
  // By block, `most` words: how many stages it has, then each of them (nets/artcnn/stream.h), then one that
  // computes nothing, for some warps end a unit at the next one; and kOver.
  std::vector<std::uint32_t> words;
  int most = 0;
  // The rows of stages of which a block keeps columns, a power of two. None: 1.
  int keep = 1;
};

// The one that ends first, a block per SM, or several when the stages of one do not fit in its shared memory.
// keeps: whether strips may make groups. Shape: nets/artcnn/stream.h.
template <class S>
Plan plan(int height, int width, int sms, bool keeps);

}  // namespace kirari::gpu::cuda::artcnn
