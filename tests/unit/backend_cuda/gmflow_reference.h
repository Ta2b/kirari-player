// GMFlow (arXiv 2111.13680) done directly, in double: what the tests of its kernels compare a card with, on
// CUDA (gmflow_*_test.cpp) and on Vulkan (vk_backend/gmfss_flow_test.cpp). Its weights are drawn at random:
// no model file is needed.
#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include "onnx/gmflow_attention.h"
#include "onnx/gmflow_mlp_plan.h"
#include "onnx/gmflow_propagation_plan.h"

namespace kirari::test::gmflow {

inline constexpr int kModel = onnx::kGmflowModel;  // the channels of a token
inline constexpr int kDirections = 2;              // from image a to image b, then from b to a

struct Size {
  int height = 0, width = 0;
  std::size_t area() const { return static_cast<std::size_t>(height) * static_cast<std::size_t>(width); }
};

// --- Transformer ---

struct Network {
  onnx::GmflowAttention attention;
  onnx::GmflowMlp mlp;
};
// Its six blocks at random weights, whose sums vary about as much as what enters them. With larger products
// of q by k, two tokens would vie for the whole of a softmax, and the roundings of the inputs alone would
// change the output.
Network random_network(std::array<int, 2> splits);

// The tokens of the images, [token][channel].
struct Tokens {
  int channels = kModel;
  std::vector<double> v;
  Tokens(std::size_t count, int depth) : channels(depth), v(count * static_cast<std::size_t>(depth)) {}
  std::size_t count() const { return v.size() / static_cast<std::size_t>(channels); }
  double* row(std::size_t token) { return v.data() + token * static_cast<std::size_t>(channels); }
  const double* row(std::size_t token) const { return v.data() + token * static_cast<std::size_t>(channels); }
};

// Images side by side, each cut into splits × splits windows.
struct Grid {
  int images = 0, height = 0, width = 0, splits = 0;
};

// The six blocks: the softmax over the tokens of the window that were beside it before the shift, the merge,
// the norms, the dense network.
Tokens replay(const Network& net, const Grid& grid, Tokens x);

// --- Matching and propagation of the flow ---

// The neighbours of each token, up to `radius` away: matching keeps those of the image and corrects the flow
// by the mean of their displacements; propagation averages their flows and counts those outside as zero.
std::vector<double> among_neighbours(Size size, const std::vector<float>& query,
                                     const std::vector<float>& keys, const std::vector<float>& flow,
                                     int radius, bool propagation);

// All the tokens of the other image (matching: the mean of their places, less one's own) or of the same one
// (propagation: the mean of their flows).
std::vector<double> among_all(Size size, const std::vector<float>& query, const std::vector<float>& keys,
                              const std::vector<float>& flow, bool propagation);

// W · x + b for each token: what the card computes, or takes for computed.
std::vector<float> projected(const onnx::GmflowProjection& by, const std::vector<float>& tokens);

// --- Convex upsampling ---

inline constexpr int kFactor = 4, kFine = kFactor * kFactor, kNeighbours = 9;

// Each vector of the flow becomes 4 × 4, four times as long: the mean of the nine around it, zero outside the
// image, by the softmax of their logits. logits: [direction][row][column][neighbour][fine place]; the result,
// two planes for each direction.
std::vector<double> enlarged(Size size, const std::vector<double>& logits, const std::vector<float>& flow);

}  // namespace kirari::test::gmflow
