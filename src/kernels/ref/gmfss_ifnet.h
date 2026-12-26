// CPU reference, in double, of what comes between the blocks of convolutions of GMFSS Fortuna Union's IFNet
// (spec/gmfss.h): each operator of the ONNX graph (DepthToSpace, bilinear Resizes at half pixels, sums of
// flows and of masks, GridSamples with aligned corners and repeated edges, Concat, sigmoid) is applied at the
// full size of the half images, one after the other, without the kernels' shortcut, which only compute the
// points that the next block's input Resize reads. No fp16 rounding. The kernels are compared with it:
// tests/unit/vk_backend/gmfss_ifnet_test.cpp, tests/unit/backend_cuda/gmfss_ifnet_test.cpp.
#pragma once

#include <array>
#include <span>
#include <vector>

#include "kernels/ref/graph_ops.h"
#include "kernels/spec/gmfss.h"

namespace kirari::kernels::ref {

struct GmfssIfnetState {
  int height = 0;  // of the half images
  int width = 0;
  std::array<std::vector<double>, 2> images;  // three planes each
  double time = 0.0;
  // The flows from the instant to each image, x then y, in pixels, then the mask before its sigmoid: what the
  // blocks so far have found.
  std::array<graph::Plane, 5> motion;
};

// The state before the first block.
GmfssIfnetState gmfss_ifnet_start(int height, int width, std::array<std::vector<double>, 2> images,
                                  double time);
// The input of a block, in planes.
std::vector<double> gmfss_ifnet_input(const GmfssIfnetState& state, int block);
// Adds what a block found: its output in planes, kGmfssIfnetOutputs or the first kGmfssIfnetRead.
void gmfss_ifnet_find(GmfssIfnetState& state, int block, std::span<const double> y);
// The image, three planes, once the four blocks have found theirs.
std::vector<double> gmfss_ifnet_image(const GmfssIfnetState& state);

}  // namespace kirari::kernels::ref
