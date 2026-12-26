// NeuFlow v2 (arXiv 2408.10161) done directly, as tools/gmfss/neuflow_graph.py writes it: what the test of
// its kernels compares a card with. Its weights are drawn at random, under the names of an exported pair: no
// model file is needed.
#pragma once

#include <vector>

#include "lower/onnx_model.h"

namespace kirari::test::neuflow {

// A graph that has the weights only. The activations vary about as much from a layer to the next, and an
// iteration moves the flow by a fraction of a cell.
lower::onnx::Model random_model();

// images: [2][3][height][width]; the flow from the first to the second then back, [2][x, y][height][width],
// in pixels.
std::vector<float> flow_of(const lower::onnx::Model& model, const std::vector<float>& images, int height,
                           int width);

}  // namespace kirari::test::neuflow
