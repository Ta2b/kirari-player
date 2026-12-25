// The weights of ArtCNN in the order of its kernels: those of the lanes (shaders/artcnn_weights.glsl), by
// role of the lanes and in the order in which they multiply; those that lanes keep in their registers
// (nets/artcnn/pack_held.cpp), a lane after another; those of the matrix units (nets/artcnn/pack_matrix.cpp),
// a matrix after another. In float16.
#pragma once

#include <cstdint>
#include <vector>

#include "gpu/vulkan/backend/nets/artcnn/plan.h"
#include "onnx/artcnn_native.h"

namespace kirari::gpu::vk::artcnn {

// net: as many channels as the form.
std::vector<std::uint32_t> pack(const onnx::ArtcnnNative& net, const Form& form);
std::vector<std::uint32_t> pack_matrix(const onnx::ArtcnnNative& net);
std::vector<std::uint32_t> pack_held(const onnx::ArtcnnNative& net);

}  // namespace kirari::gpu::vk::artcnn
