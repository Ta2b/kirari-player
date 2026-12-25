// The weights of ArtCNN in the order of its kernel (shaders/artcnn_weights.glsl): the linear layers folded
// two by two and taken at the points of their transforms (onnx/artcnn_fold.h), in float16, by role of the
// lanes and in the order in which they multiply. On the processor, in f64.
#pragma once

#include <cstdint>
#include <vector>

#include "gpu/vulkan/backend/nets/artcnn/plan.h"
#include "onnx/artcnn_native.h"

namespace kirari::gpu::vk::artcnn {

// net: 16 or 32 channels.
std::vector<std::uint32_t> pack(const onnx::ArtcnnNative& net, const Form& form);

}  // namespace kirari::gpu::vk::artcnn
