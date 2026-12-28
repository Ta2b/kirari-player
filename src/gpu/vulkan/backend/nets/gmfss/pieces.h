// What the engines of GMFSS cut in pieces share (pair_engine.h, fusion_engine.h): the key of their Artifact,
// and the check that a network is the piece it should be.
#pragma once

#include <cstddef>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"
#include "gpu/tensor.h"
#include "gpu/vulkan/backend/backend.h"
#include "gpu/vulkan/backend/sched/queue.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/recording.h"
#include "gpu/vulkan/compute/refuse.h"
#include "lower/graph.h"
#include "onnx/onnx_split.h"

namespace kirari::gpu::vk {

// "<kind>:<w>x<h>:<a0>|<a1>…": the fusion's size and the artifacts of the pieces (full paths), in the order
// of their cut.
struct GmfssPiecesKey {
  int height = 0;
  int width = 0;
  std::vector<std::string> artifacts;
};
inline constexpr std::string_view kGmfssPairKind = "gmfss-pair-vk";
inline constexpr std::string_view kNeuflowPairKind = "gmfss-neuflow-pair-vk";
inline constexpr std::string_view kGmfssFusionKind = "gmfss-fusion-vk";
std::string gmfss_pieces_key(std::string_view kind, const GmfssPiecesKey& key);
// Nothing if the key is that of another engine, or unreadable.
std::optional<GmfssPiecesKey> gmfss_pieces_key_parse(std::string_view kind, std::size_t pieces,
                                                     std::string_view text);

// The network has the tensors of `want`, by name and shape, with its types. Refused: InputMismatch.
Done check_gmfss_piece(const lower::Graph& graph, const onnx::SplitPiece& want);
// The network holds this tensor by pixel, sixteen channels by sixteen, and not in planes.
inline bool gmfss_by_pixel(const lower::Graph& graph, lower::TensorId id) {
  return graph.tensors[id].layout == lower::Layout::Nhwc16;
}

// Every output of the network goes by pixel, but for its images.
bool gmfss_all_by_pixel(const lower::Graph& graph);

// What `record` puts in a recording of its own.
std::expected<std::unique_ptr<Recording>, Refusal> gmfss_recording(
    VkContext& context, MemoryAllocator& memory, const std::function<Done(Recorder&)>& record);

// Runs a network once on these tensors.
Done gmfss_submit(BackendQueue& queue, VulkanEngine& network, std::span<const BufferView> inputs,
                  std::span<const BufferView> outputs);

// What a view that holds something of both images, one after the other, holds of `image`, 0 or 1.
inline BufferView gmfss_image_of(const BufferView& both, std::size_t image) {
  return {.buffer = both.buffer, .offset = both.offset + image * (both.size / 2), .size = both.size / 2};
}

// The view of a tensor of an FP16 engine. Refused: InputMismatch (another type or shape, no memory).
std::expected<BufferView, Refusal> gmfss_view(const Tensor& tensor, const Shape& shape,
                                              std::string_view name);

}  // namespace kirari::gpu::vk
