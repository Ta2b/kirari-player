#include "gpu/vulkan/backend/nets/gmfss/pieces.h"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <format>
#include <system_error>
#include <utility>

#include "gpu/vulkan/backend/io/kernel_ops_detail.h"
#include "kernels/spec/gmfss.h"
#include "onnx/gmfss_fused.h"

namespace kirari::gpu::vk {

std::string gmfss_pieces_key(std::string_view kind, const GmfssPiecesKey& key) {
  std::string text = std::format("{}:{}x{}:", kind, key.width, key.height);
  for (std::size_t i = 0; i < key.artifacts.size(); ++i) {
    if (i > 0) text += '|';
    text += key.artifacts[i];
  }
  return text;
}

std::optional<GmfssPiecesKey> gmfss_pieces_key_parse(std::string_view kind, std::size_t pieces,
                                                     std::string_view text) {
  if (!text.starts_with(kind) || !text.substr(kind.size()).starts_with(':')) return std::nullopt;
  text.remove_prefix(kind.size() + 1);
  const std::size_t x = text.find('x');
  const std::size_t colon = text.find(':');
  if (x == std::string_view::npos || colon == std::string_view::npos || x > colon) return std::nullopt;
  const std::string_view ws = text.substr(0, x);
  const std::string_view hs = text.substr(x + 1, colon - x - 1);
  GmfssPiecesKey key;
  if (std::from_chars(ws.data(), ws.data() + ws.size(), key.width).ec != std::errc{} ||
      std::from_chars(hs.data(), hs.data() + hs.size(), key.height).ec != std::errc{} ||
      !onnx::gmfss_fusion_size_valid(key.height, key.width))
    return std::nullopt;
  text.remove_prefix(colon + 1);
  while (!text.empty()) {
    const std::size_t bar = text.find('|');
    key.artifacts.emplace_back(text.substr(0, bar));
    if (bar == std::string_view::npos) break;
    text.remove_prefix(bar + 1);
  }
  if (key.artifacts.size() != pieces) return std::nullopt;
  return key;
}

Done check_gmfss_piece(const lower::Graph& graph, const onnx::SplitPiece& want) {
  const auto same = [&](const std::vector<lower::TensorId>& got, const std::vector<onnx::SplitTensor>& list) {
    return std::ranges::equal(got, list, [&](lower::TensorId id, const onnx::SplitTensor& t) {
      const lower::Tensor& tensor = graph.tensors[id];
      return tensor.name == t.name &&
             tensor.type == (t.elem_type == 1 ? lower::DataType::F32 : lower::DataType::F16) &&
             std::ranges::equal(tensor.dims, t.dims);
    });
  };
  if (same(graph.inputs, want.inputs) && same(graph.outputs, want.outputs)) return {};
  return refuse(RefusalCode::InputMismatch,
                std::format("GMFSS in pieces: \"{}\" has other tensors than expected", want.name));
}

bool gmfss_all_by_pixel(const lower::Graph& graph) {
  return std::ranges::all_of(graph.outputs, [&](lower::TensorId id) {
    return graph.tensors[id].dims[1] == kernels::kGmfssImagePlanes || gmfss_by_pixel(graph, id);
  });
}

Done gmfss_submit(BackendQueue& queue, VulkanEngine& network, std::span<const BufferView> inputs,
                  std::span<const BufferView> outputs) {
  auto recording = network.net().recording(inputs, outputs);
  if (!recording) return std::unexpected(recording.error());
  return queue.submit(**recording);
}

std::expected<std::unique_ptr<Recording>, Refusal> gmfss_recording(
    VkContext& context, MemoryAllocator& memory, const std::function<Done(Recorder&)>& record) {
  auto recorder = Recorder::begin(context, memory);
  if (!recorder) return std::unexpected(std::move(recorder.error()));
  if (auto ok = record(*recorder); !ok) return std::unexpected(ok.error());
  return recorder->finish();
}

std::expected<BufferView, Refusal> gmfss_view(const Tensor& tensor, const Shape& shape,
                                              std::string_view name) {
  if (tensor.type != TensorType::F16 || !(tensor.shape == shape) || tensor.handle == 0)
    return refuse(RefusalCode::InputMismatch, std::format("GMFSS: {} of an unexpected shape", name));
  VkDeviceSize bytes = sizeof(std::uint16_t);
  for (const std::int64_t d : shape.dims) bytes *= static_cast<VkDeviceSize>(d);
  return BufferView{.buffer = detail::to_buffer(tensor.handle), .offset = tensor.offset, .size = bytes};
}

}  // namespace kirari::gpu::vk
