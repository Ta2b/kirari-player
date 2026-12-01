#pragma once

#include <algorithm>
#include <bit>
#include <filesystem>
#include <fstream>
#include <ranges>

#include "span_player_assets.inc"

namespace kirari::gpu::vk::net::private_span_replay {

inline std::span<const std::uint32_t> words(std::string_view name) {
  if (name == kBody) return kBodyWords;
  if (name == "span_io_widen") return kWidenWords;
  if (name == "span_io_round") return kRoundWords;
  return {};
}

inline std::expected<bool, std::string> inject(const ir::Graph& graph, Program& program) {
  static_assert(std::endian::native == std::endian::little);
  const bool span = std::ranges::any_of(graph.nodes, [](const auto& node) {
    return node.name == "/conv_1/conv_1.1/eval_conv/Conv";
  });
  if (!span) return false;
  if (graph.inputs.size() != 1 || graph.outputs.size() != 1 || graph.nodes.empty())
    return std::unexpected("interface du SPAN non reconnue");
  const auto input = graph.inputs.front();
  const auto output = graph.outputs.front();
  const auto io = [&](ir::TensorId id, const ir::Dims& dims) {
    return id < graph.tensors.size() && graph.tensors[id].dims == dims && graph.tensors[id].known &&
           graph.tensors[id].type == ir::DataType::F16 && graph.tensors[id].layout == ir::Layout::Nchw;
  };
  if (!io(input, {1, 3, 1080, 1920}) || !io(output, {1, 3, 2160, 3840}))
    return std::unexpected("entrées et sorties SPAN NCHW FP16 requises");

  Program converted;
  converted.scratch_bytes = kArenaBytes;
  for (const auto& asset : kAssets) {
    const auto path = std::filesystem::path(kFixture) / asset.file;
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream || stream.tellg() != static_cast<std::streamoff>(asset.bytes))
      return std::unexpected("constante du rejeu SPAN absente");
    stream.seekg(0);
    std::vector<std::byte> bytes(asset.bytes);
    if (!stream.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size())))
      return std::unexpected("constante du rejeu SPAN incomplète");
    if (!asset.onnx_tensor.empty()) {
      const auto original = std::ranges::find(graph.tensors, asset.onnx_tensor, &ir::Tensor::name);
      if (original == graph.tensors.end() || original->kind != ir::TensorKind::Constant ||
          !std::ranges::equal(std::as_bytes(std::span(original->value.f)), bytes))
        return std::unexpected(std::string("poids SPAN différents : ") + std::string(asset.onnx_tensor));
    }
    converted.blobs.push_back(std::move(bytes));
  }
  converted.dispatches.reserve(kPlan.size());
  for (const auto& saved : kPlan) {
    Dispatch dispatch{.node = 0, .shader = std::string(saved.shader), .groups = saved.groups};
    dispatch.push.assign(saved.push.begin(), saved.push.begin() + saved.push_words);
    for (const auto& binding : std::span(saved.bindings).first(saved.binding_count)) {
      const auto index = binding.kind == BindingKind::Tensor ? (binding.index == 0 ? input : output) : binding.index;
      dispatch.bindings.push_back({binding.kind, index});
    }
    converted.dispatches.push_back(std::move(dispatch));
  }
  program = std::move(converted);
  return true;
}

}  // namespace kirari::gpu::vk::net::private_span_replay
