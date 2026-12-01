#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <format>
#include <span>
#include <string>
#include <string_view>

#include "gpu/ir/import.h"
#include "gpu/ir/shape.h"
#include "gpu/vulkan/backend/net_build.h"
#include "gpu/vulkan/backend/net_lower.h"

namespace {

int refuse(const kirari::Refusal& error) {
  std::fprintf(stderr, "refus %s : %s\n", std::string(kirari::name(error.code)).c_str(),
               error.detail.c_str());
  return 1;
}

}  // namespace

int main(int argc, char** argv) {
  namespace ir = kirari::gpu::ir;
  namespace net = kirari::gpu::vk::net;
  if (argc < 3 || argc > 5 || std::string_view(argv[2]) != "--vulkan") {
    std::fputs("Usage : lower convolution.onnx --vulkan [--matrices] [--packed]\n", stderr);
    return 2;
  }
  const auto options = std::span(argv + 3, static_cast<std::size_t>(argc - 3));
  const auto has = [options](std::string_view flag) {
    return std::ranges::find(options, flag) != options.end();
  };
  const bool matrices = has("--matrices");
  const bool packed = has("--packed");
  if (options.size() != static_cast<std::size_t>(matrices) + static_cast<std::size_t>(packed)) return 2;
  const net::Target target{.f16_storage = true,
                           .f16_math = matrices,
                           .matrix_units = matrices,
                           .matrix_first = matrices,
                           .subgroup_size = matrices ? 32U : 0U};
  const std::filesystem::path path(argv[1]);
  auto graph = ir::load_onnx_file(path);
  if (!graph) return refuse(graph.error());
  if (auto shapes = ir::infer_shapes(*graph); !shapes) return refuse(shapes.error());
  if (auto prepared = net::engine_passes(*graph, path.string(), true, target); !prepared)
    return refuse(prepared.error());
  if (packed && matrices) {
    for (const auto& node : graph->nodes) {
      if (node.op != ir::OpKind::Conv) continue;
      ir::Tensor& input = graph->tensors[node.inputs.front()];
      if (input.type == ir::DataType::F16 && input.dims.size() == 4) input.layout = ir::Layout::Nhwc16;
    }
  }
  const auto choices = net::default_choices(*graph, target);
  if (!choices) return refuse(choices.error());
  const auto program = net::lower(*graph, *choices, target);
  if (!program) return refuse(program.error());
  const auto shaders = net::shader_hashes(program->dispatches);
  std::printf("Après la préparation Vulkan : %zu nœuds, %zu dispatchs, %zu blobs\n", graph->nodes.size(),
              program->dispatches.size(), program->blobs.size());
  for (const auto& shader : shaders)
    std::puts(std::format("SPIRV {} {:016x}", shader.shader, shader.hash).c_str());
  for (const auto& dispatch : program->dispatches)
    std::printf("Dispatch %u %s %u %u %u\n", dispatch.node, dispatch.shader.c_str(), dispatch.groups[0],
                dispatch.groups[1], dispatch.groups[2]);
}
