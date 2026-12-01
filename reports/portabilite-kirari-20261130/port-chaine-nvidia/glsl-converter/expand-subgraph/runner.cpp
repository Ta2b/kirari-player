#include <algorithm>
#include <charconv>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>

#include "gpu/ir/graph.h"
#include "gpu/ir/passes.h"
#include "gpu/vulkan/backend/device_profile.h"
#include "gpu/vulkan/backend/net_alias.h"
#include "gpu/vulkan/backend/net_build.h"
#include "gpu/vulkan/backend/net_engine.h"
#include "gpu/vulkan/backend/net_lower.h"
#include "gpu/vulkan/compute/buffer.h"

namespace {

namespace ir = kirari::gpu::ir;
namespace vk = kirari::gpu::vk;
namespace net = vk::net;
using kirari::Refusal;
using std::filesystem::path;

std::string reason(const Refusal& error) {
  return std::string(kirari::name(error.code)) + " : " + error.detail;
}

template <typename T>
T take(std::expected<T, Refusal> value) {
  if (!value) throw std::runtime_error(reason(value.error()));
  return std::move(*value);
}

void check(std::expected<void, Refusal> value) {
  if (!value) throw std::runtime_error(reason(value.error()));
}

#ifdef KIRARI_CONCAT_PROJECT
#include "concat_project.inc"
#endif

ir::Graph prepare(const path& model, const net::Target& target, bool full) {
  auto graph = take(net::prepare_graph({.onnx = model,
                                       .model_id = "temporalfix-s1-expand-subgraph",
                                       .input_shape = full ? ir::Dims{1, 21, 540, 960} : ir::Dims{}},
                                      target));
#ifdef KIRARI_CONCAT_PROJECT
  if (full) project_concat(graph);
#endif
  return graph;
}

void inspect(const ir::Graph& graph, const net::Program& program, const net::Target& target) {
  const auto memory = take(ir::plan_memory(graph, target.storage_alignment, program.aliases));
  std::cout << "memoire " << memory.arena_bytes << '\n';
  for (std::size_t k = 0; k < graph.tensors.size(); ++k) {
    const auto& alias = program.aliases[k];
    if (alias.parent != ir::kNoTensor)
      std::cout << "alias " << graph.tensors[k].name << ' ' << graph.tensors[alias.parent].name << ' '
                << alias.offset << '\n';
  }
  for (const auto& dispatch : program.dispatches) {
    std::cout << "dispatch " << graph.nodes[dispatch.node].name << ' ' << dispatch.shader;
    for (const auto group : dispatch.groups) std::cout << ' ' << group;
    if (dispatch.shader == "net_expand_f16")
      for (const auto word : dispatch.push) std::cout << ' ' << word;
    std::cout << '\n';
  }
}

void full_blocker(const path& model, bool matrix) {
  const net::Target target{.f16_storage = true,
                           .f16_math = true,
                           .matrix_units = matrix,
                           .matrix_first = matrix,
                           .subgroup_size = 32,
                           .max_shared_memory = 49152,
                           .max_workgroup_invocations = 1024};
  const auto graph = prepare(model, target, true);
  net::Lowerer lowerer(
      graph, target,
      net::plan_aliases(graph, target.storage_alignment, target.concat_in_place, target.split_views));
  std::size_t coopmat = 0;
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    const auto choices = net::candidates(graph, k, target);
    if (!choices) {
      std::cout << "candidats " << graph.nodes[k].name << ' ' << reason(choices.error()) << " après " << k
                << " nœuds, " << coopmat << " choix coopmat\n";
      return;
    }
    if (auto result = lowerer.node(k, choices->front()); !result) {
      std::cout << "abaissement " << graph.nodes[k].name << ' ' << reason(result.error()) << " après " << k
                << " nœuds, " << coopmat << " choix coopmat\n";
      return;
    }
    coopmat += choices->front().variant.starts_with("coopmat") ? 1U : 0U;
  }
  std::cout << "abaissement complet\n";
}

void gather_audit(const path& model, bool matrix, std::uint32_t alignment) {
  const net::Target target{
      .f16_storage = true, .f16_math = true, .matrix_units = matrix, .storage_alignment = alignment};
  const auto graph = prepare(model, target, true);
  auto aliases = net::plan_aliases(graph, alignment, target.concat_in_place, target.split_views);
  (void)take(ir::plan_memory(graph, alignment, aliases));
  net::Lowerer lowerer(graph, target, aliases);
  std::cout << "profil " << matrix << ' ' << alignment << '\n';
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    const auto& node = graph.nodes[k];
    if (node.op != ir::OpKind::Gather) continue;
    const auto choices = take(net::candidates(graph, k, target));
    const auto before = lowerer.program().dispatches.size();
    check(lowerer.node(k, choices.front()));
    const auto& alias = aliases[node.outputs[0]];
    if (alias.parent == node.inputs[0]) {
      if (alias.offset % alignment != 0 || lowerer.program().dispatches.size() != before)
        throw std::runtime_error("alias Gather non aligné ou suivi d'une copie");
      std::cout << "vue " << node.name << ' ' << alias.offset << '\n';
    }
    for (const auto& d : std::span(lowerer.program().dispatches).subspan(before)) {
      std::cout << "segment " << node.name << ' ' << d.shader << ' ' << d.constants.at(0) << ' '
                << d.constants.at(1) << ' ' << d.push.at(0) << '\n';
    }
  }
}

#ifdef KIRARI_CONCAT_PROJECT
void concat_audit(const path& model, bool matrix) {
  const net::Target target{.f16_storage = true, .f16_math = true, .matrix_units = matrix};
  const auto graph = prepare(model, target, true);
  auto aliases = net::plan_aliases(graph, target.storage_alignment, target.concat_in_place, target.split_views);
  (void)take(ir::plan_memory(graph, target.storage_alignment, aliases));
  net::Lowerer lowerer(graph, target, std::move(aliases));
  std::cout << "profil " << matrix << '\n';
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    const auto& node = graph.nodes[k];
    if (node.name != "/aligner/Concat_40" && node.name != "/aligner/Concat_48") continue;
    const auto choices = take(net::candidates(graph, k, target));
    const auto before = lowerer.program().dispatches.size();
    check(lowerer.node(k, choices.front()));
    std::cout << "concat " << node.name << ' ' << graph.tensors[node.outputs.at(0)].name;
    for (const auto id : node.inputs) std::cout << ' ' << graph.tensors[id].name;
    std::cout << '\n';
    for (const auto& d : std::span(lowerer.program().dispatches).subspan(before)) {
      std::cout << "dispatch " << node.name << ' ' << d.shader;
      for (const auto word : d.groups) std::cout << ' ' << word;
      for (const auto word : d.push) std::cout << ' ' << word;
      std::cout << '\n';
    }
  }
}
#endif

std::vector<std::uint32_t> expand_shader;

std::span<const std::uint32_t> specialize(net::Dispatch& dispatch, const net::Target&) {
  return dispatch.shader == "net_expand_f16" ? std::span<const std::uint32_t>(expand_shader)
                                             : std::span<const std::uint32_t>();
}

vk::DeviceUuid parse_uuid(std::string_view text) {
  vk::DeviceUuid uuid{};
  if (text.size() != uuid.size() * 2) throw std::runtime_error("UUID Vulkan invalide");
  for (std::size_t k = 0; k < uuid.size(); ++k) {
    unsigned value{};
    const char* begin = text.data() + k * 2;
    const auto [end, error] = std::from_chars(begin, begin + 2, value, 16);
    if (error != std::errc{} || end != begin + 2) throw std::runtime_error("UUID Vulkan invalide");
    uuid[k] = static_cast<std::uint8_t>(value);
  }
  return uuid;
}

void gpu(const path& fixture, const path& shader, std::string_view uuid_text) {
  const auto uuid = parse_uuid(uuid_text);
  const auto code = take(net::read_file(shader));
  if (code.size() < 20 || code.size() % 4 != 0) throw std::runtime_error("SPIR-V invalide");
  expand_shader.resize(code.size() / 4);
  std::memcpy(expand_shader.data(), code.data(), code.size());
  const auto context = take(vk::VkContext::create({.device = uuid}));
  const auto target = vk::profile_device(*context).target;
  const auto memory = take(vk::MemoryAllocator::create(*context));
  const auto pipelines = take(vk::PipelineCache::create(*context));
  auto graph = prepare(fixture / "subgraph.onnx", target, false);
  auto program = take(net::lower(graph, take(net::default_choices(graph, target)), target));
  inspect(graph, program, target);
  const auto engine =
      take(net::NetEngine::create(*context, *memory, *pipelines, std::move(graph), std::move(program),
                                  {.specialize = specialize, .target = target}));

  std::vector<vk::Buffer> buffers;
  std::vector<vk::BufferView> inputs;
  for (std::size_t k = 0; k < engine->input_names().size(); ++k) {
    const auto bytes = take(net::read_file(fixture / ("input-" + std::to_string(k) + ".f16")));
    if (bytes.size() != engine->input_bytes(k)) throw std::runtime_error("taille entrée différente");
    auto storage = take(vk::Buffer::create(*context, *memory, bytes.size(), vk::MemoryUse::Device));
    check(vk::upload(*context, *memory, storage, 0, bytes));
    inputs.push_back(storage.view());
    buffers.push_back(std::move(storage));
  }
  const auto expected = take(net::read_file(fixture / "output.f16"));
  if (expected.size() != engine->output_bytes(0)) throw std::runtime_error("taille sortie différente");
  auto output = take(vk::Buffer::create(*context, *memory, expected.size(), vk::MemoryUse::Device));
  const std::array outputs{output.view()};
  auto* recording = take(engine->recording(inputs, outputs));
  std::vector<std::byte> received(expected.size());
  for (const auto sentinel : {std::byte{0xa5}, std::byte{0x5a}}) {
    std::ranges::fill(received, sentinel);
    check(vk::upload(*context, *memory, output, 0, received));
    check(context->submit(*recording));
    check(context->wait_on_host(recording->last_run()));
    check(vk::download(*context, *memory, output, 0, received));
    const auto mismatch = std::ranges::mismatch(expected, received);
    if (mismatch.in1 != expected.end())
      throw std::runtime_error("écart à l'octet " + std::to_string(mismatch.in1 - expected.begin()));
  }
  std::cout << "gpu_pass " << expected.size() / 2 << " valeurs, 2 passages, 0 différence\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const std::string_view mode = argc > 1 ? argv[1] : "";
    if (mode == "--inspect" && argc == 3) {
      const net::Target target{.f16_storage = true, .f16_math = true};
      const auto graph = prepare(argv[2], target, false);
      const auto program = take(net::lower(graph, take(net::default_choices(graph, target)), target));
      inspect(graph, program, target);
    } else if (mode == "--full-blocker" && argc == 3) {
      for (const bool matrix : {false, true}) full_blocker(argv[2], matrix);
    } else if (mode == "--gather-audit" && argc == 3) {
      for (const bool matrix : {false, true})
        for (const auto alignment : {4U, 16U, 256U}) gather_audit(argv[2], matrix, alignment);
#ifdef KIRARI_CONCAT_PROJECT
    } else if (mode == "--concat-audit" && argc == 3) {
      for (const bool matrix : {false, true}) concat_audit(argv[2], matrix);
#endif
    } else if (mode == "--run-local-authorized" && argc == 5) {
      gpu(argv[2], argv[3], argv[4]);
    } else {
      throw std::runtime_error("arguments invalides");
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
