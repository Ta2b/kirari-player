#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstring>
#include <exception>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "gpu/ir/graph.h"
#include "gpu/vulkan/backend/kernel_ops_detail.h"
#include "gpu/vulkan/backend/net_artifact.h"
#include "gpu/vulkan/backend/net_build.h"
#include "gpu/vulkan/backend/net_lower.h"
#include "gpu/vulkan/backend/vulkan_backend.h"
#include "gpu/vulkan/compute/buffer.h"
#include "kirari_vk_backend_spirv.h"
#include "prepare/sha256.h"

namespace {
namespace fs = std::filesystem;
using namespace kirari;
using namespace kirari::gpu;
using namespace kirari::gpu::vk;
using namespace std::chrono_literals;

constexpr Shape kX{{1, 3, 1080, 1920}}, kY{{1, 3, 2160, 3840}};
constexpr std::string_view kModel = "b308e93c3dda3c4f9f968295b2b7b8d1c0583a711bca53a08d51134d9d1cbd5c";
constexpr std::string_view kModule = "070e4bc1bb1dc29abffa9ca48d31bc303bab7a8b6c645565ed107446fb6dc664";
constexpr std::string_view kStrided = "d56b0729ad05c4d2dcc9e4176052db52ebb8f873b1c69ca4676739f51154b572";
constexpr std::string_view kAcc16 = "8d354866adcb418e8f478ac36f0452f6863adf823f1620c9f1d2fcb5171f7d0a";
constexpr std::string_view kInput = "8c8b55645d1aec50a10d960b8f278f20fe2bfbbdf3ffc3eeef58cca7c41d137f";
constexpr std::array<std::uint8_t, 16> kRtx{
    0x73, 0x4b, 0x8f, 0x77, 0x02, 0x47, 0xbd, 0x1e, 0x82, 0xeb, 0x5a, 0x94, 0xbb, 0x03, 0x1e, 0x31};
std::vector<std::uint32_t> shader, strided_shader, acc16_shader;
std::vector<std::uint32_t> eligible;
std::size_t changed = 0;

void need(bool correct, std::string_view why) {
  if (!correct) throw std::runtime_error(std::string(why));
}

template <class T>
T take(std::expected<T, Refusal> value) {
  if (!value) throw std::runtime_error(value.error().detail);
  return std::move(*value);
}

void ok(Done value) {
  if (!value) throw std::runtime_error(value.error().detail);
}

std::string hash(std::span<const std::byte> bytes) {
  prepare::Sha256 sha;
  sha.update(bytes);
  return sha.hex();
}

bool site(std::string_view node) {
  return node.starts_with("/block_") &&
         (node.ends_with("/c1_r/eval_conv/Conv") || node.ends_with("/c2_r/eval_conv/Conv"));
}

bool acc16(const net::Dispatch& d) { return d.shader == "net_conv_coopmat_acc16"; }

bool compatible(const net::Dispatch& d) {
  const auto& c = d.constants;
  const auto& b = d.bindings;
  return (d.shader == "net_conv_coopmat_f16" || acc16(d)) && c.size() == 40 && b.size() == 6 && d.push.empty() &&
         d.groups == std::array<std::uint32_t, 3>{60, 17, 1} && (d.subgroup == 0 || d.subgroup == 32) &&
         c[0] == 1 && c[1] == 1 && c[3] == 1 && c[4] == 1 && (c[6] == 64 || c[6] == 256) && (c[7] == 64 || c[7] == 256) &&
         c[9] == 1 && c[10] == 64 && c[11] == 540 && c[12] == 960 && c[13] == 64 &&
         c[14] == 540 && c[15] == 960 && c[16] == 3 && c[17] == 3 &&
         c[18] == 1 && c[19] == 1 && c[20] == 1 && c[21] == 1 && c[22] == 1 && c[23] == 1 &&
         c[24] == 1 && c[25] == 1 && c[29] == 0 && c[30] == 4 && c[31] == 256 && c[32] == 32 &&
         c[33] == 16 && c[34] == 0 && c[36] == 0 && c[37] == 0 && c[38] == 1 && c[39] == 0 &&
         b[0].kind == net::BindingKind::Tensor && b[1].kind == net::BindingKind::Blob &&
         b[2].kind == net::BindingKind::Blob && b[3].kind == net::BindingKind::Dummy &&
         b[4].kind == net::BindingKind::Dummy && b[5].kind == net::BindingKind::Tensor;
}

bool strided(const net::Dispatch& d) { return d.constants[6] != 64 || d.constants[7] != 64; }

std::span<const std::uint32_t> specialize(net::Dispatch& d, const net::Target&) {
  if (!std::ranges::contains(eligible, d.node)) return {};
  need(compatible(d), "ABI HALO différente");
  const bool half = acc16(d);
  const bool alias = strided(d);
  const auto& module = half ? acc16_shader : alias ? strided_shader : shader;
  need(!module.empty(), "Module de précision correspondant absent");
  d.shader = half ? "span_halo_relu_acc16_slang" : alias ? "span_halo_relu_strided_slang" : "span_halo_relu_slang";
  d.push = {960, 540};
  if (alias || half) d.push.insert(d.push.end(), {d.constants[6], d.constants[7]});
  d.constants.clear();
  ++changed;
  return module;
}

void load_shader(const fs::path& path, std::string_view digest, std::vector<std::uint32_t>& target) {
  auto raw = take(net::read_file(path));
  need(raw.size() % 4 == 0 && hash(raw) == digest, "Module HALO différent de l'empreinte attendue");
  target.resize(raw.size() / sizeof(std::uint32_t));
  std::memcpy(target.data(), raw.data(), raw.size());
}

void endpoint(const ir::Tensor& t, const Shape& s) {
  need(t.type == ir::DataType::F16 && t.layout == ir::Layout::Nchw &&
         std::ranges::equal(t.dims, s.dims), "Frontière FP16 NCHW différente");
}

void plan(const net::ArtifactData& data, std::string_view arm) {
  need(data.model_sha256 == kModel && data.fp16 && data.graph.inputs.size() == 1 &&
           data.graph.outputs.size() == 1 && data.dispatches.size() == 36,
       "Artefact SPAN Balanced 1080p différent");
  endpoint(data.graph.tensors.at(data.graph.inputs[0]), kX);
  endpoint(data.graph.tensors.at(data.graph.outputs[0]), kY);
  std::size_t cuts = 0;
  bool catalog_ok = true;
  for (const auto& module : data.shaders) {
    const auto known = net::spirv::words(module.shader);
    if (known.empty() || net::spirv_hash(known) != module.hash) {
      catalog_ok = false;
      std::cout << "shader-catalog-mismatch " << module.shader << '\n';
    }
  }
  for (const auto& d : data.dispatches) {
    const auto& n = data.graph.nodes.at(d.node);
    if (!site(n.name)) continue;
    const bool match = compatible(d);
    ++cuts;
    if (match && (arm == "all" || (arm == "dense" && !strided(d)) ||
                  (arm == "b3" && !strided(d) && n.name.starts_with("/block_3/"))))
      eligible.push_back(d.node);
    std::cout << "cut " << d.node << ' ' << n.name << " halo=" << match << " "
              << d.shader << " choice=" << data.choices.at(d.node).variant << " ";
    for (auto v : data.choices.at(d.node).tuning) std::cout << v << ',';
    if (match) std::cout << " pitch=" << d.constants[6] << '/' << d.constants[7];
    if (!match) {
      std::cout << " groups=";
      for (auto v : d.groups) std::cout << v << ',';
      std::cout << " subgroup=" << d.subgroup << " constants=";
      for (auto v : d.constants) std::cout << v << ',';
      std::cout << " bindings=";
      for (auto v : d.bindings) std::cout << unsigned(v.kind) << ':' << v.index << ',';
    }
    std::cout << '\n';
  }
  need(cuts == 16, "Nombre de coupes C1/C2 inattendu");
  need(catalog_ok, "Catalogue SPIR-V de l'artefact différent du binaire");
  const std::size_t count = arm == "b3" ? 2 : arm == "dense" ? 12 : 16;
  need(arm == "stock" || eligible.size() == count, "Coupes HALO sélectionnées incomplètes");
  if (arm == "stock") eligible.clear();
  std::cout << "contract model=" << data.model_sha256 << " device=" << data.device_key
            << " dispatches=" << data.dispatches.size() << " substitutions=" << eligible.size() << '\n';
}

void admit_view(const net::Program& program, const ir::Graph& graph, ir::TensorId id, std::uint32_t pitch) {
  const auto& tensor = graph.tensors.at(id);
  need(tensor.type == ir::DataType::F16 && tensor.layout == ir::Layout::Nhwc16 &&
           std::ranges::equal(tensor.dims, std::array{1, 64, 540, 960}), "Vue intermédiaire HALO différente");
  if (pitch == 64) return;
  need(!program.aliases.empty() && program.aliases.at(id).channel_slab, "Vue stridée sans alias Concat");
  std::uint64_t offset = 0;
  auto root = id;
  for (std::size_t hops = 0; program.aliases.at(root).parent != ir::kNoTensor; ++hops) {
    need(hops < graph.tensors.size(), "Cycle d'alias");
    offset += program.aliases.at(root).offset;
    root = program.aliases.at(root).parent;
  }
  constexpr std::uint64_t pixels = 960 * 540;
  const auto storage = ir::storage_bytes(graph.tensors.at(root));
  need(root != id && offset % 16 == 0 && offset <= storage &&
           ((pixels - 1) * pitch + 64) * 2 <= storage - offset, "Étendue de l'alias HALO insuffisante");
  std::cout << "alias tensor=" << id << " root=" << root << " byte_offset=" << offset << " pitch=" << pitch
            << " view_bytes=" << storage - offset << '\n';
}

void admit_blobs(const net::Program& program, const ir::Graph& graph) {
  for (const auto& d : program.dispatches) {
    if (!std::ranges::contains(eligible, d.node)) continue;
    need(compatible(d) && program.blobs.at(d.bindings[1].index).size() == 9 * 64 * 64 * 2 &&
             program.blobs.at(d.bindings[2].index).size() == 64 * 4,
         "Dimensions des poids et biais HALO différentes");
    admit_view(program, graph, d.bindings[0].index, d.constants[6]);
    admit_view(program, graph, d.bindings[5].index, d.constants[7]);
  }
}

void cpu_lower(const net::ArtifactData& data) {
  net::Target target{.f16_storage = true, .f16_math = true, .matrix_units = true,
                     .matrix_first = true, .matrix_f16_acc = true, .subgroup_size = 32,
                     .subgroup_min = 32, .subgroup_max = 32, .max_push_constants = 256,
                     .max_shared_memory = 49152, .max_workgroup_invocations = 1024};
  for (unsigned alignment : {4U, 8U, 16U, 32U, 64U, 128U, 256U}) {
    target.storage_alignment = alignment;
    auto program = net::lower(data.graph, data.choices, target);
    if (!program || program->dispatches != data.dispatches) continue;
    admit_blobs(*program, data.graph);
    for (auto& d : program->dispatches) {
      auto old = d;
      const auto translated = specialize(d, target);
      if (translated.empty()) {
        need(d == old, "Un dispatch hors C1/C2 a été modifié");
      } else {
        need(d.bindings == old.bindings && d.groups == old.groups && d.subgroup == old.subgroup,
             "Une substitution a modifié un contrat de liaison");
      }
    }
    need(changed == eligible.size(), "Nombre de substitutions du prévol différent");
    std::cout << "lower_exact=1 synthetic_alignment=" << alignment << " applied=" << changed << '\n';
    return;
  }
  need(false, "Le profil CPU ne reproduit pas l'artefact");
}

void write(const fs::path& out, std::span<const std::byte> data) {
  std::ofstream f(out, std::ios::binary);
  need(static_cast<bool>(f.write(reinterpret_cast<const char*>(data.data()),
                                 static_cast<std::streamsize>(data.size()))), "Écriture incomplète");
}

void finite(std::span<const std::byte> data) {
  for (std::size_t i = 0; i < data.size(); i += 2) {
    std::uint16_t h;
    std::memcpy(&h, data.data() + i, sizeof(h));
    need((h & 0x7c00u) != 0x7c00u, "Sortie non finie ou poison non écrasé");
  }
}

void run(net::ArtifactData data, const fs::path& input, const fs::path& out, const fs::path& qualified) {
  need(!fs::exists(out), "Nouvelle sortie privée attendue");
  auto src = take(net::read_file(input));
  need(src.size() == dense_tensor_bytes(TensorType::F16, kX) && hash(src) == kInput, "Entrée témoin différente");
  auto backend = take(VulkanBackend::create({.cache_dir = out.parent_path() / "scratch-cache"},
                                            {.autotune = false, .strict_precision = true}));
  auto& context = backend->context();
  const auto& caps = context.caps();
  const auto& profile = backend->profile();
  need(context.uuid() == kRtx && profile.target.matrix_units && profile.target.subgroup_size == 32 &&
           caps.enabled.vulkan_memory_model && caps.enabled.vulkan_memory_model_device_scope &&
           caps.enabled.shader_float16 && caps.enabled.storage_buffer_16bit,
       "RTX et capacités HALO KHR attendues");
  if (!acc16_shader.empty()) need(profile.target.matrix_f16_acc, "Accumulateur FP16 KHR indisponible");
  if (data.device_key != profile.key) {
    need(data.device_key.starts_with("10de:2782:NVIDIA:") && profile.key.starts_with("10de:2782:NVIDIA:"),
         "Revalidation privée hors périmètre RTX Ada");
    std::cout << "private_driver_revalidation " << data.device_key << " -> " << profile.key << '\n';
    data.device_key = profile.key;
  }
  auto program = take(net::verify_artifact(data, profile));
  admit_blobs(program, data.graph);
  auto pipelines = take(PipelineCache::create(context));
  auto engine = std::make_unique<VulkanEngine>(take(net::NetEngine::create(
      context, backend->memory(), *pipelines, std::move(data.graph), std::move(program),
      {.specialize = specialize, .target = profile.target})));
  need(changed == eligible.size(), "Substitutions non appliquées");
  auto x = take(backend->alloc_tensor(TensorType::F16, kX));
  auto y = take(backend->alloc_tensor(TensorType::F16, kY));
  const std::array in{x->tensor()};
  std::array outputs{y->tensor()};
  auto blit = [&](const Tensor& t, VkDeviceSize bytes) {
    return BufferView{.buffer = detail::to_buffer(t.handle), .offset = t.offset, .size = bytes};
  };
  auto transfer = [&](BufferView view, std::span<std::byte> bytes, bool upload) {
    auto staging = take(Buffer::create(context, backend->memory(), bytes.size(),
                                       upload ? MemoryUse::Upload : MemoryUse::Readback));
    if (upload) std::memcpy(staging.mapped(), bytes.data(), bytes.size());
    auto recorder = take(Recorder::begin(context, backend->memory(), {}));
    ok(recorder.commands([&](VkCommandBuffer cmd) {
      const VkBufferCopy region{.srcOffset = upload ? 0 : view.offset,
                                .dstOffset = upload ? view.offset : 0, .size = view.size};
      context.fn().vkCmdCopyBuffer(cmd, upload ? staging.handle() : view.buffer,
                                 upload ? view.buffer : staging.handle(), 1, &region);
    }));
    auto recording = take(recorder.finish());
    ok(backend->queue().submit(*recording));
    ok(context.wait_on_host(backend->queue().last(), 25s));
    if (!upload) std::memcpy(bytes.data(), staging.mapped(), bytes.size());
  };
  auto xview = blit(in.front(), src.size());
  std::vector<std::byte> first(dense_tensor_bytes(TensorType::F16, kY)), second(first.size());
  auto yview = blit(outputs.front(), first.size());
  transfer(xview, src, true);
  auto dispatch = [&] {
    ok(backend->enqueue(*engine, in, outputs));
    ok(context.wait_on_host(backend->queue().last(), 25s));
  };
  auto qualify = [&](auto& raw_output) {
    std::ranges::fill(raw_output, std::byte{0xff});
    transfer(yview, raw_output, true);
    dispatch();
    transfer(yview, raw_output, false);
    finite(raw_output);
  };
  qualify(first);
  qualify(second);
  need(first == second, "Rejeu non identique");
  if (!qualified.empty()) {
    need(first == take(net::read_file(qualified)), "Sortie d'admission différente");
    for (unsigned i = 0; i < 3; ++i) dispatch();
    const fs::path timing = out.string() + ".csv";
    need(!fs::exists(timing), "Chronos déjà présents");
    std::ofstream csv(timing);
    csv << "sample,service_ms\n";
    for (unsigned i = 0; i < 8; ++i) {
      const auto begin = std::chrono::steady_clock::now();
      dispatch();
      csv << i << ',' << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count()
          << '\n';
    }
    need(static_cast<bool>(csv), "Écriture des chronos incomplète");
    transfer(yview, second, false);
    need(first == second, "Sortie chronométrée différente");
  }
  std::vector<std::byte> mirrored(src.size());
  transfer(xview, mirrored, false);
  need(mirrored == src && engine->net().recordings() == 1, "Entrée modifiée ou enregistrement recréé");
  write(out, first);
  std::cout << "exact_replay=1 input_readonly=1 output_sha256=" << hash(first) << '\n';
}
}  // namespace

int main(int argc, char** argv) try {
  static_assert(std::endian::native == std::endian::little);
  const bool cpu = argc == 5 && std::string_view(argv[1]) == "--plan";
  need(cpu || ((argc == 7 || argc == 8) && std::string_view(argv[1]) == "--local-authorized"),
       "Usage : --plan ARTEFACT SPIRV stock|b3|dense|all ; --local-authorized ARTEFACT SPIRV stock|b3|dense|all ENTREE SORTIE [QUALIFIÉ]");
  const std::string_view arm(argv[4]);
  need(arm == "stock" || arm == "b3" || arm == "dense" || arm == "all", "Bras inconnu");
  auto raw = take(net::read_file(argv[2]));
  load_shader(argv[3], kModule, shader);
  auto data = take(net::deserialize(raw));
  std::cout << "artifact_sha256=" << hash(raw) << '\n';
  plan(data, arm);
  const auto shaders = fs::path(argv[0]).parent_path();
  for (const auto& d : data.dispatches) {
    if (!std::ranges::contains(eligible, d.node)) continue;
    if (acc16(d) && acc16_shader.empty()) load_shader(shaders / "halo-acc16.spv", kAcc16, acc16_shader);
    if (!acc16(d) && strided(d) && strided_shader.empty())
      load_shader(shaders / "halo-stride.spv", kStrided, strided_shader);
  }
  if (cpu) cpu_lower(data);
  else run(std::move(data), argv[5], argv[6], argc == 8 ? fs::path(argv[7]) : fs::path{});
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
