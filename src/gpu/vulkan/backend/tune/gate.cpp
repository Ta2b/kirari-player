// The end-to-end gate and the reduced precision notice; the contract is in gate.h.
#include "gpu/vulkan/backend/tune/gate.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <memory>
#include <ranges>

#include "core/parallel.h"
#include "gpu/vulkan/backend/net/conv_matrix_wino.h"
#include "gpu/vulkan/backend/net/engine.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/agreement.h"
#include "gpu/vulkan/backend/tune/autotune.h"
#include "gpu/vulkan/compute/buffer.h"
#include "kernels/ref/half.h"
#include "kernels/spec/rife.h"
#include "lower/graph.h"

namespace kirari::gpu::vk::net {
namespace {

// --- Gate inputs ---

// The input pattern in the tensor's type, brought to [0, 1] like an image.
std::vector<std::byte> input_bytes(const lower::Tensor& tensor) {
  const std::uint64_t bytes = lower::storage_bytes(tensor);
  std::vector<std::byte> out(bytes, std::byte{0});
  if (tensor.type == lower::DataType::F16) {
    for (std::uint64_t i = 0; i < bytes / 2; ++i) {
      const std::uint16_t h = kernels::ref::float_to_half(0.5F * (tuning_input(tensor.type, i) + 1.0F));
      std::memcpy(out.data() + (2 * i), &h, 2);
    }
  } else if (tensor.type == lower::DataType::F32) {
    for (std::uint64_t i = 0; i < bytes / 4; ++i) {
      const float v = 0.5F * (tuning_input(tensor.type, i) + 1.0F);
      std::memcpy(out.data() + (4 * i), &v, 4);
    }
  }
  return out;
}

// The plane, row and column of an element of an input [N, C, H, W].
struct Place {
  std::int64_t c = 0;
  std::int64_t y = 0;
  std::int64_t x = 0;
};

// A drawing, in four kinds of zones of 128 pixels that follow each other, so that the judgement does not rest
// on a single pattern: (0) flat areas of 32 pixels, one in two of them dark, a slow gradient on top, dark
// one-pixel lines; (1) a long sky gradient as a triangle (the bands that reduced sums dig); (2) fine oblique
// lines on a light background; (3) a fine grain around a medium grey. Dark flat areas and fine lines are what
// a float16 sum damages first. An input under 128 pixels on a side only has zone 0.
float drawing(Place at) {
  std::uint64_t z = (static_cast<std::uint64_t>(at.c) * 0x9E3779B97F4A7C15ULL) ^
                    (static_cast<std::uint64_t>(at.y / 32) * 0xBF58476D1CE4E5B9ULL) ^
                    (static_cast<std::uint64_t>(at.x / 32) * 0x94D049BB133111EBULL);
  z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  z ^= z >> 27U;
  const std::int64_t zone = ((at.x / 128) + (at.y / 128)) % 4;
  if (zone == 1) {
    const float t = static_cast<float>((at.x + (2 * at.y)) % 2048) / 2048.0F;
    return 0.5F + (0.4F * (1.0F - std::abs((2.0F * t) - 1.0F)));
  }
  if (zone == 2) {
    const bool line = (at.x + at.y) % 9 == 0 || (at.x - at.y + 4096) % 13 == 0;
    return line ? 0.1F : 0.85F;
  }
  if (zone == 3) {
    std::uint64_t g = (static_cast<std::uint64_t>(at.x) * 0x9E3779B97F4A7C15ULL) ^
                      (static_cast<std::uint64_t>(at.y) * 0xBF58476D1CE4E5B9ULL) ^
                      (static_cast<std::uint64_t>(at.c) * 0x94D049BB133111EBULL);
    g = (g ^ (g >> 31U)) * 0x94D049BB133111EBULL;
    g ^= g >> 29U;
    return 0.5F + (0.06F * ((static_cast<float>(g & 0xFFU) / 255.0F) - 0.5F));
  }
  float level = static_cast<float>(z & 0xFFU) / 255.0F;
  if (((at.x / 32) + (at.y / 32)) % 2 == 0) level *= 0.15F;
  const float shade = 0.08F * static_cast<float>((at.x + (2 * at.y)) % 256) / 255.0F;
  const bool line = (at.x + (3 * at.y)) % 41 == 0 || (at.y % 53) == 7;
  return line ? 0.04F : std::min(1.0F, (0.9F * level) + shade);
}

// The input's value at this place. 7 or 11 planes: the input of an interpolation network, two images of
// which the second has slid by two pixels, the instant, then the v1 grid (kernels/spec/rife.h); without it,
// the network's warps would read anywhere and the slightest rounding error would shift the whole output.
float gate_value(const lower::Dims& dims, Place at) {
  if (dims[1] != 7 && dims[1] != 11) return drawing(at);
  if (at.c < 3) return drawing(at);
  if (at.c < 6) return drawing({.c = at.c - 3, .y = at.y, .x = at.x + 2});
  switch (at.c) {
    case 6:
      return dims[1] == 11 ? 0.5F : 0.25F;
    case 7:
      return kernels::rife_mesh(static_cast<int>(at.x), static_cast<int>(dims[3]));
    case 8:
      return kernels::rife_mesh(static_cast<int>(at.y), static_cast<int>(dims[2]));
    case 9:
      return kernels::rife_mesh_step(static_cast<int>(dims[3]));
    default:
      return kernels::rife_mesh_step(static_cast<int>(dims[2]));
  }
}

// The gate's input in the tensor's type, rounded to float16: the float16 network and its float twin read the
// same values. In Nhwc16 (an input the caller writes that way, net/build.h nhwc_input), the same drawing
// stored pixel by pixel, zero padding channels: falling back on the input_bytes pattern, whose period depends
// on the type, the network and its twin read two different inputs (blocks 1 and 2 of DistilDRBA judged at 27
// and 32 dB, RX 6500). Outside [N, C, H, W]: the tuning_input pattern brought to [0, 1].
std::vector<std::byte> gate_bytes(const lower::Tensor& tensor) {
  const bool nhwc = tensor.layout == lower::Layout::Nhwc16;
  if (tensor.dims.size() != 4 || (tensor.layout != lower::Layout::Nchw && !nhwc) || tensor.dims[1] < 1 ||
      tensor.dims[2] < 1 || tensor.dims[3] < 1)
    return input_bytes(tensor);
  std::vector<std::byte> out(lower::storage_bytes(tensor), std::byte{0});
  if (tensor.type != lower::DataType::F16 && tensor.type != lower::DataType::F32) return out;
  const std::size_t size = tensor.type == lower::DataType::F16 ? 2 : 4;
  const auto batch = static_cast<std::size_t>(tensor.dims[0]);
  const auto channels = static_cast<std::size_t>(tensor.dims[1]);
  const auto height = static_cast<std::size_t>(tensor.dims[2]);
  const auto width = static_cast<std::size_t>(tensor.dims[3]);
  const auto stored = static_cast<std::size_t>(lower::align_up(tensor.dims[1], 16));  // Nhwc16's channels
  // A row of the image on each thread, all its channels.
  in_parallel("gate-input", batch * height, working_threads(4), [&](std::size_t k) {
    std::vector<float> values(width);
    std::vector<std::uint16_t> halves(width);
    for (std::size_t c = 0; c < channels; ++c) {
      Place at{.c = static_cast<std::int64_t>(c), .y = static_cast<std::int64_t>(k % height)};
      for (float& value : values) {
        value = gate_value(tensor.dims, at);
        ++at.x;
      }
      kernels::ref::floats_to_halves(values, halves);
      kernels::ref::halves_to_floats(halves, values);
      const auto row = size == 2 ? std::as_bytes(std::span(halves)) : std::as_bytes(std::span(values));
      const std::size_t first =
          nhwc ? (k * width * stored) + c : ((((k / height) * channels) + c) * height + k % height) * width;
      for (std::size_t x = 0; x < width; ++x)
        std::memcpy(out.data() + (size * (first + (nhwc ? x * stored : x))), row.data() + (size * x), size);
    }
  });
  return out;
}

// --- Run and fidelity ---

struct Outputs {
  std::vector<Buffer> buffers;
};

// Zero in the channels that only fill an Nhwc16 output up to sixteen: no kernel has to write them, and none
// reads them.
void clear_filling(const lower::Tensor& tensor, std::byte* bytes) {
  if (tensor.layout != lower::Layout::Nhwc16 || tensor.dims.size() != 4 || bytes == nullptr) return;
  const auto channels = static_cast<std::size_t>(tensor.dims[1]);
  const auto stored = static_cast<std::size_t>(lower::align_up(tensor.dims[1], 16));
  if (channels == stored) return;
  const std::size_t total = lower::storage_bytes(tensor);
  const auto pixels = static_cast<std::size_t>(tensor.dims[0] * tensor.dims[2] * tensor.dims[3]);
  const std::size_t pixel = total / pixels, value = pixel / stored;
  for (std::size_t at = 0; at < total; at += pixel)
    std::memset(bytes + at + (channels * value), 0, (stored - channels) * value);
}

// The program of a network, once, on the inputs: its outputs, readable by the host.
std::expected<Outputs, Refusal> run_once(VkContext& context, MemoryAllocator& memory,
                                         PipelineCache& pipelines, const lower::Graph& graph, Program program,
                                         std::span<const Buffer> inputs) {
  auto engine = NetEngine::create(context, memory, pipelines, graph, std::move(program));
  if (!engine) return std::unexpected(engine.error());
  std::vector<BufferView> in_views;
  for (const Buffer& b : inputs) in_views.push_back(b.view());
  // The outputs in the card's memory, like the network's other tensors, and brought to the host after the
  // run: a network may read its own outputs again (GMFSS's encoder does), each time over the bus from host
  // memory.
  std::vector<Buffer> written;
  std::vector<BufferView> out_views;
  for (std::size_t k = 0; k < graph.outputs.size(); ++k) {
    const VkDeviceSize words = ((*engine)->output_bytes(k) + 3) / 4;  // whole ones, for the fill below
    auto buffer = Buffer::create(context, memory, 4 * std::max<VkDeviceSize>(words, 1), MemoryUse::Device);
    if (!buffer) return std::unexpected(buffer.error());
    out_views.push_back(buffer->view());
    written.push_back(std::move(*buffer));
  }
  // NaN: what the program does not write is seen, instead of the output of the run before, which had the
  // same memory.
  if (auto ok = context.run_once([&](VkCommandBuffer cb) {
        for (const BufferView& view : out_views)
          context.fn().vkCmdFillBuffer(cb, view.buffer, view.offset, view.size, 0xFFFFFFFFU);
      });
      !ok) {
    return std::unexpected(ok.error());
  }
  // By slices: the float twin of a large network lasts several seconds on a small card.
  if (auto ok = (*engine)->run_stepwise(in_views, out_views); !ok) return std::unexpected(ok.error());
  Outputs out;
  for (std::size_t k = 0; k < written.size(); ++k) {
    auto read = read_back(context, memory, written[k], 0, written[k].size());
    if (!read) return std::unexpected(read.error());
    clear_filling(graph.tensors[graph.outputs[k]], read->mapped());
    out.buffers.push_back(std::move(*read));
  }
  return out;
}

// The bytes of the output k; without values outside float16 and float.
std::expected<OutputBytes, Refusal> output_bytes(const lower::Graph& graph, const Outputs& outputs,
                                                 std::size_t k) {
  const lower::Tensor& tensor = graph.tensors[graph.outputs[k]];
  const std::byte* mapped = outputs.buffers[k].mapped();
  if (mapped == nullptr) return refuse(RefusalCode::InputMismatch, "output not readable");
  return OutputBytes{.bytes = {mapped, lower::storage_bytes(tensor)}, .type = tensor.type};
}

std::expected<std::vector<Buffer>, Refusal> upload_inputs(VkContext& context, MemoryAllocator& memory,
                                                          const lower::Graph& graph, bool drawn) {
  std::vector<Buffer> inputs;
  for (const lower::TensorId id : graph.inputs) {
    const std::vector<std::byte> bytes =
        drawn ? gate_bytes(graph.tensors[id]) : input_bytes(graph.tensors[id]);
    auto buffer = Buffer::create(context, memory, std::max<std::size_t>(bytes.size(), 4), MemoryUse::Device);
    if (!buffer) return std::unexpected(buffer.error());
    if (auto ok = upload(context, memory, *buffer, 0, bytes); !ok) return std::unexpected(ok.error());
    inputs.push_back(std::move(*buffer));
  }
  return inputs;
}

// The PSNR of the outputs `got` (graph `graph`) against the outputs `truth` of the float twin, in dB, the
// peak being the largest absolute value of the truth. −∞ for a non-finite value, kGateExactDb without
// difference.
std::expected<double, Refusal> fidelity_db(const lower::Graph& graph, const Outputs& got,
                                           const lower::Graph& twin, const Outputs& truth) {
  double diff = 0.0;
  double peak = 0.0;
  std::size_t total = 0;
  for (std::size_t k = 0; k < graph.outputs.size(); ++k) {
    const auto mine = output_bytes(graph, got, k);
    const auto exact = output_bytes(twin, truth, k);
    if (!mine) return std::unexpected(mine.error());
    if (!exact) return std::unexpected(exact.error());
    const Gap gap = output_gap(*mine, *exact);
    if (!gap.out_finite || !gap.reference_finite) return -std::numeric_limits<double>::infinity();
    diff += gap.squared;
    peak = std::max(peak, gap.peak);
    total += mine->values();
  }
  if (diff <= 0.0 || total == 0) return kGateExactDb;
  // An all-zero truth with a difference: nothing to compare in dB, the worst finite score (the value stays
  // judgeable).
  if (peak <= 0.0) return -kGateExactDb;
  return std::min(kGateExactDb, 10.0 * std::log10(peak * peak * static_cast<double>(total) / diff));
}

// The program of the float twin with its reference kernels, then that of the graph with each set of choices.
std::expected<std::vector<Program>, Refusal> gate_programs(const lower::Graph& twin,
                                                           const lower::Graph& graph,
                                                           std::span<const std::vector<KernelChoice>> sets,
                                                           const Target& target) {
  auto twin_reference = reference_choices(twin, target);
  if (!twin_reference) return std::unexpected(twin_reference.error());
  std::vector<Program> programs;
  for (std::size_t k = 0; k <= sets.size(); ++k) {
    auto program = k == 0 ? lower(twin, *twin_reference, target) : lower(graph, sets[k - 1], target);
    if (!program) return std::unexpected(program.error());
    programs.push_back(std::move(*program));
  }
  return programs;
}

// What `kept` takes back from the autotuner's choices, in the log's words.
std::string taken_back(std::span<const KernelChoice> tuned, const GateSet& kept) {
  if (kept.verdict == GateVerdict::FullPrecision) return "full precision instead of reduced precision";
  std::size_t layers = 0;
  for (std::size_t k = 0; k < tuned.size(); ++k)
    if (tuned[k] != kept.choices[k]) ++layers;
  return std::format("{} layers back to the kernel known before", layers);
}

// The earlier gate (quadratic difference to the reference kernels in float16, on noise), when the float twin
// cannot be played.
std::expected<Gated, Refusal> gate_on_reference(VkContext& context, MemoryAllocator& memory,
                                                PipelineCache& pipelines, const lower::Graph& graph,
                                                std::vector<GateSet> order,
                                                std::vector<KernelChoice> reference, const Target& target) {
  Gated gated;
  const std::vector<KernelChoice> tuned = order.front().choices;
  for (GateSet& set : order) {
    const auto drift = network_drift(context, memory, pipelines, graph, set.choices, reference, target);
    const bool first = &set == &order.front();
    if (!drift && first) return std::unexpected(drift.error());
    // A setting that the float sums do not take (lowering refusal): the next set.
    if (!drift) continue;
    if (first) gated.drift = *drift;
    const bool low = std::ranges::any_of(set.choices, low_precision);
    if (*drift > (low ? kNetworkDriftLow : kNetworkDrift)) continue;
    if (!first)
      gated.fallback =
          std::format("{} (gap {:.4f} then {:.4f})", taken_back(tuned, set), gated.drift, *drift);
    gated.verdict = set.verdict;
    gated.choices = std::move(set.choices);
    return gated;
  }
  gated.choices = std::move(reference);
  gated.fallback = std::format("reference kernels everywhere (gap {:.4f})", gated.drift);
  gated.verdict = GateVerdict::Reference;
  return gated;
}

}  // namespace

// --- Reference precision and drift ---

lower::Graph float_twin(const lower::Graph& graph) {
  lower::Graph twin = graph;
  for (lower::Tensor& t : twin.tensors) {
    if (t.type == lower::DataType::F16) t.type = lower::DataType::F32;
    if (t.value.type == lower::DataType::F16) t.value.type = lower::DataType::F32;
  }
  return twin;
}

std::vector<KernelChoice> full_precision(std::span<const KernelChoice> choices,
                                         std::span<const KernelChoice> reference) {
  std::vector<KernelChoice> wider(choices.begin(), choices.end());
  for (std::size_t k = 0; k < wider.size(); ++k) {
    constexpr std::string_view kSums16 = "_acc16";
    if (wider[k].variant.ends_with(kSums16)) {
      wider[k].variant.erase(wider[k].variant.size() - kSums16.size());
    } else if (low_precision(wider[k])) {
      wider[k] = reference[k];
    }
  }
  return wider;
}

std::expected<std::vector<KernelChoice>, Refusal> reference_choices(const lower::Graph& graph,
                                                                    const Target& target) {
  std::vector<KernelChoice> out;
  out.reserve(graph.nodes.size());
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    auto options = candidates(graph, k, target);
    if (!options) return std::unexpected(options.error());
    const auto direct = std::ranges::find(*options, std::string("direct"), &KernelChoice::variant);
    out.push_back(direct != options->end() ? *direct : options->front());
  }
  return out;
}

std::expected<double, Refusal> network_drift(VkContext& context, MemoryAllocator& memory,
                                             PipelineCache& pipelines, const lower::Graph& graph,
                                             std::span<const KernelChoice> tuned,
                                             std::span<const KernelChoice> reference, const Target& target) {
  auto uploaded = upload_inputs(context, memory, graph, false);
  if (!uploaded) return std::unexpected(uploaded.error());
  const std::vector<Buffer>& inputs = *uploaded;
  auto tuned_program = lower(graph, tuned, target);
  if (!tuned_program) return std::unexpected(tuned_program.error());
  auto a = run_once(context, memory, pipelines, graph, std::move(*tuned_program), inputs);
  if (!a) return std::unexpected(a.error());
  auto reference_program = lower(graph, reference, target);
  if (!reference_program) return std::unexpected(reference_program.error());
  auto b = run_once(context, memory, pipelines, graph, std::move(*reference_program), inputs);
  if (!b) return std::unexpected(b.error());
  double diff = 0.0;
  double energy = 0.0;
  for (std::size_t k = 0; k < graph.outputs.size(); ++k) {
    const auto mine = output_bytes(graph, *a, k);
    const auto exact = output_bytes(graph, *b, k);
    if (!mine) return std::unexpected(mine.error());
    if (!exact) return std::unexpected(exact.error());
    const Gap gap = output_gap(*mine, *exact);
    if (!gap.out_finite) return std::numeric_limits<double>::infinity();
    diff += gap.squared;
    energy += gap.energy;
  }
  if (energy <= 0.0) return diff > 0.0 ? std::numeric_limits<double>::infinity() : 0.0;
  return std::sqrt(diff / energy);
}

float gate_drawing(std::int64_t c, std::int64_t y, std::int64_t x) {
  return drawing({.c = c, .y = y, .x = x});
}

std::expected<std::vector<Buffer>, Refusal> gate_inputs(VkContext& context, MemoryAllocator& memory,
                                                        const lower::Graph& graph) {
  return upload_inputs(context, memory, graph, true);
}

std::expected<Fidelity, Refusal> network_fidelity(VkContext& context, MemoryAllocator& memory,
                                                  PipelineCache& pipelines, const lower::Graph& graph,
                                                  std::span<const std::vector<KernelChoice>> sets,
                                                  const Target& target, const GateWatch& watch,
                                                  const NextSet& next) {
  // A requested stop is seen before each pipeline, then before each replay: the float twin, then one set of
  // choices after the other.
  const auto cancelled = [&]() -> std::optional<Refusal> {
    if (watch.stop.stop_requested()) return Refusal{RefusalCode::Cancelled, "build stopped during the gate"};
    return std::nullopt;
  };
  const auto report = [&](float share, const std::string& stage) {
    if (watch.report) watch.report(watch.from + ((watch.to - watch.from) * share), stage);
  };
  // The pipelines take two fifths of a gate whose network opens for the first time (layers_share,
  // net/build.h).
  constexpr float kPipelinesShare = 0.4F;
  const auto report_pipelines = [&](std::size_t made, std::size_t missing) {
    report(kPipelinesShare * static_cast<float>(made) / static_cast<float>(missing),
           std::format("pipelines: {} / {}", made, missing));
  };
  const auto report_replays = [&](std::size_t done, std::size_t total, const std::string& stage) {
    const float replays = static_cast<float>(done) / static_cast<float>(total);
    report(kPipelinesShare + ((1.0F - kPipelinesShare) * replays), stage);
  };
  if (auto stop = cancelled()) return std::unexpected(*stop);
  const lower::Graph twin = float_twin(graph);
  auto programs = gate_programs(twin, graph, sets, target);
  if (!programs) return std::unexpected(programs.error());
  prepare_pipelines(pipelines, *programs, {.stop = watch.stop, .report = report_pipelines});
  if (auto stop = cancelled()) return std::unexpected(*stop);
  auto twin_inputs = upload_inputs(context, memory, twin, true);
  if (!twin_inputs) return std::unexpected(twin_inputs.error());
  auto truth = run_once(context, memory, pipelines, twin, std::move(programs->front()), *twin_inputs);
  if (!truth) return std::unexpected(truth.error());
  twin_inputs->clear();
  report_replays(1, sets.size() + 1, "gate: float twin");
  auto inputs = upload_inputs(context, memory, graph, true);
  if (!inputs) return std::unexpected(inputs.error());
  const auto replay = [&](std::expected<Program, Refusal> program) -> std::expected<double, Refusal> {
    if (!program) return std::unexpected(program.error());
    auto got = run_once(context, memory, pipelines, graph, std::move(*program), *inputs);
    if (!got) return std::unexpected(got.error());
    return fidelity_db(graph, *got, twin, *truth);
  };
  Fidelity out;
  const std::vector<KernelChoice>* asked = nullptr;
  while (out.db.size() < sets.size() || asked != nullptr) {
    if (auto stop = cancelled()) return std::unexpected(*stop);
    std::expected<Program, Refusal> program =
        asked == nullptr ? std::move((*programs)[out.db.size() + 1]) : lower(graph, *asked, target);
    if (asked != nullptr && program)
      prepare_pipelines(pipelines, std::span(&*program, 1), {.stop = watch.stop});
    auto db = replay(std::move(program));
    // Without a set that was given, or without a device, there is nothing to judge.
    if (!db && (asked == nullptr || db.error().code == RefusalCode::DeviceLost))
      return std::unexpected(db.error());
    out.db.push_back(db.value_or(-std::numeric_limits<double>::infinity()));
    asked = next && out.db.size() >= sets.size() ? next(out.db) : nullptr;
    const std::size_t total = std::max(sets.size(), out.db.size() + (asked != nullptr ? 1 : 0));
    report_replays(out.db.size() + 1, total + 1, std::format("gate: {} / {}", out.db.size(), total));
  }
  return out;
}

std::expected<std::vector<double>, Refusal> program_fidelity(VkContext& context, MemoryAllocator& memory,
                                                             PipelineCache& pipelines,
                                                             const lower::Graph& graph, const Target& target,
                                                             std::vector<Program> programs) {
  const lower::Graph twin = float_twin(graph);
  auto twin_program = gate_programs(twin, graph, {}, target);
  if (!twin_program) return std::unexpected(twin_program.error());
  auto twin_inputs = upload_inputs(context, memory, twin, true);
  if (!twin_inputs) return std::unexpected(twin_inputs.error());
  const auto truth =
      run_once(context, memory, pipelines, twin, std::move(twin_program->front()), *twin_inputs);
  if (!truth) return std::unexpected(truth.error());
  twin_inputs->clear();
  const auto inputs = upload_inputs(context, memory, graph, true);
  if (!inputs) return std::unexpected(inputs.error());
  std::vector<double> out;
  for (Program& program : programs) {
    const auto got = run_once(context, memory, pipelines, graph, std::move(program), *inputs);
    if (!got) return std::unexpected(got.error());
    const auto db = fidelity_db(graph, *got, twin, *truth);
    if (!db) return std::unexpected(db.error());
    out.push_back(*db);
  }
  return out;
}

// --- Gate of a network ---

double added_error_db(double floor_db, double db) {
  const double added = std::pow(10.0, -db / 10.0) - std::pow(10.0, -floor_db / 10.0);
  return added > 0.0 ? std::min(kGateExactDb, -10.0 * std::log10(added)) : kGateExactDb;
}

bool passes_gate(double floor_db, double db, bool strict, double invisible_db) {
  // A float32 graph (exact floor) only has the kGateLossDb rule: precision is wanted there.
  if (floor_db >= kGateExactDb) return db >= kGateExactFloorDb - kGateLossDb;
  // Reference kernels that lose more than kGateInvisibleDb themselves leave no sense to kGateStrictDb.
  const bool closer = strict && floor_db >= kGateInvisibleDb;
  const double unseen = closer ? kGateStrictDb : std::min(invisible_db, floor_db - kGateOwnDb);
  return db >= floor_db - kGateLossDb || added_error_db(floor_db, db) >= unseen;
}

std::expected<Gated, Refusal> gate_network(VkContext& context, MemoryAllocator& memory,
                                           PipelineCache& pipelines, const lower::Graph& graph,
                                           std::vector<KernelChoice> tuned, const Target& target,
                                           const GateWatch& watch, bool strict,
                                           std::span<const KernelChoice> known) {
  auto reference = reference_choices(graph, target);
  if (!reference) return std::unexpected(reference.error());
  if (tuned == *reference) return Gated{.choices = std::move(tuned)};
  std::vector<GateSet> order = gate_order(tuned, known, *reference);
  const auto next = [&](std::span<const double> db) -> const std::vector<KernelChoice>* {
    const std::size_t judged = db.size() - 1;
    const bool settled = !std::isfinite(db.front()) || passes_gate(db.front(), db.back(), strict);
    return settled || judged == order.size() ? nullptr : &order[judged].choices;
  };
  const std::vector<std::vector<KernelChoice>> sets{*reference, std::move(tuned)};
  auto fidelity = network_fidelity(context, memory, pipelines, graph, sets, target, watch, next);
  // Neither a stop nor a lost device is an unplayable twin: both go through the gate, the earlier one would
  // only say that the device had been lost before it.
  if (!fidelity &&
      (fidelity.error().code == RefusalCode::Cancelled || fidelity.error().code == RefusalCode::DeviceLost))
    return std::unexpected(fidelity.error());
  // The float twin does not play (memory, operator without a float kernel): the earlier gate.
  if (!fidelity) {
    auto gated =
        gate_on_reference(context, memory, pipelines, graph, std::move(order), std::move(*reference), target);
    if (gated) gated->unjudged = fidelity.error();
    return gated;
  }
  // A twin or reference kernels that output a non-finite value (a constant that overflows in float16, a
  // network that diverges) judge nothing: -∞ for all sets passed for "no loss". Refusal.
  if (!std::isfinite(fidelity->db[0])) {
    return refuse(RefusalCode::GraphInvalid,
                  "the reference computation outputs a non-finite value: the network cannot be judged");
  }
  return settle_gate(std::move(order), std::move(*reference), fidelity->db, strict);
}

namespace {

// The same kernels, the matrix Winograd with float sums instead of float16 ones: 3 to 4 dB more on SPAN, 8 to
// 15 % slower on RDNA 4.
std::vector<KernelChoice> float_wino_sums(std::span<const KernelChoice> choices) {
  std::vector<KernelChoice> out(choices.begin(), choices.end());
  for (KernelChoice& choice : out)
    if (choice.variant == detail::kMatrixWinoAcc16) choice.variant = detail::kMatrixWino;
  return out;
}

}  // namespace

std::vector<GateSet> gate_order(std::span<const KernelChoice> tuned, std::span<const KernelChoice> known,
                                std::span<const KernelChoice> reference) {
  std::vector<GateSet> order{{.choices = {tuned.begin(), tuned.end()}}};
  // Each layer where the choice given differs goes back to it, in the order of the network, in so many sets.
  const auto give_back = [&](std::span<const KernelChoice> given, std::size_t steps) {
    std::vector<std::size_t> won;
    for (std::size_t k = 0; k < given.size(); ++k)
      if (tuned[k] != given[k]) won.push_back(k);
    std::size_t back = 0;
    for (std::size_t step = 1; step <= steps && back < won.size(); ++step) {
      GateSet next{.choices = order.back().choices, .verdict = GateVerdict::GivenBack};
      for (; back < won.size() && back * steps < won.size() * step; ++back)
        next.choices[won[back]] = given[won[back]];
      order.push_back(std::move(next));
    }
  };
  give_back(float_wino_sums(tuned), 2);
  give_back(known, 4);
  if (std::ranges::any_of(order.back().choices, low_precision))
    order.push_back(
        {.choices = full_precision(order.back().choices, reference), .verdict = GateVerdict::FullPrecision});
  return order;
}

Gated settle_gate(std::vector<GateSet> order, std::vector<KernelChoice> reference,
                  std::span<const double> played_db, bool strict) {
  const std::span<const double> judged = played_db.subspan(1);
  Gated gated{.against_float = true, .db = judged.front(), .floor_db = played_db.front()};
  const auto passing = static_cast<std::size_t>(
      std::ranges::find_if(judged, [&](double db) { return passes_gate(gated.floor_db, db, strict); }) -
      judged.begin());
  if (passing == judged.size()) {
    gated.choices = std::move(reference);
    gated.verdict = GateVerdict::Reference;
    gated.fallback = std::format(
        "reference kernels everywhere ({:.1f} dB against the float computation, {:.1f} dB "
        "for the reference kernels)",
        gated.db, gated.floor_db);
    return gated;
  }
  GateSet& kept = order[passing];
  if (passing > 0)
    gated.fallback = std::format(
        "{} ({:.1f} dB then {:.1f} dB against the float computation, {:.1f} dB for the reference kernels)",
        taken_back(order.front().choices, kept), gated.db, judged[passing], gated.floor_db);
  gated.db = judged[passing];
  gated.verdict = kept.verdict;
  gated.choices = std::move(kept.choices);
  return gated;
}

// --- Reduced precision notice ---

namespace {

// What the autotuner's records say about the layers whose precision is announced (announced_precision). The
// gain is summed in one unit: the layers timed on this card (µs) when there are any, otherwise the ranks of a
// preset table (times relative to each layer's fastest rank, recorded on the table's card).
struct ReducedSummary {
  std::size_t layers = 0;
  std::size_t timed = 0;  // those whose two variants were measured
  double chosen_us = 0.0;
  double full_us = 0.0;
  bool from_table = false;
  bool gain_measured() const { return timed > 0 && chosen_us > 0.0; }
  double gain_percent() const { return ((full_us / chosen_us) - 1.0) * 100.0; }
};

ReducedSummary summarize_reduced(std::span<const KernelChoice> choices,
                                 std::span<const ReducedChoice> measured) {
  ReducedSummary sum;
  sum.layers = static_cast<std::size_t>(std::ranges::count_if(choices, announced_precision));
  if (sum.layers == 0) return sum;
  // The gain is only quantified for the layers whose two variants were measured; a record whose choice was
  // then taken back by the gate (another variant at the same node) does not count.
  const auto kept = [&](const ReducedChoice& r) {
    return r.node < choices.size() && choices[r.node].variant == r.variant && r.full_precision_us;
  };
  sum.from_table =
      std::ranges::none_of(measured, [&](const ReducedChoice& r) { return kept(r) && !r.from_table; });
  for (const ReducedChoice& r : measured) {
    if (!kept(r) || r.from_table != sum.from_table || !r.full_precision_us) continue;
    sum.chosen_us += r.chosen_us;
    sum.full_us += *r.full_precision_us;
    ++sum.timed;
  }
  return sum;
}

}  // namespace

PrecisionNotice precision_notice(std::span<const KernelChoice> choices, const Gated& gated,
                                 std::span<const ReducedChoice> measured) {
  const ReducedSummary sum = summarize_reduced(choices, measured);
  PrecisionNotice notice{.layers = static_cast<std::uint32_t>(sum.layers)};
  if (sum.layers == 0) return notice;
  notice.gain_measured = sum.gain_measured();
  if (notice.gain_measured) {
    notice.gain_percent = static_cast<float>(sum.gain_percent());
    notice.gain_from_table = sum.from_table;
  }
  notice.loss_measured = gated.against_float;
  if (notice.loss_measured) notice.loss_db = static_cast<float>(added_error_db(gated.floor_db, gated.db));
  return notice;
}

PrecisionNotice merge_notices(const PrecisionNotice& whole, const PrecisionNotice& piece) {
  const auto announces = [](const PrecisionNotice& n) { return n.layers > 0 || n.half_storage; };
  if (!announces(piece)) return whole;
  if (!announces(whole)) return piece;
  PrecisionNotice out{.layers = whole.layers + piece.layers,
                      .half_storage = whole.half_storage || piece.half_storage};
  // A piece with only half storage judged nothing against float: it does not weigh on the loss or the gain.
  const bool both = whole.layers > 0 && piece.layers > 0;
  const PrecisionNotice& only = whole.layers > 0 ? whole : piece;
  out.loss_measured = both ? whole.loss_measured && piece.loss_measured : only.loss_measured;
  if (out.loss_measured) out.loss_db = both ? std::min(whole.loss_db, piece.loss_db) : only.loss_db;
  out.gain_measured = both ? whole.gain_measured && piece.gain_measured : only.gain_measured;
  if (out.gain_measured) {
    out.gain_percent = both ? std::min(whole.gain_percent, piece.gain_percent) : only.gain_percent;
    out.gain_from_table = both ? whole.gain_from_table || piece.gain_from_table : only.gain_from_table;
  }
  return out;
}

std::string reduced_precision_notice(std::string_view model, std::span<const KernelChoice> choices,
                                     const Gated& gated, std::span<const ReducedChoice> measured) {
  const ReducedSummary sum = summarize_reduced(choices, measured);
  if (sum.layers == 0) return {};
  std::string gain = "speed gain not measured (choices not timed in this build)";
  if (sum.gain_measured() && sum.from_table) {
    gain = std::format(
        "gain {:+.0f} % in speed on {} layer(s) of {}, recorded by the preset table on its card (relative "
        "times {:.2f} against {:.2f} without float16 rounding), not timed on this card",
        sum.gain_percent(), sum.timed, sum.layers, sum.chosen_us, sum.full_us);
  } else if (sum.gain_measured()) {
    gain = std::format(
        "measured gain {:+.0f} % in speed on {} layer(s) of {} ({:.0f} µs against {:.0f} µs without "
        "float16 rounding)",
        sum.gain_percent(), sum.timed, sum.layers, sum.chosen_us, sum.full_us);
  }
  const std::string loss = gated.against_float
                               ? std::format(
                                     "{:.1f} dB against the float computation, {:+.2f} dB versus the "
                                     "reference kernels ({:.1f} dB)",
                                     gated.db, gated.db - gated.floor_db, gated.floor_db)
                               : std::string("loss not measured (the float computation was not played)");
  return std::format("{}: reduced precision on {} layer(s) to gain speed: {}; {}", model, sum.layers, loss,
                     gain);
}

}  // namespace kirari::gpu::vk::net
