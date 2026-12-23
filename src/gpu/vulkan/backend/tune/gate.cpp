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

#include "gpu/vulkan/backend/net/engine.h"
#include "gpu/vulkan/backend/net/lower.h"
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

// The input's value at this element. 7 or 11 planes: the input of an interpolation network, two images of
// which the second has slid by two pixels, the instant, then the v1 grid (kernels/spec/rife.h); without it,
// the network's warps would read anywhere and the slightest rounding error would shift the whole output.
float gate_value(const lower::Dims& dims, std::uint64_t index) {
  const std::int64_t w = dims[3];
  const std::int64_t h = dims[2];
  const Place at{.c = static_cast<std::int64_t>(index / static_cast<std::uint64_t>(h * w)) % dims[1],
                 .y = static_cast<std::int64_t>(index / static_cast<std::uint64_t>(w)) % h,
                 .x = static_cast<std::int64_t>(index % static_cast<std::uint64_t>(w))};
  if (dims[1] != 7 && dims[1] != 11) return drawing(at);
  if (at.c < 3) return drawing(at);
  if (at.c < 6) return drawing({.c = at.c - 3, .y = at.y, .x = at.x + 2});
  switch (at.c) {
    case 6:
      return dims[1] == 11 ? 0.5F : 0.25F;
    case 7:
      return kernels::rife_mesh(static_cast<int>(at.x), static_cast<int>(w));
    case 8:
      return kernels::rife_mesh(static_cast<int>(at.y), static_cast<int>(h));
    case 9:
      return kernels::rife_mesh_step(static_cast<int>(w));
    default:
      return kernels::rife_mesh_step(static_cast<int>(h));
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
  const std::uint64_t size = tensor.type == lower::DataType::F16 ? 2 : 4;
  const auto channels = static_cast<std::uint64_t>(tensor.dims[1]);
  const auto plane = static_cast<std::uint64_t>(tensor.dims[2] * tensor.dims[3]);
  const auto cp = static_cast<std::uint64_t>(lower::align_up(tensor.dims[1], 16));
  const std::uint64_t count = lower::element_count(tensor.dims);
  for (std::uint64_t i = 0; i < count; ++i) {
    // i in [N, C, H, W] order; at, its place in the tensor's layout.
    const std::uint64_t n = i / (channels * plane);
    const std::uint64_t at = nhwc ? ((n * plane + (i % plane)) * cp) + ((i / plane) % channels) : i;
    const std::uint16_t h = kernels::ref::float_to_half(gate_value(tensor.dims, i));
    const float v = kernels::ref::half_to_float(h);
    if (size == 2) {
      std::memcpy(out.data() + (2 * at), &h, 2);
    } else {
      std::memcpy(out.data() + (4 * at), &v, 4);
    }
  }
  return out;
}

// --- Run and fidelity ---

double value_at(const std::byte* data, lower::DataType type, std::uint64_t i) {
  if (type == lower::DataType::F16) {
    std::uint16_t h = 0;
    std::memcpy(&h, data + (2 * i), 2);
    return kernels::ref::half_to_float(h);
  }
  float v = 0.0F;
  std::memcpy(&v, data + (4 * i), 4);
  return v;
}

struct Outputs {
  std::vector<Buffer> buffers;
};

// The network with the given choices, once, on the inputs: its outputs, readable by the host.
std::expected<Outputs, Refusal> run_once(VkContext& context, MemoryAllocator& memory,
                                         PipelineCache& pipelines, const lower::Graph& graph,
                                         std::span<const KernelChoice> choices, const Target& target,
                                         std::span<const Buffer> inputs) {
  auto program = lower(graph, choices, target);
  if (!program) return std::unexpected(program.error());
  auto engine = NetEngine::create(context, memory, pipelines, graph, std::move(*program));
  if (!engine) return std::unexpected(engine.error());
  Outputs out;
  std::vector<BufferView> in_views;
  std::vector<BufferView> out_views;
  for (const Buffer& b : inputs) in_views.push_back(b.view());
  for (std::size_t k = 0; k < graph.outputs.size(); ++k) {
    auto buffer = Buffer::create(context, memory, std::max<std::uint64_t>((*engine)->output_bytes(k), 4),
                                 MemoryUse::Readback);
    if (!buffer) return std::unexpected(buffer.error());
    out_views.push_back(buffer->view());
    out.buffers.push_back(std::move(*buffer));
  }
  // By slices: the float twin of a large network lasts several seconds on a small card.
  if (auto ok = (*engine)->run_stepwise(in_views, out_views); !ok) return std::unexpected(ok.error());
  return out;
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
  std::uint64_t total = 0;
  for (std::size_t k = 0; k < graph.outputs.size(); ++k) {
    const lower::Tensor& t = graph.tensors[graph.outputs[k]];
    const lower::Tensor& u = twin.tensors[twin.outputs[k]];
    if (t.type != lower::DataType::F16 && t.type != lower::DataType::F32) continue;
    const std::uint64_t count = lower::storage_bytes(t) / (t.type == lower::DataType::F16 ? 2 : 4);
    const std::byte* pa = got.buffers[k].mapped();
    const std::byte* pb = truth.buffers[k].mapped();
    if (pa == nullptr || pb == nullptr) return refuse(RefusalCode::InputMismatch, "output not readable");
    for (std::uint64_t i = 0; i < count; ++i) {
      const double va = value_at(pa, t.type, i);
      const double vb = value_at(pb, u.type, i);
      if (!std::isfinite(va) || !std::isfinite(vb)) return -std::numeric_limits<double>::infinity();
      diff += (va - vb) * (va - vb);
      peak = std::max(peak, std::abs(vb));
    }
    total += count;
  }
  if (diff <= 0.0 || total == 0) return kGateExactDb;
  // An all-zero truth with a difference: nothing to compare in dB, the worst finite score (the value stays
  // judgeable).
  if (peak <= 0.0) return -kGateExactDb;
  return std::min(kGateExactDb, 10.0 * std::log10(peak * peak * static_cast<double>(total) / diff));
}

// The earlier gate (quadratic difference to the reference kernels in float16, on noise), when the float twin
// cannot be played.
std::expected<Gated, Refusal> gate_on_reference(VkContext& context, MemoryAllocator& memory,
                                                PipelineCache& pipelines, const lower::Graph& graph,
                                                Gated gated, std::vector<KernelChoice> reference,
                                                const Target& target) {
  auto drift = network_drift(context, memory, pipelines, graph, gated.choices, reference, target);
  if (!drift) return std::unexpected(drift.error());
  gated.drift = *drift;
  const bool low = std::ranges::any_of(gated.choices, low_precision);
  if (*drift <= (low ? kNetworkDriftLow : kNetworkDrift)) return gated;
  if (low) {
    std::vector<KernelChoice> wider = full_precision(gated.choices, reference);
    // A setting that the float sums do not take (lowering refusal): the reference everywhere.
    auto again = network_drift(context, memory, pipelines, graph, wider, reference, target);
    if (again && *again <= kNetworkDrift) {
      gated.choices = std::move(wider);
      gated.fallback =
          std::format("full precision instead of reduced precision (gap {:.4f} then {:.4f})", *drift, *again);
      gated.verdict = GateVerdict::FullPrecision;
      return gated;
    }
  }
  gated.choices = std::move(reference);
  gated.fallback = std::format("reference kernels everywhere (gap {:.4f})", *drift);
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
    if (wider[k].variant == "coopmat_acc16") {
      wider[k].variant = "coopmat";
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
  auto a = run_once(context, memory, pipelines, graph, tuned, target, inputs);
  if (!a) return std::unexpected(a.error());
  auto b = run_once(context, memory, pipelines, graph, reference, target, inputs);
  if (!b) return std::unexpected(b.error());
  double diff = 0.0;
  double energy = 0.0;
  for (std::size_t k = 0; k < graph.outputs.size(); ++k) {
    const lower::Tensor& t = graph.tensors[graph.outputs[k]];
    if (t.type != lower::DataType::F16 && t.type != lower::DataType::F32) continue;
    const std::uint64_t count = lower::storage_bytes(t) / (t.type == lower::DataType::F16 ? 2 : 4);
    const std::byte* pa = a->buffers[k].mapped();
    const std::byte* pb = b->buffers[k].mapped();
    if (pa == nullptr || pb == nullptr) return refuse(RefusalCode::InputMismatch, "output not readable");
    for (std::uint64_t i = 0; i < count; ++i) {
      const double va = value_at(pa, t.type, i);
      const double vb = value_at(pb, t.type, i);
      if (!std::isfinite(va)) return std::numeric_limits<double>::infinity();
      diff += (va - vb) * (va - vb);
      energy += vb * vb;
    }
  }
  if (energy <= 0.0) return diff > 0.0 ? std::numeric_limits<double>::infinity() : 0.0;
  return std::sqrt(diff / energy);
}

std::expected<Fidelity, Refusal> network_fidelity(VkContext& context, MemoryAllocator& memory,
                                                  PipelineCache& pipelines, const lower::Graph& graph,
                                                  std::span<const std::vector<KernelChoice>> sets,
                                                  const Target& target, const GateWatch& watch) {
  // A requested stop is seen before each replay: the float twin, then one set of choices after the other.
  const auto cancelled = [&]() -> std::optional<Refusal> {
    if (watch.stop.stop_requested()) return Refusal{RefusalCode::Cancelled, "build stopped during the gate"};
    return std::nullopt;
  };
  const auto report = [&](std::size_t done, const std::string& stage) {
    if (!watch.report) return;
    const float share = static_cast<float>(done) / static_cast<float>(sets.size() + 1);
    watch.report(watch.from + ((watch.to - watch.from) * share), stage);
  };
  if (auto stop = cancelled()) return std::unexpected(*stop);
  const lower::Graph twin = float_twin(graph);
  auto twin_reference = reference_choices(twin, target);
  if (!twin_reference) return std::unexpected(twin_reference.error());
  auto twin_inputs = upload_inputs(context, memory, twin, true);
  if (!twin_inputs) return std::unexpected(twin_inputs.error());
  auto truth = run_once(context, memory, pipelines, twin, *twin_reference, target, *twin_inputs);
  if (!truth) return std::unexpected(truth.error());
  twin_inputs->clear();
  report(1, "gate: float twin");
  auto inputs = upload_inputs(context, memory, graph, true);
  if (!inputs) return std::unexpected(inputs.error());
  Fidelity out;
  for (const std::vector<KernelChoice>& choices : sets) {
    if (auto stop = cancelled()) return std::unexpected(*stop);
    auto got = run_once(context, memory, pipelines, graph, choices, target, *inputs);
    if (!got) return std::unexpected(got.error());
    auto db = fidelity_db(graph, *got, twin, *truth);
    if (!db) return std::unexpected(db.error());
    out.db.push_back(*db);
    report(out.db.size() + 1, std::format("gate: {} / {}", out.db.size(), sets.size()));
  }
  return out;
}

// --- Gate of a network ---

std::expected<Gated, Refusal> gate_network(VkContext& context, MemoryAllocator& memory,
                                           PipelineCache& pipelines, const lower::Graph& graph,
                                           std::vector<KernelChoice> tuned, const Target& target,
                                           const GateWatch& watch, bool strict) {
  auto reference = reference_choices(graph, target);
  if (!reference) return std::unexpected(reference.error());
  Gated gated{.choices = std::move(tuned)};
  if (gated.choices == *reference) return gated;
  const bool low = std::ranges::any_of(gated.choices, low_precision);
  std::vector<std::vector<KernelChoice>> sets{*reference, gated.choices};
  if (low) sets.push_back(full_precision(gated.choices, *reference));
  auto fidelity = network_fidelity(context, memory, pipelines, graph, sets, target, watch);
  // A stop is not an unplayable twin: it goes through the gate.
  if (!fidelity && fidelity.error().code == RefusalCode::Cancelled) return std::unexpected(fidelity.error());
  // The float twin does not play (memory, operator without a float kernel): the earlier gate. A setting that
  // the float sums do not take is removed from the list and replayed without it.
  if (!fidelity && low) {
    sets.pop_back();
    fidelity = network_fidelity(context, memory, pipelines, graph, sets, target, watch);
    if (!fidelity && fidelity.error().code == RefusalCode::Cancelled)
      return std::unexpected(fidelity.error());
  }
  if (!fidelity) {
    gated.unjudged = fidelity.error().detail;
    return gate_on_reference(context, memory, pipelines, graph, std::move(gated), std::move(*reference),
                             target);
  }
  // A twin or reference kernels that output a non-finite value (a constant that overflows in float16, a
  // network that diverges) judge nothing: -∞ for all sets passed for "no loss". Refusal.
  if (!std::isfinite(fidelity->db[0])) {
    return refuse(RefusalCode::GraphInvalid,
                  "the reference computation outputs a non-finite value: the network cannot be judged");
  }
  return settle_gate(std::move(gated), std::move(sets), fidelity->db, strict);
}

Gated settle_gate(Gated gated, std::vector<std::vector<KernelChoice>> sets, std::span<const double> played_db,
                  bool strict) {
  gated.against_float = true;
  gated.floor_db = played_db[0];
  gated.db = played_db[1];
  const std::optional<double> wider = played_db.size() == 3 ? std::optional(played_db[2]) : std::nullopt;
  gated.verdict = gate_verdict(gated.floor_db, gated.db, wider, strict);
  if (gated.verdict == GateVerdict::Keep) return gated;
  if (gated.verdict == GateVerdict::FullPrecision && wider) {
    gated.choices = std::move(sets[2]);
    gated.fallback = std::format(
        "full precision instead of reduced precision ({:.1f} dB then {:.1f} dB "
        "against the float computation, {:.1f} dB for the reference kernels)",
        gated.db, *wider, gated.floor_db);
    gated.db = *wider;
    return gated;
  }
  gated.choices = std::move(sets[0]);
  gated.fallback = std::format(
      "reference kernels everywhere ({:.1f} dB against the float computation, {:.1f} dB "
      "for the reference kernels)",
      gated.db, gated.floor_db);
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
  if (notice.loss_measured) notice.loss_db = static_cast<float>(gated.db);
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
