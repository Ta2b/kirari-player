// The waves of a network (net/wave_program.h). The smaller the bands of rows, the more of what its layers
// pass on to one another stays in the cache of the card, but each dispatch has its start; how to cut the
// network depends on that cache, which Vulkan does not give the size of. Each build therefore times the whole
// network, layer after layer, then in the waves planned for a few sizes of cache, and keeps the fastest.
//
// Only some kernels run by bands of rows (net/conv_relay.h, net/conv_ends.h), and what they gain by it is not
// in one layer: a duel (tune/autotune.h), which times each of them on whole images, may have refused them,
// and has no way to time those that take two nodes in. In waves, every layer that has such a kernel takes it,
// and the network is compared with the one that the duels and the gate (tune/gate.h) have settled, and with
// that one once the layers of two nodes have theirs. It is judged by the rule of the gate, against it; if it
// fails, layers are given back from the input on, as the gate does.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <stop_token>
#include <string>
#include <vector>

#include "core/types.h"
#include "gpu/vulkan/backend/net/program.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {

struct WaveTrial {
  std::uint64_t cache = 0;            // the bytes that its waves count on (net/lower.h, lower); 0: none
  std::vector<KernelChoice> choices;  // one per node
  Program program;
};

// The network with these choices, layer after layer; the same with the kernels that take two nodes in, if it
// has some; then in the waves of each size of cache, once each, the largest bands first. None if none of its
// layers can run in waves. Refusal: those of the lowering.
std::expected<std::vector<WaveTrial>, Refusal> wave_trials(const lower::Graph& graph,
                                                           std::span<const KernelChoice> choices,
                                                           const Target& target);

// These waves with layers given back to the kernels of the whole images, from the input on, by quarters
// (gate_order), as long as some of the rest runs in waves.
std::expected<std::vector<WaveTrial>, Refusal> partial_trials(const lower::Graph& graph, const Target& target,
                                                              const WaveTrial& whole, const WaveTrial& waves);

struct WaveTime {
  std::uint64_t cache = 0;
  // Of the network: the mean of two measurements, in the order a, b, c, c, b, a, but for those far from the
  // fastest, timed once.
  double ms = 0.0;
};

// The rank of the trial to keep: the fastest, or the first in whole layers that is within a hundredth of it;
// 0 without any time.
std::size_t fastest_trial(std::span<const WaveTime> times);

struct WaveChoice {
  WaveTrial kept;
  std::vector<WaveTime> times;  // of each trial
  // The PSNR against the float twin of the first trial and of the fastest one; 0 if the first is the fastest.
  double whole_db = 0.0;
  double waves_db = 0.0;
  // What the fastest gave back to pass the gate: the layers, the PSNR it brought and the time of what
  // remains; 0 without need, or if nothing passes.
  std::size_t given_back = 0;
  double kept_db = 0.0;
  double kept_ms = 0.0;
};

// trials: those of wave_trials, two at least; the first one is kept if no other is faster and as faithful.
// strict: the rule of the gate (passes_gate). Refusal: Cancelled (stop), those of the runs.
std::expected<WaveChoice, Refusal> choose_waves(VkContext& context, MemoryAllocator& memory,
                                                PipelineCache& pipelines, const lower::Graph& graph,
                                                const Target& target, std::vector<WaveTrial> trials,
                                                bool strict, const std::stop_token& stop = {});

// What was timed, judged and kept, for the log.
std::string waves_line(const WaveChoice& choice);

}  // namespace kirari::gpu::vk::net
