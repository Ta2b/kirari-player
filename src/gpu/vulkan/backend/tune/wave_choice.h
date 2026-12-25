// How many waves a network runs in (net/wave_program.h). In more waves, more of what its layers pass on to
// one another stays in the cache of the card, but each dispatch has its start; the right number depends on
// that cache, which Vulkan does not give the size of. Each build therefore times the whole network, layer
// after layer then in a few numbers of waves, and keeps the fastest.
//
// Only some kernels run by bands of rows (net/conv_relay.h), and what they gain by it is not in one layer: a
// duel (tune/autotune.h), which times each of them on whole images, may have refused them. In waves, every
// layer that has such a kernel takes it, and the network is compared with the one that the duels and the gate
// (tune/gate.h) have settled. It is judged by the rule of the gate, against it; if it fails, layers are given
// back from the input on, as the gate does.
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
  std::uint32_t waves = 1;
  std::vector<KernelChoice> choices;  // one per node
  Program program;
};

// The network with these choices, layer after layer, then by bands of rows in each number of waves to time;
// none if no chain of its layers can run in waves. Refusal: those of the lowering.
std::expected<std::vector<WaveTrial>, Refusal> wave_trials(const lower::Graph& graph,
                                                           std::span<const KernelChoice> choices,
                                                           const Target& target);

// These waves with layers given back to the kernels of the whole images, from the input on, by quarters
// (gate_order), as long as some of the rest runs in waves.
std::expected<std::vector<WaveTrial>, Refusal> partial_trials(const lower::Graph& graph, const Target& target,
                                                              const WaveTrial& whole, const WaveTrial& waves);

struct WaveTime {
  std::uint32_t waves = 1;
  double ms = 0.0;  // of the network: the mean of two measurements, in the order a, b, c, c, b, a
};

// The number of waves to keep: of those as fast as the fastest, within a hundredth, the smallest; 1 without
// any time.
std::uint32_t fastest_waves(std::span<const WaveTime> times);

struct WaveChoice {
  WaveTrial kept;
  std::vector<WaveTime> times;  // of each trial
  // The PSNR against the float twin of the whole images and of the fastest waves; 0 if the whole images are
  // the fastest.
  double whole_db = 0.0;
  double waves_db = 0.0;
  // What the waves gave back to pass the gate: the layers, the PSNR it brought and the time of what remains;
  // 0 without need, or if nothing passes.
  std::size_t given_back = 0;
  double kept_db = 0.0;
  double kept_ms = 0.0;
};

// trials: those of wave_trials, two at least. strict: the rule of the gate (passes_gate). Refusal: Cancelled
// (stop), those of the runs.
std::expected<WaveChoice, Refusal> choose_waves(VkContext& context, MemoryAllocator& memory,
                                                PipelineCache& pipelines, const lower::Graph& graph,
                                                const Target& target, std::vector<WaveTrial> trials,
                                                bool strict, const std::stop_token& stop = {});

// What was timed, judged and kept, for the log.
std::string waves_line(const WaveChoice& choice);

}  // namespace kirari::gpu::vk::net
