// The trial of a fused engine at load time: its whole chain on inputs of zeros, three times on a stream of
// its own (a cold run, a graph capture, a replay). A kernel that does not run on this card shows up there,
// not in the middle of playback.
#pragma once

#include <cstddef>
#include <cuda_runtime_api.h>
#include <expected>
#include <functional>
#include <span>
#include <string_view>

#include "core/types.h"

namespace kirari::gpu::cuda {

// who: the engine's name in refusals ("fused RIFE"). bytes: of its buffers, three at most, all zeros at
// first. pass queues the chain on the stream it is given, the buffers at the addresses it is given. forget
// runs after the last pass, while the stream and the buffers still exist: the caller drops there what the
// passes left it (graphs, kept images), because another tensor may take the buffers' place.
using TrialPass = std::function<std::expected<void, Refusal>(cudaStream_t, std::span<void* const>)>;
std::expected<void, Refusal> trial_on_zeros(std::string_view who, std::span<const std::size_t> bytes,
                                            const TrialPass& pass, const std::function<void()>& forget);

}  // namespace kirari::gpu::cuda
