// Rig of the network engine tests: a Vulkan device created (the RTX here, lavapipe in CI), the run of a
// lowered lower graph, and its comparison with the FP32 CPU interpreter. Without Vulkan, the test is skipped
// with the reason; any other refusal fails it.
#pragma once

#include <bit>
#include <chrono>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "core/fnv1a.h"
#include "core/types.h"
#include "gpu/vulkan/backend/net/head_split.h"
#include "gpu/vulkan/backend/net/matrix_form.h"
#include "gpu/vulkan/backend/net/program.h"
#include "gpu/vulkan/backend/tune/autotune.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "lower/interpreter.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::test {

std::string describe(const Refusal& refusal);

template <class T>
T require_value(std::expected<T, Refusal> result) {
  if (!result) FAIL(describe(result.error()));
  return std::move(*result);
}

inline void require_ok(const std::expected<void, Refusal>& done) {
  if (!done) FAIL(describe(done.error()));
}

template <class T>
void require_refusal(const std::expected<T, Refusal>& result, RefusalCode code) {
  REQUIRE_FALSE(result.has_value());
  INFO(describe(result.error()));
  CHECK(result.error().code == code);
}

struct NetRig {
  std::unique_ptr<VkContext> context;
  std::unique_ptr<MemoryAllocator> memory;
  std::unique_ptr<PipelineCache> pipelines;
  net::Target target;
};

// System device with cooperative matrices enabled if it has them. Skips without Vulkan.
NetRig make_net_rig();
// Skips without 16-bit storage.
void require_f16(const NetRig& rig);
// The pipelines of the device's cache released, between two nodes of a variant sweep: it would keep them all
// until the end of the case (under TSan, 4.9 GB for the ConvTranspose by phases), and ctest runs three at a
// time. Nothing must hold *rig.pipelines any longer (Autotuner, engine).
void release_pipelines(NetRig& rig);

// Shared memory holds anything before a group writes it, though a CPU driver gives it zeros at first: no
// numbers there, for what runs next.
void dirty_shared_memory(NetRig& rig);

// The forms in which this device runs a kernel on matrices of 16 × 16 (net/matrix_form.h): its products
// written out, on any device, by the modules of this executable, which the cache of the rig then holds; then
// its own matrices if it has them, whole and by eight inputs.
std::vector<net::MatrixForm> matrix_forms(NetRig& rig);
std::string_view form_name(net::MatrixForm form);
// The target that lowers to this form.
net::Target target_in(const NetRig& rig, net::MatrixForm form);

// The graph run on the device with these choices (the default ones if empty), inputs in the order of
// graph.inputs; outputs in float in the order of graph.outputs. timeout: the wait for the end (a large graph
// under lavapipe exceeds the default 10 s).
std::vector<kirari::lower::Value> run_on_device(NetRig& rig, const kirari::lower::Graph& graph,
                                                std::span<const kirari::lower::NamedValue> inputs,
                                                std::span<const net::KernelChoice> choices = {},
                                                std::chrono::nanoseconds timeout = std::chrono::seconds(10));

// The same with a program already lowered, which a test may have changed.
std::vector<kirari::lower::Value> run_program(NetRig& rig, const kirari::lower::Graph& graph,
                                              net::Program program,
                                              std::span<const kirari::lower::NamedValue> inputs,
                                              std::chrono::nanoseconds timeout = std::chrono::seconds(10));

// The output of this node with a choice that the autotuner measured, in float.
std::vector<float> measured_output(const kirari::lower::Graph& graph, std::size_t node,
                                   const net::Measured& measured);

// The interpreter on the same graph.
std::vector<kirari::lower::Value> run_reference(const kirari::lower::Graph& graph,
                                                std::span<const kirari::lower::NamedValue> inputs);

// Tolerated difference: |gpu − ref| ≤ atol + rtol × |ref| for each element; the worst is reported.
struct Tolerance {
  float rtol = 1e-4F;
  float atol = 1e-5F;
};
inline constexpr Tolerance kFp32{.rtol = 1e-4F, .atol = 1e-5F};
// float16: each stored tensor rounds to within 2^-11; a few roundings accumulate.
inline constexpr Tolerance kFp16{.rtol = 8e-3F, .atol = 4e-3F};
// float16 sums round each product of a tile, then their combinations.
inline constexpr Tolerance kReducedSums{.rtol = 2e-2F, .atol = 2e-2F};

void require_close(const kirari::lower::Value& got, const kirari::lower::Value& want, Tolerance tolerance,
                   const std::string& what);

// Runs and compares each output with the interpreter. timeout: as for run_on_device.
void check_graph(NetRig& rig, const kirari::lower::Graph& graph,
                 std::span<const kirari::lower::NamedValue> inputs, Tolerance tolerance,
                 std::span<const net::KernelChoice> choices = {},
                 std::chrono::nanoseconds timeout = std::chrono::seconds(10));

// Deterministic values of the given shape, in [lo, hi[, rounded to float16 if type F16. FNV-1a fingerprint of
// the bits of an output: the benches write it, to compare two versions of a shader to the bit.
inline std::uint64_t fingerprint(std::span<const float> values) {
  std::uint64_t h = kirari::core::kFnv1aBasis;
  for (const float v : values) h = kirari::core::fnv1a_step(h, std::bit_cast<std::uint32_t>(v));
  return h;
}

kirari::lower::Value test_values(kirari::lower::DataType type, const kirari::lower::Dims& dims,
                                 std::size_t seed, float lo = -1.0F, float hi = 1.0F);

// The 4 × 4 ConvTranspose with stride 2, padding 1, of a tail (net/head_split.h, read_tail), in double on F
// in Nhwc (h × w points, tail.in_channels channels): Y in planes of 2 h × 2 w. The ground truth of the
// projections by phases.
std::vector<double> conv_transpose_of(const net::ConvTail& tail, const std::vector<double>& f, int h, int w);

}  // namespace kirari::gpu::vk::test
