// The shared memory that an embedded SPIR-V module declares, given its specialization constants: the sum of
// the sizes of its Workgroup variables, array lengths evaluated as the driver would (OpSpecConstantOp on the
// specialization constants). Serves to compare the host's count (matrix_shared_bytes and its neighbours,
// net/lower_detail.h) with what the kernel really declares.
#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <vector>

namespace kirari::gpu::vk::test {

// constants: SpecId → value, the module's default value for the others. nullopt: unreadable module, or
// constant operation that the evaluator does not know.
std::optional<std::uint64_t> spirv_shared_bytes(std::span<const std::uint32_t> words,
                                                const std::map<std::uint32_t, std::uint32_t>& constants);

// The size of each of these variables, in the module's order. nullopt: as above.
std::optional<std::vector<std::uint64_t>> spirv_shared_sizes(
    std::span<const std::uint32_t> words, const std::map<std::uint32_t, std::uint32_t>& constants);

// The module uses cooperative matrices (its capability).
bool spirv_uses_matrices(std::span<const std::uint32_t> words);

// What a module leaves the driver to settle: loops it asks to unroll, those of them whose number of turns its
// constants do not fix, and places in the variables of an invocation that are not constants. In a module that
// spirv-opt has not seen, constants are still read from variables: such a loop counts as moving. nullopt:
// unreadable module.
struct LeftToDriver {
  int loops = 0;
  int moving_loops = 0;
  int places = 0;
};
std::optional<LeftToDriver> spirv_left_to_driver(std::span<const std::uint32_t> words);

// The constants of a dispatch (Dispatch::constants: SpecId i for entry i), as the pipeline passes them.
std::map<std::uint32_t, std::uint32_t> spec_constants(std::span<const std::uint32_t> constants);

}  // namespace kirari::gpu::vk::test
