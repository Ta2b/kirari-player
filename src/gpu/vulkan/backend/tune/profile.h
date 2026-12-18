// Dispatch profile of a network: GPU time and number of dispatches per shader name.
//
// Debug option (the player's --profile-dispatches through BackendInit::profile_dispatches,
// BackendOptions::profile_dispatches): the engine writes a timestamp before and after each dispatch of the
// recording, reads the results once the run is finished, and logs at its destruction a table per shader, then
// one per IR node in program order (where the time goes, layer by layer). Disabled, no pool is created and
// the recording is the usual one. Each dispatch is framed by two end-of-pipeline timestamps, the barrier that
// precedes it included: an interval counts the kernel, its barrier and its launch, not the kernel alone
// (ProfileReport::span_ms for the overall duration).
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "gpu/vulkan/backend/net/program.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {

// A measured run: duration of each dispatch (ms, in program order) and duration from the first timestamp to
// the last.
struct ProfileRun {
  std::vector<double> dispatch_ms;
  double span_ms = 0.0;
};

struct ShaderTime {
  std::string shader;
  std::uint32_t dispatches = 0;
  double ms = 0.0;     // median, over the runs, of the sum of its dispatches
  double share = 0.0;  // share of the sum of the medians per shader
};

struct ProfileReport {
  std::vector<ShaderTime> shaders;  // by decreasing time
  double total_ms = 0.0;            // median of the sum of the dispatches
  double span_ms = 0.0;             // median of the duration between the first and the last timestamp
  std::size_t runs = 0;
};

// The report of the runs: medians per shader. Empty without a run.
ProfileReport summarize_profile(std::span<const Dispatch> dispatches, std::span<const ProfileRun> runs);

// The table for the log: one line per shader, then the total.
std::string format_profile(const ProfileReport& report);

// The time of an IR node: its dispatches (distinct shaders, in order), its output and the median, over the
// runs, of the sum of its dispatches.
struct NodeTime {
  std::uint32_t node = 0;
  std::string op;       // "Conv", "Concat"…
  std::string output;   // name of the first output
  lower::Dims dims;     // its shape
  std::string shaders;  // "net_conv_coopmat_f16", several separated by "+"
  std::uint32_t dispatches = 0;
  double ms = 0.0;
  double share = 0.0;  // share of the sum of the medians per node
};

// Per node, in program order. Empty without a run.
std::vector<NodeTime> summarize_nodes(const lower::Graph& graph, std::span<const Dispatch> dispatches,
                                      std::span<const ProfileRun> runs);

// The table for the log: one line per node (rank, operator, shape, shaders, ms, share).
std::string format_node_profile(std::span<const NodeTime> nodes);

// What the program launches, before any run: per shader, the number of dispatches and the bytes read and
// written estimated from the shapes (a bound tensor counts in full; output of the node: written, otherwise
// read; a blob: read).
struct ShaderCount {
  std::string shader;
  std::uint32_t dispatches = 0;
  std::uint64_t read_bytes = 0;
  std::uint64_t written_bytes = 0;
};

// By decreasing number of dispatches.
std::vector<ShaderCount> static_count(const lower::Graph& graph, const Program& program);

}  // namespace kirari::gpu::vk::net
