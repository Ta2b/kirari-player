// Outputs in the place of their residual; the contract is in in_place.h.
#include "gpu/vulkan/backend/net/in_place.h"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <string_view>
#include <vector>

#include "lower/graph.h"

namespace kirari::gpu::vk::net {
namespace {

// The bindings of a Conv's residual and output, in every kernel (net_conv_entry.glsl).
constexpr std::size_t kResidual = 4;
constexpr std::size_t kOutput = 5;

// Whether the kernel reads each pixel of the residual where it writes it, and writes it only once.
bool pixel_by_pixel(std::string_view shader, const lower::Tensor& output) {
  if (shader.starts_with("net_conv_matrix_wino")) return true;
  // Its last group covers the last 16 columns, those of its neighbour again if they overlap.
  return shader.starts_with("net_conv_window") && output.dims.back() % 16 == 0;
}

class InPlace {
 public:
  InPlace(const lower::Graph& graph, Program& program)
      : graph_(graph),
        program_(program),
        producer_(lower::producers(graph)),
        prefix_(lower::constant_prefix(graph)),
        last_(graph.tensors.size(), 0),
        bound_(graph.tensors.size(), false),
        taken_(graph.tensors.size(), false) {
    program.aliases.resize(graph.tensors.size());
    for (std::size_t d = 0; d < program.dispatches.size(); ++d) {
      for (const Binding& b : program.dispatches[d].bindings) {
        if (b.kind != BindingKind::Tensor) continue;
        last_[b.index] = d;
        bound_[b.index] = true;
      }
    }
  }

  void visit(std::size_t rank) {
    const Dispatch& dispatch = program_.dispatches[rank];
    if (dispatch.bindings.size() <= kOutput) return;
    const Binding& residual = dispatch.bindings[kResidual];
    const Binding& output = dispatch.bindings[kOutput];
    if (residual.kind != BindingKind::Tensor || output.kind != BindingKind::Tensor) return;
    const lower::Tensor& from = graph_.tensors[residual.index];
    const lower::Tensor& to = graph_.tensors[output.index];
    if (!pixel_by_pixel(dispatch.shader, to)) return;
    if (from.dims != to.dims || from.type != to.type || from.layout != to.layout) return;
    if (std::ranges::count(dispatch.bindings, residual) != 1) return;
    if (!of_arena(residual.index) || !of_arena(output.index)) return;
    if (last_[residual.index] != rank || read_beside(residual.index, dispatch.node)) return;
    if (!stored_alone(output.index) || !(taken_[residual.index] || stored_alone(residual.index))) return;
    program_.aliases[output.index] = {.parent = residual.index};
    taken_[output.index] = true;
  }

 private:
  // A tensor of each run, that only the network sees.
  bool of_arena(lower::TensorId id) const {
    return graph_.tensors[id].kind == lower::TensorKind::Activation && !lower::is_graph_input(graph_, id) &&
           !lower::is_graph_output(graph_, id) && producer_[id] < graph_.nodes.size() &&
           producer_[id] >= prefix_;
  }
  // Neither inside another tensor, nor the place of another one that a kernel reads or writes.
  bool stored_alone(lower::TensorId id) const {
    if (program_.aliases[id].parent != lower::kNoTensor) return false;
    for (std::size_t other = 0; other < program_.aliases.size(); ++other)
      if (program_.aliases[other].parent == id && bound_[other]) return false;
    return true;
  }
  // Whether a node that runs at the same time reads it (Program::together).
  bool read_beside(lower::TensorId id, std::uint32_t node) const {
    return std::ranges::any_of(program_.together, [&](const lower::Together& group) {
      if (node < group.first || node > group.last) return false;
      for (std::size_t n = group.first; n <= group.last; ++n)
        if (n != node && std::ranges::contains(graph_.nodes[n].inputs, id)) return true;
      return false;
    });
  }

  const lower::Graph& graph_;
  Program& program_;
  std::vector<std::size_t> producer_;
  std::size_t prefix_;
  std::vector<std::size_t> last_;  // by tensor, the last dispatch that binds it
  std::vector<bool> bound_;        // by tensor: a dispatch binds it
  std::vector<bool> taken_;        // by tensor: written in the place of its residual
};

}  // namespace

void write_in_place(const lower::Graph& graph, Program& program) {
  InPlace pass(graph, program);
  for (std::size_t rank = 0; rank < program.dispatches.size(); ++rank) pass.visit(rank);
}

}  // namespace kirari::gpu::vk::net
