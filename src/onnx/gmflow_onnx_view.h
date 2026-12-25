// A decoded ONNX seen as a graph to walk, for native GMFlow's reads (docs/engines.md): the nodes by name, the
// producer and readers of each tensor, the constants (initializers and Constant outputs, through Identity).
// The model must outlive the view, whose keys are its names.
#pragma once

#include <cstdint>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "lower/onnx_model.h"

namespace kirari::onnx {

class OnnxView {
 public:
  explicit OnnxView(const lower::onnx::Model& model);

  // Node name if it exists, does op and has its required inputs (node_arity.h), otherwise null.
  const lower::onnx::Node* node(std::string_view name, std::string_view op) const;
  // The node that writes tensor (null: graph input or constant).
  const lower::onnx::Node* producer(std::string_view tensor) const;
  // The nodes that read tensor, in graph order.
  std::vector<const lower::onnx::Node*> readers(std::string_view tensor) const;
  // Constant tensor (initializer or output of a Constant), through Identity nodes; otherwise null.
  const lower::onnx::Tensor* constant(std::string_view tensor) const;
  // The integer or floating constant with a single value, if there is one.
  std::optional<std::int64_t> integer(std::string_view tensor) const;
  std::optional<float> scalar(std::string_view tensor) const;
  // tensor without the Cast, Unsqueeze and Identity nodes that write it: the first tensor computed otherwise.
  std::string_view base(std::string_view tensor) const;
  // The producer of base(tensor) if it does op and has its required inputs, otherwise null.
  const lower::onnx::Node* made_by(std::string_view tensor, std::string_view op) const;

 private:
  std::unordered_map<std::string_view, const lower::onnx::Tensor*> constants_;
  std::unordered_map<std::string_view, const lower::onnx::Node*> nodes_;
  std::unordered_map<std::string_view, const lower::onnx::Node*> producers_;
  std::unordered_map<std::string_view, std::vector<const lower::onnx::Node*>> readers_;
};

}  // namespace kirari::onnx
