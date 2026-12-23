// A decoded ONNX seen as a graph to walk, for native GMFlow's reads (docs/engines.md): the nodes by name, the
// producer and readers of each tensor, the constants (initializers and Constant outputs, through Identity).
// The model's tensors must outlive the view.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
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
  std::map<std::string, const lower::onnx::Tensor*, std::less<>> constants_;
  std::map<std::string, const lower::onnx::Node*, std::less<>> nodes_;
  std::map<std::string, const lower::onnx::Node*, std::less<>> producers_;
  std::map<std::string, std::vector<const lower::onnx::Node*>, std::less<>> readers_;
};

}  // namespace kirari::onnx
