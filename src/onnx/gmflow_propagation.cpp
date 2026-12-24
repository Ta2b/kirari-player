#include "onnx/gmflow_propagation.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "onnx/gmflow_attention.h"
#include "onnx/gmflow_onnx_view.h"

namespace kirari::onnx {
namespace {

namespace ir = lower::onnx;
constexpr int kD = kGmflowModel;
constexpr std::string_view kPrefix = "/flownet/feature_flow_attn/";

struct Projection {
  GmflowProjection data;
  std::string input;
  std::string output;
};

std::expected<Projection, Refusal> read(const OnnxView& g, const std::string& name) {
  const auto bad = [&](std::string_view what) {
    return refuse(RefusalCode::ModelMismatch, "GMFlow: " + name + ": " + std::string(what));
  };
  const ir::Node* mul = g.node(name + "/MatMul", "MatMul");
  const ir::Node* add = g.node(name + "/Add", "Add");
  if (mul == nullptr || add == nullptr || mul->inputs.size() != 2 || add->inputs.size() != 2 ||
      mul->outputs.size() != 1 || add->outputs.size() != 1)
    return bad("MatMul followed by the bias expected");
  const auto& product = mul->outputs[0];
  if (add->inputs[0] != product && add->inputs[1] != product)
    return bad("the bias does not read the product");
  const auto* w = g.constant(mul->inputs[1]);
  const auto* b = g.constant(add->inputs[add->inputs[0] == product ? 1U : 0U]);
  const auto fp16 = [](float x) { return std::isfinite(x) && std::abs(x) <= 65504.F; };
  if (w == nullptr || w->dims != std::vector<std::int64_t>{kD, kD} ||
      w->floats.size() != static_cast<std::size_t>(kD) * kD || !std::ranges::all_of(w->floats, fp16))
    return bad("128 × 128 matrix in FP16 expected");
  if (b == nullptr || b->dims != std::vector<std::int64_t>{kD} || b->floats.size() != kD ||
      !std::ranges::all_of(b->floats, fp16))
    return bad("bias of 128 finite values expected");

  std::vector<float> weights;
  weights.reserve(static_cast<std::size_t>(kD) * kD);
  for (std::size_t o = 0; o < kD; ++o)
    for (std::size_t i = 0; i < kD; ++i) weights.push_back(w->floats[i * kD + o]);
  return Projection{.data = {.weights = std::move(weights), .bias = b->floats},
                    .input = mul->inputs[0],
                    .output = add->outputs[0]};
}

}  // namespace

std::expected<GmflowPropagation, Refusal> gmflow_propagation(std::span<const std::byte> pair) {
  auto parsed = ir::read_onnx(pair);
  if (!parsed) return refuse(RefusalCode::ModelUnreadable, parsed.error().detail);
  const OnnxView g(*parsed);
  auto q = read(g, std::string(kPrefix) + "q_proj");
  if (!q) return std::unexpected(std::move(q.error()));
  auto k = read(g, std::string(kPrefix) + "k_proj");
  if (!k) return std::unexpected(std::move(k.error()));
  auto q4 = read(g, std::string(kPrefix) + "q_proj_1");
  if (!q4) return std::unexpected(std::move(q4.error()));
  auto k4 = read(g, std::string(kPrefix) + "k_proj_1");
  if (!k4) return std::unexpected(std::move(k4.error()));
  if (k->input != q->output || k4->input != q4->input || q->data != q4->data || k->data != k4->data)
    return refuse(RefusalCode::ModelMismatch, "GMFlow: the propagation projections differ between scales");
  return GmflowPropagation{std::move(q->data), std::move(k->data)};
}

}  // namespace kirari::onnx
