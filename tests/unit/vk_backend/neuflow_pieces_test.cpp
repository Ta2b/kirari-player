// The networks of GMFSS's pair cut with NeuFlow v2 (onnx/neuflow_pieces.h) on the device against the
// interpreter, each alone, as a hidden test (a real model read in place).
//   kirari_vk_backend_tests "[.gmfss_pair]"
#include "onnx/neuflow_pieces.h"

#include <array>
#include <filesystem>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "backend_rig.h"
#include "core/utf8_path.h"
#include "lower/import.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"

namespace kirari::gpu::vk::test {

TEST_CASE("NeuFlow in pieces: each network against the interpreter", "[vk_backend][gmfss][.gmfss_pair]") {
  constexpr int kH = 64, kW = 96;
  const std::filesystem::path model =
      std::filesystem::path(KIRARI_GMFSS_MODEL_DIR) / "gmfss_neuflow_pair.onnx";
  if (!std::filesystem::exists(model)) SKIP("no GMFSS pair with NeuFlow: " << model.string());
  const TempDir dir("kirari-neuflow-pieces");
  const std::filesystem::path pair = dir.path() / "pair.onnx";
  std::filesystem::copy_file(model, pair);
  const auto manifest = require_value(onnx::load_gmfss_pieces(
      onnx::kNeuflowPairCut, require_value(onnx::derive_neuflow_pair_pieces(pair, kH, kW))));
  NetRig rig = make_net_rig();
  require_f16(rig);
  const auto piece = GENERATE(onnx::NeuflowPiece::Backbone, onnx::NeuflowPiece::Coarse,
                              onnx::NeuflowPiece::Refine, onnx::NeuflowPiece::Mask);
  INFO(onnx::piece_name(piece));
  lower::Graph graph = require_value(lower::load_onnx_file(
      dir.path() / core::path_from_utf8(manifest.pieces[1 + static_cast<std::size_t>(piece)])));
  require_ok(lower::infer_shapes(graph));
  (void)require_value(lower::optimize(graph));
  std::vector<lower::NamedValue> inputs;
  for (const lower::TensorId id : graph.inputs) {
    const lower::Tensor& t = graph.tensors[id];
    inputs.push_back({t.name, test_values(t.type, t.dims, 5)});
  }
  check_graph(rig, graph, inputs, {.rtol = 2e-2F, .atol = 2e-2F});
}

}  // namespace kirari::gpu::vk::test
