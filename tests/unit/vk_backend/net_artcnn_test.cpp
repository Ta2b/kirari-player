// The two shipped ArtCNN models (C4F32, and C4F16 for the smallest cards), read from the repository
// (tools/upscale/models): the graph the Vulkan engine prepares, in float16 as in playback, against the
// interpreter on the graph imported as is, with each candidate kernel of each layer. The RGB wrapper (Cast,
// luma, colour Resize, Clip) and the Convs in auto_pad SAME followed by a fused DepthToSpace all go through.
// The reference does not run on the prepared graph: the Casts that fold_float_casts removes leave operands of
// mixed types there, which the typed kernels read but the interpreter refuses.
#include <algorithm>
#include <array>
#include <cstddef>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "gpu/vulkan/backend/net/build.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "lower/graph.h"
#include "lower/import.h"
#include "lower/shape.h"
#include "net_rig.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;

namespace {

constexpr std::array<std::string_view, 2> kArtCnn{"2x_ArtCNN_C4F32_rgb_fp16.onnx",
                                                  "2x_ArtCNN_C4F16_rgb_fp16.onnx"};

void check_choices(NetRig& rig, const kirari::lower::Graph& graph,
                   std::span<const kirari::lower::NamedValue> inputs, const kirari::lower::Value& want,
                   std::span<const vk::net::KernelChoice> choices, const std::string& what) {
  const std::vector<kirari::lower::Value> got = run_on_device(rig, graph, inputs, choices);
  REQUIRE(got.size() == 1);
  require_close(got[0], want, kFp16, what);
}

}  // namespace

TEST_CASE("Network: the shipped ArtCNNs, from the prepared graph to the ×2 frame",
          "[vk_backend][net][graph]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  // Neither the height nor the width are multiples of 8: the tile borders of each Conv count.
  const kirari::lower::Dims shape{1, 3, 18, 26};
  for (const std::string_view file : kArtCnn) {
    const std::filesystem::path onnx = std::filesystem::path(KIRARI_ARTCNN_MODEL_DIR) / file;
    INFO(onnx.string());
    REQUIRE(std::filesystem::is_regular_file(onnx));
    const vk::net::BuildRequest request{
        .onnx = onnx, .model_id = std::string(file), .model_sha256 = "", .input_shape = shape, .fp16 = true};
    const kirari::lower::Graph graph = require_value(vk::net::prepare_graph(request, rig.target));
    REQUIRE(graph.inputs.size() == 1);
    REQUIRE(graph.outputs.size() == 1);
    const kirari::lower::Tensor& in = graph.tensors[graph.inputs[0]];
    CHECK(graph.tensors[graph.outputs[0]].dims == kirari::lower::Dims{1, 3, 36, 52});
    // The end of the wrapper as one node (lower::fuse_luma_chroma): neither Resize, nor Concat, nor Clip.
    const auto count = [&](kirari::lower::OpKind op) {
      return std::ranges::count(graph.nodes, op, &kirari::lower::Node::op);
    };
    CHECK(count(kirari::lower::OpKind::LumaChroma) == 1);
    CHECK(count(kirari::lower::OpKind::Resize) == 0);
    CHECK(count(kirari::lower::OpKind::Concat) == 0);
    CHECK(count(kirari::lower::OpKind::Clip) == 0);
    // Computed in FP16 (net/build.cpp, demote_to_half): the file is FP32 inside.
    CHECK(std::ranges::all_of(graph.nodes, [&](const kirari::lower::Node& n) {
      return n.op != kirari::lower::OpKind::Conv ||
             graph.tensors[n.outputs[0]].type == kirari::lower::DataType::F16;
    }));

    kirari::lower::Graph imported = require_value(kirari::lower::load_onnx_file(onnx));
    const std::vector<kirari::lower::InputShape> shapes{{.name = in.name, .dims = shape}};
    require_ok(kirari::lower::infer_shapes(imported, shapes));
    // An image between 0 and 1, like the player's R'G'B' input.
    const std::vector<kirari::lower::NamedValue> inputs{
        {in.name, test_values(in.type, shape, 41, 0.0F, 1.0F)}};
    const std::vector<kirari::lower::Value> want = run_reference(imported, inputs);
    REQUIRE(want.size() == 1);

    const std::vector<vk::net::KernelChoice> defaults =
        require_value(vk::net::default_choices(graph, rig.target));
    check_choices(rig, graph, inputs, want[0], defaults, std::string(file) + ", noyaux par défaut");
    for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
      const auto options = require_value(vk::net::candidates(graph, k, rig.target));
      for (std::size_t c = 1; c < options.size(); ++c) {
        std::vector<vk::net::KernelChoice> choices = defaults;
        choices[k] = options[c];
        check_choices(rig, graph, inputs, want[0], choices,
                      std::string(file) + ", nœud " + graph.nodes[k].name + " : " + options[c].variant);
      }
    }
  }
}

TEST_CASE("Network: ArtCNN C4F16 in float, fused end written in float", "[vk_backend][net][graph]") {
  NetRig rig = make_net_rig();
  const kirari::lower::Dims shape{1, 3, 7, 11};
  const std::filesystem::path onnx = std::filesystem::path(KIRARI_ARTCNN_MODEL_DIR) / kArtCnn[1];
  const vk::net::BuildRequest request{.onnx = onnx,
                                      .model_id = std::string(kArtCnn[1]),
                                      .model_sha256 = "",
                                      .input_shape = shape,
                                      .fp16 = false};
  const kirari::lower::Graph graph = require_value(vk::net::prepare_graph(request, rig.target));
  REQUIRE(std::ranges::count(graph.nodes, kirari::lower::OpKind::LumaChroma, &kirari::lower::Node::op) == 1);
  kirari::lower::Graph imported = require_value(kirari::lower::load_onnx_file(onnx));
  const kirari::lower::Tensor& in = graph.tensors[graph.inputs[0]];
  const std::vector<kirari::lower::InputShape> shapes{{.name = in.name, .dims = shape}};
  require_ok(kirari::lower::infer_shapes(imported, shapes));
  // The values of a float16 input (the file), given to the graph prepared in float.
  const kirari::lower::Value half =
      test_values(imported.tensors[imported.inputs[0]].type, shape, 43, 0.0F, 1.0F);
  kirari::lower::Value full = half;
  full.type = in.type;
  const std::vector<kirari::lower::NamedValue> reference{{in.name, half}};
  const std::vector<kirari::lower::NamedValue> inputs{{in.name, full}};
  const std::vector<kirari::lower::Value> want = run_reference(imported, reference);
  REQUIRE(want.size() == 1);
  const std::vector<vk::net::KernelChoice> defaults =
      require_value(vk::net::default_choices(graph, rig.target));
  const std::vector<kirari::lower::Value> got = run_on_device(rig, graph, inputs, defaults);
  REQUIRE(got.size() == 1);
  // The reference ends with the file's float16 Cast: its output is rounded, not that of the float graph.
  require_close(got[0], want[0], kFp16, "C4F16 en float");
}
