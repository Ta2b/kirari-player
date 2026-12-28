#include "onnx/neuflow_pieces.h"

#include <array>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "lower/onnx_model.h"
#include "onnx/gmflow_onnx_view.h"
#include "onnx/gmfss_pair_native.h"
#include "onnx/model_source.h"
#include "onnx/neuflow_native.h"

namespace kirari::onnx {
namespace {

constexpr std::array kAll{NeuflowPiece::Encode, NeuflowPiece::Backbone, NeuflowPiece::Coarse,
                          NeuflowPiece::Refine, NeuflowPiece::Mask,     NeuflowPiece::Metric};
static_assert(kAll.size() == kNeuflowPieces);

// The pair as our kernels redo it: every weight of NeuFlow and of the networks around it has the name and the
// shape that the native kernels read.
std::expected<void, Refusal> recognized(std::span<const std::byte> bytes) {
  const auto model = lower::onnx::read_onnx(bytes);
  if (!model) return refuse(RefusalCode::ModelUnreadable, model.error().detail);
  const OnnxView view(*model);
  if (auto ok = neuflow_weights(view); !ok) return std::unexpected(std::move(ok.error()));
  if (auto ok = gmfss_pair_nets(view); !ok) return std::unexpected(std::move(ok.error()));
  return {};
}

SplitTensor float_tensor(std::string name, std::initializer_list<std::int64_t> dims) {
  SplitTensor tensor = half_tensor(std::move(name), dims);
  tensor.elem_type = 1;
  return tensor;
}

}  // namespace

std::string_view piece_name(NeuflowPiece piece) {
  switch (piece) {
    case NeuflowPiece::Encode:
      return "encode";
    case NeuflowPiece::Backbone:
      return "backbone";
    case NeuflowPiece::Coarse:
      return "coarse";
    case NeuflowPiece::Refine:
      return "refine";
    case NeuflowPiece::Mask:
      return "mask";
    case NeuflowPiece::Metric:
      return "metric";
  }
  return "?";
}

SplitPiece neuflow_piece(NeuflowPiece piece, int height, int width) {
  const std::int64_t h = height, w = width;
  const std::int64_t h8 = h / 8, w8 = w / 8;
  const auto coarse = [&](std::int64_t images) {
    return half_tensor("/flownet/backbone/Concat_10_output_0", {images, 192, h8 / 2, w8 / 2});
  };
  const auto fine = [&](std::int64_t images) {
    return half_tensor("/flownet/backbone/block_cat_8/LeakyRelu_1_output_0", {images, 192, h8, w8});
  };
  SplitPiece cut{.name = std::string(piece_name(piece)), .inputs = {}, .outputs = {}};
  switch (piece) {
    case NeuflowPiece::Encode:
      cut.inputs = {half_tensor("/Slice_1_output_0", {1, 3, 2 * h, 2 * w})};
      cut.outputs = {half_tensor("feature1_1", {1, 64, h, w}),
                     half_tensor("source1_2", {1, 128, h / 2, w / 2}),
                     half_tensor("source1_3", {1, 192, h / 4, w / 4}), half_tensor("half1", {1, 3, h, w})};
      break;
    case NeuflowPiece::Backbone:
      cut.inputs = {half_tensor("/flownet/Concat_output_0", {1, 3, h, w})};
      cut.outputs = {coarse(1), fine(1),
                     half_tensor("/flownet/conv_s8/LeakyRelu_1_output_0", {1, 128, h8, w8})};
      break;
    case NeuflowPiece::Coarse:
      cut.inputs = {coarse(2), fine(2)};
      cut.outputs = {float_tensor("/flownet/Mul_14_output_0", {2, 2, h8, w8}),
                     half_tensor("/flownet/merge_s8/conv2/Conv_output_0", {2, 128, h8, w8}),
                     half_tensor("/flownet/context_merge_s8/conv2/Conv_output_0", {2, 64, h8, w8})};
      break;
    case NeuflowPiece::Refine:
      cut.inputs = {half_tensor("/flownet/refine_s8/Concat_output_0", {2, kNeuflowRefineInputs, h8, w8})};
      cut.outputs = {half_tensor("/flownet/refine_s8/conv3/Conv_output_0", {2, 66, h8, w8})};
      break;
    case NeuflowPiece::Mask:
      cut.inputs = {half_tensor("/flownet/upsample_s8/Concat_output_0", {2, 130, h8, w8})};
      cut.outputs = {half_tensor("/flownet/upsample_s8/conv3/Conv_output_0", {2, 576, h8, w8})};
      break;
    case NeuflowPiece::Metric:
      cut.inputs = {half_tensor("/metricnet/Concat_30_output_0", {1, 14, h, w})};
      cut.outputs = {half_tensor("/metricnet/Mul_9_output_0", {1, 2, h, w})};
      break;
  }
  return cut;
}

std::expected<std::filesystem::path, Refusal> derive_neuflow_pair_pieces(const std::filesystem::path& pair,
                                                                         int height, int width) {
  return derive_gmfss_cut(
      kNeuflowPairCut, pair, height, width,
      [&](std::span<const std::byte> bytes) -> std::expected<std::vector<SplitPiece>, Refusal> {
        if (auto ok = recognized(bytes); !ok) return std::unexpected(std::move(ok.error()));
        std::vector<SplitPiece> pieces;
        pieces.reserve(kAll.size());
        for (const NeuflowPiece piece : kAll) pieces.push_back(neuflow_piece(piece, height, width));
        return pieces;
      });
}

}  // namespace kirari::onnx
