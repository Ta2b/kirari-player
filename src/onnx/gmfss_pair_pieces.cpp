#include "onnx/gmfss_pair_pieces.h"

#include <span>
#include <string>
#include <utility>
#include <vector>

#include "lower/onnx_model.h"
#include "onnx/gmflow_attention_native.h"
#include "onnx/gmflow_mlp.h"
#include "onnx/gmflow_native.h"
#include "onnx/gmflow_onnx_view.h"
#include "onnx/gmflow_propagation.h"
#include "onnx/gmfss_pair_native.h"
#include "onnx/model_source.h"

namespace kirari::onnx {
namespace {

// The pair as our kernels redo it: the readers of the native kernels follow GMFlow's transformer, its
// projections and every convolution node by node.
std::expected<void, Refusal> recognized(std::span<const std::byte> bytes) {
  const auto model = lower::onnx::read_onnx(bytes);
  if (!model) return refuse(RefusalCode::ModelUnreadable, model.error().detail);
  const OnnxView view(*model);
  if (auto ok = gmflow_full_flow(view); !ok) return std::unexpected(std::move(ok.error()));
  if (auto ok = gmflow_attention(view); !ok) return std::unexpected(std::move(ok.error()));
  if (auto ok = gmflow_mlp(view); !ok) return std::unexpected(std::move(ok.error()));
  if (auto ok = gmflow_propagation(view); !ok) return std::unexpected(std::move(ok.error()));
  if (auto ok = gmflow_backbone(view); !ok) return std::unexpected(std::move(ok.error()));
  if (auto ok = gmflow_upsampler(view); !ok) return std::unexpected(std::move(ok.error()));
  if (auto ok = gmfss_pair_nets(view); !ok) return std::unexpected(std::move(ok.error()));
  return {};
}

}  // namespace

std::string_view piece_name(GmfssPiece piece) {
  switch (piece) {
    case GmfssPiece::Encode:
      return "encode";
    case GmfssPiece::Backbone:
      return "backbone";
    case GmfssPiece::Mask:
      return "mask";
    case GmfssPiece::Metric:
      return "metric";
  }
  return "?";
}

SplitPiece gmfss_piece(GmfssPiece piece, int height, int width) {
  const std::int64_t h = height;
  const std::int64_t w = width;
  SplitPiece cut{.name = std::string(piece_name(piece)), .inputs = {}, .outputs = {}};
  switch (piece) {
    case GmfssPiece::Encode:
      cut.inputs = {half_tensor("/Slice_1_output_0", {1, 3, 2 * h, 2 * w})};
      cut.outputs = {
          half_tensor("feature1_1", {1, 64, h, w}),
          half_tensor("source1_2", {1, 128, h / 2, w / 2}),
          half_tensor("source1_3", {1, 192, h / 4, w / 4}),
          half_tensor("half1", {1, 3, h, w}),
          half_tensor("/flownet/Div_1_output_0", {1, 3, h, w}),
      };
      break;
    case GmfssPiece::Backbone:
      cut.inputs = {half_tensor("/flownet/Concat_output_0", {1, 3, h, w})};
      cut.outputs = {
          half_tensor("/flownet/backbone/trident_conv/Conv_output_0", {1, 128, h / 4, w / 4}),
          half_tensor("/flownet/backbone/trident_conv/Conv_1_output_0", {1, 128, h / 8, w / 8}),
      };
      break;
    case GmfssPiece::Mask:
      cut.inputs = {half_tensor("/flownet/Concat_65_output_0", {2, 130, h / 4, w / 4})};
      cut.outputs = {half_tensor("/flownet/upsampler/upsampler.2/Conv_output_0", {2, 144, h / 4, w / 4})};
      break;
    case GmfssPiece::Metric:
      cut.inputs = {half_tensor("/metricnet/Concat_30_output_0", {1, 14, h, w})};
      cut.outputs = {half_tensor("/metricnet/Mul_9_output_0", {1, 2, h, w})};
      break;
  }
  return cut;
}

std::expected<std::filesystem::path, Refusal> derive_gmfss_pair_pieces(const std::filesystem::path& pair,
                                                                       int height, int width) {
  return derive_gmfss_cut(
      kGmfssPairCut, pair, height, width,
      [&](std::span<const std::byte> bytes) -> std::expected<std::vector<SplitPiece>, Refusal> {
        if (auto ok = recognized(bytes); !ok) return std::unexpected(std::move(ok.error()));
        return std::vector{
            gmfss_piece(GmfssPiece::Encode, height, width), gmfss_piece(GmfssPiece::Backbone, height, width),
            gmfss_piece(GmfssPiece::Mask, height, width), gmfss_piece(GmfssPiece::Metric, height, width)};
      });
}

}  // namespace kirari::onnx
