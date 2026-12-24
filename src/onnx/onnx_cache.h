// Keeping an encoder's output from one pass to the next (TemporalFix, chain/plan/temporal_fix.h): the graph
// encodes each of its seven images (a batch of seven, convolutions image by image) before aligning them. An
// image read by seven passes in a row was encoded seven times. The split makes two models of it:
//
// - the encoder, one image 1 × 3 × H × W → its features 1 × C × H × W, run once per ingested image;
// - the window, the original graph where the encoder's output is replaced by the concatenation (axis 0) of
//   frames inputs of kept features, one per image.
//
// Idea taken from libaji (the-database/animejanai-inference, src/native/tfix.cpp, commit 1fea490: "each image
// is encoded once"), written here on our own ONNX splits; no line taken.
//
// Half size (app/play/engines/temporal_fix_model.h): the encoder first averages its image 2 × 2, and its
// half-size features are stored in DepthToSpace (C / 4 channels at full size); the window puts them back with
// SpaceToDepth. All inputs thus keep the images' H and W dimensions: the build profile gives them to all.
#pragma once

#include <cstddef>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"

namespace kirari::onnx {

struct EncoderCache {
  std::string_view source = "/Reshape_1_output_0";       // the encoder's input: N·frames × 3 × H × W
  std::string_view encoded = "/encode/Resize_output_0";  // its output: N·frames × channels × H × W
  std::string_view input = "input";                      // the input of the encoder's model
  std::string_view features = "features";                // the window's feature inputs
  int frames = 7;
  int channels = 4;
  bool half = false;
};

// The name of the window's feature input k: "<features>_<k>".
std::string feature_input_name(std::string_view features, int k);
// The channels of a feature input: channels, or channels / 4 at half size (DepthToSpace).
int feature_channels(const EncoderCache& cache);

// The encoder alone: input cache.input (1 × 3 × H × W, H and W free), output the features (stored in
// DepthToSpace at half size). Refused: ModelUnreadable, ModelMismatch (source or encoded absent from the
// graph), FieldOutOfRange (channels not a multiple of 4 at half size), those of extract_subgraph.
std::expected<std::vector<std::byte>, Refusal> cached_encoder(std::span<const std::byte> model,
                                                              const EncoderCache& cache);

// The window: model (already split into images, onnx_frames.h) whose inputs remain, followed by frames
// feature inputs (1 × feature_channels × H × W); the encoder is no longer there. Same refusals.
std::expected<std::vector<std::byte>, Refusal> with_cached_encoder(std::span<const std::byte> model,
                                                                   const EncoderCache& cache);

}  // namespace kirari::onnx
