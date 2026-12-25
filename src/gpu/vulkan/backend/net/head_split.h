// The first Conv of a network split on its input's channels (a pass specific to the Vulkan engine): Conv(x,
// W) = Conv(x[0, c), W[:, 0, c)) + Conv(x[c, C), W[:, c, C)). The blocks of fused DistilDRBA
// (nets/drba/fused_engine.h) read on their first c channels images and encodings that do not change from one
// instant to the next of the same pair: the fixed part is computed only once per pair, the remainder takes it
// as a residual (same model, two artifacts).
#pragma once

#include <array>
#include <expected>
#include <vector>

#include "core/types.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {

// Single-input graph, known shapes, read by a single Conv without groups. fixed: the graph becomes this Conv
// on channels [0, channels), without bias, and its output the graph's. Otherwise the input only keeps
// channels [channels, C) and a second input, "fixed" (the output of the fixed part), is added to the Conv's
// output before its activation (fuse_residuals fuses it). Refusal: GraphInvalid (expected structure missing),
// ShapeInvalid (channels outside ]0, C[). padded: the remainder's input rounded up to a multiple of 16
// channels, with zero weights, which the caller writes as zero (the fast variants that sum by slices of 16
// channels then take it).
std::expected<void, Refusal> split_head(lower::Graph& graph, int channels, bool fixed, bool padded = false);

// After the passes: the remainder reads "fixed" in Nhwc16, the layout that the fixed part writes, where a
// Conv alone adds it as its residual.
void fixed_part_as_nhwc(lower::Graph& graph);

// The head of a fused RIFE block: its first Conv (3 × 3, stride 2, padding 1, without groups, bias), followed
// by a LeakyRelu, which the glue computes itself (rife_fused_glue_conv.comp). Weights [output][input][3][3].
struct ConvHead {
  int out_channels = 0;
  int in_channels = 0;
  std::vector<float> weights;
  std::vector<float> bias;
  float alpha = 0.0F;
};

// Single-input graph of known shape, read by the head alone. Refusal: GraphInvalid.
std::expected<ConvHead, Refusal> read_head(const lower::Graph& graph);

// The graph's output reduced to its first channels channels: the ConvTranspose that writes it, without
// groups, no longer computes the others (weights and bias cut). The last block of fused RIFE and DistilDRBA,
// whose end only reads the flow and the mask (20 channels out of 52). Refusal: GraphInvalid, ShapeInvalid
// (channels outside ]0, C[).
std::expected<void, Refusal> keep_output_channels(lower::Graph& graph, int channels);

// The head removed: the graph's input becomes the output of its LeakyRelu (same shape). Refusal: those of
// read_head.
std::expected<void, Refusal> drop_head(lower::Graph& graph);

// The tail of the last block of fused RIFE: the 4 × 4 ConvTranspose with stride 2, padding 1, without groups,
// which writes the graph's output, reduced to its first out_channels outputs (the flow and the mask that the
// end reads), and which the end computes itself (rife_fused_finish_conv.comp). Weights [input][output][4][4].
struct ConvTail {
  int in_channels = 0;
  int out_channels = 0;
  std::vector<float> weights;
  std::vector<float> bias;
};

// Refusal: GraphInvalid (expected structure missing), ShapeInvalid (channels outside ]0, C]).
std::expected<ConvTail, Refusal> read_tail(const lower::Graph& graph, int channels);

// The encoder of fused RIFE, whole: the head, two 3 × 3 Convs of stride 1, each followed by a LeakyRelu of
// the same slope as the head's, then the tail, the only layers of the graph. A single kernel computes it
// (nets/rife/encoder.h).
struct ConvEncoder {
  std::array<ConvHead, 3> convs;
  ConvTail tail;
};
// Refusal: GraphInvalid (another structure).
std::expected<ConvEncoder, Refusal> read_encoder(const lower::Graph& graph);

// The confidence head of fused TemporalFix, whole: three 3 × 3 Convs of stride 1 with bias, a LeakyRelu after
// the first two, the only layers of the graph. The last one has a slope of 1: nothing follows it. A single
// kernel computes it (tfix_fused_head.comp). Refusal: GraphInvalid (another structure).
using ConvConfidence = std::array<ConvHead, 3>;
std::expected<ConvConfidence, Refusal> read_confidence(const lower::Graph& graph);

// The encoder of fused TemporalFix, whole: the same with four Convs, the first one of stride 2
// (nets/tfix/encoder.h).
using ConvTraits = std::array<ConvHead, 4>;
std::expected<ConvTraits, Refusal> read_traits(const lower::Graph& graph);

// The tail removed: the graph's output becomes the ConvTranspose's input (same shape). Refusal: those of
// read_tail.
std::expected<void, Refusal> drop_tail(lower::Graph& graph);

// The output of a fused RIFE block stored as the glue reads it, without a separate rearrangement: read_tail's
// ConvTranspose, with 4 m channels (m ≤ group), writes channel 4 c + p (phase p of the CRD DepthToSpace that
// the glue reads) to channel p · group + c, with zero weights and bias beyond m, then a block-2 SpaceToDepth
// stores its four spatial phases on the channels: output [1, 16 group, H / 2, W / 2], channel (2 (y & 1) + (x
// & 1)) · 4 group + p · group + c. Rewritten as a Conv per phase (transposes_as_convs), it writes this output
// directly (cancel_space_pairs). Refusal: those of read_tail, ShapeInvalid (4 m > 4 group).
std::expected<void, Refusal> output_by_phase(lower::Graph& graph, int group);

}  // namespace kirari::gpu::vk::net
