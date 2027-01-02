#include "gpu/vulkan/backend/nets/gmfss/flow_tiles.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>

#include "gpu/vulkan/backend/device/matrix_lanes.h"
#include "kernels/ref/half.h"

namespace kirari::gpu::vk::gmflow {
namespace {

using kernels::ref::float_to_half;

constexpr std::size_t kChannels = onnx::kGmflowModel;
constexpr std::size_t kSide = 16;  // of a tile

// Four lanes read a token as it lies in memory, sixteen bytes each: the place of a channel, among 128, in the
// tiles of use A that they then hold.
constexpr std::size_t place_of_channel(std::size_t c) {
  const std::size_t e = c % 8;
  return (2 * (c / 32) + (e >> 2U)) * kSide + 2 * (c % 32 / 8) + (e & 1U) + 8 * ((e >> 1U) & 1U);
}
// The same for the queries, whose tiles of 32 channels in 8 bits meet the keys as they lie in memory.
constexpr std::size_t place_of_key_channel(std::size_t c) {
  const std::size_t e = c % 4;
  return c / 16 * kSide + 2 * (c % 16 / 4) + (e & 1U) + 8 * (e >> 1U);
}
// The channel of each place.
constexpr std::array<std::size_t, kChannels> channels_of(std::size_t (*place)(std::size_t)) {
  std::array<std::size_t, kChannels> channels{};
  for (std::size_t c = 0; c < kChannels; ++c) channels[place(c)] = c;
  return channels;
}
constexpr std::array<std::size_t, kChannels> kTokenChannels = channels_of(place_of_channel);
constexpr std::array<std::size_t, kChannels> kKeyChannels = channels_of(place_of_key_channel);

// A tile of use B, its rows being inputs and its columns outputs: value(row, column).
template <class Value>
void put_tile(Halves& to, const Value& value) {
  for (std::size_t lane = 0; lane < kMatrixLanes; ++lane) {
    for (std::size_t e = 0; e < kLaneHalves; ++e) {
      const auto [row, column] = place_in_b(lane, e);
      to.push_back(float_to_half(value(row, column)));
    }
  }
}

}  // namespace

Halves attention_tiles(const onnx::GmflowAttentionLayer& layer, float scale) {
  const Folded matrices = folded(layer, scale);
  Halves out;
  out.reserve(2 * kChannels * kChannels);
  const auto put = [&out](const auto& weight) {
    for (std::size_t o = 0; o < kChannels; o += kSide)
      for (std::size_t i = 0; i < kChannels; i += kSide)
        put_tile(out, [&](std::size_t row, std::size_t column) { return weight(o + column, i + row); });
  };
  put([&](std::size_t o, std::size_t i) {
    return matrices.queries[kKeyChannels[o] * kChannels + kTokenChannels[i]];
  });
  put([&](std::size_t o, std::size_t i) { return matrices.merge[kTokenChannels[o] * kChannels + i]; });
  return out;
}

Halves attention_norm(const onnx::GmflowAttentionLayer& layer) {
  Halves out;
  for (std::size_t first = 0; first < kChannels; first += 8) {
    for (std::size_t c = first; c < first + 8; ++c) out.push_back(float_to_half(64.0F * layer.gamma[c]));
    for (std::size_t c = first; c < first + 8; ++c) out.push_back(float_to_half(layer.beta[c]));
  }
  return out;
}

Halves mlp_tiles(const onnx::GmflowMlpLayer& layer) {
  constexpr std::size_t kHidden = kTiledHidden;
  constexpr std::size_t kSlice = 2;  // tiles of the hidden layer
  constexpr std::size_t kSlices = kHidden / kSide / kSlice;
  Halves out;
  out.reserve(3 * kHidden * kChannels);
  // Of W1, the tiles that make a slice: those of x, then those of the message.
  const auto enter = [&](std::size_t slice) {
    for (std::size_t input = 0; input < 2 * kChannels; input += kSide) {
      const std::size_t half = input / kChannels * kChannels;
      for (std::size_t j = 0; j < kSlice; ++j) {
        put_tile(out, [&](std::size_t row, std::size_t column) {
          const std::size_t unit = (kSlice * slice + j) * kSide + column;
          return layer.w1[unit * 2 * kChannels + half + kTokenChannels[input - half + row]];
        });
      }
    }
  };
  // Of W2, those that take one.
  const auto leave = [&](std::size_t slice) {
    for (std::size_t j = 0; j < kSlice; ++j) {
      for (std::size_t o = 0; o < kChannels; o += kSide) {
        put_tile(out, [&](std::size_t row, std::size_t column) {
          return layer.w2[kTokenChannels[o + column] * kHidden + (kSlice * slice + j) * kSide + row];
        });
      }
    }
  };
  enter(0);
  leave(kSlices - 1);
  for (std::size_t slice = 1; slice < kSlices; ++slice) {
    enter(slice);
    leave(slice - 1);
  }
  return out;
}

Halves global_tiles(const onnx::GmflowPropagation& projections) {
  const onnx::GmflowProjection queries = folded(projections);
  Halves out;
  out.reserve((kChannels + 1) * kChannels);
  for (std::size_t o = 0; o < kChannels; o += kSide) {
    for (std::size_t i = 0; i < kChannels; i += kSide) {
      put_tile(out, [&](std::size_t row, std::size_t column) {
        return queries.weights[(o + column) * kChannels + kTokenChannels[i + row]];
      });
    }
  }
  for (const float bias : queries.bias) out.push_back(float_to_half(bias));
  return out;
}

// --- By rows ---

namespace {

// A block of weights: weight(output, input).
template <class Weight>
void put_block(Halves& to, const Weight& weight) {
  for (std::size_t o = 0; o < kSide; ++o)
    for (std::size_t i = 0; i < kSide; ++i) to.push_back(float_to_half(weight(o, i)));
}
// A matrix of 128 × 128, [8 outputs][8 inputs] blocks.
void put_blocks(Halves& to, std::span<const float> matrix) {
  for (std::size_t o = 0; o < kChannels; o += kSide)
    for (std::size_t i = 0; i < kChannels; i += kSide)
      put_block(to, [&](std::size_t row, std::size_t column) {
        return matrix[(o + row) * kChannels + i + column];
      });
}
void put_values(Halves& to, std::span<const float> values) {
  for (const float v : values) to.push_back(float_to_half(v));
}
void put_floats(Halves& to, std::span<const float> values) {
  for (const float v : values) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    to.push_back(static_cast<std::uint16_t>(bits & 0xFFFFU));
    to.push_back(static_cast<std::uint16_t>(bits >> 16U));
  }
}
template <class Value>
void put_byte_block(Halves& to, const std::array<float, kSide>& inv_scales, const Value& value) {
  for (std::size_t row = 0; row < kSide; ++row) {
    const float inv = inv_scales[row];
    const auto q = [&](std::size_t column) {
      return static_cast<std::uint8_t>(static_cast<std::int8_t>(
          std::clamp<int>(static_cast<int>(std::lround(value(row, column) * inv)), -127, 127)));
    };
    for (std::size_t column = 0; column < kSide; column += 2) {
      to.push_back(static_cast<std::uint16_t>(q(column) | (static_cast<std::uint16_t>(q(column + 1)) << 8U)));
    }
  }
}

}  // namespace

Halves attention_blocks(const onnx::GmflowAttentionLayer& layer, float scale) {
  const Folded matrices = folded(layer, scale);
  Halves out;
  out.reserve((2 * kChannels + 2) * kChannels);
  put_blocks(out, matrices.queries);
  put_blocks(out, matrices.merge);
  put_values(out, layer.gamma);
  put_values(out, layer.beta);
  return out;
}

Halves mlp_blocks(const onnx::GmflowMlpLayer& layer) {
  constexpr std::size_t kHidden = kTiledHidden;
  Halves out;
  out.reserve((3 * kHidden + 2) * kChannels);
  for (std::size_t unit = 0; unit < kHidden; unit += kSide) {
    for (std::size_t i = 0; i < 2 * kChannels; i += kSide)
      put_block(out, [&](std::size_t row, std::size_t column) {
        return layer.w1[(unit + row) * 2 * kChannels + i + column];
      });
    for (std::size_t o = 0; o < kChannels; o += kSide)
      put_block(out, [&](std::size_t row, std::size_t column) {
        return layer.w2[(o + row) * kHidden + unit + column];
      });
  }
  put_values(out, layer.gamma);
  put_values(out, layer.beta);
  return out;
}

Halves mlp_byte_blocks(const onnx::GmflowMlpLayer& layer) {
  constexpr std::size_t kHidden = kTiledHidden;
  constexpr std::size_t kSliceLines = 424;  // 256 W1 + 128 W2 + 4 scale_w1_tok + 4 scale_w1_msg + 32 scale_w2
  Halves out;
  out.reserve((kHidden / kSide * kSliceLines + 32) * 8);
  for (std::size_t unit = 0; unit < kHidden; unit += kSide) {
    std::array<float, kSide> scale_w1_tok{}, inv_w1_tok{};
    std::array<float, kSide> scale_w1_msg{}, inv_w1_msg{};
    for (std::size_t r = 0; r < kSide; ++r) {
      float max_t = 1.0F / 256.0F;
      float max_m = 1.0F / 256.0F;
      const std::size_t base = (unit + r) * 2 * kChannels;
      for (std::size_t c = 0; c < kChannels; ++c) max_t = std::max(max_t, std::abs(layer.w1[base + c]));
      for (std::size_t c = kChannels; c < 2 * kChannels; ++c)
        max_m = std::max(max_m, std::abs(layer.w1[base + c]));
      scale_w1_tok[r] = max_t / 127.0F;
      inv_w1_tok[r] = 127.0F / max_t;
      scale_w1_msg[r] = max_m / 127.0F;
      inv_w1_msg[r] = 127.0F / max_m;
    }
    for (std::size_t i = 0; i < kChannels; i += kSide)
      put_byte_block(out, inv_w1_tok, [&](std::size_t row, std::size_t column) {
        return layer.w1[(unit + row) * 2 * kChannels + i + column];
      });
    for (std::size_t i = kChannels; i < 2 * kChannels; i += kSide)
      put_byte_block(out, inv_w1_msg, [&](std::size_t row, std::size_t column) {
        return layer.w1[(unit + row) * 2 * kChannels + i + column];
      });
    std::array<float, kChannels> scale_w2{}, inv_w2{};
    for (std::size_t o = 0; o < kChannels; ++o) {
      float max_abs = 1.0F / 256.0F;
      const std::size_t base = o * kHidden + unit;
      for (std::size_t c = 0; c < kSide; ++c) max_abs = std::max(max_abs, std::abs(layer.w2[base + c]));
      scale_w2[o] = max_abs / 127.0F;
      inv_w2[o] = 127.0F / max_abs;
    }
    for (std::size_t o = 0; o < kChannels; o += kSide) {
      std::array<float, kSide> inv_slice{};
      for (std::size_t r = 0; r < kSide; ++r) inv_slice[r] = inv_w2[o + r];
      put_byte_block(out, inv_slice, [&](std::size_t row, std::size_t column) {
        return layer.w2[(o + row) * kHidden + unit + column];
      });
    }
    put_floats(out, scale_w1_tok);
    put_floats(out, scale_w1_msg);
    put_floats(out, scale_w2);
  }
  put_values(out, layer.gamma);
  put_values(out, layer.beta);
  return out;
}

Halves global_blocks(const onnx::GmflowPropagation& projections) {
  const onnx::GmflowProjection queries = folded(projections);
  Halves out;
  out.reserve((kChannels + 1) * kChannels);
  put_blocks(out, queries.weights);
  put_values(out, queries.bias);
  return out;
}

// --- The tables of a cut ---

std::vector<std::uint32_t> attention_tile_jobs(const kernels::gmflow::Cut& cut, int images, int queries,
                                               bool cross, KeysBy keys_by) {
  const int tiles = cut.tiles();
  std::vector<std::uint32_t> jobs;
  for (const kernels::gmflow::Region& region : cut.regions) {
    for (int image = 0; image < images; ++image) {
      const int keys = (image + (cross ? images / 2 : 0)) % images * tiles + region.first;
      for (int q = 0; q < region.tiles(); q += queries) {
        for (const int word : {image * tiles + region.first + q, std::min(queries, region.tiles() - q), keys,
                               keys_by == KeysBy::Tiles ? region.tiles() : region.tokens})
          jobs.push_back(static_cast<std::uint32_t>(word));
      }
    }
  }
  return jobs;
}

std::vector<std::uint32_t> places_of(const kernels::gmflow::Cut& cut) {
  std::vector<std::uint32_t> places(cut.order.size(), kNowhere);
  std::size_t tokens = 0;
  for (std::size_t place = 0; place < cut.order.size(); ++place) {
    if (cut.order[place] < 0) continue;
    places[static_cast<std::size_t>(cut.order[place])] = static_cast<std::uint32_t>(place);
    ++tokens;
  }
  places.resize(tokens);
  return places;
}

std::vector<std::uint32_t> moves(const kernels::gmflow::Cut& from, std::span<const std::uint32_t> to,
                                 std::size_t stride, int images, std::size_t rows) {
  std::vector<std::uint32_t> places;
  places.reserve(rows);
  for (std::size_t image = 0; image < static_cast<std::size_t>(images); ++image) {
    for (const int token : from.order)
      places.push_back(token < 0 ? kNowhere
                                 : static_cast<std::uint32_t>(image * stride) +
                                       to[static_cast<std::size_t>(token)]);
  }
  places.resize(rows, kNowhere);
  return places;
}

}  // namespace kirari::gpu::vk::gmflow
