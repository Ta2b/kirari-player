// The native NeuFlow v2 (nets/neuflow/net.h): its 3 × 3 convolutions on the networks of GMFSS
// (nets/gmfss/network.cuh), which take the kernels of the card, the rest on nets/neuflow/kernels.h.
// Reference: NeuFlow v2 (arXiv 2408.10161); its graph, tools/gmfss/neuflow_graph.py.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/card.h"
#include "gpu/nvidia/kernels/conv/net.h"
#include "gpu/nvidia/nets/gmflow/net.h"
#include "gpu/nvidia/nets/gmfss/network.cuh"
#include "gpu/nvidia/nets/neuflow/kernels.h"
#include "gpu/nvidia/nets/neuflow/net.h"
#include "gpu/nvidia/nets/neuflow/pointwise.h"

namespace kirari::gpu::cuda {
namespace {

namespace nf = neuflow;
using gmfss_plan::Network;
using onnx::GmfssGridConv, onnx::kNeuflowContext, onnx::kNeuflowFeatures, onnx::kNeuflowFold,
    onnx::kNeuflowTokens;

constexpr std::int64_t kHalf = sizeof(__half);

// The channels of a tensor written by a convolution: whole products of the kernels of the card. The resident
// ones have blocks of 48 for two images (kernels/conv/net.h).
int written(const GmfssGridConv& conv, bool two) {
  if (!resident::supported()) return (conv.cout + 15) / 16 * 16;
  const auto of_48 = [](int channels) { return channels > 64 && channels <= 96; };
  return two && of_48(conv.cin) && of_48(conv.cout) ? 96 : resident::padded(conv.cout);
}

// --- Networks of 3 × 3 ---

// A network at one size being written: its tensors, then its convolutions in order. two: on both images, or
// both directions, one above the other.
class Draft {
 public:
  explicit Draft(bool two = false) { io_.two = two; }

  // Given at launch, in the order of the calls.
  int external(int channels) {
    io_.external.push_back(tensor(channels));
    return io_.external.back();
  }
  // from, of whose channels conv reads those that start at first, through conv; skip is added before the
  // activation.
  int conv(const GmfssGridConv& conv, int from, int skip = -1, int first = 0) {
    const int to = tensor(written(conv, io_.two));
    onnx::GmfssGridStep& step = grid_.steps.emplace_back();
    const int channels = grid_.tensors[static_cast<std::size_t>(from)].channels;
    // The resident kernels read a part of a tensor, of more than sixteen channels; the others all of it.
    step.conv = widened(conv, resident::supported() ? std::max(first + conv.cin, 17) : channels, first);
    step.from = from;
    step.skip = skip;
    step.to = to;
    return to;
  }
  int keep(int tensor) {
    io_.kept.push_back(tensor);
    return tensor;
  }
  std::unique_ptr<Network> plan(nf::Cells cells, cudaStream_t stream, std::string& error) const {
    auto network = gmfss_plan::make_network(io_.two ? 2 * cells.height : cells.height, cells.width);
    if (!network->plan(grid_, io_, stream, error)) return nullptr;
    return network;
  }

 private:
  int tensor(int channels) {
    grid_.tensors.push_back({.level = 0, .channels = channels});
    return static_cast<int>(grid_.tensors.size()) - 1;
  }
  // Null weights for the inputs that conv does not have.
  static GmfssGridConv widened(const GmfssGridConv& conv, int channels, int first) {
    GmfssGridConv out = conv;
    out.cin = channels;
    out.weights.assign(
        conv.weights.size() / static_cast<std::size_t>(conv.cin) * static_cast<std::size_t>(channels), 0.F);
    auto to = out.weights.begin() + first;
    for (auto from = conv.weights.begin(); from != conv.weights.end(); from += conv.cin) {
      std::copy_n(from, conv.cin, to);
      if (from + conv.cin != conv.weights.end()) to += channels;
    }
    return out;
  }

  onnx::GmfssGrid grid_;
  gmfss_plan::Io io_;
};

// A planned network and the tensors that it leaves in its zone.
struct Part {
  std::unique_ptr<Network> network;
  std::array<int, 2> kept{-1, -1};

  std::int64_t bytes() const { return network->zone_bytes(); }
  int stride(int i) const { return network->tensor(kept[static_cast<std::size_t>(i)]).channels; }
  void* left(void* zone, int i) const {
    return Network::at(zone, network->tensor(kept[static_cast<std::size_t>(i)]));
  }
  void run(cudaStream_t stream, void* zone, std::initializer_list<const void*> bound) const {
    static_cast<void>(network->run(stream, zone, std::span(bound.begin(), bound.size())));
  }
};

// A tensor of both directions: that of the second one starts step bytes behind.
struct Both {
  void* first = nullptr;
  std::int64_t step = 0;

  void* of(std::size_t side) const {
    return static_cast<char*>(first) + static_cast<std::int64_t>(side) * step;
  }
};

// A network that does the same for both directions: in one go where the kernels take two images, one after
// the other in a zone of its own otherwise.
struct Sides {
  Part part;
  bool two = false;
  std::int64_t cells = 0;

  std::int64_t bytes() const { return two ? part.bytes() : 2 * one(); }
  int stride(int i) const { return part.stride(i); }
  Both left(void* zone, int i) const {
    return {.first = part.left(zone, i), .step = two ? cells * part.stride(i) * kHalf : one()};
  }
  void run(cudaStream_t stream, void* zone, std::initializer_list<Both> bound) const {
    for (std::size_t side = 0; side < (two ? 1 : 2); ++side) {
      std::vector<const void*> addresses;
      for (const Both& b : bound) addresses.push_back(b.of(side));
      static_cast<void>(part.network->run(stream, Both{zone, one()}.of(side), addresses));
    }
  }

 private:
  std::int64_t one() const { return (part.bytes() + 255) / 256 * 256; }
};

// What the radius, a plane of kNeuflowRadius with zeros around it, adds to the first convolution of a
// refinement, for both directions.
std::vector<__half> radius_part(const std::vector<float>& weights, nf::Cells cells) {
  constexpr std::size_t kOut = kNeuflowFeatures;
  std::vector<__half> out;
  out.reserve(2 * static_cast<std::size_t>(cells.count()) * kOut);
  for (int y = 0; y < cells.height; ++y)
    for (int x = 0; x < cells.width; ++x)
      for (std::size_t o = 0; o < kOut; ++o) {
        float sum = 0.F;
        for (int tap = 0; tap < 9; ++tap) {
          const int py = y + tap / 3 - 1, px = x + tap % 3 - 1;
          if (py >= 0 && py < cells.height && px >= 0 && px < cells.width)
            sum += weights[o * 9 + static_cast<std::size_t>(tap)];
        }
        out.push_back(__float2half_rn(static_cast<float>(onnx::kNeuflowRadius) * sum));
      }
  out.insert(out.end(), out.begin(), out.end());
  return out;
}

// --- Attention ---

struct Layer {
  nf::Pointwise projection, merge, widen, narrow;
  DeviceBuffer norms;  // the gain and the offset of the message, then those of the tokens

  bool build(const onnx::NeuflowAttention& from, nf::Cells both, cudaStream_t stream, std::string& error) {
    std::vector<float> values;
    for (const std::vector<float>* v : {&from.message_gain, &from.message_offset, &from.gain, &from.offset})
      values.insert(values.end(), v->begin(), v->end());
    if (const cudaError_t e = norms.upload(values.data(), values.size() * sizeof(float), stream);
        e != cudaSuccess) {
      error = cudaGetErrorString(e);
      return false;
    }
    return projection.build(from.projection, both.height, both.width, stream, error) &&
           merge.build(from.merge, both.height, both.width, stream, error) &&
           widen.build(from.widen, both.height, both.width, stream, error) &&
           narrow.build(from.narrow, both.height, both.width, stream, error);
  }
  const float* norm(int i) const { return norms.as<const float>() + i * kNeuflowTokens; }
};

// --- Memory ---

// Of an image, kept for the next pair: what the networks of the eighth and of the sixteenth leave.
struct Slot {
  std::int64_t eighth = 0, sixteenth = 0;
};
struct Places {
  std::array<Slot, 2> slots;
  // By turns: the cells of an image, then the tokens and what the attention makes of them, then the
  // refinements.
  std::int64_t pooled = 0, coarse_pooled = 0, pixels = 0, hidden = 0, folded = 0;
  std::int64_t tokens = 0, projected = 0, message = 0, joined = 0, widened = 0;
  std::int64_t coarse_context = 0, coarse_features = 0, coarse_flow = 0, coarse_moving = 0, scratch = 0;
  std::int64_t coarse_zone = 0, merge_zone = 0, state_zone = 0, fine_zone = 0;
  std::int64_t features = 0, context = 0, flow = 0, moving = 0, mask_flow = 0, mask_zone = 0, logits = 0;
  std::int64_t bytes = 0;
};

class Net final : public NeuflowNet {
 public:
  Net(int height, int width)
      : fine_{height / onnx::kNeuflowFactor, width / onnx::kNeuflowFactor},
        coarse_{fine_.height / 2, fine_.width / 2} {}

  bool build(const onnx::NeuflowWeights& from, cudaStream_t stream, std::string& error) {
    if (!networks(from, stream, error) || !tokens(from, stream, error)) return false;
    place();
    cudaError_t result = read_card(card_);
    if (result == cudaSuccess) result = nf::allow_attend();
    if (result == cudaSuccess) result = memory_.allocate(static_cast<std::size_t>(places_.bytes));
    if (result == cudaSuccess) return true;
    static_cast<void>(cudaGetLastError());
    error = std::string("memory: ") + cudaGetErrorString(result);
    return false;
  }

  std::int64_t workspace_bytes() const override { return places_.bytes; }

  cudaError_t run(cudaStream_t stream, const void* images, float* flow, bool reuse,
                  bool swapped) const override {
    const std::array<const Slot*, 2> slots{&places_.slots[swapped ? 1 : 0], &places_.slots[swapped ? 0 : 1]};
    const std::int64_t image_bytes = std::int64_t{fine_.count()} * onnx::kNeuflowCells8 * kHalf;
    for (std::size_t i = reuse ? 1 : 0; i < 2; ++i)
      if (const auto e =
              describe(stream, static_cast<const char*>(images) + static_cast<std::int64_t>(i) * image_bytes,
                       *slots[i]);
          e != cudaSuccess)
        return e;
    if (const auto e = attend(stream, slots); e != cudaSuccess) return e;
    if (const auto e = refine_coarse(stream); e != cudaSuccess) return e;
    if (const auto e = descend(stream, slots); e != cudaSuccess) return e;
    if (const auto e = refine_fine(stream); e != cudaSuccess) return e;
    return enlarge(stream, slots, flow);
  }

 private:
  // --- Construction ---

  bool networks(const onnx::NeuflowWeights& from, cudaStream_t stream, std::string& error) {
    const auto planned = [&](Part& part, const Draft& draft, std::array<int, 2> kept, nf::Cells cells,
                             const char* name) {
      part.kept = kept;
      part.network = draft.plan(cells, stream, error);
      if (part.network == nullptr) error = std::string(name) + ", " + error;
      return part.network != nullptr;
    };
    // The second image has to start with a tile of the kernels.
    const auto two = [](nf::Cells cells) { return resident::supported() && cells.height % 4 == 0; };
    const auto planned_twice = [&](Sides& sides, const Draft& draft, std::array<int, 2> kept, nf::Cells cells,
                                   const char* name) {
      sides.two = two(cells);
      sides.cells = cells.count();
      return planned(sides.part, draft, kept, cells, name);
    };
    Draft eighth;
    {
      const int pooled = eighth.external(nf::kPooled), hidden = eighth.external(kNeuflowFeatures);
      const int wide = eighth.conv(from.eighth_wide.second, eighth.conv(from.eighth_wide.first, pooled));
      const int narrow = eighth.conv(from.eighth_narrow.second,
                                     eighth.conv(from.eighth_narrow.first, pooled, -1, onnx::kNeuflowCells4));
      const int both = eighth.conv(from.eighth_from_narrow, narrow, eighth.conv(from.eighth_from_wide, wide));
      const int features = eighth.keep(eighth.conv(from.eighth_last, both));
      const int mask = eighth.keep(eighth.conv(from.mask_features, eighth.conv(from.image_last, hidden)));
      if (!planned(eighth_, eighth, {features, mask}, fine_, "eighth")) return false;
    }
    Draft sixteenth;
    {
      const int pooled = sixteenth.external(nf::kCoarsePooled), folded = sixteenth.external(kNeuflowFold);
      const int image =
          sixteenth.conv(from.sixteenth_image.second, sixteenth.conv(from.sixteenth_image.first, pooled));
      const int fold =
          sixteenth.conv(from.sixteenth_fold.second, sixteenth.conv(from.sixteenth_fold.first, folded));
      const int both =
          sixteenth.conv(from.sixteenth_from_fold, fold, sixteenth.conv(from.sixteenth_from_image, image));
      const int features = sixteenth.keep(sixteenth.conv(from.sixteenth_last, both));
      if (!planned(sixteenth_, sixteenth, {features, -1}, coarse_, "sixteenth")) return false;
    }
    Draft coarse(two(coarse_));
    {
      const int context = coarse.external(kNeuflowContext), radius = coarse.external(kNeuflowFeatures);
      const int still = coarse.conv(from.coarse.context, context, radius);
      const int last = coarse.keep(refined(coarse, from.coarse, coarse.external(nf::kMoving), still));
      if (!planned_twice(refine_coarse_, coarse, {last, -1}, coarse_, "refinement at a sixteenth"))
        return false;
    }
    Draft fine(two(fine_));
    {
      const int still = fine.external(kNeuflowFeatures);
      const int last = fine.keep(refined(fine, from.fine, fine.external(nf::kMoving), still));
      if (!planned_twice(refine_fine_, fine, {last, -1}, fine_, "refinement at an eighth")) return false;
    }
    Draft merge(two(fine_));
    {
      const int features = merge.external(2 * kNeuflowFeatures),
                context = merge.external(2 * kNeuflowContext);
      const std::array kept{merge.keep(merge.conv(from.features.first, features)),
                            merge.keep(merge.conv(from.context.first, context))};
      if (!planned_twice(merge_, merge, kept, fine_, "merge")) return false;
    }
    Draft state(two(fine_));
    {
      const int features = state.external(kNeuflowFeatures), context = state.external(kNeuflowContext),
                radius = state.external(kNeuflowFeatures);
      const int merged = state.keep(state.conv(from.features.second, features));
      const int still =
          state.keep(state.conv(from.fine.context, state.conv(from.context.second, context), radius));
      if (!planned_twice(state_, state, {merged, still}, fine_, "end of the merge")) return false;
    }
    Draft mask;
    const int flow = mask.external(nf::kMaskFlow), features = mask.external(2 * kNeuflowFeatures);
    const int hidden = mask.keep(mask.conv(from.mask_next, mask.conv(from.mask_flow, flow, features)));
    return planned(mask_, mask, {hidden, -1}, fine_, "mask");
  }

  static int refined(Draft& draft, const onnx::NeuflowRefine& from, int moving, int still) {
    int at = draft.conv(from.first, moving, still);
    for (const GmfssGridConv& conv : from.inner) at = draft.conv(conv, at);
    return draft.conv(from.last, at);
  }

  bool tokens(const onnx::NeuflowWeights& from, cudaStream_t stream, std::string& error) {
    const nf::Cells both{2 * coarse_.height, coarse_.width};
    for (std::size_t i = 0; i < layers_.size(); ++i)
      if (!layers_[i].build(from.attention[i], both, stream, error)) return false;
    if (!image_cells_.build(from.image_cells, fine_.height, fine_.width, stream, error) ||
        !mask_last_.build(from.mask_last, fine_.height, fine_.width, stream, error))
      return false;
    // Only its matching is used: its propagation keeps null projections.
    const onnx::GmflowProjection null{.weights = std::vector<float>(kNeuflowFeatures * kNeuflowFeatures, 0.F),
                                      .bias = std::vector<float>(kNeuflowFeatures, 0.F)};
    global_ = make_layer_global({.query = null, .keys = null}, coarse_.height, coarse_.width, error);
    if (global_ == nullptr) return false;
    std::vector<float> ends = from.scale;
    ends.insert(ends.end(), from.shift.begin(), from.shift.end());
    const std::vector<__half> coarse = radius_part(from.coarse.radius, coarse_),
                              fine = radius_part(from.fine.radius, fine_);
    cudaError_t result = ends_.upload(ends.data(), ends.size() * sizeof(float), stream);
    if (result == cudaSuccess)
      result = coarse_radius_.upload(coarse.data(), coarse.size() * sizeof(__half), stream);
    if (result == cudaSuccess)
      result = fine_radius_.upload(fine.data(), fine.size() * sizeof(__half), stream);
    // The host's copies go away with this call.
    if (result == cudaSuccess) result = cudaStreamSynchronize(stream);
    if (result == cudaSuccess) return true;
    error = cudaGetErrorString(result);
    return false;
  }

  // The parts that follow one another take the same memory.
  void place() {
    std::int64_t at = 0, most = 0;
    const auto region = [&](std::int64_t bytes) {
      const std::int64_t from = at;
      at += (bytes + 255) / 256 * 256;
      most = std::max(most, at);
      return from;
    };
    const std::int64_t fine = fine_.count() * kHalf, coarse = coarse_.count() * kHalf;
    Places& p = places_;
    for (Slot& slot : p.slots)
      slot.eighth = region(eighth_.bytes()), slot.sixteenth = region(sixteenth_.bytes());
    const std::int64_t shared = at;
    p.pooled = region(fine * nf::kPooled);
    p.coarse_pooled = region(coarse * nf::kCoarsePooled);
    p.pixels = region(fine * onnx::kNeuflowCells8);
    p.hidden = region(fine * kNeuflowFeatures);
    p.folded = region(coarse * kNeuflowFold);

    at = shared;
    p.coarse_context = region(2 * coarse * kNeuflowContext);
    p.coarse_features = region(2 * coarse * kNeuflowFeatures);
    p.coarse_flow = region(coarse_.count() * std::int64_t{2 * sizeof(float2)});
    p.coarse_zone = region(refine_coarse_.bytes());
    p.coarse_moving = region(2 * coarse * nf::kMoving);
    const std::int64_t after_coarse = at;
    p.scratch = region(static_cast<std::int64_t>(global_->scratch_bytes()));
    at = p.coarse_flow;  // written once the tokens are done
    p.tokens = region(2 * coarse * kNeuflowTokens);
    p.projected = region(2 * coarse * 3 * kNeuflowTokens);
    p.message = region(2 * coarse * kNeuflowTokens);
    p.joined = region(2 * coarse * 2 * kNeuflowTokens);
    p.widened = region(2 * coarse * 2 * kNeuflowTokens);

    at = after_coarse;
    p.features = region(2 * fine * 2 * kNeuflowFeatures);
    p.context = region(2 * fine * 2 * kNeuflowContext);
    p.flow = region(fine_.count() * std::int64_t{2 * sizeof(float2)});
    p.merge_zone = region(merge_.bytes());
    p.state_zone = region(state_.bytes());
    p.moving = region(2 * fine * nf::kMoving);
    p.fine_zone = region(refine_fine_.bytes());
    p.mask_flow = region(2 * fine * nf::kMaskFlow);
    p.mask_zone = region(mask_.bytes());
    p.logits = region(2 * fine * 9 * onnx::kNeuflowFactor * onnx::kNeuflowFactor);
    p.bytes = most;
  }

  // --- A pass ---

  void* at(std::int64_t bytes) const { return memory_.as<char>() + bytes; }

  // What an image alone gives.
  cudaError_t describe(cudaStream_t stream, const void* image, const Slot& slot) const {
    const Places& p = places_;
    if (const auto e =
            nf::launch_cells(stream, image, fine_, at(p.pooled), at(p.coarse_pooled), at(p.pixels));
        e != cudaSuccess)
      return e;
    if (const auto e = image_cells_.run(stream, at(p.pixels), at(p.hidden)); e != cudaSuccess) return e;
    eighth_.run(stream, at(slot.eighth), {at(p.pooled), at(p.hidden)});
    if (const auto e = nf::launch_fold(stream, eighth_.left(at(slot.eighth), 0), fine_, at(p.folded));
        e != cudaSuccess)
      return e;
    sixteenth_.run(stream, at(slot.sixteenth), {at(p.coarse_pooled), at(p.folded)});
    return cudaGetLastError();
  }

  cudaError_t attend(cudaStream_t stream, const std::array<const Slot*, 2>& slots) const {
    const Places& p = places_;
    void* const tokens = at(p.tokens);
    const auto coarse = [&](std::size_t i) { return sixteenth_.left(at(slots[i]->sixteenth), 0); };
    if (const auto e = nf::launch_tokens(stream, {coarse(0), coarse(1)}, coarse_, tokens); e != cudaSuccess)
      return e;
    for (const Layer& layer : layers_)
      if (const auto e = attend(stream, layer, tokens); e != cudaSuccess) return e;
    const auto* const ends = ends_.as<const float>();
    if (const auto e = nf::launch_leave(stream, tokens, ends, ends + kNeuflowTokens, coarse_,
                                        at(p.coarse_context), at(p.coarse_features));
        e != cudaSuccess)
      return e;
    return global_->match(stream, at(p.coarse_features), at(p.scratch), at(p.coarse_flow));
  }

  cudaError_t attend(cudaStream_t stream, const Layer& layer, void* tokens) const {
    const Places& p = places_;
    void* const message = at(p.message);
    if (const auto e = layer.projection.run(stream, tokens, at(p.projected)); e != cudaSuccess) return e;
    if (const auto e = nf::launch_attend(stream, at(p.projected), coarse_, at(p.joined), card_.sms);
        e != cudaSuccess)
      return e;
    if (const auto e = layer.merge.run(stream, at(p.joined), message); e != cudaSuccess) return e;
    if (const auto e =
            nf::launch_join(stream, tokens, message, layer.norm(0), layer.norm(1), coarse_, at(p.joined));
        e != cudaSuccess)
      return e;
    if (const auto e = layer.widen.run(stream, at(p.joined), at(p.widened)); e != cudaSuccess) return e;
    if (const auto e =
            nf::launch_gelu(stream, at(p.widened), std::int64_t{4} * coarse_.count() * kNeuflowTokens);
        e != cudaSuccess)
      return e;
    if (const auto e = layer.narrow.run(stream, at(p.widened), message); e != cudaSuccess) return e;
    return nf::launch_add(stream, message, layer.norm(2), layer.norm(3), coarse_, tokens);
  }

  // Of both directions, channels per cell.
  Both halves(std::int64_t from, nf::Cells cells, std::int64_t channels) const {
    return {.first = at(from), .step = cells.count() * channels * kHalf};
  }
  static std::array<const void*, 2> each(const Both& b) { return {b.of(0), b.of(1)}; }

  cudaError_t refine_coarse(cudaStream_t stream) const {
    const Places& p = places_;
    const nf::LookUp from{.features = each(halves(p.coarse_features, coarse_, kNeuflowFeatures))};
    if (const auto e = nf::launch_look_up(stream, from, coarse_, static_cast<float*>(at(p.coarse_flow)),
                                          at(p.coarse_moving));
        e != cudaSuccess)
      return e;
    refine_coarse_.run(stream, at(p.coarse_zone),
                       {halves(p.coarse_context, coarse_, kNeuflowContext),
                        {.first = coarse_radius_.as<void>()},
                        halves(p.coarse_moving, coarse_, nf::kMoving)});
    return cudaGetLastError();
  }

  cudaError_t descend(cudaStream_t stream, const std::array<const Slot*, 2>& slots) const {
    const Places& p = places_;
    const auto eighth = [&](std::size_t i) { return eighth_.left(at(slots[i]->eighth), 0); };
    const nf::Descent from{.fine = {eighth(0), eighth(1)},
                           .last = each(refine_coarse_.left(at(p.coarse_zone), 0)),
                           .stride = refine_coarse_.stride(0),
                           .features = at(p.coarse_features),
                           .context = at(p.coarse_context),
                           .flow = static_cast<const float*>(at(p.coarse_flow))};
    if (const auto e = nf::launch_descend(stream, from, fine_, at(p.features), at(p.context),
                                          static_cast<float*>(at(p.flow)));
        e != cudaSuccess)
      return e;
    merge_.run(
        stream, at(p.merge_zone),
        {halves(p.features, fine_, 2 * kNeuflowFeatures), halves(p.context, fine_, 2 * kNeuflowContext)});
    const std::array merged{merge_.left(at(p.merge_zone), 0), merge_.left(at(p.merge_zone), 1)};
    for (int i = 0; i < 2; ++i)
      for (std::size_t side = 0; side < 2; ++side)
        if (const auto e = nf::launch_gelu(stream, merged[static_cast<std::size_t>(i)].of(side),
                                           std::int64_t{fine_.count()} * merge_.stride(i));
            e != cudaSuccess)
          return e;
    state_.run(stream, at(p.state_zone), {merged[0], merged[1], {.first = fine_radius_.as<void>()}});
    return cudaGetLastError();
  }

  cudaError_t refine_fine(cudaStream_t stream) const {
    const Places& p = places_;
    const Both features = state_.left(at(p.state_zone), 0), still = state_.left(at(p.state_zone), 1);
    nf::LookUp from{.features = each(features), .last = {}, .stride = refine_fine_.stride(0)};
    for (int i = 0; i < onnx::kNeuflowIterations; ++i) {
      if (const auto e =
              nf::launch_look_up(stream, from, fine_, static_cast<float*>(at(p.flow)), at(p.moving));
          e != cudaSuccess)
        return e;
      refine_fine_.run(stream, at(p.fine_zone), {still, halves(p.moving, fine_, nf::kMoving)});
      from.last = each(refine_fine_.left(at(p.fine_zone), 0));
    }
    return cudaGetLastError();
  }

  cudaError_t enlarge(cudaStream_t stream, const std::array<const Slot*, 2>& slots, float* out) const {
    const Places& p = places_;
    auto* const flow = static_cast<float*>(at(p.flow));
    if (const auto e = nf::launch_mask_flow(stream, each(refine_fine_.left(at(p.fine_zone), 0)),
                                            refine_fine_.stride(0), fine_, flow, at(p.mask_flow));
        e != cudaSuccess)
      return e;
    const Both mask_flow = halves(p.mask_flow, fine_, nf::kMaskFlow),
               logits = halves(p.logits, fine_, 9 * onnx::kNeuflowFactor * onnx::kNeuflowFactor);
    for (std::size_t side = 0; side < 2; ++side) {
      mask_.run(stream, at(p.mask_zone), {mask_flow.of(side), eighth_.left(at(slots[side]->eighth), 1)});
      if (const auto e = mask_last_.run(stream, mask_.left(at(p.mask_zone), 0), logits.of(side));
          e != cudaSuccess)
        return e;
    }
    return nf::launch_expand(stream, logits.first, flow, fine_, out);
  }

  nf::Cells fine_, coarse_;
  Card card_;  // at an eighth, at a sixteenth
  Part eighth_, sixteenth_, mask_;
  Sides refine_coarse_, merge_, state_, refine_fine_;
  std::array<Layer, 2> layers_;
  nf::Pointwise image_cells_, mask_last_;
  std::unique_ptr<GmflowGlobalNet> global_;
  DeviceBuffer ends_, coarse_radius_, fine_radius_;
  Places places_;
  DeviceBuffer memory_;
};

}  // namespace

std::unique_ptr<NeuflowNet> NeuflowNet::create(const onnx::NeuflowWeights& weights, int height, int width,
                                               cudaStream_t stream, std::string& error) {
  if (height < 32 || width < 32 || height % 32 != 0 || width % 32 != 0 || height > 2176 || width > 3840) {
    error = "image size";
    return nullptr;
  }
  auto net = std::make_unique<Net>(height, width);
  if (!net->build(weights, stream, error)) return nullptr;
  return net;
}

}  // namespace kirari::gpu::cuda
