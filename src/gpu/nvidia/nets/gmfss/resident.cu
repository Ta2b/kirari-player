// GMFSS's native networks from the RTX 30 on (nets/gmfss/network.cuh): their convolutions handed to the
// resident kernels (kernels/conv/net.h), and the two layers that end the GridNet made one
// (nets/gmfss/grid_tail.cuh).
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/conv/net.h"
#include "gpu/nvidia/nets/gmfss/grid_tail.cuh"
#include "gpu/nvidia/nets/gmfss/network.cuh"
#include "gpu/nvidia/nets/gmfss/splat.h"
#include "kernels/spec/gmfss.h"

namespace kirari::gpu::cuda::gmfss_plan {
namespace {

using onnx::GmfssGrid;
using onnx::GmfssGridStep;

// --- End of the GridNet ---

class Tail final : public resident::Unit {
 public:
  Tail(int height, int width, int sms) : fh_(height), fw_(width), sms_(sms) {}

  bool load(const onnx::GmfssGridConv& first, const onnx::GmfssGridConv& last, cudaStream_t stream,
            std::string& error) {
    const gmfss_tail::Joined joined = gmfss_tail::join({.first = first.weights.data(),
                                                        .first_bias = first.bias.data(),
                                                        .last = last.weights.data(),
                                                        .last_bias = last.bias.data()});
    cudaError_t result =
        weights_.upload(joined.weights.data(), joined.weights.size() * sizeof(std::uint32_t), stream);
    if (result == cudaSuccess)
      result = bias_.upload(joined.bias.data(), joined.bias.size() * sizeof(float), stream);
    if (result == cudaSuccess)
      result = cudaFuncSetAttribute(gmfss_tail::convolution, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    gmfss_tail::kShared);
    if (result == cudaSuccess) return true;
    static_cast<void>(cudaGetLastError());
    error = std::string("weights of the GridNet's end: ") + cudaGetErrorString(result);
    return false;
  }

  // The two rows of the output an input row gives count as one.
  bands::Reach reach() const override { return bands::Reach::kPair; }
  // Measured on an L4 at 900 MHz.
  bands::Cost cost() const override {
    return {.launches = 1,
            .pieces = 1,
            .high = 1,
            .across = (fw_ + gmfss_tail::kSpan - 1) / gmfss_tail::kSpan,
            .tile = 3400.,
            .start = 11600.};
  }
  void launch(cudaStream_t stream, const resident::Place& from, const resident::Place* /*more*/,
              const resident::Place& to, bands::Rows rows) const override {
    gmfss_tail::Params p;
    p.in = from.data;
    p.in_ring = from.ring;
    p.in_row = from.at.row;
    p.out = reinterpret_cast<__half*>(to.data);
    p.w = weights_.as<const uint4>();
    p.bias = bias_.as<const float>();
    p.fh = fh_;
    p.fw = fw_;
    p.y0 = rows.from;
    p.y1 = rows.to;
    gmfss_tail::convolution<<<gmfss_tail::Way::blocks(fw_, rows.count(), sms_), gmfss_tail::kThreads,
                              gmfss_tail::kShared, stream>>>(p);
  }

 private:
  int fh_, fw_, sms_;
  DeviceBuffer weights_, bias_;
};

// A PixelShuffle of 64 channels that only the last convolution reads, to three colours.
bool ends_joined(const GmfssGrid& grid) {
  if (grid.steps.size() < 3) return false;
  const GmfssGridStep &first = grid.steps[grid.steps.size() - 2], &last = grid.steps.back();
  const auto plain = [](const GmfssGridStep& s) {
    return s.skip < 0 && s.conv.in_slope == 1.F && s.conv.out_slope == 1.F && s.conv.stride == 1 &&
           !s.conv.transposed && s.conv.cin == gmfss_tail::kC;
  };
  return plain(first) && plain(last) && first.shuffle && !last.shuffle && last.from == first.to &&
         first.conv.cout == 4 * gmfss_tail::kC && last.conv.cout == gmfss_tail::kColours;
}

// --- Inputs of the GridNet ---

// Some rows of an input (nets/gmfss/splat.h), as a layer that reads what both sides push there.
class Input final : public resident::Unit {
 public:
  Input(const splat::GridInputs& inputs, int input) : inputs_(inputs), input_(input) {}

  bands::Reach reach() const override { return bands::Reach::kSame; }
  bands::Cost cost() const override { return inputs_.cost(input_); }
  void launch(cudaStream_t stream, const resident::Place& from, const resident::Place* more,
              const resident::Place& to, bands::Rows rows) const override {
    inputs_.fill(stream, input_, from.data, more->data, to, rows);
  }

 private:
  const splat::GridInputs& inputs_;
  int input_;
};

// --- Network ---

class ResidentNetwork final : public Network {
 public:
  ResidentNetwork(int height, int width) : height_(height), width_(width) {}

  bool plan(const GmfssGrid& grid, const Io& io, cudaStream_t stream, std::string& error) override {
    bands::Card card;
    if (!resident::read_card(card, error)) return false;
    joined_ = io.rgb >= 0 && ends_joined(grid);
    if (io.rgb >= 0 && !joined_) {
      error = "end of the GridNet";
      return false;
    }
    std::vector<resident::Tensor> tensors = placed(grid, io);
    std::vector<resident::Layer> layers;
    const std::vector<Slopes> slopes = folded(grid, io);
    const std::size_t count = grid.steps.size() - (joined_ ? 2 : 0);
    for (std::size_t i = 0; i < count; ++i) {
      const GmfssGridStep& step = grid.steps[i];
      if (io.inputs != nullptr) add_inputs(step, static_cast<int>(grid.tensors.size()), *io.inputs, layers);
      resident::Layer& layer = layers.emplace_back();
      layer.from = step.from;
      layer.skip = step.skip;
      layer.to = step.to;
      layer.unit = unit(step, io, slopes[i], tensors, card, stream, error);
      if (layer.unit != nullptr) continue;
      error = "convolution " + std::to_string(i) + ": " + error;
      return false;
    }
    if (joined_) {
      const GmfssGridStep &first = grid.steps[count], &last = grid.steps[count + 1];
      auto tail = std::make_unique<Tail>(height_, width_, card.sms);
      if (!tail->load(first.conv, last.conv, stream, error)) return false;
      resident::Layer& layer = layers.emplace_back();
      layer.from = first.from;
      layer.to = last.to;
      layer.unit = std::move(tail);
    }
    net_.plan(std::move(tensors), std::move(layers), card);
    return true;
  }

  std::int64_t zone_bytes() const override { return net_.bytes(); }
  Placed tensor(int id) const override {
    const resident::Tensor& t = net_.tensor(id);
    return {.height = t.height, .width = t.width, .channels = t.channels, .offset = net_.offset(id)};
  }
  bool tail() const override { return joined_; }
  bool run(cudaStream_t stream, void* zone, std::span<const void* const> bound, __half* rgb) const override {
    std::vector<void*> addresses;
    for (const void* address : bound) addresses.push_back(const_cast<void*>(address));
    addresses.push_back(rgb);
    net_.run(stream, zone, addresses);
    return joined_;
  }

 private:
  struct Slopes {
    float in = 1.F, out = 1.F;
  };

  // The tensors at their sizes: the features of the GridNet by groups of eight channels, the images by
  // planes; the final one, given last, has a row for two of the image.
  std::vector<resident::Tensor> placed(const GmfssGrid& grid, const Io& io) const {
    std::vector<resident::Tensor> tensors;
    for (const onnx::GmfssGridTensor& t : grid.tensors) {
      const bool full = t.level == onnx::kGmfssFullLevel;
      tensors.push_back({.height = full ? 2 * height_ : height_ >> t.level,
                         .width = full ? 2 * width_ : width_ >> t.level,
                         .channels = t.channels});
    }
    const auto of = [&](int id) -> resident::Tensor& { return tensors[static_cast<std::size_t>(id)]; };
    for (std::size_t i = 0; i < io.external.size(); ++i) of(io.external[i]).bound = static_cast<int>(i);
    for (const int id : io.written) of(id).before = true;
    for (const int id : io.kept) of(id).after = true;
    if (io.image >= 0) of(io.image).channels = 3, of(io.image).form = resident::Form::kPlanes;
    auto bound = static_cast<int>(io.external.size());
    for (const int id : io.grouped) of(id).form = resident::Form::kGroups, of(id).bound = bound++;
    if (io.inputs != nullptr) {
      for (int id = 1; id < onnx::kGmfssGridInputs; ++id) of(id).form = resident::Form::kGroups;
      for (int pushed = 0; pushed < kPushed; ++pushed) {
        const int level = pushed % image_of(1) - 1;  // −1: an image
        resident::Tensor from = of(level + 1);
        from.bound = bound++;
        from.channels = level < 0 ? kernels::kGmfssImagePlanes : from.channels / 2;
        if (level < 0) from.form = resident::Form::kPlanes;
        tensors.push_back(from);
      }
    }
    if (joined_)
      of(io.rgb) = {.height = height_,
                    .width = width_,
                    .channels = 4 * gmfss_tail::kColours,
                    .form = resident::Form::kPlanes,
                    .bound = bound};
    return tensors;
  }

  // The inputs of the GridNet that a convolution is the first to read; first: the rank of what the sides push
  // among the tensors.
  static void add_inputs(const GmfssGridStep& step, int first, const splat::GridInputs& inputs,
                         std::vector<resident::Layer>& layers) {
    for (const int id : {step.from, step.skip}) {
      if (id < 0 || id >= onnx::kGmfssGridInputs ||
          std::ranges::find(layers, id, &resident::Layer::to) != layers.end())
        continue;
      resident::Layer& layer = layers.emplace_back();
      layer.from = first + (id == 0 ? image_of(0) : features_of(0, id - 1));
      layer.skip = first + (id == 0 ? image_of(1) : features_of(1, id - 1));
      layer.to = id;
      layer.unit = std::make_unique<Input>(inputs, id);
    }
  }

  // The PReLU of an input goes to the convolution that writes it, when nothing else reads that input, not
  // even as a residual: it is then applied once per value, not once per value read.
  static std::vector<Slopes> folded(const GmfssGrid& grid, const Io& io) {
    const auto read_after = [&](int id) {
      return std::ranges::find(io.kept, id) != io.kept.end() ||
             std::ranges::find(io.grouped, id) != io.grouped.end();
    };
    std::vector<Slopes> slopes;
    for (const GmfssGridStep& s : grid.steps) slopes.push_back({s.conv.in_slope, s.conv.out_slope});
    for (std::size_t i = 0; i < grid.steps.size(); ++i) {
      const int t = grid.steps[i].from;
      std::ptrdiff_t reads = 0;
      for (const GmfssGridStep& s : grid.steps) reads += (s.from == t ? 1 : 0) + (s.skip == t ? 1 : 0);
      if (reads != 1 || read_after(t)) continue;
      for (std::size_t j = 0; j < i; ++j)
        if (grid.steps[j].to == t && slopes[j].out == 1.F) std::swap(slopes[j].out, slopes[i].in);
    }
    return slopes;
  }

  static std::unique_ptr<resident::Unit> unit(const GmfssGridStep& step, const Io& io, Slopes slopes,
                                              const std::vector<resident::Tensor>& tensors,
                                              const bands::Card& card, cudaStream_t stream,
                                              std::string& error) {
    using resident::Kind;
    const onnx::GmfssGridConv& conv = step.conv;
    const auto of = [&](int id) { return tensors[static_cast<std::size_t>(id)]; };
    const resident::Tensor from = of(step.from), to = of(step.to);
    const bool image = step.from == io.image;
    if (step.shuffle ||
        (step.skip >= 0 && (of(step.skip).channels != to.channels || of(step.skip).form != to.form ||
                            of(step.skip).height != to.height)) ||
        (!image && from.channels < conv.cin) || to.channels < conv.cout) {
      error = "input, output or residual";
      return nullptr;
    }
    return resident::make_unit({.kind = image              ? Kind::kImage
                                        : conv.transposed  ? Kind::kDouble
                                        : conv.stride == 2 ? Kind::kHalf
                                                           : Kind::kSame,
                                .cin = conv.cin,
                                .cout = conv.cout,
                                .weights = &conv.weights,
                                .bias = &conv.bias,
                                .in_slope = slopes.in,
                                .out_slope = slopes.out,
                                .more = step.skip >= 0,
                                .ih = from.height,
                                .iw = from.width,
                                .ow = to.width,
                                .split = io.two ? from.height / 2 : 0},
                               card, stream, error);
  }

  int height_, width_;
  bool joined_ = false;  // the last two convolutions of the GridNet
  resident::Net net_;
};

}  // namespace

std::unique_ptr<Network> make_resident_network(int height, int width) {
  return std::make_unique<ResidentNetwork>(height, width);
}

}  // namespace kirari::gpu::cuda::gmfss_plan
