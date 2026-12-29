// Sections: Weights; Creation; Recording.
#include "gpu/vulkan/backend/nets/artcnn/held.h"

#include <array>
#include <bit>
#include <cstddef>
#include <cstring>
#include <span>
#include <string_view>
#include <utility>

#include "gpu/vulkan/backend/net/conv_held_wino.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/nets/artcnn/taps.h"
#include "gpu/vulkan/compute/refuse.h"
#include "kirari_vk_backend_spirv.h"
#include "lower/graph.h"
#include "onnx/artcnn_fold.h"

namespace kirari::gpu::vk::artcnn {
namespace {

// --- Weights ---

constexpr int kBorders = 8;  // artcnn_held.glsl, border
Border border_of(int number) {
  return {.row = (number + 1) / 3, .column = (number + 1) % 3};
}

constexpr int kPart = 8;  // channels of an invocation of the last kernel

// The activations that a 3 × 3 layer reads and writes: pixel after pixel.
net::Desc4 activations(std::uint32_t channels, const Frame& frame) {
  return {.n = 1, .c = channels, .h = frame.height, .w = frame.width, .order = 1, .cp = channels};
}

// turned: the rows for the columns.
lower::Tensor onnx_order(const onnx::RifeNativeLayer& layer, bool turned = false) {
  lower::Tensor w;
  w.value.f.resize(at(layer.cout * layer.cin * 9));
  for (int o = 0; o < layer.cout; ++o)
    for (int t = 0; t < 9; ++t)
      for (int i = 0; i < layer.cin; ++i)
        w.value.f[at((o * layer.cin + i) * 9 + (turned ? t % 3 * 3 + t / 3 : t))] =
            layer.weights[at((o * 9 + t) * layer.cin + i)];
  return w;
}

// The 5 × 5 of the luma. apart: the layers behind the skip are not folded, and count their own biases.
std::vector<std::uint32_t> pack_luma(const onnx::ArtcnnNative& net, bool apart) {
  std::vector<std::uint32_t> to;
  const Borders borders(net);
  const int pairs = net.channels / 2 + 2;
  // The outputs of the pair: two channels, or two phases of the skip.
  const auto each = [&](const Ends& ends, const auto& give) {
    for (int pair = 0; pair < pairs; ++pair) {
      const bool skip = pair >= net.channels / 2;
      std::vector<double> bias = skip ? ends.skip_bias : ends.first_bias;
      if (skip && apart)
        for (std::size_t o = 0; o < bias.size(); ++o) bias[o] -= ends.last.bias[o];
      give(skip ? ends.skip : ends.first, bias, 2 * (skip ? pair - net.channels / 2 : pair));
    }
  };
  each(borders.of({}), [&](const onnx::ArtcnnFold& fold, const std::vector<double>& bias, int o) {
    for (int t = 0; t < 25; ++t)
      to.push_back(halves(fold.tap(o, t / 5, t % 5, 0), fold.tap(o + 1, t / 5, t % 5, 0)));
    to.push_back(halves(one_tap(fold, bias, o), one_tap(fold, bias, o + 1)));
    to.insert(to.end(), 2, 0U);
  });
  for (int i = 0; i < kBorders; ++i) {
    const Border border = border_of(i);
    each(borders.of(border), [&](const onnx::ArtcnnFold& fold, const std::vector<double>& bias, int o) {
      for (int t = 0; t < 5; ++t) to.push_back(halves(border.tap(fold, o, t), border.tap(fold, o + 1, t)));
      to.push_back(halves(border.one_tap(fold, bias, o), border.one_tap(fold, bias, o + 1)));
      to.insert(to.end(), 2, 0U);
    });
  }
  return to;
}

}  // namespace

std::vector<std::uint32_t> pack_held_head(const onnx::ArtcnnNative& net) {
  return pack_luma(net, false);
}

std::vector<std::uint32_t> pack_held_whole(const onnx::ArtcnnNative& net) {
  std::vector<std::uint32_t> to = pack_luma(net, true);
  const auto points = [&](const onnx::RifeNativeLayer& layer, const net::detail::HeldWinoShape& shape) {
    const std::vector<std::byte> bytes = net::detail::held_wino_weights(onnx_order(layer, true), shape);
    std::vector<std::uint32_t> words(bytes.size() / sizeof(std::uint32_t));
    std::memcpy(words.data(), bytes.data(), bytes.size());
    to.insert(to.end(), words.begin(), words.end());
  };
  for (std::size_t k = 2; k < 6; ++k)
    points(net.layers[k], {.cin = 16, .cout = 16, .outs = 2, .parts = 1, .pairs = 1, .run = 2});
  points(net.layers[6], {.cin = 16, .cout = 4, .outs = 0, .parts = 2, .pairs = 1, .run = 1});
  for (std::size_t k = 2; k < 6; ++k)
    for (std::size_t o = 0; o < 16; o += 2)
      to.push_back(halves(double{net.layers[k].bias[o]}, double{net.layers[k].bias[o + 1]}));
  return to;
}

std::vector<std::uint32_t> pack_held_tail(const onnx::ArtcnnNative& net) {
  std::vector<std::uint32_t> to;
  const Borders borders(net);
  // Eight channels to a phase, by pairs: the weight of a channel.
  const auto part_of = [&](int part, const auto& weight) {
    for (int i = kPart * part; i < kPart * (part + 1); i += 2) to.push_back(halves(weight(i), weight(i + 1)));
  };
  const onnx::ArtcnnFold& last = borders.of({}).last;
  for (int phase = 0; phase < 4; ++phase)
    for (int part = 0; part < net.channels / kPart; ++part)
      for (int p = 0; p < onnx::kArtcnnProductPoints; ++p)
        for (int column = 4; column >= 0; --column)
          part_of(part, [&](int i) {
            return onnx::artcnn_product_at(p, [&](int row) { return last.tap(phase, row, column, i); });
          });
  for (int number = 0; number < kBorders; ++number) {
    const Border border = border_of(number);
    const onnx::ArtcnnFold& fold = borders.of(border).last;
    for (int phase = 0; phase < 4; ++phase)
      for (int part = 0; part < net.channels / kPart; ++part)
        for (int run = 0; run < onnx::kArtcnnProductPoints; ++run)
          part_of(part, [&](int i) {
            const auto tap = [&](int t) { return border.tap(fold, phase, t, i); };
            if (border.row == 0) return onnx::artcnn_product_at(run, tap);
            return run < 5 ? tap(run) : 0.;
          });
  }
  return to;
}

// --- Creation ---

std::expected<HeldKernels, Refusal> HeldKernels::create(VkContext& context, MemoryAllocator& memory,
                                                        PipelineCache& pipelines,
                                                        const onnx::ArtcnnNative& net, const Form& form,
                                                        const Frame& frame) {
  HeldKernels made;
  made.form_ = form;
  if (!form.held) return refuse(RefusalCode::InputMismatch, "ArtCNN: no kernels on held weights");
  const Held& held = *form.held;
  std::expected<void, Refusal> ok;
  // Nothing once a step has been refused.
  const auto buffer = [&](VkDeviceSize bytes) {
    if (!ok) return;
    auto created = Buffer::create(context, memory, bytes, MemoryUse::Device);
    if (created)
      made.buffers_.push_back(std::move(*created));
    else
      ok = std::unexpected(std::move(created.error()));
  };
  const auto filled = [&](std::span<const std::byte> bytes) {
    buffer(bytes.size());
    if (ok) ok = upload(context, memory, made.buffers_.back(), 0, bytes);
  };
  const std::vector<std::uint32_t> head = pack_held_head(net), tail = pack_held_tail(net);
  filled(std::as_bytes(std::span(head)));
  filled(std::as_bytes(std::span(tail)));
  for (std::size_t k = 0; k < kWide; ++k) {
    const onnx::RifeNativeLayer& layer = net.layers[2 + k];
    filled(net::detail::held_wino_weights(onnx_order(layer), held.wide));
    filled(std::as_bytes(std::span(layer.bias)));
  }
  const VkDeviceSize pixels = VkDeviceSize{frame.height} * frame.width;
  for (int k = 0; k < 2; ++k) buffer(pixels * form.channels * 2);
  buffer(pixels * 4 * 2);

  const auto pipeline = [&](std::string_view shader, std::span<const std::uint32_t> constants,
                            std::uint32_t push_bytes) -> const Pipeline* {
    if (!ok) return nullptr;
    auto got = pipelines.get({.shader = shader,
                              .constants = constants,
                              .buffers = 0,
                              .push_bytes = push_bytes,
                              .spirv = net::spirv::words(shader)});
    if (got) return *got;
    ok = std::unexpected(std::move(got.error()));
    return nullptr;
  };
  constexpr std::uint32_t kAddress = sizeof(VkDeviceAddress);
  constexpr std::uint32_t kNumbers = sizeof(Numbers);
  made.first_ = pipeline(kHeldHead, held.head_constants(form.channels), (4 * kAddress) + kNumbers);
  const net::Desc4 acts = activations(form.channels, frame);
  constexpr std::uint32_t kF16 = 1;
  std::vector<std::uint32_t> layer =
      net::detail::conv_constants(acts, kF16, acts, kF16, {.kh = 3, .kw = 3, .pt = 1, .pl = 1}, 1,
                                  {.act = static_cast<std::uint32_t>(lower::Activation::Relu)});
  const net::detail::HeldWinoShape& s = held.wide;
  layer.insert(layer.end(),
               {s.outs, s.lanes(), s.parts, s.across, 0U, s.pairs, s.run, held.signs ? 1U : 0U, 0U, s.slots});
  made.layer_ = pipeline(kHeldLayer, layer, 5 * kAddress);
  made.last_ = pipeline(kHeldTail, held.tail_constants(form.channels), (5 * kAddress) + kNumbers);
  if (!ok) return std::unexpected(std::move(ok.error()));
  return made;
}

// --- Recording ---

std::expected<void, Refusal> HeldKernels::record(Recorder& recorder, const VkContext& context,
                                                 const BufferView& source, const BufferView& enlarged,
                                                 Numbers numbers) const {
  std::vector<std::byte> push;
  const auto start = [&](std::span<const BufferView> reached) {
    push.clear();
    for (const BufferView& view : reached) {
      const auto address =
          std::bit_cast<std::array<std::byte, sizeof(VkDeviceAddress)>>(address_of(context, view));
      push.insert(push.end(), address.begin(), address.end());
    }
  };
  const auto finish = [&](std::int32_t cut) {
    numbers.cut = cut;
    const auto bytes = std::bit_cast<std::array<std::byte, sizeof(Numbers)>>(numbers);
    push.insert(push.end(), bytes.begin(), bytes.end());
  };
  if (!form_.held) return refuse(RefusalCode::InputMismatch, "ArtCNN: no kernels on held weights");
  const Held& held = *form_.held;
  const Frame frame{.height = static_cast<std::uint32_t>(numbers.height),
                    .width = static_cast<std::uint32_t>(numbers.width)};
  const std::int32_t cut = numbers.cut;

  const std::array head{source, buffers_[kHead].view(), buffers_[kActs].view(), buffers_[kSkip].view()};
  start(head);
  finish(static_cast<std::int32_t>(Held::kHeadRows));
  const Groups first = held.head_groups(frame);
  auto ok = recorder.dispatch_reaching(*first_,
                                       {.reads = std::span(head).first(2), .writes = std::span(head).last(2)},
                                       push, {first.strips, first.pieces, 1});
  for (std::size_t k = 0; k < kWide && ok; ++k) {
    const BufferView from = buffers_[kActs + (k % 2)].view(), to = buffers_[kActs + ((k + 1) % 2)].view();
    // Its residual, which it has not, takes the place of another view.
    const std::array layer{from, buffers_[kLayers + (2 * k)].view(), buffers_[kLayers + (2 * k) + 1].view(),
                           from, to};
    start(layer);
    ok = recorder.dispatch_reaching(*layer_,
                                    {.reads = std::span(layer).first(4), .writes = std::span(layer).last(1)},
                                    push, {held.wide_groups(), 1, 1});
  }
  if (!ok) return ok;
  const std::array tail{buffers_[kActs + (kWide % 2)].view(), buffers_[kSkip].view(), source,
                        buffers_[kTail].view(), enlarged};
  start(tail);
  finish(cut);
  const Groups last = held.tail_groups(frame, static_cast<std::uint32_t>(cut));
  return recorder.dispatch_reaching(*last_,
                                    {.reads = std::span(tail).first(4), .writes = std::span(tail).last(1)},
                                    push, {last.strips, last.pieces, 1});
}

}  // namespace kirari::gpu::vk::artcnn
