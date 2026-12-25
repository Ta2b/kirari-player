// GMFlow's CNN backbone read for the native kernels (onnx/gmflow_native.h): a fake backbone with the names,
// operators and attributes of the exported pair (reduced channels), read and stored, its faults refused, the
// plan and its faults, then the real pair when it is there (KIRARI_RIFE_MODEL_DIR): backbone, attention
// (onnx/gmflow_attention_native.h), MLP (onnx/gmflow_mlp.h) and propagation, in a single case that skips only
// once without it (their fakes are in gmflow_attention_test.cpp and gmflow_mlp_test.cpp).
#include "onnx/gmflow_native.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <set>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "kernels/ref/half.h"
#include "onnx/gmflow_attention_native.h"
#include "onnx/gmflow_mlp.h"
#include "onnx/gmflow_propagation.h"
#include "onnx/model_source.h"
#include "rife_fake.h"
#include "support.h"

#ifndef KIRARI_RIFE_MODEL_DIR
#define KIRARI_RIFE_MODEL_DIR ""
#endif

namespace kirari::onnx {
namespace {

Bytes ints_attribute(std::string_view name, std::initializer_list<std::int64_t> values) {
  Bytes out;
  delimited(out, 1, text(name));
  for (const std::int64_t v : values) integer(out, 8, static_cast<std::uint64_t>(v));
  return out;
}
Bytes float_attribute(std::string_view name, float value) {
  Bytes out;
  delimited(out, 1, text(name));
  varint(out, (2U << 3U) | 5U);
  const auto bits = std::bit_cast<std::uint32_t>(value);
  for (unsigned i = 0; i < 4; ++i) out.push_back(static_cast<std::byte>((bits >> (8U * i)) & 0xffU));
  return out;
}
Bytes with_attributes(Bytes n, const std::vector<Bytes>& attrs) {
  for (const Bytes& a : attrs) delimited(n, 5, a);
  return n;
}
Bytes raw(const std::vector<float>& values) {
  Bytes out(values.size() * 4);
  for (std::size_t i = 0; i < values.size(); ++i) {
    const auto bits = std::bit_cast<std::uint32_t>(values[i]);
    std::memcpy(out.data() + 4 * i, &bits, 4);
  }
  return out;
}

// The ONNX weight (o, c, ky, kx) of the fake backbone: distinct values, exact in FP32.
float weight(int o, int c, int ky, int kx) {
  return static_cast<float>((o * 7 + c * 3 + ky * 5 + kx) % 17 - 8) * 0.0625F;
}

// The fake backbone: 3 → c1 (7 × 7), layer1 c1, layer2 c1 → c2 (stride 2), layer3 c2 → c2, conv2 c2 → 128,
// trident 128. Each fault breaks a link the reading must see.
struct FakeBackbone {
  int c1 = 32;
  int c2 = 64;
  std::int64_t trident_stride = 2;
  std::int64_t layer1_pads = 1;
  std::int64_t group = 1;
  std::int64_t dilation = 1;
  float norm_scale = 1.0F;
  float last_epsilon = 1e-5F;
  bool ds_bias = true;
  bool add_swapped = false;
  bool second_mean_differs = false;
  bool conv1_bias = false;
};

class Builder {
 public:
  explicit Builder(const FakeBackbone& f) : f_(f) {}

  std::string conv(const std::string& name, const std::string& module, const std::string& in, int cin,
                   int cout, std::int64_t k, std::int64_t stride, bool bias, std::int64_t pads = -1) {
    const std::string w = std::format("gmfss.flownet.backbone.{}.weight", module);
    std::vector<float> values;
    for (int o = 0; o < cout; ++o)
      for (int c = 0; c < cin; ++c)
        for (int y = 0; y < k; ++y)
          for (int x = 0; x < k; ++x) values.push_back(weight(o, c, y, x));
    if (!weights_.contains(w)) {
      init(w, {cout, cin, k, k}, values);
      weights_.insert(w);
    }
    std::vector<std::string> inputs{in, w};
    if (bias) {
      const std::string b = std::format("gmfss.flownet.backbone.{}.bias", module);
      init(b, {cout}, std::vector<float>(static_cast<std::size_t>(cout), 0.5F));
      inputs.push_back(b);
    }
    const std::int64_t p = pads >= 0 ? pads : k / 2;
    add(with_attributes(
        node(name, "Conv", inputs, {name + "_output_0"}),
        {ints_attribute("kernel_shape", {k, k}), ints_attribute("strides", {stride, stride}),
         ints_attribute("pads", {p, p, p, p}), ints_attribute("dilations", {f_.dilation, f_.dilation}),
         attribute({.name = "group", .num = f_.group})}));
    return name + "_output_0";
  }

  std::string norm(const std::string& name, const std::string& in, int channels, float epsilon = 1e-5F) {
    const std::string scale = std::format("ones{}", channels), shift = std::format("zeros{}", channels);
    if (!weights_.contains(scale)) {
      init(scale, {channels}, std::vector<float>(static_cast<std::size_t>(channels), f_.norm_scale));
      init(shift, {channels}, std::vector<float>(static_cast<std::size_t>(channels), 0.0F));
      weights_.insert(scale);
    }
    add(with_attributes(node(name, "InstanceNormalization", {in, scale, shift}, {name + "_output_0"}),
                        {float_attribute("epsilon", epsilon)}));
    return name + "_output_0";
  }

  std::string simple(const std::string& name, std::string_view op, std::vector<std::string> in) {
    add(node(name, op, std::move(in), {name + "_output_0"}));
    return name + "_output_0";
  }

  void init(const std::string& name, const std::vector<std::int64_t>& dims,
            const std::vector<float>& values) {
    delimited(graph_, 5, tensor_dims(name, dims, raw(values)));
  }
  void add(const Bytes& n) { delimited(graph_, 1, n); }
  Bytes model() const {
    Bytes out;
    integer(out, 1, 8);
    delimited(out, 7, graph_);
    return out;
  }

 private:
  const FakeBackbone& f_;
  Bytes graph_;
  std::set<std::string> weights_;
};

std::string block(Builder& b, const FakeBackbone& f, int layer, int index, const std::string& x, int cin,
                  int cout, int stride, bool ds) {
  const std::string module = std::format("layer{}.{}", layer, index);
  const std::string p = std::format("/flownet/backbone/layer{}/{}/", layer, module);
  const bool first = layer == 1 && index == 0;
  const std::string a = b.conv(p + "conv1/Conv", module + ".conv1", x, cin, cout, 3, stride,
                               first && f.conv1_bias, layer == 1 ? f.layer1_pads : -1);
  const std::string h1 =
      b.simple(p + "relu/Relu", "Relu", {b.norm(p + "norm1/InstanceNormalization", a, cout)});
  const std::string c = b.conv(p + "conv2/Conv", module + ".conv2", h1, cout, cout, 3, 1, false);
  const bool last = layer == 3 && index == 1;
  const std::string h2 =
      b.simple(p + "relu_1/Relu", "Relu",
               {b.norm(p + "norm2/InstanceNormalization", c, cout, last ? f.last_epsilon : 1e-5F)});
  std::string skip = x;
  if (ds) {
    const std::string d = b.conv(p + "downsample/downsample.0/Conv", module + ".downsample.0", x, cin, cout,
                                 1, stride, f.ds_bias);
    skip = b.norm(p + "downsample/norm3/InstanceNormalization", d, cout);
  }
  const std::string sum =
      b.simple(p + "Add", "Add", f.add_swapped ? std::vector{h2, skip} : std::vector{skip, h2});
  return b.simple(p + "relu_2/Relu", "Relu", {sum});
}

constexpr float kMean[3] = {0.5F, 0.25F, 0.125F};
constexpr float kDeviation[3] = {0.25F, 0.5F, 2.0F};

Bytes fake_backbone(const FakeBackbone& f) {
  Builder b(f);
  b.init("mean", {1, 3, 1, 1}, {kMean[0], kMean[1], kMean[2]});
  b.init("mean_1", {1, 3, 1, 1}, {kMean[0], kMean[1], f.second_mean_differs ? 0.5F : kMean[2]});
  b.init("deviation", {1, 3, 1, 1}, {kDeviation[0], kDeviation[1], kDeviation[2]});
  const std::string d0 =
      b.simple("/flownet/Div", "Div", {b.simple("/flownet/Sub", "Sub", {"half0", "mean"}), "deviation"});
  const std::string d1 = b.simple("/flownet/Div_1", "Div",
                                  {b.simple("/flownet/Sub_1", "Sub", {"half1", "mean_1"}), "deviation"});
  b.add(node("/flownet/Concat", "Concat", {d0, d1}, {"/flownet/Concat_output_0"},
             {{.name = "axis", .num = 0}}));
  const std::string n = "/flownet/backbone/";
  const std::string stem =
      b.conv(n + "conv1/Conv", "conv1", "/flownet/Concat_output_0", 3, f.c1, 7, 2, false);
  std::string x = b.simple(n + "relu1/Relu", "Relu", {b.norm(n + "norm1/InstanceNormalization", stem, f.c1)});
  x = block(b, f, 1, 0, x, f.c1, f.c1, 1, false);
  x = block(b, f, 1, 1, x, f.c1, f.c1, 1, false);
  x = block(b, f, 2, 0, x, f.c1, f.c2, 2, true);
  x = block(b, f, 2, 1, x, f.c2, f.c2, 1, false);
  x = block(b, f, 3, 0, x, f.c2, f.c2, 1, true);
  x = block(b, f, 3, 1, x, f.c2, f.c2, 1, false);
  const std::string e = b.conv(n + "conv2/Conv", "conv2", x, f.c2, 128, 1, 1, true);
  b.conv(n + "trident_conv/Conv", "trident_conv", e, 128, 128, 3, 1, false);
  b.conv(n + "trident_conv/Conv_1", "trident_conv", e, 128, 128, 3, f.trident_stride, false);
  return b.model();
}

float as_half(float v) {
  return kernels::ref::half_to_float(kernels::ref::float_to_half(v));
}

}  // namespace

TEST_CASE("native GMFlow: the fake backbone is read, laid out for the kernels", "[onnx][gmflow]") {
  const auto backbone = read_graph(gmflow_backbone, fake_backbone(FakeBackbone{}), GmflowStemInput::kFolded);
  INFO((backbone ? std::string() : backbone.error().detail));
  REQUIRE(backbone);
  const GmflowBackbone& b = *backbone;
  CHECK(b.convs.size() == 17);  // 18 convolutions, the trident twice with the same weights
  CHECK(b.ops.size() == 18 + 6);
  CHECK(b.stats == 15);
  CHECK(b.epsilon == 1e-5F);
  CHECK(b.tensors[static_cast<std::size_t>(b.quarter)].level == 2);
  CHECK(b.tensors[static_cast<std::size_t>(b.eighth)].level == 3);
  // [cout][tap][cin] from [cout][cin][ky][kx]: layer1.0.conv1, output 5, tap (2, 1), input 7.
  const GmflowConv& l1 = b.convs[1];
  CHECK(l1.weights[(5 * 9 + 7) * 32 + 7] == weight(5, 7, 2, 1));
  // The image's normalization in the 7 × 7: weights × 1/deviation, bias -Σ weights · mean, edge at the mean.
  const GmflowConv& stem = b.convs[0];
  CHECK(b.pad[1] == as_half(kMean[1]));
  CHECK(stem.weights[(3 * 49 + 10) * 3 + 2] == weight(3, 2, 1, 3) / kDeviation[2]);
  double bias = 0.0;
  for (int c = 0; c < 3; ++c)
    for (int t = 0; t < 49; ++t) bias -= double{weight(4, c, t / 7, t % 7)} / kDeviation[c] * kMean[c];
  CHECK(std::abs(stem.bias[4] - bias) <= 1e-6 * (1.0 + std::abs(bias)));
  // The first block adds the normalized output of the 7 × 7 (Relu included); layer2.0, its normalized 1 × 1
  // shortcut, without Relu; the trident: same weights, stride 1 then 2.
  const GmflowOp& end1 = b.ops[3];
  CHECK(end1.kind == GmflowOpKind::kBlockEnd);
  CHECK((end1.in.relu && end1.skip.stats == 0 && end1.skip.relu));
  const GmflowOp& end3 = b.ops[10];
  CHECK(end3.kind == GmflowOpKind::kBlockEnd);
  CHECK((end3.skip.stats >= 0 && !end3.skip.relu));
  CHECK(b.convs[7].bias == std::vector<float>(64, 0.5F));
  const GmflowOp& quarter = b.ops[22];
  const GmflowOp& eighth = b.ops[23];
  CHECK((quarter.conv == eighth.conv && quarter.stride == 1 && eighth.stride == 2));
  CHECK((quarter.out == b.quarter && eighth.out == b.eighth));
}

TEST_CASE("native GMFlow: normalized at read time, the 7 × 7 keeps its weights", "[onnx][gmflow]") {
  // What the player asks for (pair_flow_net.cpp): only the 7 × 7 and the constants of the image change.
  const Bytes pair = fake_backbone(FakeBackbone{});
  const auto folded = read_graph(gmflow_backbone, pair, GmflowStemInput::kFolded);
  const auto played = read_graph(gmflow_backbone, pair, GmflowStemInput::kNormalizeF16);
  REQUIRE(folded);
  REQUIRE(played);
  CHECK(played->stem_input == GmflowStemInput::kNormalizeF16);
  for (std::size_t c = 0; c < 3; ++c) {
    CHECK(played->pad[c] == as_half(kMean[c]));
    CHECK(played->deviation[c] == as_half(kDeviation[c]));
  }
  const GmflowConv& stem = played->convs[0];
  CHECK(stem.weights[(3 * 49 + 10) * 3 + 2] == weight(3, 2, 1, 3));
  CHECK(stem.bias == std::vector<float>(stem.bias.size(), 0.0F));
  REQUIRE(played->convs.size() == folded->convs.size());
  for (std::size_t i = 1; i < played->convs.size(); ++i) {
    CHECK(played->convs[i].weights == folded->convs[i].weights);
    CHECK(played->convs[i].bias == folded->convs[i].bias);
  }
  CHECK(played->ops.size() == folded->ops.size());
  CHECK((played->quarter == folded->quarter && played->eighth == folded->eighth));

  GmflowBackbone broken = *played;
  broken.deviation[1] = 0.0F;
  CHECK(test::refusal(gmflow_backbone_check(broken)) == RefusalCode::ModelMismatch);
}

TEST_CASE("native GMFlow: the faults of the fake backbone are refused", "[onnx][gmflow]") {
  const auto refused = [](const FakeBackbone& f) {
    const auto backbone = read_graph(gmflow_backbone, fake_backbone(f), GmflowStemInput::kNormalizeF16);
    return !backbone && backbone.error().code == RefusalCode::ModelMismatch;
  };
  CHECK(refused({.trident_stride = 1}));  // the trident no longer outputs the eighth
  CHECK(refused({.layer1_pads = 0}));
  CHECK(refused({.group = 2}));
  CHECK(refused({.dilation = 2}));
  CHECK(refused({.norm_scale = 2.0F}));  // a learned InstanceNorm
  CHECK(refused({.last_epsilon = 1e-3F}));
  CHECK(refused({.ds_bias = false}));
  CHECK(refused({.add_swapped = true}));
  CHECK(refused({.second_mean_differs = true}));
  CHECK(refused({.conv1_bias = true}));
  CHECK(refused({.c1 = 48}));  // input channels that cannot be taken by 32
}

TEST_CASE("native GMFlow: the plan holds, its faults are refused", "[onnx][gmflow]") {
  const auto read = read_graph(gmflow_backbone, fake_backbone(FakeBackbone{}), GmflowStemInput::kFolded);
  REQUIRE(read);
  CHECK(gmflow_backbone_check(*read));
  const auto broken = [&](auto&& change) {
    GmflowBackbone b = *read;
    change(b);
    const auto ok = gmflow_backbone_check(b);
    return !ok && ok.error().code == RefusalCode::ModelMismatch;
  };
  CHECK(broken([](GmflowBackbone& b) { b.ops[1].in.tensor = b.ops[2].out; }));  // not written yet
  CHECK(broken([](GmflowBackbone& b) { b.ops[2].in.stats = 0; }));           // statistics of another tensor
  CHECK(broken([](GmflowBackbone& b) { b.ops[4].in.relu = true; }));         // Relu without InstanceNorm
  CHECK(broken([](GmflowBackbone& b) { b.ops[2].out = b.ops[1].out; }));     // written twice
  CHECK(broken([](GmflowBackbone& b) { b.ops[9].in = b.ops[3].in; }));       // normalization on a 1 × 1
  CHECK(broken([](GmflowBackbone& b) { b.ops[7].stride = 1; }));             // the size no longer follows the
                                                                             // stride
  CHECK(broken([](GmflowBackbone& b) { b.ops[1].conv = 0; }));               // the 7 × 7 outside the image
  CHECK(broken([](GmflowBackbone& b) { b.ops.erase(b.ops.begin() + 2); }));  // a missing operation
  CHECK(broken([](GmflowBackbone& b) { ++b.stats; }));                       // an InstanceNorm never done
  CHECK(broken([](GmflowBackbone& b) { b.eighth = b.quarter; }));
  CHECK(broken([](GmflowBackbone& b) { b.convs[3].weights.pop_back(); }));
}

TEST_CASE("native GMFlow: the backbone, the attention and the MLP of the exported pair are read",
          "[onnx][gmflow]") {
  const std::filesystem::path file =
      std::filesystem::path(KIRARI_RIFE_MODEL_DIR) / "gmfss_fortuna_union_pair.onnx";
  if (!std::filesystem::exists(file)) SKIP("gmfss_fortuna_union_pair.onnx missing");
  auto bytes = read_onnx_bytes(file);
  REQUIRE(bytes);
  const auto model = lower::onnx::read_onnx(*bytes);
  REQUIRE(model);
  const OnnxView pair(*model);
  const auto backbone = gmflow_backbone(pair);
  INFO((backbone ? std::string() : backbone.error().detail));
  REQUIRE(backbone);
  const GmflowBackbone& b = *backbone;
  CHECK(b.convs.size() == 17);
  CHECK(b.ops.size() == 24);
  CHECK(b.stats == 15);
  CHECK(std::abs(b.epsilon - 1e-5F) < 1e-9F);
  CHECK(b.pad[0] == as_half(0.485F));  // ImageNet's mean, already in FP16 in the player's pair
  const std::vector<int> kernels{7, 3, 3, 3, 3, 3, 3, 1, 3, 3, 3, 3, 1, 3, 3, 1, 3};
  const std::vector<int> outs{64, 64, 64, 64, 64, 96, 96, 96, 96, 96, 128, 128, 128, 128, 128, 128, 128};
  for (std::size_t i = 0; i < b.convs.size(); ++i) {
    CHECK(b.convs[i].kernel == kernels[i]);
    CHECK(b.convs[i].cout == outs[i]);
  }
  CHECK(b.tensors[static_cast<std::size_t>(b.quarter)].channels == 128);
  // The transformer's attention: twelve layers, odd blocks shifted, windows 2 and 8 per side.
  const auto attention = gmflow_attention(pair);
  INFO((attention ? std::string() : attention.error().detail));
  REQUIRE(attention);
  CHECK(attention->splits == std::array<int, 2>{2, 8});
  CHECK(attention->mask == -100.F);
  CHECK(std::abs(attention->epsilon - 1e-5F) < 1e-9F);
  REQUIRE(attention->layers.size() == 12);
  for (std::size_t i = 0; i < attention->layers.size(); ++i) {
    CHECK(attention->layers[i].cross == (i % 2 == 1));
    CHECK(attention->layers[i].shifted == (i / 2 % 2 == 1));
  }
  // The MLP of the cross-attentions: six layers 256 → 1024 → 128, twelve uses (eighth then quarter).
  const auto mlp = gmflow_mlp(pair);
  INFO((mlp ? std::string() : mlp.error().detail));
  REQUIRE(mlp);
  CHECK(mlp->hidden == 1024);
  CHECK(mlp->layers.size() == 6);
  REQUIRE(mlp->uses.size() == 12);
  CHECK(std::abs(mlp->layers[0].epsilon - 1e-5F) < 1e-9F);
  CHECK(mlp->uses[0].source == "/flownet/transformer/layers.0/self_attn/Add_output_0");
  CHECK(mlp->uses[11].output == "/flownet/transformer/layers.5/cross_attn_ffn_1/Add_17_output_0");

  const auto propagation = gmflow_propagation(pair);
  INFO((propagation ? std::string() : propagation.error().detail));
  REQUIRE(propagation);
  CHECK(propagation->query.weights.size() == 128 * 128);
  CHECK(propagation->query.bias.size() == 128);
  CHECK(propagation->keys.weights.size() == 128 * 128);
  CHECK(propagation->keys.bias.size() == 128);
}

}  // namespace kirari::onnx
