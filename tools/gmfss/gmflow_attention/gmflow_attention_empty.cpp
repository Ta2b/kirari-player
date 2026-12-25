// The GMFlow attention layers read by onnx/gmflow_attention_native.h, dumped for
// tools/gmfss/gmflow_attention_emulate.py: the plan as text (OUTPUT.txt), the weights as little-endian
// float32 (OUTPUT.bin), per layer qkv [384][128], fusion [128][128], the LayerNorm's γ then β, at the place
// the text gives (in floats).
//   gmflow_attention_empty PAIR.onnx OUTPUT
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <span>
#include <string>
#include <vector>

#include "lower/onnx_model.h"
#include "onnx/gmflow_attention_native.h"
#include "onnx/gmflow_onnx_view.h"

namespace {

using kirari::onnx::GmflowAttention;
using kirari::onnx::GmflowAttnOp;
using kirari::onnx::GmflowAttnOpKind;

void write_plan(const GmflowAttention& a, std::FILE* text, std::ofstream& weights) {
  std::fprintf(text, "gmflow-attention 1\nscale %.9g\nmask %.9g\nepsilon %.9g\nsplits %d %d\n",
               static_cast<double>(a.scale), static_cast<double>(a.mask), static_cast<double>(a.epsilon),
               a.splits[0], a.splits[1]);
  std::fprintf(text, "tensors %d\ninput %d\noutput %d\n", a.tensors, a.input, a.output);
  std::size_t offset = 0;
  for (std::size_t i = 0; i < a.layers.size(); ++i) {
    const auto& l = a.layers[i];
    std::fprintf(text, "layer %zu %d %d %zu\n", i, l.cross ? 1 : 0, l.shifted ? 1 : 0, offset);
    for (const std::vector<float>* v : {&l.qkv, &l.merge, &l.gamma, &l.beta}) {
      weights.write(reinterpret_cast<const char*>(v->data()),
                    static_cast<std::streamsize>(v->size() * sizeof(float)));
      offset += v->size();
    }
  }
  for (const GmflowAttnOp& op : a.ops) {
    if (op.kind == GmflowAttnOpKind::kAttention)
      std::fprintf(text, "op attention %d %d %d %d %d %d\n", op.layer, op.query, op.keys,
                   op.other_half ? 1 : 0, op.residual ? 1 : 0, op.out);
    else
      std::fprintf(text, "op mlp %d %d %d\n", op.query, op.message, op.out);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: gmflow_attention_empty PAIR.onnx OUTPUT\n");
    return 2;
  }
  std::ifstream in(std::filesystem::path(argv[1]), std::ios::binary);
  const std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  const auto attention =
      kirari::lower::onnx::read_onnx(std::as_bytes(std::span(bytes))).and_then([](const auto& model) {
        return kirari::onnx::gmflow_attention(kirari::onnx::OnnxView(model));
      });
  if (!attention) {
    std::fprintf(stderr, "refused: %s\n", attention.error().detail.c_str());
    return 1;
  }
  const std::string out = argv[2];
  std::FILE* text = std::fopen((out + ".txt").c_str(), "w");
  std::ofstream weights(std::filesystem::path(out + ".bin"), std::ios::binary);
  if (text == nullptr || !weights) {
    std::fprintf(stderr, "cannot write %s\n", out.c_str());
    return 1;
  }
  write_plan(*attention, text, weights);
  std::fclose(text);
  std::printf("%zu layers, %zu operations, windows %d and %d per side, mask %g\n", attention->layers.size(),
              attention->ops.size(), attention->splits[0], attention->splits[1],
              static_cast<double>(attention->mask));
  return 0;
}
