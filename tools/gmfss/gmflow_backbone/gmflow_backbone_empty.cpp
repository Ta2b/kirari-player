// The GMFlow skeleton read by onnx/gmflow_native.h, dumped for tools/gmfss/gmflow_backbone_emulate.py: the
// plan as text (OUTPUT.txt), the weights as little-endian float32 (OUTPUT.bin), [cout][k²][cin] then each
// convolution's bias, at the place the text gives (in floats).
//   gmflow_backbone_empty PAIR.onnx OUTPUT
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <span>
#include <string>
#include <vector>

#include "lower/onnx_model.h"
#include "onnx/gmflow_native.h"
#include "onnx/gmflow_onnx_view.h"

namespace {

using kirari::onnx::GmflowBackbone;
using kirari::onnx::GmflowOp;
using kirari::onnx::GmflowOpKind;

void write_plan(const GmflowBackbone& b, std::FILE* text, std::ofstream& weights) {
  std::fprintf(text, "gmflow-backbone 1\nimage %d\nquarter %d\neighth %d\nstats %d\nepsilon %.9g\n", b.image,
               b.quarter, b.eighth, b.stats, static_cast<double>(b.epsilon));
  std::fprintf(text, "pad %.9g %.9g %.9g\n", static_cast<double>(b.pad[0]), static_cast<double>(b.pad[1]),
               static_cast<double>(b.pad[2]));
  for (std::size_t i = 0; i < b.tensors.size(); ++i)
    std::fprintf(text, "tensor %zu %d %d\n", i, b.tensors[i].level, b.tensors[i].channels);
  std::size_t offset = 0;
  for (std::size_t i = 0; i < b.convs.size(); ++i) {
    const auto& c = b.convs[i];
    std::fprintf(text, "conv %zu %d %d %d %zu %zu\n", i, c.kernel, c.cin, c.cout, offset,
                 offset + c.weights.size());
    for (const std::vector<float>* v : {&c.weights, &c.bias})
      weights.write(reinterpret_cast<const char*>(v->data()),
                    static_cast<std::streamsize>(v->size() * sizeof(float)));
    offset += c.weights.size() + c.bias.size();
  }
  for (const GmflowOp& op : b.ops) {
    if (op.kind == GmflowOpKind::kConv)
      std::fprintf(text, "op conv %d %d %d %d %d %d %d\n", op.conv, op.stride, op.in.tensor, op.in.stats,
                   op.in.relu ? 1 : 0, op.out, op.stats);
    else
      std::fprintf(text, "op end %d %d %d %d %d %d %d\n", op.in.tensor, op.in.stats, op.in.relu ? 1 : 0,
                   op.skip.tensor, op.skip.stats, op.skip.relu ? 1 : 0, op.out);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: gmflow_backbone_empty PAIR.onnx OUTPUT\n");
    return 2;
  }
  std::ifstream in(std::filesystem::path(argv[1]), std::ios::binary);
  const std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  const auto backbone =
      kirari::lower::onnx::read_onnx(std::as_bytes(std::span(bytes))).and_then([](const auto& model) {
        return kirari::onnx::gmflow_backbone(kirari::onnx::OnnxView(model));
      });
  if (!backbone) {
    std::fprintf(stderr, "refused: %s\n", backbone.error().detail.c_str());
    return 1;
  }
  const std::string out = argv[2];
  std::FILE* text = std::fopen((out + ".txt").c_str(), "w");
  std::ofstream weights(std::filesystem::path(out + ".bin"), std::ios::binary);
  if (text == nullptr || !weights) {
    std::fprintf(stderr, "cannot write %s\n", out.c_str());
    return 1;
  }
  write_plan(*backbone, text, weights);
  std::fclose(text);
  std::printf("%zu convolutions, %zu operations, %d InstanceNorm, %zu tensors\n", backbone->convs.size(),
              backbone->ops.size(), backbone->stats, backbone->tensors.size());
  return 0;
}
