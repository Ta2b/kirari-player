// GMFlow's MLP read by onnx/gmflow_mlp.h, dumped for tools/gmfss/gmflow_mlp_emule.py: the text (OUTPUT.txt)
// gives the layers (ε and the place of w1 [hidden][256], w2 [128][hidden], gamma, beta in OUTPUT.bin, in
// floats) and the uses (scale, layer, ONNX names of x, the message and the output); OUTPUT.bin: the weights
// as little-endian float32, laid out as the player returns them.
//   gmflow_mlp_vide PAIR.onnx OUTPUT
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "onnx/gmflow_mlp.h"

namespace {

using kirari::onnx::GmflowMlp;

void write_plan(const GmflowMlp& mlp, std::FILE* text, std::ofstream& weights) {
  std::fprintf(text, "gmflow-mlp 1\nchannels %d\nhidden %d\n", mlp.channels, mlp.hidden);
  std::size_t offset = 0;
  for (std::size_t i = 0; i < mlp.layers.size(); ++i) {
    const auto& l = mlp.layers[i];
    std::fprintf(text, "layer %zu %.9g", i, static_cast<double>(l.epsilon));
    for (const std::vector<float>* v : {&l.w1, &l.w2, &l.gamma, &l.beta}) {
      std::fprintf(text, " %zu", offset);
      weights.write(reinterpret_cast<const char*>(v->data()),
                    static_cast<std::streamsize>(v->size() * sizeof(float)));
      offset += v->size();
    }
    std::fprintf(text, "\n");
  }
  for (const auto& use : mlp.uses)
    std::fprintf(text, "use %d %d %s %s %s\n", use.scale, use.layer, use.source.c_str(), use.message.c_str(),
                 use.output.c_str());
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage : gmflow_mlp_vide PAIRE.onnx SORTIE\n");
    return 2;
  }
  std::ifstream in(std::filesystem::path(argv[1]), std::ios::binary);
  const std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  const auto mlp = kirari::onnx::gmflow_mlp({reinterpret_cast<const std::byte*>(bytes.data()), bytes.size()});
  if (!mlp) {
    std::fprintf(stderr, "refusé : %s\n", mlp.error().detail.c_str());
    return 1;
  }
  const std::string out = argv[2];
  std::FILE* text = std::fopen((out + ".txt").c_str(), "w");
  std::ofstream weights(std::filesystem::path(out + ".bin"), std::ios::binary);
  if (text == nullptr || !weights) {
    std::fprintf(stderr, "écriture de %s impossible\n", out.c_str());
    return 1;
  }
  write_plan(*mlp, text, weights);
  std::fclose(text);
  std::printf("%zu couches, couche cachée de %d, %zu emplois\n", mlp->layers.size(), mlp->hidden,
              mlp->uses.size());
  return 0;
}
