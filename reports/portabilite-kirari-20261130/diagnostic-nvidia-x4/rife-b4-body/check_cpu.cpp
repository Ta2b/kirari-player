#include <ncnn/net.h>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

namespace fs = std::filesystem;

constexpr int kInputWidth = 1920;
constexpr int kInputHeight = 1088;
constexpr int kInputChannels = 28;
constexpr int kBodyWidth = 480;
constexpr int kBodyHeight = 272;
constexpr int kBodyChannels = 32;
constexpr std::string_view kBodyBlob = "58";

void require(bool ok, std::string_view detail) {
  if (!ok) throw std::runtime_error(std::string(detail));
}

std::unique_ptr<ncnn::Net> load(const fs::path& path) {
  auto net = std::make_unique<ncnn::Net>();
  net->opt.use_vulkan_compute = false;
  net->opt.use_packing_layout = false;
  net->opt.use_fp16_arithmetic = net->opt.use_fp16_storage = net->opt.use_fp16_packed = false;
  net->opt.num_threads = 2;
  require(net->load_param((path / "model.param").c_str()) == 0, "Paramètres B4 NCNN invalides");
  require(net->load_model((path / "model.bin").c_str()) == 0, "Poids B4 NCNN invalides");
  return net;
}

ncnn::Mat read_input(const fs::path& path) {
  constexpr std::size_t channel_bytes = std::size_t{kInputWidth} * kInputHeight * sizeof(float);
  require(fs::file_size(path) == channel_bytes * kInputChannels, "Forme de l'entrée X4 invalide");
  std::ifstream stream(path, std::ios::binary);
  ncnn::Mat input(kInputWidth, kInputHeight, kInputChannels, sizeof(float), 1);
  require(!input.empty() && stream.good(), "Allocation ou lecture de l'entrée X4 refusée");
  for (int c = 0; c < kInputChannels; ++c) {
    float* channel = input.channel(c);
    stream.read(reinterpret_cast<char*>(channel), channel_bytes);
  }
  require(stream.good(), "Lecture de X4 incomplète");
  return input;
}

ncnn::Mat execute(const ncnn::Net& net, const ncnn::Mat& input) {
  auto extractor = net.create_extractor();
  require(extractor.input("in0", input) == 0, "Entrée du corps B4 refusée");
  ncnn::Mat state;
  require(extractor.extract(kBodyBlob.data(), state) == 0 && state.dims == 3 && state.w == kBodyWidth &&
              state.h == kBodyHeight && state.c == kBodyChannels && state.elempack == 1 &&
              state.elemsize == sizeof(float),
          "Activation FP32 de la frontière B4 inattendue");
  return state;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 5, "usage : check_cpu B4_ENTIER B4_CORPS ENTREE_X4_F32 SORTIE_F32");
    const auto whole = load(argv[1]);
    const auto body = load(argv[2]);
    require(body->input_names().size() == 1 && std::string_view(body->input_names().front()) == "in0" &&
                body->output_names().size() == 1 && std::string_view(body->output_names().front()) == kBodyBlob,
            "La couche finale du corps B4 n'est pas la seule sortie");
    const auto input = read_input(argv[3]);
    const auto expected = execute(*whole, input);
    const auto actual = execute(*body, input);
    const auto active_words = std::size_t{kBodyWidth} * kBodyHeight;
    std::ofstream out(argv[4], std::ios::binary);
    require(out.good(), "Sortie B4 non inscriptible");
    for (int c = 0; c < kBodyChannels; ++c) {
      const float* before = expected.channel(c);
      const float* after = actual.channel(c);
      const auto bytes = active_words * sizeof(float);
      require(std::memcmp(before, after, bytes) == 0, "Écart au corps B4 original");
      out.write(reinterpret_cast<const char*>(after), bytes);
    }
    require(out.good(), "Dump FP32 incomplet");
    std::cout << "mots_FP32_exacts=" << active_words * kBodyChannels << " cstep=" << actual.cstep
              << " elempack=" << actual.elempack << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
