#include "span_partitions.h"

#include <ncnn/net.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

namespace fs = std::filesystem;
namespace parts = kirari::ncnn_portable::span_partitions;

void require(bool ok, std::string_view detail) {
  if (!ok) throw std::runtime_error(std::string(detail));
}

std::unique_ptr<ncnn::Net> load(const fs::path& path) {
  auto net = std::make_unique<ncnn::Net>();
  net->opt.use_vulkan_compute = false;
  net->opt.use_packing_layout = false;
  net->opt.use_fp16_arithmetic = net->opt.use_fp16_storage = net->opt.use_fp16_packed = false;
  net->opt.num_threads = 2;
  require(net->load_param((path / "model.param").c_str()) == 0, "Paramètres NCNN invalides");
  require(net->load_model((path / "model.bin").c_str()) == 0, "Poids NCNN invalides");
  return net;
}

ncnn::Mat fixture(int width, int height, int salt) {
  ncnn::Mat input(width, height, 3, 4U, 1);
  require(!input.empty(), "Allocation de l'entrée");
  for (int c = 0; c < 3; ++c) {
    float* channel = input.channel(c);
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        const int word = (x * 41 + y * 61 + c * 93 + salt + x * y * 19) % 521;
        const float noise = static_cast<float>(word) / 512.0F;
        channel[y * width + x] = salt == 3 ? 2.0F * noise - 0.9F : noise;
      }
    }
  }
  return input;
}

struct TestCase {
  int width;
  int height;
  int salt;
};

std::size_t check(std::unique_ptr<ncnn::Net>& whole, const auto& nets, TestCase test) {
  const ncnn::Mat input = fixture(test.width, test.height, test.salt);
  auto normal = whole->create_extractor();
  require(normal.input("in0", input) == 0, "Entrée du graphe entier");
  ncnn::Mat expected;
  require(normal.extract("out0", expected) == 0, "Sortie du graphe entier");
  std::map<std::string_view, ncnn::Mat> values{{"in0", input}};
  for (std::size_t i = 0; i < nets.size(); ++i) {
    const auto& part = parts::kParts[i];
    auto extractor = nets[i]->create_extractor();
    for (const auto& port : part.inputs) {
      require(extractor.input(port.name.data(), values.at(port.name)) == 0, "Entrée de partition");
    }
    for (const auto& port : part.outputs) {
      ncnn::Mat value;
      require(extractor.extract(port.name.data(), value) == 0 && !value.empty() && value.c == port.channels,
              "Sortie de partition");
      require(values.emplace(port.name, std::move(value)).second, "Blob de sortie en double");
    }
  }
  const auto& actual = values.at("out0");
  require(actual.w == expected.w && expected.w == 2 * test.width && actual.h == expected.h &&
              expected.h == 2 * test.height && actual.c == expected.c && expected.c == 3 &&
              actual.elemsize == sizeof(float) && expected.elemsize == sizeof(float) &&
              actual.elempack == 1 && expected.elempack == 1,
          "Contrat de sortie FP32");
  const auto plane = static_cast<std::size_t>(expected.w) * static_cast<std::size_t>(expected.h);
  for (int c = 0; c < expected.c; ++c) {
    const float* left = expected.channel(c);
    const float* right = actual.channel(c);
    require(std::memcmp(left, right, plane * sizeof(float)) == 0, "Les sorties ne sont pas exactes");
  }
  return 3 * plane;
}

bool matches_names(const auto& actual, std::span<const parts::Port> expected) {
  return actual.size() == expected.size() && std::ranges::all_of(expected, [&](const auto& port) {
    return std::ranges::any_of(actual, [&](const char* name) { return name == port.name; });
  });
}

}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 3, "usage : check_cpu PAQUET_ENTIER PARTITIONS");
    auto whole = load(argv[1]);
    std::array<std::unique_ptr<ncnn::Net>, parts::kParts.size()> nets;
    for (std::size_t i = 0; i < nets.size(); ++i) {
      const auto& part = parts::kParts[i];
      nets[i] = load(fs::path(argv[2]) / part.folder);
      require(matches_names(nets[i]->input_names(), part.inputs) &&
                  matches_names(nets[i]->output_names(), part.outputs),
              "Divergence entre l'interface et les noms NCNN");
    }
    const std::array tests{TestCase{24, 18, 1}, TestCase{50, 34, 3}, TestCase{64, 48, 7}};
    std::size_t count = 0;
    for (const auto test : tests) {
      const auto checked = check(whole, nets, test);
      count += checked;
      std::cout << test.width << 'x' << test.height << " mots_FP32_exacts=" << checked << '\n';
    }
    std::cout << "partitions=" << nets.size() << " total=" << count << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
