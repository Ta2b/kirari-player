#include <charconv>
#include <fstream>
#include <iostream>
#include <ncnn/net.h>
#include <string_view>

class KirariPrefixSum final : public ncnn::Layer {
 public:
  KirariPrefixSum() {
    one_blob_only = true;
    support_inplace = false;
  }

  int load_param(const ncnn::ParamDict& params) override {
    axis = params.get(0, -1);
    return axis == 2 || axis == 3 ? 0 : -1;
  }

  int forward(const ncnn::Mat& input, ncnn::Mat& output, const ncnn::Option& opt) const override {
    if (input.dims != 3 || input.c != 1 || input.elempack != 1 || input.elemsize != sizeof(float) ||
        (axis == 2 && input.w != 1) || (axis == 3 && input.h != 1)) {
      std::cerr << "Préfixe de forme inattendue : " << axis << ' ' << input.dims << ' ' << input.w << ' '
                << input.h << ' ' << input.c << '\n';
      return -1;
    }
    output.create(input.w, input.h, 1, sizeof(float), opt.blob_allocator);
    if (output.empty()) {
      return -100;
    }
    const auto* source = static_cast<const float*>(input.data);
    auto* destination = static_cast<float*>(output.data);
    const int length = axis == 2 ? input.h : input.w;
    float sum = 0.0F;
    for (int i = 0; i < length; ++i) {
      sum += source[i];
      destination[i] = sum;
    }
    return 0;
  }

 private:
  int axis = -1;
};
DEFINE_LAYER_CREATOR(KirariPrefixSum)

int positive_size(std::string_view text) {
  int value = 0;
  auto result = std::from_chars(text.data(), text.data() + text.size(), value);
  return result.ec == std::errc{} && result.ptr == text.data() + text.size() && value > 0 ? value : 0;
}

int main(int argc, char** argv) {
  if (argc != 7 && argc != 9) {
    std::cerr << "usage: run_tfix_cpu PARAM BIN H W INPUT.f32 OUTPUT.f32 [BLOB CHANNELS]\n";
    return 2;
  }
  const int height = positive_size(argv[3]);
  const int width = positive_size(argv[4]);
  const char* output_name = argc == 9 ? argv[7] : "out0";
  const int channels = argc == 9 ? positive_size(argv[8]) : 3;
  if (height == 0 || width == 0 || channels == 0) {
    return 2;
  }

  ncnn::Net net;
  net.opt.num_threads = 1;
  net.opt.use_vulkan_compute = false;
  net.opt.use_packing_layout = false;
  net.opt.use_fp16_storage = false;
  net.opt.use_fp16_packed = false;
  net.opt.use_fp16_arithmetic = false;
  net.opt.use_fp16_uniform = false;
  net.opt.use_bf16_storage = false;
  net.opt.use_bf16_packed = false;
  net.opt.use_int8_inference = false;
  if (net.register_custom_layer("KirariPrefixSum", KirariPrefixSum_layer_creator) ||
      net.load_param(argv[1]) || net.load_model(argv[2])) {
    std::cerr << "Chargement NCNN refusé\n";
    return 1;
  }

  const auto plane_bytes = static_cast<std::streamsize>(width) * height * sizeof(float);
  ncnn::Mat input(width, height, 21);
  std::ifstream source(argv[5], std::ios::binary);
  if (input.empty()) {
    return 1;
  }
  for (int channel = 0; channel < 21; ++channel) {
    const ncnn::Mat plane = input.channel(channel);
    if (!source.read(static_cast<char*>(plane.data), plane_bytes)) {
      return 1;
    }
  }
  if (source.peek() != std::char_traits<char>::eof()) {
    return 1;
  }

  auto extractor = net.create_extractor();
  ncnn::Mat output;
  const int fed = extractor.input("in0", input);
  const int extracted = fed == 0 ? extractor.extract(output_name, output) : fed;
  if (extracted || output.dims != 3 || output.c != channels || output.h != height || output.w != width ||
      output.elemsize != sizeof(float) || output.elempack != 1) {
    std::cerr << "Sortie NCNN refusée : " << extracted << ", " << output.c << 'x' << output.h << 'x'
              << output.w << '\n';
    return 1;
  }
  std::ofstream destination(argv[6], std::ios::binary);
  for (int channel = 0; channel < channels; ++channel) {
    const ncnn::Mat plane = output.channel(channel);
    destination.write(static_cast<const char*>(plane.data), plane_bytes);
  }
  return destination ? 0 : 1;
}
