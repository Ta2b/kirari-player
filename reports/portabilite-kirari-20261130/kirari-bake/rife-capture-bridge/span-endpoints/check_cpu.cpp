#include <iostream>
#include <memory>
#include <ncnn/layer.h>
#include <ncnn/net.h>

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  ncnn::Net net;
  // Vérifie l'import NCNN et le registre de construction sans initialiser de VkDevice.
  net.opt.use_vulkan_compute = false;
  if (net.load_param(argv[1]) || net.load_model(argv[2])) return 1;
  int supported = 0;
  for (const auto* layer : net.layers()) {
    if (!layer) return 1;
    if (layer->type == "Input") continue;
    const std::unique_ptr<ncnn::Layer> vulkan(ncnn::create_layer_vulkan(layer->type.c_str()));
    if (!vulkan || !vulkan->support_vulkan) {
      std::cerr << "couche Vulkan absente : " << layer->type << '\n';
      return 1;
    }
    ++supported;
  }
  const std::unique_ptr<ncnn::Layer> reshape(ncnn::create_layer_vulkan("Reshape"));
  if (supported != 79 || !reshape || !reshape->support_vulkan || net.input_indexes().size() != 1 ||
      net.output_indexes().size() != 1)
    return 1;
  std::cout << "registre CPU : " << supported << " couches SPAN Vulkan et Reshape interne\n";
}
