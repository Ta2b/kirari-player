#include "native_packer_bridge.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "gpu/cuda/backend/rife_native_net.h"
#include "prepare/rife_native.h"

// Les objets nvcc ont un constructeur d’enregistrement des images CUDA.
// Aucun runtime n’est lié et aucun de ces trois symboles ne lance de calcul.
extern "C" void** __cudaRegisterFatBinary(void*) {
  static void* token = nullptr;
  return &token;
}
extern "C" void __cudaRegisterFatBinaryEnd(void**) {}
extern "C" void __cudaUnregisterFatBinary(void**) {}

namespace {
namespace fs = std::filesystem;
using Layer = kirari::prepare::RifeNativeLayer;
using Conv = kirari::gpu::cuda::RifeNativeConv;

std::vector<std::byte> read(const fs::path& path) {
  const auto size = fs::file_size(path);
  if (size == 0 || size > 1'000'000) throw std::runtime_error("taille de fichier invalide");
  std::vector<std::byte> data(static_cast<std::size_t>(size));
  std::ifstream in(path, std::ios::binary);
  if (!in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(size)))
    throw std::runtime_error("lecture du témoin impossible");
  return data;
}

Conv convert(Layer& layer, int cin, int cout) {
  if (layer.transposed || layer.cin != cin || layer.cout != cout || layer.stride != 2 ||
      layer.kernel != 3 || !layer.scale.empty() || layer.slope.size() != static_cast<std::size_t>(cout))
    throw std::runtime_error("couche de l’archive différente");
  return {.transposed = layer.transposed, .cin = layer.cin, .cout = layer.cout, .stride = layer.stride,
          .weights = std::move(layer.weights), .bias = std::move(layer.bias), .slope = std::move(layer.slope),
          .scale = std::move(layer.scale)};
}

template<class T>
bool compare(std::string_view name, const std::vector<T>& actual, std::span<const std::byte> expected) {
  const auto bytes = std::as_bytes(std::span(actual));
  if (bytes.size() != expected.size()) throw std::runtime_error("étendue du témoin différente");
  std::size_t differences = 0;
  for (std::size_t i = 0; i < bytes.size(); i += sizeof(T))
    differences += std::memcmp(bytes.data() + i, expected.data() + i, sizeof(T)) != 0;
  std::cout << name << " words=" << actual.size() << " differing=" << differences << '\n';
  return differences == 0;
}

bool check(const fs::path& model, const fs::path& candidate, const fs::path& capture66) {
  const auto data = read(model);
  auto layers = kirari::prepare::rife_native_layers(data);
  if (!layers) throw std::runtime_error(layers.error().detail);
  if (!kirari::prepare::rife_native_check(*layers, 28, 52) || layers->size() != 11)
    throw std::runtime_error("plan de couches différent");
  auto first = convert((*layers)[0], 28, 16);
  auto second = convert((*layers)[1], 16, 32);

  const auto probe66 = glue65::archived_packet(second, 16);
  const auto epilogue66 = read(capture66 / "bias.f32");
  if (epilogue66.size() != 64 * sizeof(float)) throw std::runtime_error("épilogue 66 différent");
  const auto actual66 = std::span(epilogue66);
  bool ok = compare("captured66_weights", probe66.weights, read(capture66 / "cuda_weights.u32"));
  ok &= compare("captured66_bias", probe66.bias, actual66.first(32 * sizeof(float)));
  ok &= compare("captured66_slope", second.slope, actual66.last(32 * sizeof(float)));

  const auto probe65 = glue65::archived_packet(first, 32);
  ok &= compare("compiled65_weights", probe65.weights, read(candidate / "glue65-weights.u32"));
  ok &= compare("compiled65_bias", probe65.bias, read(candidate / "glue65-bias.f32"));
  ok &= compare("compiled65_slope", first.slope, read(candidate / "glue65-slope.f32"));
  const auto offset = glue65::archived_params_weight_offset();
  std::cout << "Params::w offset=" << offset << " bias_offset=72 slope_offset=80\n";
  return ok && offset == 64;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 4) throw std::runtime_error("usage : verify_native_weights B4.onnx paquet capture66");
    return check(argv[1], argv[2], argv[3]) ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
