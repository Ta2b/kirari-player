#include <algorithm>
#include <bit>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "b4_cpu.generated.cpp"

namespace {

template <typename T>
std::vector<T> load(const std::filesystem::path& path, unsigned count) {
  std::vector<T> out(count);
  std::ifstream in(path, std::ios::binary);
  if (!in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(T))) ||
      in.peek() != std::char_traits<char>::eof())
    throw std::runtime_error("taille de fixture invalide");
  return out;
}

unsigned ulp(half a, half b) {
  const auto key = [](half value) {
    const unsigned raw = std::bit_cast<std::uint16_t>(value);
    return static_cast<int>(raw & 0x7fff) * ((raw & 0x8000) != 0 ? -1 : 1);
  };
  return static_cast<unsigned>(std::abs(key(a) - key(b)));
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const std::filesystem::path base = argv[1];
  constexpr unsigned width = 7, height = 5, pixels = width * height * 16, stride = pixels + 3;
  auto activation = load<half>(base / "activation.f16", width * height * 32);
  auto weights = load<std::uint32_t>(base / "cuda_weights.u32", 16384);
  auto bias = load<float>(base / "bias.f32", 4 * 64);
  const auto packed = load<half>(base / "accumulated.f16", pixels * 4);
  const auto expected_flow = load<half>(base / "expected-flow.f16", pixels * 4);
  const auto expected_mask = load<half>(base / "expected-mask.f16", pixels);
  std::vector<half> flow(4 * stride), mask(pixels);
  const half poison = half(7.0f);
  unsigned max_flow = 0, max_mask = 0;
  for (const unsigned pitch : {4U, 32U, 0U}) {
    std::vector<half> x(pitch != 0 ? pitch * pixels : 28 * stride, poison);
    for (unsigned i = 0; i < pixels; ++i)
      for (unsigned c = 0; c < 4; ++c) {
        const unsigned to = pitch == 0 ? (24 + c) * stride + i : i * pitch + (pitch == 4 ? c : 24 + c);
        x[to] = packed[4 * i + c];
      }
    std::fill(flow.begin(), flow.end(), poison);
    std::fill(mask.begin(), mask.end(), poison);
    GlobalParams_0 params{{activation.data(), activation.size()},
                          {weights.data(), weights.size()},
                          {bias.data(), bias.size()},
                          {x.data(), x.size()},
                          {flow.data(), flow.size()},
                          {mask.data(), mask.size()},
                          width,
                          height,
                          32,
                          pitch,
                          stride,
                          stride};
    ComputeVaryingInput dispatch{};
    dispatch.endGroupID = {1, 1, 4};
    main_0(&dispatch, nullptr, &params);
    for (unsigned c = 0; c < 4; ++c) {
      for (unsigned i = 0; i < pixels; ++i)
        max_flow = std::max(max_flow, ulp(flow[c * stride + i], expected_flow[c * pixels + i]));
      for (unsigned i = pixels; i < stride; ++i)
        if (flow[c * stride + i] != poison) return 3;
    }
    for (unsigned i = 0; i < pixels; ++i) max_mask = std::max(max_mask, ulp(mask[i], expected_mask[i]));
  }
  std::cout << "CPU: " << 5 * pixels * 3 << " comparaisons, flow_max_ulp=" << max_flow
            << " mask_max_ulp=" << max_mask << '\n';
  return max_flow > 1 || max_mask > 1;
}
