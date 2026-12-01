#pragma once

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

#include "../span-native-glue/gate_cat_abi.h"

namespace kirari::bake::span::c1 {
namespace fs = std::filesystem;
#ifdef SPAN_STEM
constexpr std::size_t kInputChannels = 12;
constexpr std::size_t kWeights = 9 * 16 * 64 / 2;
constexpr char kInputFile[] = "rgb.f16";
#else
constexpr std::size_t kInputChannels = 64;
constexpr std::size_t kWeights = 3 * 4 * 64 * 64 / 2;
constexpr char kInputFile[] = "stem.f16";
#endif

#ifdef SPAN_GATE
constexpr std::size_t kGateWeights = 64 * 64 / 2;
constexpr std::size_t kBindings = 8;
#else
constexpr std::size_t kBindings = 5;
#endif

inline std::uint32_t group_rows([[maybe_unused]] GateCatParams p, [[maybe_unused]] GateCatRanges sizes) {
#ifdef SPAN_STEM
  return p.row_end - p.row_begin;
#else
  return sizes.group_rows;
#endif
}

inline void require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}

template <class T>
std::vector<T> load(const fs::path& path, std::size_t count) {
  const auto bytes = count * sizeof(T);
  require(fs::file_size(path) == bytes, path.string() + " : taille incorrecte");
  std::vector<T> data(count);
  require(
      static_cast<bool>(std::ifstream(path, std::ios::binary)
                            .read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(bytes))),
      path.string() + " : lecture incomplète");
  return data;
}

struct Fixture {
  GateCatParams params;
  GateCatRanges sizes;
  std::vector<std::uint16_t> source, seed;
  std::vector<std::uint32_t> weights;
  std::vector<float> bias;
  std::vector<std::uint32_t> mask;
#ifdef SPAN_GATE
  std::vector<std::uint16_t> skip;
  std::vector<std::uint32_t> attention;
  std::vector<float> attention_bias;
#endif
};

inline Fixture fixture(const fs::path& folder) {
  const auto p = load<GateCatParams>(folder / "params.bin", 1).front();
  const auto sizes = ranges(p);
  require(sizes.has_value() && p.row_end != 0, "géométrie ou bande invalide");
  return {p,
          *sizes,
          load<std::uint16_t>(folder / kInputFile, sizes->image_elements / 64 * kInputChannels),
          load<std::uint16_t>(folder / "seed.f16", sizes->image_elements),
          load<std::uint32_t>(folder / "weights.u32", kWeights),
          load<float>(folder / "bias.f32", 64),
          load<std::uint32_t>(folder / "mask.u32", sizes->mask_words)
#ifdef SPAN_GATE
              ,
          load<std::uint16_t>(folder / "skip.f16", sizes->image_elements),
          load<std::uint32_t>(folder / "attention-weights.u32", kGateWeights),
          load<float>(folder / "attention-bias.f32", 64)
#endif
  };
}

inline void save(const fs::path& path, const void* data, std::size_t count) {
  require(static_cast<bool>(std::ofstream(path, std::ios::binary)
                                .write(static_cast<const char*>(data), static_cast<std::streamsize>(count))),
          "écriture du résultat incomplète");
}
}  // namespace kirari::bake::span::c1
