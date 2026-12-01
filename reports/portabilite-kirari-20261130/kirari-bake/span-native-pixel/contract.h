#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace kirari::bake::pixel {

struct Shape {
  std::uint32_t width, height, row_begin, row_end, use_mask, surf_width, surf_height, dither;
};
static_assert(sizeof(Shape) == 8 * sizeof(std::uint32_t));
constexpr std::size_t kWeights = 9 * 64 * 48 / 2;

inline void require(bool ok, const std::string& reason) {
  if (!ok) throw std::runtime_error(reason);
}

template <class T>
std::vector<T> load(const std::filesystem::path& path, std::size_t count) {
  const auto bytes = count * sizeof(T);
  require(std::filesystem::file_size(path) == bytes, path.string() + " : taille incorrecte");
  std::vector<T> data(count);
  require(
      static_cast<bool>(std::ifstream(path, std::ios::binary)
                            .read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(bytes))),
      path.string() + " : lecture incomplète");
  return data;
}

inline Shape shape(const std::filesystem::path& path) {
  const auto p = load<Shape>(path, 1).front();
  require(p.width > 0 && p.width <= 1024 && p.height > 0 && p.height <= 1024 && p.row_begin < p.row_end &&
              p.row_end <= p.height && p.use_mask <= 1 && p.surf_width > 0 && p.surf_width <= p.width * 4 &&
              p.surf_height > 0 && p.surf_height <= p.height * 4 && p.dither <= 1,
          "forme de fixture ou bande invalide");
  return p;
}

inline std::size_t mask_words(const Shape& p) {
  const auto tiles = ((p.width + 31) / 32) * ((p.row_end - p.row_begin + 7) / 8);
  return p.use_mask ? (tiles + 31) / 32 : 1;
}

inline void save(const std::filesystem::path& path, const void* data, std::size_t count) {
  require(static_cast<bool>(std::ofstream(path, std::ios::binary)
                                .write(static_cast<const char*>(data), static_cast<std::streamsize>(count))),
          path.string() + " : écriture incomplète");
}

}  // namespace kirari::bake::pixel
