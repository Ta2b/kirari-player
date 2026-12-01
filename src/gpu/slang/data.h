#pragma once
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace c64 {
namespace fs = std::filesystem;
using U = std::uint32_t;
using Bytes = std::vector<std::byte>;

inline void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
inline Bytes read(const fs::path& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  require(in && in.tellg() > 0, "fichier attendu");
  Bytes bytes(static_cast<std::size_t>(in.tellg()));
  in.seekg(0);
  in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  require(in.good(), "lecture incomplète");
  return bytes;
}
inline U dimension(const char* arg, U limit) {
  std::size_t end;
  const auto n = std::stoul(arg, &end);
  require(arg[end] == 0 && n > 0 && n <= limit, "dimension ou nombre de répétitions hors limites");
  return static_cast<U>(n);
}

}  // namespace c64
