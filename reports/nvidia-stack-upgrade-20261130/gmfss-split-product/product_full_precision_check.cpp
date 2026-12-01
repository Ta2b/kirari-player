#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

#include "prepare/gmfss_full_precision.h"
#include "prepare/sha256.h"

int main(int argc, char** argv) {
  if (argc != 2 || std::filesystem::file_size(argv[1]) != 10736271) return 1;
  std::vector<std::byte> source(10736271);
  std::ifstream in(argv[1], std::ios::binary);
  if (!in.read(reinterpret_cast<char*>(source.data()), static_cast<std::streamsize>(source.size()))) return 2;
  auto got = kirari::prepare::gmfss_full_precision(source);
  if (!got) {
    std::cerr << got.error().detail << '\n';
    return 3;
  }
  kirari::prepare::Sha256 sha;
  sha.update(*got);
  if (got->size() != 21349139 ||
      sha.hex() != "796bcaf98e0d3fa5b0cff301c45420a1449aeab470f10439867b617d3fd57863")
    return 4;
  source.back() ^= std::byte{1};
  if (kirari::prepare::gmfss_full_precision(source)) return 5;
  std::cout << "Dérivation produit exacte et source altérée refusée : " << sha.hex() << '\n';
}
