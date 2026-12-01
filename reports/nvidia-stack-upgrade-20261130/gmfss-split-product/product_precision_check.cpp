#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

#include "prepare/gmfss_nonconv_precision.h"
#include "prepare/sha256.h"

int main(int argc, char** argv) {
  if (argc != 2 || std::filesystem::file_size(argv[1]) != 10736271) return 1;
  std::vector<std::byte> source(10736271);
  std::ifstream in(argv[1], std::ios::binary);
  if (!in.read(reinterpret_cast<char*>(source.data()), static_cast<std::streamsize>(source.size()))) return 2;
  auto got = kirari::prepare::gmfss_nonconv_precision(source);
  if (!got) {
    std::cerr << got.error().detail << '\n';
    return 3;
  }
  kirari::prepare::Sha256 sha;
  sha.update(*got);
  if (got->size() != 10749750 ||
      sha.hex() != "dbdaef15d3b1809d35bd0c153b929acdbb0dd2b7551d030406afdfda1e3c0fde")
    return 4;
  source.back() ^= std::byte{1};
  if (kirari::prepare::gmfss_nonconv_precision(source)) return 5;
  std::cout << "Dérivation produit exacte et source altérée refusée : " << sha.hex() << '\n';
}
