#include <filesystem>
#include <fstream>
#include <iostream>

#include "prepare/gmfss_seeded_tactics.h"

int main(int argc, char** argv) {
  if (argc != 3) return 64;
  namespace fs = std::filesystem;
  using kirari::RefusalCode;
  using namespace kirari::prepare;
  const fs::path root(argv[1]);
  if (!fs::is_directory(root) || !fs::is_empty(root)) return 64;
  const auto seed = root / "gmfss-fusion115-qualified.timing-seed";
  const auto staged = root / "timing.cache";
  auto missing = stage_gmfss_seed(root, staged);
  if (missing || missing.error().code != RefusalCode::FieldMissing || fs::exists(staged)) return 1;
  fs::create_symlink(fs::absolute(argv[2]), seed);
  auto linked = stage_gmfss_seed(root, staged);
  if (linked || linked.error().code != RefusalCode::FieldMissing || fs::exists(staged)) return 2;
  fs::remove(seed);
  fs::copy_file(argv[2], seed);
  {
    std::fstream corrupt(seed, std::ios::binary | std::ios::in | std::ios::out);
    const char byte = static_cast<char>(corrupt.get());
    corrupt.seekp(0);
    corrupt.put(static_cast<char>(byte ^ 1));
  }
  auto corrupt = stage_gmfss_seed(root, staged);
  if (corrupt || corrupt.error().code != RefusalCode::ModelMismatch || fs::exists(staged)) return 3;
  fs::copy_file(argv[2], seed, fs::copy_options::overwrite_existing);
  if (!stage_gmfss_seed(root, staged)) return 4;
  if (sha256_file(staged) != "847dfd767c9dcb097cd8162a18c7c5bf7057c82bbce9f5ef93dc483495df30b4") return 5;
  std::cout << "semence absente, lien, empreinte altérée et copie authentique vérifiés\n";
}
