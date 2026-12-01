// Lecture réelle du tampon, isolée du runtime GPU.
#include <iostream>

#include "candidate-full-f32-reviewed-v2/src/gpu/cuda/backend/trt_engine.cpp"

int main(int argc, char** argv) {
  using namespace kirari;
  using namespace kirari::gpu::cuda;
  if (argc != 2) return 1;
  const std::filesystem::path path = std::filesystem::path(argv[1]) / "attested-read.bin";
  {
    std::ofstream file(path, std::ios::binary | std::ios::noreplace);
    const std::array<char, 5> bytes{'P', '\0', 'L', 'A', 'N'};
    if (!file.write(bytes.data(), bytes.size())) return 2;
  }
  auto oversize = read_plan(path, 4, true);
  if (oversize || oversize.error().code != RefusalCode::IoFailed) return 3;
  auto exact = read_plan(path, 5, true);
  if (!exact || exact->size != 5 ||
      std::string_view(exact->bytes.get(), exact->size) != std::string_view("P\0LAN", 5))
    return 4;
  if (kMaxAttestedPlanBytes != (384ULL << 20U)) return 5;
  std::cout << "lecture tampon exacte, même octet NUL, dépassement refusé avant allocation\n";
}
