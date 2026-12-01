#include <bit>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <vector>

#include "ncnn_frontier.h"
#include "verify-frontier.generated.cpp"

namespace {
bool check_shader(std::uint32_t count, std::uint32_t channels, std::uint32_t pack, std::uint32_t step) {
  std::vector<float> logical(count * channels);
  for (std::size_t i = 0; i < logical.size(); ++i)
    logical[i] = static_cast<float>(static_cast<int>(i % 173) - 87) * 0.000123F;
  logical.front() = -0x1p-26F;
  std::vector<float> physical;
  for (std::uint32_t first = 0; first < channels; first += pack)
    for (std::uint32_t pixel = 0; pixel < step; ++pixel)
      for (std::uint32_t lane = 0; lane < pack; ++lane)
        physical.push_back(pixel < count ? logical[pixel * channels + first + lane] : 129.F);
  std::vector<float> output(logical.size() + 11, 17.F);
  GlobalParams_0 params{{physical.data(), physical.size()}, {output.data(), output.size()},
                        count, channels, pack, step};
  ComputeVaryingInput dispatch{};
  dispatch.endGroupID = {(count * channels + 15U) / 16U, 1, 1};
  main_0(&dispatch, nullptr, &params);
  for (std::size_t i = 0; i < logical.size(); ++i) {
    const auto want = std::bit_cast<std::uint32_t>(static_cast<float>(static_cast<_Float16>(logical[i])));
    if (std::bit_cast<std::uint32_t>(output[i]) != want) return false;
  }
  for (std::size_t i = logical.size(); i < output.size(); ++i)
    if (output[i] != 17.F) return false;
  return true;
}

bool check_descriptors() {
  using namespace glue65;
  std::array<ncnn::VkBufferMemory, 6> backing{};
  std::array<ncnn::VkMat, 6> sources;
  for (std::size_t i = 0; i < sources.size(); ++i) {
    const int pack = i % 2 == 0 ? 1 : 4;
    const auto [w, h, c] = kFrontierShapes[i];
    sources[i] = ncnn::VkMat(w, h, c / pack, &backing[i], 4U * static_cast<unsigned>(pack), pack, nullptr);
    sources[i].cstep += 8U;
  }
  const auto words = frontier_words(sources);
  if (!words) return false;
  for (std::size_t i = 0; i < sources.size(); ++i)
    if ((*words)[i * 2] != static_cast<unsigned>(sources[i].elempack) ||
        (*words)[2 * i + 1] != sources[i].cstep)
      return false;
  --sources[0].w;
  if (frontier_words(sources)) return false;
  ++sources[0].w;
  sources[5].cstep = std::numeric_limits<std::uint32_t>::max() / 52U + 1;
  return !frontier_words(sources);
}

bool check_reflection(const char* path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  const auto size = in.tellg();
  if (size < 20 || size > 1'000'000 || size % 4 != 0) return false;
  std::vector<std::uint32_t> words(static_cast<std::size_t>(size) / 4U);
  in.seekg(0);
  ncnn::ShaderInfo info{};
  return static_cast<bool>(in.read(reinterpret_cast<char*>(words.data()), size)) &&
         ncnn::resolve_shader_info(words.data(), words.size() * sizeof(words[0]), info) == 0 &&
         info.binding_count == 12 && info.specialization_count == 2 && info.push_constant_count == 12;
}
}  // namespace

int main(int argc, char** argv) {
  const bool formats = check_descriptors();
  const bool logical = check_shader(17, 4, 1, 23) && check_shader(17, 4, 4, 23) &&
                       check_shader(17, 52, 1, 23) && check_shader(17, 52, 4, 23);
  const bool reflection = argc == 2 && check_reflection(argv[1]);
  std::cout << "frontier_cpu descriptors=" << formats << " pack1_pack4_rte=" << logical
            << " reflection=" << reflection << " compared_scalars=1904\n";
  return !(formats && logical && reflection);
}
