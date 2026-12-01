#include <array>
#include <cstdint>
#include <cstring>

namespace {

constexpr Tile kScalarGrid{60, 68, 64};
constexpr Tile kTiledGrid{15, 68, 32};

double elapsed(const c64::Device& gpu, const Pipeline& pipeline) {
  std::array<std::uint64_t, 2> raw{};
  ck(vkGetQueryPoolResults(gpu.device, pipeline.timestamps, 0, static_cast<U>(raw.size()), sizeof(raw), raw.data(),
                           sizeof(raw[0]), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
  const auto mask =
      gpu.timestamp_bits < 64 ? (std::uint64_t{1} << gpu.timestamp_bits) - 1 : ~std::uint64_t{0};
  const auto ticks = (raw[1] - raw[0]) & mask;
  require(ticks > 0 && gpu.props.limits.timestampPeriod > 0, "horodatage Vulkan vide");
  return static_cast<double>(ticks) * static_cast<double>(gpu.props.limits.timestampPeriod) / 1e6;
}

U repetitions(std::string_view text) {
  U count = 0;
  auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), count);
  require(error == std::errc{} && end == text.data() + text.size() && count >= 2 && count <= 20,
          "nombre de cycles ABBA attendu de 2 à 20");
  return count;
}

void emit_timing(std::string_view name, const std::vector<double>& values) {
  std::vector sorted(values);
  std::ranges::sort(sorted);
  const auto p50 = (sorted[(sorted.size() - 1) / 2] + sorted[sorted.size() / 2]) * 0.5;
  const auto p95 = sorted[(95U * sorted.size() + 99U) / 100U - 1U];
  std::cout << ",\"" << name << "\":{\"p50_ms\":" << p50 << ",\"p95_ms\":" << p95 << ",\"values_ms\":[";
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i) std::cout << ',';
    std::cout << values[i];
  }
  std::cout << "]}";
}

void compare_shaders(Fixture a, Fixture b, const Uuid& wanted, U cycles) {
  require(a.grid == kScalarGrid && b.grid == kScalarGrid && a.input_half && a.output_half &&
              a.input_elements == 64U * 540U * 960U && a.output_elements == a.input_elements &&
              a.weights == b.weights && a.bias == b.bias && a.salt == b.salt,
          "contrat FP16 de la convolution C64");
  b.grid = kTiledGrid;
  c64::Device gpu;
  open(gpu, wanted, true);
  const auto& limits = gpu.props.limits;
  require(limits.maxComputeWorkGroupInvocations >= 128 && limits.maxComputeWorkGroupSize[0] >= 16 &&
              limits.maxComputeWorkGroupSize[1] >= 8 && limits.maxPerStageDescriptorStorageBuffers >= 4 &&
              std::max({a.input_bytes(), a.output_bytes(), a.weight_bytes, a.bias_bytes}) <=
                  limits.maxStorageBufferRange,
          "limites de calcul/tampon insuffisantes");
  for (U axis = 0; axis < 3; ++axis)
    require(a.grid[axis] <= limits.maxComputeWorkGroupCount[axis], "limite de grille");

  MappedBuffer input(gpu.device), weights(gpu.device), bias(gpu.device), output(gpu.device);
  input.allocate(gpu, a.input_bytes());
  weights.allocate(gpu, a.weight_bytes);
  bias.allocate(gpu, a.bias_bytes);
  output.allocate(gpu, a.output_bytes());
  fill_input(input, a);
  std::memcpy(weights.mapped, a.weights.data(), a.weight_bytes);
  std::memcpy(bias.mapped, a.bias.data(), a.bias_bytes);
  const std::array<MappedBuffer*, 4> buffers{&input, &weights, &bias, &output};
  Pipeline scalar{gpu.device}, tiled{gpu.device};
  scalar.prepare(gpu, a, buffers, true);
  tiled.prepare(gpu, b, buffers, true);

  std::memset(output.mapped, 0xa5, output.size);
  scalar.submit(gpu.queue);
  const auto* memory = static_cast<const std::uint16_t*>(output.mapped);
  const std::span values(memory, a.output_elements);
  const std::vector<std::uint16_t> reference(values.begin(), values.end());
  std::memset(output.mapped, 0x5a, output.size);
  tiled.submit(gpu.queue);
  std::size_t errors = 0, nonfinite = 0;
  float max_abs = 0;
  for (std::size_t i = 0; i < values.size(); ++i) {
    const auto av = reference[i], bv = values[i];
    const float x = half_to_float(av), y = half_to_float(bv);
    errors += av != bv;
    nonfinite += !std::isfinite(x) || !std::isfinite(y);
    max_abs = std::max(max_abs, std::abs(x - y));
  }
  for (const auto& sample : a.samples) {
    const float x = half_to_float(reference[sample.index]);
    const float y = half_to_float(values[sample.index]);
    require(x >= sample.lower && x <= sample.upper && y >= sample.lower && y <= sample.upper,
            "sortie hors enveloppe de l'oracle CPU");
  }
  std::cout << "{\"status\":\"" << (errors || nonfinite ? "parity_refused" : "pass")
            << "\",\"outputs\":" << values.size() << ",\"different_bits\":" << errors
            << ",\"nonfinite\":" << nonfinite << ",\"max_abs_error\":" << max_abs
            << ",\"oracle_samples\":" << a.samples.size() << ",\"abba_cycles\":" << cycles;
  if (errors || nonfinite) {
    std::cout << "}\n";
    throw std::runtime_error("parité exacte requise avant chronométrage");
  }
  std::vector<double> scalar_ms, tiled_ms;
  for (U i = 0; i < cycles; ++i) {
    for (const Pipeline* arm : {&scalar, &tiled, &tiled, &scalar}) {
      arm->submit(gpu.queue);
      auto& samples = arm == &scalar ? scalar_ms : tiled_ms;
      samples.push_back(elapsed(gpu, *arm));
    }
  }
  require(std::memcmp(weights.mapped, a.weights.data(), a.weight_bytes) == 0 &&
              std::memcmp(bias.mapped, a.bias.data(), a.bias_bytes) == 0, "poids/biais du GPU modifiés");
  emit_timing("ordered_scalar", scalar_ms);
  emit_timing("tiled", tiled_ms);
  std::cout << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 7 && std::string_view(argv[1]) == "pair") {
      const auto wanted = parse_uuid(argv[2]);
      compare_shaders(Fixture::load(argv[3], argv[4]), Fixture::load(argv[3], argv[5]), wanted,
                      repetitions(argv[6]));
      return 0;
    }
    return base_main(argc, argv);
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
