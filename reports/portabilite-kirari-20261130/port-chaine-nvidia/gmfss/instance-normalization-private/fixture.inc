namespace {

constexpr U kBatch = 2;
constexpr U kChannels = 3;
constexpr float kEpsilon = 1e-5F;
constexpr std::array<U, 4> kPlanes{129, 8640, 34560, 138240};
constexpr std::array<float, 3> kScale{1.F, -0.75F, 1.25F};
constexpr std::array<float, 3> kBias{0.25F, 0.F, -0.25F};

std::vector<U> load_shader(const path& shader) {
  const auto code = c64::read(shader);
  require(code.size() >= 5 * sizeof(U) && code.size() <= 65536 && code.size() % sizeof(U) == 0,
          "taille SPIR-V de la sonde");
  std::vector<U> result(code.size() / sizeof(U));
  std::memcpy(result.data(), code.data(), code.size());
  require(result[0] == 0x07230203, "en-tête SPIR-V");
  return result;
}

float input_value(U batch, U channel, U pixel, U plane) {
  if (channel == 0) return batch == 0 ? 4096.F : -2048.F;
  if (channel == 1) return batch == 0 ? 4096.F + (pixel % 3 == 0 ? 4.F : 0.F)
                                       : 0.5F + (pixel % 7 == 0 ? 0x1p-11F : 0.F);
  if (batch == 1) return -2048.F + (pixel == plane - 1 ? 1.F : 0.F);
  return static_cast<float>(static_cast<int>(pixel % 37) - 18) * 0.25F;
}

int fp16_order(std::uint16_t bits) {
  const int magnitude = bits & 0x7fff;
  return (bits & 0x8000) ? -magnitude : magnitude;
}

std::pair<U, std::size_t> verify(const c64::Device& gpu, const std::vector<U>& shader, U pixels) {
  const Push push{kChannels, pixels, kEpsilon};
  const auto elements = static_cast<std::size_t>(kBatch) * kChannels * pixels;
  const auto bytes = elements * sizeof(std::uint16_t);
  auto run = [&](MappedBuffer& buf, std::span<const float> source) {
    buf.allocate(gpu, source.size() * sizeof(std::uint16_t));
    std::ranges::transform(source, static_cast<std::uint16_t*>(buf.mapped), float_to_half);
  };
  MappedBuffer input(gpu.device), scale(gpu.device), bias(gpu.device), output(gpu.device);
  input.allocate(gpu, bytes);
  run(scale, kScale);
  run(bias, kBias);
  output.allocate(gpu, bytes);
  auto* x = static_cast<std::uint16_t*>(input.mapped);
  auto* y = static_cast<std::uint16_t*>(output.mapped);
  std::vector<std::uint16_t> witness(elements);
  for (U n = 0; n < kBatch; ++n) {
    for (U c = 0; c < kChannels; ++c) {
      const auto base = static_cast<std::size_t>(n * kChannels + c) * pixels;
      for (U i = 0; i < pixels; ++i) x[base + i] = float_to_half(input_value(n, c, i, pixels));
      double mean = 0, variance = 0;
      for (U i = 0; i < pixels; ++i) mean += half_to_float(x[base + i]);
      mean /= pixels;
      for (U i = 0; i < pixels; ++i) {
        const double delta = half_to_float(x[base + i]) - mean;
        variance += delta * delta;
      }
      variance /= pixels;
      const double denom = std::sqrt(variance + kEpsilon);
      for (U i = 0; i < pixels; ++i) {
        const double value = kScale[c] * (half_to_float(x[base + i]) - mean) / denom + kBias[c];
        witness[base + i] = float_to_half(static_cast<float>(value));
      }
    }
  }
  const std::array<MappedBuffer*, 4> buffers{&input, &scale, &bias, &output};
  Pipeline pipeline{gpu.device};
  pipeline.prepare(gpu, shader, buffers, push, kBatch);
  std::vector<std::uint16_t> first;
  U maximum = 0;
  std::size_t differences = 0;
  for (int pattern : {0xa5, 0x5a}) {
    std::memset(y, pattern, bytes);
    pipeline.submit(gpu.queue);
    if (first.empty()) first.assign(y, y + elements);
    else require(first == std::vector<std::uint16_t>(y, y + elements), "rejeu non déterministe");
    for (std::size_t i = 0; i < elements; ++i) {
      require(std::isfinite(half_to_float(y[i])), "résultat GPU non fini");
      const auto distance = static_cast<U>(std::abs(fp16_order(y[i]) - fp16_order(witness[i])));
      maximum = std::max(maximum, distance);
      if (pattern == 0xa5) differences += distance != 0;
    }
  }
  require(maximum <= 1, "oracle FP64 hors de la borne locale 1 ULP FP16");
  return {maximum, differences};
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 3 && std::string_view(argv[1]) == "--check") {
      const auto shader = load_shader(argv[2]);
      std::cout << "{\"status\":\"cpu_preflight_pass\",\"words\":" << shader.size() << "}\n";
      return 0;
    }
    require(argc == 4 && std::string_view(argv[1]) == "--run-local-authorized",
            "--run-local-authorized UUID SHADER.spv");
    const auto shader = load_shader(argv[3]);
    c64::Device gpu;
    open(gpu, parse_uuid(argv[2]), true);
    for (U pixels : kPlanes) {
      auto [ulps, changes] = verify(gpu, shader, pixels);
      std::cout << "{\"status\":\"gpu_pass\",\"spatial\":" << pixels << ",\"max_ulp16\":" << ulps
                << ",\"different_outputs\":" << changes << "}\n";
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
