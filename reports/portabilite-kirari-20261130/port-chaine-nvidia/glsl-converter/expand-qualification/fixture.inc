namespace {

using Shape = std::array<U, 5>;

struct Case {
  std::string_view name;
  Shape source;
  Shape destination;
  Push push;
  Tile dispatch;
  U width;
};

constexpr Case cases[] = {
#include "cases.inc"
};

static_assert(sizeof(Push) == 44);
static_assert(std::endian::native == std::endian::little);

std::vector<U> load_shader(const path& shader) {
  const auto code = c64::read(shader);
  require(code.size() >= 5 * sizeof(U) && code.size() <= 65536 && code.size() % sizeof(U) == 0,
          "taille SPIR-V de la sonde");
  std::vector<U> result(code.size() / sizeof(U));
  std::memcpy(result.data(), code.data(), code.size());
  require(result[0] == 0x07230203, "en-tête SPIR-V");
  return result;
}

std::size_t elements(const Shape& shape) {
  std::size_t count = 1;
  for (const U extent : shape) count *= extent;
  return count;
}

template <typename Word>
Word payload(U index) {
  // ±0, sous-normal, NaN avec charge, Inf, puis une progression de codes bruts.
  if constexpr (sizeof(Word) == 2) {
    constexpr std::array<Word, 6> reserved{0x0000, 0x8000, 0x0001, 0x7d37, 0x7c00, 0xfc00};
    if (index < reserved.size()) return reserved[index];
  } else {
    constexpr std::array<Word, 6> reserved{0x00000000, 0x80000000, 0x00000001,
                                           0x7fa11357, 0x7f800000, 0xff800000};
    if (index < reserved.size()) return reserved[index];
  }
  return static_cast<Word>(index * 0x9e3779b9u + 0x7f4a7c15u);
}

template <typename Word>
std::vector<Word> oracle(const Shape& source, const Shape& destination) {
  // Parcours des coordonnées de sortie sans les strides ni la grille du planificateur.
  Shape coordinate{};
  std::vector<Word> output(elements(destination));
  for (auto& expected : output) {
    U input_index = 0;
    for (U axis = 0; axis < coordinate.size(); ++axis) {
      input_index = input_index * source[axis] + (source[axis] == 1 ? 0 : coordinate[axis]);
    }
    expected = payload<Word>(input_index);
    for (std::size_t axis = coordinate.size(); axis > 0; --axis) {
      if (++coordinate[axis - 1] < destination[axis - 1]) break;
      coordinate[axis - 1] = 0;
    }
  }
  return output;
}

template <typename Word>
void verify(const c64::Device& gpu, const std::vector<U>& shader, const Case& c) {
  constexpr std::size_t guard = 257;
  const auto expected = oracle<Word>(c.source, c.destination);
  const auto in_count = elements(c.source);
  const auto out_count = expected.size();
  const auto out_with_guard = out_count + guard;
  MappedBuffer input(gpu.device), output(gpu.device);
  input.allocate(gpu, in_count * sizeof(Word));
  output.allocate(gpu, out_with_guard * sizeof(Word));
  auto* x = static_cast<Word*>(input.mapped);
  auto* y = static_cast<Word*>(output.mapped);
  for (U i = 0; i < in_count; ++i) x[i] = payload<Word>(i);

  const std::array<MappedBuffer*, 2> buffers{&input, &output};
  Pipeline pipeline{gpu.device};
  pipeline.prepare(gpu, shader, buffers, c.push, c.dispatch);
  for (const int sentinel : {0xa5, 0x5a}) {
    std::memset(y, sentinel, output.size);
    pipeline.submit(gpu.queue);
    const auto mismatch = std::mismatch(expected.begin(), expected.end(), y);
    if (mismatch.first != expected.end()) {
      const auto index = mismatch.first - expected.begin();
      throw std::runtime_error(std::string(c.name) + " bit de sortie différent à " + std::to_string(index) +
                               " attendu " + std::to_string(*mismatch.first) + " obtenu " +
                               std::to_string(*mismatch.second));
    }
    Word guard_value{};
    std::memset(&guard_value, sentinel, sizeof(Word));
    require(std::all_of(y + out_count, y + out_with_guard,
                        [guard_value](Word value) { return value == guard_value; }),
            "sentinelles après la sortie écrasées");
    for (U i = 0; i < in_count; ++i) require(x[i] == payload<Word>(i), "entrée modifiée");
  }
  std::cout << "{\"status\":\"gpu_pass\",\"case\":\"" << c.name << "\",\"bits\":" << sizeof(Word) * 8
            << ",\"elements\":" << out_count << ",\"guard_elements\":" << guard
            << ",\"submissions\":2,\"different_outputs\":0}\n";
}

void check_cpu(const std::vector<U>& s16, const std::vector<U>& s32) {
  const auto expected = oracle<std::uint16_t>({1, 1, 1, 2, 1}, {1, 1, 1, 2, 3});
  require(expected == std::vector<std::uint16_t>{0, 0, 0, 0x8000, 0x8000, 0x8000}, "témoin CPU invalide");
  std::size_t dispatch_cases = 0;
  std::size_t checked_elements = 0;
  for (const Case& c : cases) {
    const U copies = c.width == 0 ? 2 : 1;
    dispatch_cases += copies;
    checked_elements += copies * elements(c.destination);
  }
  std::cout << "{\"status\":\"cpu_preflight_pass\",\"words16\":" << s16.size()
            << ",\"words32\":" << s32.size() << ",\"push_bytes\":" << sizeof(Push)
            << ",\"dispatch_cases\":" << dispatch_cases << ",\"elements_per_pass\":" << checked_elements
            << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 4 && std::string_view(argv[1]) == "--check") {
      check_cpu(load_shader(argv[2]), load_shader(argv[3]));
      return 0;
    }
    require(argc == 5 && std::string_view(argv[1]) == "--run-local-authorized",
            "--run-local-authorized UUID EXPAND16.spv EXPAND32.spv");
    const auto shader16 = load_shader(argv[3]);
    const auto shader32 = load_shader(argv[4]);
    c64::Device gpu;
    open(gpu, parse_uuid(argv[2]), true);
    for (const Case& c : cases) {
      if (c.width != 32) verify<std::uint16_t>(gpu, shader16, c);
      if (c.width != 16) verify<std::uint32_t>(gpu, shader32, c);
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
