#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "gpu/vulkan/compute/recording.h"

namespace kirari::bake::span_native::detail {
namespace fs = std::filesystem;
namespace vk = kirari::gpu::vk;
using kirari::Refusal;
constexpr std::array<std::string_view, 6> features{"S0", "K1", "X0", "X1", "T1", "T2"};
constexpr std::array<std::string_view, 5> shader_names{"stem", "relu", "gate", "gate-cat", "pixel"};

enum class Op { Stem, C1, C2, Gate, GateCat, Pixel };

struct Call {
  Op op;
  unsigned block, first, end;
  std::string destination;
  std::array<std::string, 5> sources;
};

struct Plan {
  unsigned width, height, band;
  std::vector<Call> calls;
};

inline void require(bool ok, const std::string& reason) {
  if (!ok) throw std::runtime_error(reason);
}

template <class T>
T checked(std::expected<T, Refusal> value) {
  if (!value) throw std::runtime_error(value.error().detail);
  return std::move(*value);
}

inline void checked(vk::Done value) {
  if (!value) throw std::runtime_error(value.error().detail);
}

inline Op operation(std::string_view name) {
  if (name == "conv_1") return Op::Stem;
  if (name == "c1_relu") return Op::C1;
  if (name == "c2_relu") return Op::C2;
  if (name == "c3_gate") return Op::Gate;
  if (name == "c3_gate_cat") return Op::GateCat;
  if (name == "pixel") return Op::Pixel;
  throw std::runtime_error("opération de graphe inconnue");
}

inline bool feature(std::string_view name) {
  return std::ranges::find(features, name) != features.end();
}

inline void validate(const Call& call) {
  const auto& src = call.sources;
  switch (call.op) {
    case Op::Stem:
      require(call.block == 0 && call.destination == "S0" && src[0] == "input", "liaison du stem");
      break;
    case Op::C1:
      require(call.block >= 1 && call.block <= 8 && call.destination == "T1" && feature(src[0]) &&
                  src[0] != "T1" && src[0] != "T2",
              "liaison C1");
      break;
    case Op::C2:
      require(call.block >= 1 && call.block <= 8 && call.destination == "T2" && src[0] == "T1", "liaison C2");
      break;
    case Op::Gate:
      require(call.block >= 1 && call.block <= 7 && src[0] == "T2" && feature(src[1]) &&
                  feature(call.destination) && src[1] != call.destination && call.destination != "T2",
              "liaison C3");
      break;
    case Op::GateCat:
      require(call.block == 8 && call.destination == "S0" &&
                  src == std::array<std::string, 5>{"T2", "X1", "S0", "K1", "T1"},
              "liaison avec alias explicite de la dernière porte");
      break;
    case Op::Pixel:
      require(call.block == 0 && call.destination == "rgb" && src[0] == "S0", "liaison de l'épilogue");
      break;
  }
}

// Les mêmes six allocations physiques sont recyclées. Chaque ligne doit encore appartenir
// au producteur logique attendu lorsque le shader lit son halo ou le résidu.
inline void validate_lifetimes(const Plan& plan) {
  constexpr unsigned stem = 1, cat = 2, c1 = 10, c2 = 20, gate = 30;
  std::map<std::string_view, std::vector<unsigned>> rows;
  for (const auto name : features) rows.emplace(name, std::vector<unsigned>(plan.height));
  std::array<unsigned, 39> front{};
  const auto read = [&](std::string_view name, unsigned expected, unsigned first, unsigned end) {
    const auto& memory = rows.at(name);
    require(std::all_of(memory.data() + first, memory.data() + end,
                        [&](unsigned owner) { return owner == expected; }),
            "durée de vie invalide : " + std::string(name) + " lignes " + std::to_string(first) + " à " +
                std::to_string(end));
  };
  for (const auto& call : plan.calls) {
    const auto& src = call.sources;
    const auto first_pair = call.first & ~1u;
    const auto low = first_pair == 0 ? 0 : first_pair - 1;
    const auto high = std::min(plan.height, ((call.end + 1) & ~1u) + 1);
    const auto previous = call.block == 1 ? stem : gate + call.block - 1;
    unsigned written = stem;
    switch (call.op) {
      case Op::Stem:
        break;
      case Op::C1:
        read(src[0], previous, low, high);
        written = c1 + call.block;
        break;
      case Op::C2:
        read(src[0], c1 + call.block, low, high);
        written = c2 + call.block;
        break;
      case Op::Gate:
      case Op::GateCat:
        read(src[0], c2 + call.block, low, high);
        read(src[1], previous, call.first, call.end);
        written = gate + call.block;
        if (call.op == Op::GateCat) {
          read(src[2], stem, call.first, call.end);
          read(src[3], gate + 1, call.first, call.end);
          read(src[4], c1 + 8, call.first, call.end);
          written = cat;
        }
        break;
      case Op::Pixel:
        read("S0", cat, 0, plan.height);
        continue;
    }
    require(front[written] == call.first, "bande logique discontinue");
    front[written] = call.end;
    auto& memory = rows.at(call.destination);
    std::fill(memory.data() + call.first, memory.data() + call.end, written);
  }
  require(front[stem] == plan.height && front[cat] == plan.height, "frontière stem/concat incomplète");
  for (unsigned block = 1; block <= 8; ++block) {
    require(front[c1 + block] == plan.height && front[c2 + block] == plan.height &&
                (block == 8 || front[gate + block] == plan.height),
            "bloc incomplet");
  }
}

inline Plan load_plan(const fs::path& path) {
  std::ifstream in(path);
  std::string magic;
  unsigned count = 0;
  Plan plan{};
  require(static_cast<bool>(in >> magic >> plan.width >> plan.height >> plan.band >> count) &&
              magic == "KIRARI_SPAN_V1" && plan.width > 0 && plan.width <= 960 && plan.height > 0 &&
              plan.height <= 540 && plan.band > 0 && plan.band <= plan.height &&
              (count == 126 || count == 26),
          "en-tête SPAN invalide");
  plan.calls.reserve(count);
  for (unsigned i = 0; i < count; ++i) {
    unsigned id = 0;
    std::string op;
    Call c{};
    require(static_cast<bool>(in >> id >> op >> c.block >> c.first >> c.end >> c.destination >>
                              c.sources[0] >> c.sources[1] >> c.sources[2] >> c.sources[3] >> c.sources[4]) &&
                id == i && c.first < c.end && c.end <= plan.height,
            "ligne ou bande SPAN invalide");
    c.op = operation(op);
    validate(c);
    require(c.op != Op::Pixel || (i + 1 == count && c.first == 0 && c.end == plan.height),
            "placement de l'épilogue invalide");
    plan.calls.push_back(std::move(c));
  }
  require(!(in >> magic) && plan.calls.back().op == Op::Pixel, "fin du plan SPAN invalide");
  validate_lifetimes(plan);
  return plan;
}

template <class T>
std::vector<T> load(const fs::path& path) {
  const auto size = fs::file_size(path);
  require(size && size % sizeof(T) == 0, "taille de fichier invalide : " + path.string());
  std::vector<T> result(size / sizeof(T));
  std::ifstream input(path, std::ios::binary);
  require(static_cast<bool>(
              input.read(reinterpret_cast<char*>(result.data()), static_cast<std::streamsize>(size))),
          "lecture incomplète : " + path.string());
  return result;
}

class Graph {
 public:
  Graph(const fs::path& package, const Plan& plan, vk::VkContext& context)
      : plan_(plan),
        context_(context),
        memory_(checked(vk::MemoryAllocator::create(context))),
        cache_(checked(vk::PipelineCache::create(context))) {
    const auto pixels = static_cast<VkDeviceSize>(plan_.width) * plan_.height;
    for (auto name : features) add(name, pixels * 64 * 2);
    for (const auto& entry : fs::directory_iterator(package / "weights")) {
      uploaded(entry.path().filename().string(), load<std::byte>(entry.path()));
    }
    for (std::size_t i = 0; i < shader_names.size(); ++i) {
      const auto name = shader_names[i];
      code_[i] = load<std::uint32_t>(package / "shaders" / (std::string(name) + ".spv"));
      const unsigned binding_count = (i == 2 || i == 3) ? 8 : 5;
      const unsigned bytes = (i == 4 ? 8 : 5) * 4;
      pipelines_[i] = checked(cache_->get(
          {.shader = name, .buffers = binding_count, .images = 0, .push_bytes = bytes, .spirv = code_[i]}));
    }
  }

  std::unique_ptr<vk::Recording> record(vk::BufferView input, vk::BufferView output) {
    auto recorder = checked(vk::Recorder::begin(context_, *memory_, {.sets = 128, .buffers = 1024}));
    for (const auto& call : plan_.calls) record_call(recorder, call, input, output);
    auto commands = checked(recorder.finish());
    require(
        commands->dispatches() == plan_.calls.size() && commands->barriers() + 1 == commands->dispatches(),
        "compte de dispatchs ou de barrières dépendantes inattendu");
    return commands;
  }

  void replay(const fs::path& input, const fs::path& output) {
    const auto pixels = static_cast<VkDeviceSize>(plan_.width) * plan_.height;
    const auto rgb = load<std::byte>(input);
    require(rgb.size() == pixels * 12 * 2, "l'entrée RGB doit être FP16 NCHW 3 × 2h × 2w");
    auto in = checked(vk::Buffer::create(context_, *memory_, rgb.size(), vk::MemoryUse::Device));
    auto out = checked(vk::Buffer::create(context_, *memory_, pixels * 48 * 2, vk::MemoryUse::Device));
    checked(vk::upload(context_, *memory_, in, 0, rgb));
    auto commands = record(in.view(), out.view());
    checked(context_.submit(*commands, {}, {}));
    checked(context_.wait_on_host(commands->last_run(), std::chrono::seconds(25)));
    std::vector<std::byte> bytes(out.size());
    checked(vk::download(context_, *memory_, out, 0, bytes));
    std::ofstream file(output, std::ios::binary);
    require(static_cast<bool>(file.write(reinterpret_cast<const char*>(bytes.data()),
                                         static_cast<std::streamsize>(bytes.size()))),
            "écriture du résultat incomplète");
    std::cout << "dispatchs=" << commands->dispatches() << " barrieres=" << commands->barriers()
              << " allocations_trait=6 sorties_fp16=" << bytes.size() / 2 << '\n';
  }

 private:
  const vk::Buffer& get(std::string_view name) const {
    auto it = buffers_.find(name);
    require(it != buffers_.end(), "tampon absent : " + std::string(name));
    return it->second;
  }

  void add(std::string_view name, VkDeviceSize bytes) {
    auto [_, added] = buffers_.emplace(
        std::string(name), checked(vk::Buffer::create(context_, *memory_, bytes, vk::MemoryUse::Device)));
    require(added, "identité de tampon répétée");
  }

  void uploaded(std::string_view name, std::span<const std::byte> data) {
    add(name, data.size());
    checked(vk::upload(context_, *memory_, get(name), 0, data));
  }

  void record_call(vk::Recorder& recorder, const Call& call, vk::BufferView input, vk::BufferView output) {
    const auto buf = [&](std::string_view name) {
      if (name == "input") return input;
      if (name == "rgb") return output;
      return get(name).view();
    };
    const auto& src = call.sources;
    const auto mask = buf("mask.u32");
    const auto dst = buf(call.destination);
    const unsigned pair_y = (call.end - (call.first & ~1u) + 1) / 2;
    const std::array<unsigned, 5> push{plan_.width, plan_.height, call.first, call.end, 0};
    switch (call.op) {
      case Op::Stem: {
        const std::array buffers{buf("input"), dst, buf("stem.u32"), buf("stem.f32"), mask};
        checked(recorder.dispatch(*pipelines_[0], buffers, {}, std::as_bytes(std::span(push)),
                                  {plan_.width, call.end - call.first, 1}));
        break;
      }
      case Op::C1:
      case Op::C2: {
        const auto key = std::string(call.op == Op::C1 ? "c1-" : "c2-") + std::to_string(call.block);
        const std::array buffers{buf(src[0]), dst, buf(key + ".u32"), buf(key + ".f32"), mask};
        checked(recorder.dispatch(*pipelines_[1], buffers, {}, std::as_bytes(std::span(push)),
                                  {plan_.width, pair_y, 1}));
        break;
      }
      case Op::Gate: {
        const auto layer = std::to_string(call.block);
        const auto c3 = "c3-" + layer, att = "attention-" + layer;
        const std::array buffers{buf(src[0]), dst,         buf(c3 + ".u32"),  buf(c3 + ".f32"),
                                 mask,        buf(src[1]), buf(att + ".u32"), buf(att + ".f32")};
        checked(recorder.dispatch(*pipelines_[2], buffers, {}, std::as_bytes(std::span(push)),
                                  {plan_.width, pair_y, 1}));
        break;
      }
      case Op::GateCat: {
        const std::array buffers{buf(src[0]),         buf(src[1]),         dst, buf(src[3]), buf(src[4]),
                                 buf("gate-cat.f16"), buf("gate-cat.f32"), mask};
        checked(recorder.dispatch(*pipelines_[3], buffers, {}, std::as_bytes(std::span(push)),
                                  {plan_.width, pair_y, 1}));
        break;
      }
      case Op::Pixel: {
        const std::array buffers{buf(src[0]), dst, buf("pixel.u32"), buf("pixel.f32"), mask};
        const std::array<unsigned, 8> tail{plan_.width,     plan_.height,     0, plan_.height, 0,
                                           4 * plan_.width, 4 * plan_.height, 0};
        checked(recorder.dispatch(*pipelines_[4], buffers, {}, std::as_bytes(std::span(tail)),
                                  {plan_.width, plan_.height, 1}));
        break;
      }
    }
  }

  const Plan& plan_;
  vk::VkContext& context_;
  std::unique_ptr<vk::MemoryAllocator> memory_;
  std::array<std::vector<std::uint32_t>, 5> code_;
  std::unique_ptr<vk::PipelineCache> cache_;
  std::array<const vk::Pipeline*, 5> pipelines_{};
  std::map<std::string, vk::Buffer, std::less<>> buffers_;
};

inline void preflight_assets(const fs::path& package) {
  for (const auto name : shader_names) {
    const auto code = load<std::uint32_t>(package / "shaders" / (std::string(name) + ".spv"));
    require(code.size() >= 5 && code[0] == 0x07230203U, "signature SPIR-V incorrecte");
  }
  const auto size = [&](const std::string& path, std::uint64_t expected) {
    require(fs::file_size(package / "weights" / path) == expected, "poids hors format : " + path);
  };
  size("mask.u32", 4);
  size("stem.u32", 9 * 16 * 64 * 2);
  size("stem.f32", 64 * 4);
  size("pixel.u32", 9 * 64 * 48 * 2);
  size("pixel.f32", 48 * 4);
  size("gate-cat.f16", (12 + 1 + 4) * 64 * 64 * 2);
  size("gate-cat.f32", 3 * 64 * 4);
  for (unsigned layer = 1; layer <= 8; ++layer) {
    const auto n = std::to_string(layer);
    for (const auto tag : {"c1-", "c2-", "c3-"}) {
      if (layer == 8 && std::string_view(tag) == "c3-") continue;
      const auto key = tag + n;
      size(key + ".u32", 3 * 4 * 64 * 64 * 2);
      size(key + ".f32", 64 * 4);
    }
    if (layer != 8) {
      size("attention-" + n + ".u32", 64 * 64 * 2);
      size("attention-" + n + ".f32", 64 * 4);
    }
  }
}

inline void preflight(const fs::path& package, const fs::path& view, const Plan& plan) {
  require(fs::file_size(view / "input.f16") == std::uint64_t{plan.width} * plan.height * 24,
          "taille RGB incorrecte");
  preflight_assets(package);
  std::cout << "preflight=1 h=" << plan.height << " w=" << plan.width << " dispatchs=" << plan.calls.size()
            << " shaders=5 allocations_trait=6\n";
}
}  // namespace kirari::bake::span_native::detail
