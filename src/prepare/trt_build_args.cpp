// Les arguments de trtexec du constructeur dans le processus (prepare/trt_build_args.h).
#include "prepare/trt_build_args.h"

#include <array>
#include <charconv>
#include <format>

namespace kirari::prepare {
namespace {

std::unexpected<Refusal> unreadable(std::string_view what) {
  return std::unexpected(
      Refusal{RefusalCode::FieldOutOfRange, std::format("constructeur dans le processus : {}", what)});
}

template <typename T>
bool number(std::string_view text, T& value) {
  const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
  return ec == std::errc{} && end == text.data() + text.size() && !text.empty();
}

}  // namespace

std::expected<std::vector<NamedShape>, Refusal> parse_shape_list(std::string_view text) {
  std::vector<NamedShape> out;
  while (!text.empty()) {
    const std::size_t comma = text.find(',');
    const std::string_view item = text.substr(0, comma);
    text = comma == std::string_view::npos ? std::string_view{} : text.substr(comma + 1);
    const std::size_t colon = item.rfind(':');
    if (colon == std::string_view::npos || colon == 0) return unreadable(std::format("forme « {} »", item));
    NamedShape shape{.name = std::string(item.substr(0, colon)), .dims = {}};
    std::string_view dims = item.substr(colon + 1);
    while (true) {
      const std::size_t x = dims.find('x');
      std::int64_t d = 0;
      if (!number(dims.substr(0, x), d) || d <= 0) return unreadable(std::format("forme « {} »", item));
      shape.dims.push_back(d);
      if (x == std::string_view::npos) break;
      dims = dims.substr(x + 1);
    }
    out.push_back(std::move(shape));
  }
  if (out.empty()) return unreadable("liste de formes vide");
  return out;
}

namespace {

// Les options à texte, à entier ou à formes, chacune vers son champ.
struct TextFlag {
  std::string_view flag;
  std::string TrtBuildArgs::* field;
};
constexpr std::array kTextFlags{TextFlag{"--onnx", &TrtBuildArgs::onnx},
                                TextFlag{"--saveEngine", &TrtBuildArgs::engine},
                                TextFlag{"--exportLayerInfo", &TrtBuildArgs::layer_info},
                                TextFlag{"--timingCacheFile", &TrtBuildArgs::timing_cache}};
struct IntFlag {
  std::string_view flag;
  int TrtBuildArgs::* field;
};
constexpr std::array kIntFlags{IntFlag{"--device", &TrtBuildArgs::device},
                               IntFlag{"--builderOptimizationLevel", &TrtBuildArgs::optimization_level},
                               IntFlag{"--tilingOptimizationLevel", &TrtBuildArgs::tiling_level}};
struct ShapeFlag {
  std::string_view flag;
  std::vector<NamedShape> TrtBuildArgs::* field;
};
constexpr std::array kShapeFlags{ShapeFlag{"--minShapes", &TrtBuildArgs::min},
                                 ShapeFlag{"--optShapes", &TrtBuildArgs::opt},
                                 ShapeFlag{"--maxShapes", &TrtBuildArgs::max}};

// Les options sans table : drapeaux seuls et taille de l'espace de travail. Faux : argument non suivi.
std::expected<bool, Refusal> read_switch(std::string_view a, std::string_view flag, std::string_view value,
                                         TrtBuildArgs& out) {
  if (a == "--stronglyTyped") {
    out.strongly_typed = true;
  } else if (a == "--profilingVerbosity=detailed") {
    out.detailed = true;
  } else if (a == "--skipInference") {
  } else if (flag == "--memPoolSize" && value.starts_with("workspace:") && value.ends_with('M')) {
    const std::string_view mib = value.substr(10, value.size() - 11);
    if (!number(mib, out.workspace_mib) || out.workspace_mib <= 0) return unreadable(a);
  } else {
    return false;
  }
  return true;
}

// Un argument lu dans out ; refus s'il est illisible ou non suivi.
std::expected<void, Refusal> read_arg(std::string_view a, TrtBuildArgs& out) {
  const std::size_t eq = a.find('=');
  const std::string_view flag = a.substr(0, eq);
  const std::string_view value = eq == std::string_view::npos ? std::string_view{} : a.substr(eq + 1);
  for (const TextFlag& f : kTextFlags) {
    if (flag != f.flag || value.empty()) continue;
    out.*f.field = value;
    return {};
  }
  for (const IntFlag& f : kIntFlags) {
    if (flag != f.flag) continue;
    if (!number(value, out.*f.field) || out.*f.field < 0) return unreadable(a);
    return {};
  }
  for (const ShapeFlag& f : kShapeFlags) {
    if (flag != f.flag) continue;
    auto parsed = parse_shape_list(value);
    if (!parsed) return std::unexpected(std::move(parsed.error()));
    out.*f.field = std::move(*parsed);
    return {};
  }
  auto known = read_switch(a, flag, value, out);
  if (!known) return std::unexpected(std::move(known.error()));
  if (!*known) return unreadable(std::format("argument non suivi « {} »", a));
  return {};
}

}  // namespace

std::expected<TrtBuildArgs, Refusal> parse_trt_build_args(std::span<const std::string> args) {
  TrtBuildArgs out;
  for (const std::string& arg : args)
    if (auto ok = read_arg(arg, out); !ok) return std::unexpected(std::move(ok.error()));
  if (out.onnx.empty()) return unreadable("--onnx manquant");
  if (out.min.empty()) out.min = out.opt;
  if (out.max.empty()) out.max = out.opt;
  return out;
}

}  // namespace kirari::prepare
