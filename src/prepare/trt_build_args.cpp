// Les arguments de trtexec du constructeur dans le processus (prepare/trt_build_args.h).
#include "prepare/trt_build_args.h"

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

std::expected<TrtBuildArgs, Refusal> parse_trt_build_args(std::span<const std::string> args) {
  TrtBuildArgs out;
  for (const std::string& arg : args) {
    const std::string_view a = arg;
    const std::size_t eq = a.find('=');
    const std::string_view flag = a.substr(0, eq);
    const std::string_view value = eq == std::string_view::npos ? std::string_view{} : a.substr(eq + 1);
    const auto shapes = [&](std::vector<NamedShape>& into) -> std::expected<void, Refusal> {
      auto parsed = parse_shape_list(value);
      if (!parsed) return std::unexpected(std::move(parsed.error()));
      into = std::move(*parsed);
      return {};
    };
    std::expected<void, Refusal> ok;
    if (flag == "--onnx" && !value.empty()) {
      out.onnx = value;
    } else if (flag == "--saveEngine" && !value.empty()) {
      out.engine = value;
    } else if (flag == "--exportLayerInfo" && !value.empty()) {
      out.layer_info = value;
    } else if (flag == "--timingCacheFile" && !value.empty()) {
      out.timing_cache = value;
    } else if (flag == "--device") {
      if (!number(value, out.device) || out.device < 0) return unreadable(arg);
    } else if (flag == "--builderOptimizationLevel") {
      if (!number(value, out.optimization_level) || out.optimization_level < 0) return unreadable(arg);
    } else if (flag == "--tilingOptimizationLevel") {
      if (!number(value, out.tiling_level) || out.tiling_level < 0) return unreadable(arg);
    } else if (a == "--stronglyTyped") {
      out.strongly_typed = true;
    } else if (a == "--profilingVerbosity=detailed") {
      out.detailed = true;
    } else if (a == "--skipInference") {
    } else if (flag == "--memPoolSize" && value.starts_with("workspace:") && value.ends_with('M')) {
      const std::string_view mib = value.substr(10, value.size() - 11);
      if (!number(mib, out.workspace_mib) || out.workspace_mib <= 0) return unreadable(arg);
    } else if (flag == "--minShapes") {
      ok = shapes(out.min);
    } else if (flag == "--optShapes") {
      ok = shapes(out.opt);
    } else if (flag == "--maxShapes") {
      ok = shapes(out.max);
    } else {
      return unreadable(std::format("argument non suivi « {} »", arg));
    }
    if (!ok) return std::unexpected(std::move(ok.error()));
  }
  if (out.onnx.empty()) return unreadable("--onnx manquant");
  if (out.min.empty()) out.min = out.opt;
  if (out.max.empty()) out.max = out.opt;
  return out;
}

}  // namespace kirari::prepare
