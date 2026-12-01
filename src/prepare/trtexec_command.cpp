// Repris de animejanai-inference-rtx@118c272 src/aji_trt.cpp:202-208, 812-860,
// 862-890 et 1313-1320. sanitize_trt11 garde l'algorithme du fork, espaces
// compris, et dit en plus ce qu'il retire.
#include "prepare/trtexec_command.h"

#include <algorithm>
#include <array>
#include <format>
#include <ranges>
#include <span>

#include "prepare/process.h"
#include "prepare/sha256.h"
#include "prepare/utf8.h"

namespace kirari::prepare {
namespace {

bool is_fixed(const gpu::ShapeSet& shapes) {
  return shapes.min.dims == shapes.opt.dims && shapes.opt.dims == shapes.max.dims;
}

// « input:1x3x1080x1920 », suivi des jumelles (« ,input_1:1x3x1080x1920 ») : les mêmes formes, chacune avec
// ses canaux (ceux de input s'ils sont libres).
std::string shape_list(std::string_view input, std::span<const ShapeTwin> twins, const gpu::Shape& shape) {
  std::string list = std::format("{}:{}", input, shape_text(shape));
  for (const ShapeTwin& twin : twins) {
    gpu::Shape own = shape;
    if (twin.channels > 0) own.dims[1] = twin.channels;
    list += std::format(",{}:{}", twin.name, shape_text(own));
  }
  return list;
}

// Formes de trtexec : --optShapes seul pour un moteur statique (le défaut du
// fork), les trois profils pour un moteur dynamique.
std::string profile_flags(std::string_view input, std::span<const ShapeTwin> twins,
                          const gpu::ShapeSet& shapes) {
  if (is_fixed(shapes)) return " --optShapes=" + shape_list(input, twins, shapes.opt);
  return std::format(" --minShapes={} --optShapes={} --maxShapes={}", shape_list(input, twins, shapes.min),
                     shape_list(input, twins, shapes.opt), shape_list(input, twins, shapes.max));
}

bool positive(const gpu::Shape& shape) {
  return std::ranges::all_of(shape.dims, [](std::int64_t d) { return d > 0; });
}

bool not_above(const gpu::Shape& low, const gpu::Shape& high) {
  for (std::size_t i = 0; i < low.dims.size(); ++i) {
    if (low.dims[i] > high.dims[i]) return false;
  }
  return true;
}

}  // namespace

std::string shape_text(const gpu::Shape& shape) {
  return std::format("{}x{}x{}x{}", shape.dims[0], shape.dims[1], shape.dims[2], shape.dims[3]);
}

std::string shapes_label(const gpu::ShapeSet& shapes) {
  const auto size = [](const gpu::Shape& s) { return std::format("{}x{}", s.dims[3], s.dims[2]); };
  const std::string low = size(shapes.min);
  const std::string high = size(shapes.max);
  return low == high ? size(shapes.opt) : low + "-" + high;
}

std::expected<void, Refusal> check_shapes(const gpu::ShapeSet& shapes) {
  if (!positive(shapes.min) || !positive(shapes.opt) || !positive(shapes.max)) {
    return std::unexpected(
        Refusal{RefusalCode::FieldOutOfRange, "formes : chaque dimension doit être positive"});
  }
  if (!not_above(shapes.min, shapes.opt) || !not_above(shapes.opt, shapes.max)) {
    return std::unexpected(
        Refusal{RefusalCode::FieldOutOfRange,
                std::format("formes : min {} ≤ opt {} ≤ max {} attendu", shape_text(shapes.min),
                            shape_text(shapes.opt), shape_text(shapes.max))});
  }
  return {};
}

std::string engine_settings(Recipe recipe, std::string_view input_name,
                            const std::optional<gpu::ShapeSet>& shapes, std::span<const ShapeTwin> twins) {
  const std::string profile = shapes ? profile_flags(input_name, twins, *shapes) : "";
  switch (recipe) {
    case Recipe::Upscaler:
      // Le préréglage « Dynamic » du Manager ajoute ses trois profils après
      // --skipInference (MainWindowViewModel.cs:1606-1610, InsertBeforeTactics) :
      // même ordre ici, pour que la clé d'un moteur dynamique du fork reste la sienne.
      if (shapes && !is_fixed(*shapes)) return "--builderOptimizationLevel=5 --skipInference" + profile;
      return "--builderOptimizationLevel=5" + profile + " --skipInference";
    case Recipe::Fp32Islands:
    case Recipe::Fp32IslandsTuned:
      return std::string(recipe == Recipe::Fp32IslandsTuned ? "--builderOptimizationLevel=5 " : "") +
             "--stronglyTyped" + profile +
             " --inputIOFormats=fp16:chw --outputIOFormats=fp16:chw"
             " --tacticSources=-CUDNN,-CUBLAS,-CUBLAS_LT --skipInference";
  }
  return {};
}

SanitizedSettings sanitize_trt11(std::string_view settings) {
  SanitizedSettings result{.kept = std::string(settings)};
  std::string& s = result.kept;
  constexpr std::array<std::string_view, 5> kDropped = {"--fp16", "--bf16", "--int8", "--best",
                                                        "--buildOnly"};
  for (const std::string_view flag : kDropped) {
    std::size_t pos = 0;
    while ((pos = s.find(flag, pos)) != std::string::npos) {
      std::size_t end = pos + flag.size();
      if (end < s.size() && s[end] != ' ') {  // drapeau entier seulement : pas --fp16xyz
        pos = end;
        continue;
      }
      while (end < s.size() && s[end] == ' ') ++end;
      s.erase(pos, end - pos);
      result.removed.emplace_back(flag);
    }
  }
  constexpr std::array<std::string_view, 3> kDroppedValues = {
      "--inputIOFormats=", "--outputIOFormats=", "--tacticSources="};
  for (const std::string_view flag : kDroppedValues) {
    std::size_t pos = 0;
    while ((pos = s.find(flag)) != std::string::npos) {
      const std::size_t space = s.find(' ', pos);
      const std::size_t end = space == std::string::npos ? s.size() : space + 1;
      result.removed.push_back(s.substr(pos, (space == std::string::npos ? s.size() : space) - pos));
      s.erase(pos, end - pos);
    }
  }
  constexpr std::string_view kWorkspace = "--workspace=";
  if (const std::size_t pos = s.find(kWorkspace); pos != std::string::npos) {
    const std::size_t value_start = pos + kWorkspace.size();
    const std::size_t value_end = s.find(' ', value_start);
    const std::size_t end = value_end == std::string::npos ? s.size() : value_end;
    const std::string value = s.substr(value_start, end - value_start);
    const std::string replacement = "--memPoolSize=workspace:" + value + "M";
    result.removed.push_back(s.substr(pos, end - pos) + " → " + replacement);
    s.replace(pos, end - pos, replacement);
  }
  return result;
}

std::filesystem::path layer_info_for(const std::filesystem::path& engine) {
  std::filesystem::path info = engine;
  info += ".layers.json";
  return info;
}

std::expected<std::vector<std::string>, Refusal> tuning_arguments(const TrtexecTuning& tuning) {
  const auto outside = [](auto value, auto min, auto max) { return value && (*value < min || *value > max); };
  if (outside(tuning.builder_level, 0, 5) || outside(tuning.tiling_level, 0, 3) ||
      (tuning.l2_limit_bytes && *tuning.l2_limit_bytes < 0) ||
      (tuning.workspace_mib && *tuning.workspace_mib <= 0) ||
      (tuning.max_aux_streams && *tuning.max_aux_streams < 0) ||
      (tuning.max_tactics && *tuning.max_tactics <= 0) ||
      tuning.route.find_first_of(std::string_view("\r\n\0", 3)) != std::string::npos) {
    return std::unexpected(Refusal{RefusalCode::FieldOutOfRange, "profil de recherche TensorRT invalide"});
  }
  std::vector<std::string> args;
  if (tuning.builder_level)
    args.push_back(std::format("--builderOptimizationLevel={}", *tuning.builder_level));
  if (tuning.tiling_level) args.push_back(std::format("--tilingOptimizationLevel={}", *tuning.tiling_level));
  if (tuning.l2_limit_bytes) args.push_back(std::format("--l2LimitForTiling={}", *tuning.l2_limit_bytes));
  if (tuning.workspace_mib) args.push_back(std::format("--memPoolSize=workspace:{}M", *tuning.workspace_mib));
  if (tuning.max_aux_streams) args.push_back(std::format("--maxAuxStreams={}", *tuning.max_aux_streams));
  if (tuning.max_tactics) args.push_back(std::format("--maxTactics={}", *tuning.max_tactics));
  if (!tuning.route.empty()) args.push_back("--setBuildRoute=" + tuning.route);
  return args;
}

std::string tuning_identity(std::span<const std::string> arguments) {
  if (arguments.empty()) return {};
  std::string identity = "\ntrtexec-research-v1\n";
  for (const std::string& arg : arguments) identity += std::format("{}:{}\n", arg.size(), arg);
  return identity;
}

std::vector<std::string> trtexec_arguments(const TrtexecPaths& paths, std::string_view command_settings,
                                           int cuda_device, std::span<const std::string> tuning) {
  std::vector<std::string> args{"--onnx=" + ansi_safe_path(paths.onnx),
                                "--saveEngine=" + ansi_safe_path(paths.engine)};
  if (cuda_device >= 0) args.push_back(std::format("--device={}", cuda_device));
  for (auto&& word : std::views::split(command_settings, ' ')) {
    if (!word.empty()) args.emplace_back(word.begin(), word.end());
  }
  for (const std::string& arg : tuning) {
    if (const auto equals = arg.find('='); equals != std::string::npos) {
      const auto flag = std::string_view(arg).substr(0, equals + 1);
      std::erase_if(args, [flag](const std::string& old) { return old.starts_with(flag); });
    }
    args.push_back(arg);
  }
  if (!paths.layer_info.empty()) {
    args.emplace_back("--profilingVerbosity=detailed");
    args.push_back("--exportLayerInfo=" + ansi_safe_path(paths.layer_info));
  }
  // Pavage L2 (TensorRT 10.8 et plus) : les suites de couches calculées tuile par tuile dans le cache L2, au
  // niveau le plus fouillé ; la limite de L2 reste celle que TensorRT choisit (-1). Le SPAN FP16 en 1080p
  // fait passer 66 Mo par activation pour 48 Mo de L2 sur une RTX 4070 Ti. Le constructeur garde la tactique
  // la plus rapide qu'il mesure : sans gain, le moteur reste celui d'avant, la construction seule est plus
  // longue.
  if (std::ranges::none_of(
          args, [](const std::string& arg) { return arg.starts_with("--tilingOptimizationLevel="); }))
    args.emplace_back(kTilingOption);
  args.push_back("--timingCacheFile=" + ansi_safe_path(paths.timing_cache));
  return args;
}

std::optional<std::string> trtexec_selected_device(std::string_view line) {
  constexpr std::string_view kKey = "Selected Device:";
  const std::size_t at = line.find(kKey);
  if (at == std::string_view::npos) return std::nullopt;
  std::string_view name = line.substr(at + kKey.size());
  while (!name.empty() && (name.front() == ' ' || name.front() == '\t')) name.remove_prefix(1);
  while (!name.empty() && (name.back() == ' ' || name.back() == '\r' || name.back() == '\t'))
    name.remove_suffix(1);
  if (name.empty()) return std::nullopt;
  return std::string(name);
}

LayerCounts layer_counts(std::string_view json) {
  constexpr std::string_view kKey = "\"LayerType\"";
  LayerCounts counts;
  for (std::size_t at = json.find(kKey); at != std::string_view::npos; at = json.find(kKey, at + 1)) {
    std::size_t value = at + kKey.size();
    while (value < json.size() && (json[value] == ' ' || json[value] == ':' || json[value] == '\n' ||
                                   json[value] == '\t' || json[value] == '\r'))
      ++value;
    ++counts.layers;
    if (json.substr(value).starts_with("\"Reformat\"")) ++counts.reformats;
  }
  return counts;
}

std::filesystem::path pick_trtexec(const std::filesystem::path& beside, std::string_view expected_sha256,
                                   const std::filesystem::path& fallback) {
  std::error_code error;
  if (is_sha256_hex(expected_sha256) && std::filesystem::is_regular_file(beside, error)) {
    if (const auto got = sha256_file(beside); got && *got == expected_sha256) return beside;
  }
  return fallback;
}

}  // namespace kirari::prepare
