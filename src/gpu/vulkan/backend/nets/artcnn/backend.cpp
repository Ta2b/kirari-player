// ArtCNN in the Vulkan backend: its own kernel (nets/artcnn/engine.h) or the graph, the faster one on the
// card (nets/artcnn/race.h). "Building" checks each form of the kernel that the card can run, and times them
// and the graph the first time; the artifact is then that of the graph, or a key that "loading" reads.
#include "gpu/vulkan/backend/backend.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/binary_file.h"
#include "core/fnv1a.h"
#include "gpu/vulkan/backend/net/build.h"
#include "gpu/vulkan/backend/nets/artcnn/engine.h"
#include "gpu/vulkan/backend/nets/artcnn/race.h"
#include "gpu/vulkan/compute/refuse.h"
#include "kirari_vk_backend_spirv.h"
#include "onnx/artcnn_native.h"

namespace kirari::gpu::vk {
namespace {

// Of a build: the checks of the kernel, then the graph, then the race.
constexpr float kChecksEnd = 0.1F, kGraphEnds = 0.9F;

void report(const Progress& progress, float fraction, const std::string& stage) {
  if (progress.report) progress.report(fraction, stage);
}

// What a race is of: these forms, by module and by cut, against this graph, on its card and driver.
std::uint64_t race_key(std::uint64_t graph, std::span<const artcnn::Form> forms, const artcnn::Frame& frame,
                       std::uint32_t compute_units) {
  std::string rivals = std::format("{:016x}", graph);
  for (const artcnn::Form& form : forms) {
    rivals += std::format("|{}", form.key());
    for (const std::string_view module : form.modules())
      rivals += std::format("|{:016x}", net::spirv_hash(net::spirv::words(module)));
    for (const std::uint32_t cut : artcnn::cuts(form, frame, compute_units))
      rivals += std::format(":{}", cut);
  }
  return core::fnv1a(std::as_bytes(std::span(rivals)));
}

}  // namespace

std::optional<onnx::ArtcnnNative> VulkanBackend::read_artcnn(const std::filesystem::path& path) {
  // The shipped files take 51 and 190 KB: a larger one is another network, not read for nothing.
  constexpr std::uintmax_t kMaxBytes = std::uintmax_t{1} << 20U;
  const auto bytes = core::read_binary_file(path, kMaxBytes);
  if (!bytes) return std::nullopt;
  auto net = onnx::artcnn_native(*bytes);
  if (!net) return std::nullopt;
  return std::move(*net);
}

std::vector<artcnn::Form> VulkanBackend::artcnn_forms(const onnx::ArtcnnNative& net,
                                                      const artcnn::Frame& frame) const {
  // Nothing judges the sums in float16 when "Check the kernels" is unticked.
  const bool strict = options_.strict_precision || !options_.tuner.verify;
  return artcnn::forms(static_cast<std::uint32_t>(net.channels), frame, profile_, strict);
}

// The loss of a form of the kernel, once it has given the right image on the card; nothing otherwise, with
// the reason in the log.
std::optional<double> VulkanBackend::check_artcnn(const ModelSpec& model, const onnx::ArtcnnNative& net,
                                                  const artcnn::Form& form, const artcnn::Frame& frame) {
  const auto check = vk::check_artcnn(*context_, *memory_, *pipelines_, net, form, frame);
  if (!check || !check->passes()) {
    log(BackendLogLevel::Warn,
        std::format("{}: its kernel {} is set aside, {}", model.id, form.key(),
                    check ? std::format("{:.1f} dB against the processor, {:.4f} off at worst", check->db,
                                        check->worst)
                          : check.error().detail));
    return std::nullopt;
  }
  save_pipelines();
  log(BackendLogLevel::Info,
      std::format("{}: kernel {}, {:.1f} dB against the processor", model.id, form.key(), check->db));
  return check->db;
}

// The forms that have given the right image on the card, each at all its cuts.
std::expected<std::vector<ArtcnnRunner>, Refusal> VulkanBackend::artcnn_runners(
    const ModelSpec& model, const onnx::ArtcnnNative& net, std::span<const artcnn::Form> forms,
    const artcnn::Frame& frame, const Progress& progress) {
  std::vector<ArtcnnRunner> out;
  for (std::size_t i = 0; i < forms.size(); ++i) {
    std::optional<double> loss_db = 0.0;
    if (options_.tuner.verify) {
      if (progress.stop.stop_requested()) return refuse(RefusalCode::Cancelled, "build stopped");
      report(progress, kChecksEnd * static_cast<float>(i) / static_cast<float>(forms.size()),
             "gate: its kernel");
      loss_db = check_artcnn(model, net, forms[i], frame);
    }
    if (!loss_db) continue;
    for (const std::uint32_t cut : artcnn::cuts(forms[i], frame, profile_.target.compute_units))
      out.push_back({.form = forms[i], .cut = cut, .loss_db = *loss_db});
  }
  return out;
}

std::expected<Artifact, Refusal> VulkanBackend::build_artcnn(const ModelSpec& model, const ShapeSet& shapes,
                                                             Progress& progress,
                                                             const onnx::ArtcnnNative& net) {
  const artcnn::Frame frame{.height = static_cast<std::uint32_t>(shapes.opt.dims[2]),
                            .width = static_cast<std::uint32_t>(shapes.opt.dims[3])};
  const std::vector<artcnn::Form> forms = artcnn_forms(net, frame);
  if (forms.empty()) {
    log(BackendLogLevel::Info, std::format("{}: its kernel asks more than this device offers", model.id));
    return build_graph(model, shapes, progress);
  }
  const auto request = request_for(model, shapes);
  if (!request) return std::unexpected(request.error());
  const bool checked = options_.tuner.verify;
  const auto by_kernel = [&](const ArtcnnTimes& times, bool reused) {
    return Artifact{.cache_key = artcnn_artifact_key({.frame = frame, .cut = times.cut, .form = times.form}),
                    .path = model.onnx_path,
                    .reused = reused,
                    .reduced = checked ? PrecisionNotice{.layers = onnx::ArtcnnNative::kLayers,
                                                         .loss_measured = true,
                                                         .loss_db = static_cast<float>(times.loss_db)}
                                       : PrecisionNotice{.half_storage = true}};
  };
  const std::uint64_t race =
      race_key(net::artifact_key(*request, profile_), forms, frame, profile_.target.compute_units);
  const std::filesystem::path file = cache_dir_ / "vulkan" / "artcnn-races.txt";
  const auto tell = [&](const ArtcnnTimes& times) {
    log(BackendLogLevel::Info,
        std::format("{} at {}×{} on this card: {:.2f} ms by its kernel ({}, cut {}), {:.2f} by the graph",
                    model.id, frame.width, frame.height, times.kernel_ms, times.form, times.cut,
                    times.graph_ms));
  };
  const bool fastest = options_.artcnn == ArtcnnBy::Fastest;
  if (const auto times = fastest && !remeasure_ ? read_artcnn_times(file, race) : std::nullopt) {
    tell(*times);
    if (times->kernel_wins()) return by_kernel(*times, true);
    return build_graph(model, shapes, progress);
  }

  const auto runners = artcnn_runners(model, net, forms, frame, progress);
  if (!runners) return std::unexpected(runners.error());
  if (runners->empty()) return build_graph(model, shapes, progress);

  std::optional<Artifact> graph;
  if (fastest) {
    Progress most{.report =
                      [&progress](float fraction, const std::string& stage) {
                        report(progress, std::lerp(kChecksEnd, kGraphEnds, fraction), stage);
                      },
                  .stop = progress.stop};
    auto built = build_graph(model, shapes, most);
    if (!built) return built;
    graph = std::move(*built);
  }
  report(progress, kGraphEnds, "kernels: its kernel and the graph");
  auto times = race_artcnn(net, *runners, graph ? &*graph : nullptr, frame, progress);
  if (!times) {
    if (!graph || times.error().code == RefusalCode::Cancelled || context_->lost())
      return std::unexpected(std::move(times.error()));
    log(BackendLogLevel::Warn, std::format("{}: its kernel and the graph not timed ({}), the graph serves",
                                           model.id, times.error().detail));
    return *graph;
  }
  tell(*times);
  if (graph)
    if (auto ok = write_artcnn_times(file, race, *times); !ok) log(BackendLogLevel::Warn, ok.error().detail);
  report(progress, 1.0F, "done");
  return !graph || times->kernel_wins() ? by_kernel(*times, false) : *graph;
}

// graph: nothing to time the forms of the kernel only.
std::expected<ArtcnnTimes, Refusal> VulkanBackend::race_artcnn(const onnx::ArtcnnNative& net,
                                                               std::span<const ArtcnnRunner> runners,
                                                               const Artifact* graph,
                                                               const artcnn::Frame& frame,
                                                               const Progress& progress) {
  std::unique_ptr<Engine> loaded;
  net::NetEngine* graph_net = nullptr;
  if (graph != nullptr) {
    // The graph kept in memory only (disk full) is for the player to load, once.
    std::error_code error;
    if (!std::filesystem::exists(graph->path, error))
      return refuse(RefusalCode::CacheIo, "the graph is not on disk");
    auto engine = load(*graph);
    if (!engine) return std::unexpected(std::move(engine.error()));
    loaded = std::move(*engine);
    graph_net = &dynamic_cast<VulkanEngine&>(*loaded).net();
  }
  // What the frames hold changes nothing to the time.
  const VkDeviceSize read = std::max(ArtcnnEngine::source_bytes(frame),
                                     graph_net != nullptr ? graph_net->input_bytes(0) : VkDeviceSize{0});
  auto source = Buffer::create(*context_, *memory_, read, MemoryUse::Device);
  if (!source) return std::unexpected(std::move(source.error()));
  const VkDeviceSize made = std::max(ArtcnnEngine::enlarged_bytes(frame),
                                     graph_net != nullptr ? graph_net->output_bytes(0) : VkDeviceSize{0});
  auto enlarged = Buffer::create(*context_, *memory_, made, MemoryUse::Device);
  if (!enlarged) return std::unexpected(std::move(enlarged.error()));

  // The runners of a form follow one another: they share its engine.
  std::vector<std::unique_ptr<ArtcnnEngine>> engines;
  std::vector<std::unique_ptr<Recording>> by_kernel;
  std::vector<Recording*> all;
  for (std::size_t i = 0; i < runners.size(); ++i) {
    const ArtcnnRunner& runner = runners[i];
    if (i == 0 || !(runner.form == runners[i - 1].form)) {
      auto engine =
          ArtcnnEngine::create(*context_, *memory_, *pipelines_, net, runner.form, frame, runner.cut);
      if (!engine) return std::unexpected(std::move(engine.error()));
      engines.push_back(std::move(*engine));
    }
    engines.back()->set_cut(runner.cut);
    auto recording = engines.back()->record(source->view(), enlarged->view());
    if (!recording) return std::unexpected(std::move(recording.error()));
    by_kernel.push_back(std::move(*recording));
    all.push_back(by_kernel.back().get());
  }
  if (graph_net != nullptr) {
    const std::array in{source->view()}, out{enlarged->view()};
    auto recording = graph_net->recording(in, out);
    if (!recording) return std::unexpected(std::move(recording.error()));
    all.push_back(*recording);
  }
  const auto times = vk::race(*context_, all, progress.stop);
  if (!times) return std::unexpected(times.error());
  const std::size_t best = static_cast<std::size_t>(std::distance(
      times->begin(),
      std::min_element(times->begin(), times->begin() + static_cast<std::ptrdiff_t>(runners.size()))));
  return ArtcnnTimes{.form = runners[best].form.key(),
                     .cut = runners[best].cut,
                     .kernel_ms = (*times)[best],
                     .graph_ms = graph != nullptr ? times->back() : 0.0,
                     .loss_db = runners[best].loss_db};
}

std::expected<std::unique_ptr<Engine>, Refusal> VulkanBackend::load_artcnn(const Artifact& artifact,
                                                                           const ArtcnnKey& key) {
  const std::optional<onnx::ArtcnnNative> net = read_artcnn(artifact.path);
  if (!net) return refuse(RefusalCode::GraphInvalid, "ArtCNN: file changed since its build");
  const std::vector<artcnn::Form> forms = artcnn_forms(*net, key.frame);
  const auto form = std::ranges::find(forms, key.form, &artcnn::Form::key);
  if (form == forms.end() ||
      !std::ranges::contains(artcnn::cuts(*form, key.frame, profile_.target.compute_units), key.cut))
    return refuse(RefusalCode::DeviceMismatch, "ArtCNN: kernel checked on another device");
  auto engine = ArtcnnEngine::create(*context_, *memory_, *pipelines_, *net, *form, key.frame, key.cut);
  if (!engine) return std::unexpected(std::move(engine.error()));
  save_pipelines();
  return std::move(*engine);
}

}  // namespace kirari::gpu::vk
