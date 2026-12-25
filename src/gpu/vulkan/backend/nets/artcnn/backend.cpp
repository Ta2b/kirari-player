// ArtCNN in the Vulkan backend: its own kernel (nets/artcnn/engine.h) or the graph, the faster one on the
// card (nets/artcnn/race.h). "Building" cuts the frame for the card, checks the kernel on it, and times both
// the first time; the artifact is then that of the graph, or a key that "loading" the kernel reads.
#include "gpu/vulkan/backend/backend.h"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>

#include "core/binary_file.h"
#include "core/fnv1a.h"
#include "gpu/vulkan/backend/net/build.h"
#include "gpu/vulkan/backend/nets/artcnn/engine.h"
#include "gpu/vulkan/backend/nets/artcnn/race.h"
#include "gpu/vulkan/compute/refuse.h"
#include "kirari_vk_backend_spirv.h"
#include "onnx/artcnn_native.h"

namespace kirari::gpu::vk {

std::optional<onnx::ArtcnnNative> VulkanBackend::read_artcnn(const std::filesystem::path& path) {
  // The shipped files take 51 and 190 KB: a larger one is another network, not read for nothing.
  constexpr std::uintmax_t kMaxBytes = std::uintmax_t{1} << 20U;
  const auto bytes = core::read_binary_file(path, kMaxBytes);
  if (!bytes) return std::nullopt;
  auto net = onnx::artcnn_native(*bytes);
  if (!net) return std::nullopt;
  return std::move(*net);
}

std::optional<artcnn::Plan> VulkanBackend::artcnn_plan(const onnx::ArtcnnNative& net,
                                                       const artcnn::Frame& frame) const {
  // Nothing judges the sums in float16 when "Check the kernels" is unticked.
  const bool strict = options_.strict_precision || !options_.tuner.verify;
  return artcnn::plan(static_cast<std::uint32_t>(net.channels), frame, profile_,
                      context_->caps().compute_units, strict);
}

// The loss of the kernel, once it has given the right image on the card; nothing otherwise, with the reason
// in the log.
std::optional<double> VulkanBackend::check_artcnn(const ModelSpec& model, const onnx::ArtcnnNative& net,
                                                  const artcnn::Plan& plan, const artcnn::Frame& frame) {
  const auto check = vk::check_artcnn(*context_, *memory_, *pipelines_, net, plan, frame);
  if (!check || !check->passes()) {
    log(BackendLogLevel::Warn,
        std::format("{}: its kernel {} is set aside, {}", model.id, plan.shader(),
                    check ? std::format("{:.1f} dB against the processor, {:.4f} off at worst", check->db,
                                        check->worst)
                          : check.error().detail));
    return std::nullopt;
  }
  save_pipelines();
  log(BackendLogLevel::Info,
      std::format("{}: kernel {}, {:.1f} dB against the processor, {} × {} groups of {} columns by {} rows",
                  model.id, plan.shader(), check->db, plan.strips, plan.pieces, plan.strip, plan.rows));
  return check->db;
}

std::expected<Artifact, Refusal> VulkanBackend::build_artcnn(const ModelSpec& model, const ShapeSet& shapes,
                                                             Progress& progress,
                                                             const onnx::ArtcnnNative& net) {
  const artcnn::Frame frame{.height = static_cast<std::uint32_t>(shapes.opt.dims[2]),
                            .width = static_cast<std::uint32_t>(shapes.opt.dims[3])};
  const std::optional<artcnn::Plan> plan = artcnn_plan(net, frame);
  if (!plan) {
    log(BackendLogLevel::Info, std::format("{}: its kernel asks more than this device offers", model.id));
    return build_graph(model, shapes, progress);
  }
  const auto request = request_for(model, shapes);
  if (!request) return std::unexpected(request.error());
  const bool checked = options_.tuner.verify;
  const auto by_kernel = [&](double loss_db, bool reused) {
    return Artifact{.cache_key = artcnn_artifact_key(frame, *plan),
                    .path = model.onnx_path,
                    .reused = reused,
                    .reduced = checked ? PrecisionNotice{.layers = onnx::ArtcnnNative::kLayers,
                                                         .loss_measured = true,
                                                         .loss_db = static_cast<float>(loss_db)}
                                       : PrecisionNotice{.half_storage = true}};
  };
  // The race is of this kernel against this graph, on this card and driver.
  const std::string rivals =
      std::format("{:016x}|{}|{:016x}", net::artifact_key(*request, profile_),
                  artcnn_artifact_key(frame, *plan), net::spirv_hash(net::spirv::words(plan->shader())));
  const std::uint64_t race = core::fnv1a(std::as_bytes(std::span(rivals)));
  const std::filesystem::path file = cache_dir_ / "vulkan" / "artcnn-races.txt";
  const auto tell = [&](const ArtcnnTimes& times) {
    log(BackendLogLevel::Info,
        std::format("{} at {}×{} on this card: {:.2f} ms by its kernel, {:.2f} by the graph", model.id,
                    frame.width, frame.height, times.kernel_ms, times.graph_ms));
  };
  const bool fastest = options_.artcnn == ArtcnnBy::Fastest;
  if (const auto times = fastest && !remeasure_ ? read_artcnn_times(file, race) : std::nullopt) {
    tell(*times);
    if (times->kernel_wins()) return by_kernel(times->loss_db, true);
    return build_graph(model, shapes, progress);
  }

  const auto report = [&progress](float fraction, const std::string& stage) {
    if (progress.report) progress.report(fraction, stage);
  };
  double loss_db = 0.0;
  if (checked) {
    report(0.0F, "gate: its kernel");
    const std::optional<double> loss = check_artcnn(model, net, *plan, frame);
    if (!loss) return build_graph(model, shapes, progress);
    loss_db = *loss;
  }
  if (!fastest) return by_kernel(loss_db, false);
  constexpr float kCheckEnds = 0.1F, kGraphEnds = 0.9F;
  Progress most{.report =
                    [&report](float fraction, const std::string& stage) {
                      report(std::lerp(kCheckEnds, kGraphEnds, fraction), stage);
                    },
                .stop = progress.stop};
  auto graph = build_graph(model, shapes, most);
  if (!graph) return graph;
  report(kGraphEnds, "kernels: its kernel and the graph");
  auto times = race_artcnn(by_kernel(loss_db, false), *graph, frame, progress);
  if (!times) {
    if (times.error().code == RefusalCode::Cancelled || context_->lost())
      return std::unexpected(std::move(times.error()));
    log(BackendLogLevel::Warn, std::format("{}: its kernel and the graph not timed ({}), the graph serves",
                                           model.id, times.error().detail));
    return graph;
  }
  times->loss_db = loss_db;
  tell(*times);
  if (auto ok = write_artcnn_times(file, race, *times); !ok) log(BackendLogLevel::Warn, ok.error().detail);
  report(1.0F, "done");
  return times->kernel_wins() ? by_kernel(loss_db, false) : *graph;
}

std::expected<ArtcnnTimes, Refusal> VulkanBackend::race_artcnn(const Artifact& kernel, const Artifact& graph,
                                                               const artcnn::Frame& frame,
                                                               const Progress& progress) {
  // The graph kept in memory only (disk full) is for the player to load, once.
  std::error_code error;
  if (!std::filesystem::exists(graph.path, error))
    return refuse(RefusalCode::CacheIo, "the graph is not on disk");
  auto own = load_artcnn(kernel, frame);
  if (!own) return std::unexpected(std::move(own.error()));
  auto loaded = load(graph);
  if (!loaded) return std::unexpected(std::move(loaded.error()));
  net::NetEngine& net = dynamic_cast<VulkanEngine&>(**loaded).net();
  // What the frames hold changes nothing to the time.
  auto source = Buffer::create(*context_, *memory_, net.input_bytes(0), MemoryUse::Device);
  if (!source) return std::unexpected(std::move(source.error()));
  auto enlarged = Buffer::create(*context_, *memory_, net.output_bytes(0), MemoryUse::Device);
  if (!enlarged) return std::unexpected(std::move(enlarged.error()));
  auto by_kernel = (*own)->record(source->view(), enlarged->view());
  if (!by_kernel) return std::unexpected(std::move(by_kernel.error()));
  const std::array in{source->view()}, out{enlarged->view()};
  auto by_graph = net.recording(in, out);
  if (!by_graph) return std::unexpected(std::move(by_graph.error()));
  return vk::race_artcnn(*context_, **by_kernel, **by_graph, progress.stop);
}

std::expected<std::unique_ptr<ArtcnnEngine>, Refusal> VulkanBackend::load_artcnn(const Artifact& artifact,
                                                                                 const artcnn::Frame& frame) {
  const std::optional<onnx::ArtcnnNative> net = read_artcnn(artifact.path);
  if (!net) return refuse(RefusalCode::GraphInvalid, "ArtCNN: file changed since its build");
  const std::optional<artcnn::Plan> plan = artcnn_plan(*net, frame);
  if (!plan || artcnn_artifact_key(frame, *plan) != artifact.cache_key)
    return refuse(RefusalCode::DeviceMismatch, "ArtCNN: kernel checked on another device");
  auto engine = ArtcnnEngine::create(*context_, *memory_, *pipelines_, *net, *plan, frame);
  if (engine) save_pipelines();
  return engine;
}

}  // namespace kirari::gpu::vk
