#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <deque>
#include <fstream>
#include <iterator>
#include <limits>
#include <mutex>
#include <ncnn/command.h>
#include <ncnn/gpu.h>
#include <ncnn/net.h>
#include <ncnn/pipeline.h>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gpu/vulkan/backend/shared_models/rife_ncnn_runtime.h"

namespace kirari::gpu::vk::rife_ncnn {
namespace {

namespace fs = std::filesystem;
using Status = std::expected<void, Refusal>;
using kernels::FusedDims;
constexpr FusedDims kRgb{3, kHeight, kWidth};
constexpr FusedDims kEncoding{4, kHeight, kWidth};
constexpr std::uint64_t kWaitNs = 10'000'000'000ULL;
constexpr std::size_t kMaxPending = 3;
constexpr std::uint32_t kDensePlane = kHeight * kWidth;
static_assert(kernels::rife_fused_size_valid(kPlan, kHeight, kWidth));

[[noreturn]] void reject(RefusalCode code, std::string message) {
  throw Refusal{code, "RIFE 4.25 NCNN : " + std::move(message)};
}

void require(bool ok, RefusalCode code, const char* message) {
  if (!ok) reject(code, message);
}

void die_on_vk_error(VkResult result, const char* call) {
  if (result == VK_SUCCESS) return;
  auto code = RefusalCode::VulkanCallFailed;
  if (result == VK_ERROR_DEVICE_LOST) code = RefusalCode::DeviceLost;
  if (result == VK_ERROR_OUT_OF_HOST_MEMORY || result == VK_ERROR_OUT_OF_DEVICE_MEMORY)
    code = RefusalCode::GpuMemoryExhausted;
  reject(code, std::string(call) + " (VkResult " + std::to_string(static_cast<int>(result)) + ")");
}

// Certaines couches demandent une soumission implicite en cas de repli CPU ou de lot trop grand.
// La fonction de soumission de NCNN est chargée par GIPA. Ce garde empêche toute telle demande
// d'atteindre la file avant que le moteur ait fini et accepté l'enregistrement.
thread_local bool* forbidden_submit = nullptr;
std::atomic<PFN_vkGetInstanceProcAddr> render_get_proc = nullptr;
std::atomic<PFN_vkQueueSubmit> render_submit = nullptr;

VKAPI_ATTR VkResult VKAPI_CALL submit_guarded(VkQueue queue, std::uint32_t count, const VkSubmitInfo* submit,
                                              VkFence fence) {
  if (forbidden_submit) {
    *forbidden_submit = true;
    return VK_ERROR_FEATURE_NOT_PRESENT;
  }
  return render_submit.load(std::memory_order_acquire)(queue, count, submit, fence);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL ncnn_get_proc(VkInstance instance, const char* name) {
  const auto original = render_get_proc.load(std::memory_order_acquire)(instance, name);
  if (original && std::strcmp(name, "vkQueueSubmit") == 0)
    return reinterpret_cast<PFN_vkVoidFunction>(&submit_guarded);
  return original;
}

struct RecordingOnly {
  explicit RecordingOnly(bool& attempted) : previous(std::exchange(forbidden_submit, &attempted)) {}
  ~RecordingOnly() { forbidden_submit = previous; }
  bool* previous;
};

struct Adoption {
  std::mutex mutex;
  std::size_t leases = 0;
  ncnn::BorrowedVulkanContext context{};
  const ncnn::VulkanDevice* device = nullptr;
  VkPhysicalDeviceLimits limits{};
};

Adoption adoption;

class Lease {
 public:
  ~Lease() {
    if (!device) return;
    const std::scoped_lock lock(adoption.mutex);
    if (--adoption.leases == 0) {
      ncnn::destroy_gpu_instance();
      adoption.device = nullptr;
      adoption.context = {};
      render_submit.store(nullptr, std::memory_order_release);
      render_get_proc.store(nullptr, std::memory_order_release);
    }
  }
  Lease() = default;
  Lease(const Lease&) = delete;
  Lease& operator=(const Lease&) = delete;

  const ncnn::VulkanDevice* device = nullptr;
  VkPhysicalDeviceLimits limits{};
};

std::unique_ptr<Lease> acquire(const GpuDevice& render) {
  require(render.api == GpuApi::Vulkan && render.vulkan.has_value(), RefusalCode::FormatUnsupported,
          "appareil de rendu Vulkan absent");
  const auto& vk = *render.vulkan;
  require(vk.instance && vk.physical_device && vk.device && vk.get_instance_proc_addr,
          RefusalCode::FormatUnsupported, "description du VkDevice emprunté incomplète");
  require(vk.api_version >= VK_MAKE_VERSION(1, 2, 0), RefusalCode::FormatUnsupported,
          "Vulkan 1.2 requis pour emprunter la file");
  require(static_cast<bool>(vk.lock_queue) == static_cast<bool>(vk.unlock_queue),
          RefusalCode::FormatUnsupported, "verrou de file Vulkan incomplet");
  const auto instance = static_cast<VkInstance>(vk.instance);
  const auto device = static_cast<VkDevice>(vk.device);
  const auto physical = static_cast<VkPhysicalDevice>(vk.physical_device);
  const auto get = reinterpret_cast<PFN_vkGetInstanceProcAddr>(vk.get_instance_proc_addr);
  const auto get_device = reinterpret_cast<PFN_vkGetDeviceProcAddr>(get(instance, "vkGetDeviceProcAddr"));
  const auto get_props =
      reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(get(instance, "vkGetPhysicalDeviceProperties"));
  const auto submit = reinterpret_cast<PFN_vkQueueSubmit>(get(instance, "vkQueueSubmit"));
  require(get_device && get_props && submit, RefusalCode::FormatUnsupported, "chargeur Vulkan incomplet");
  const auto get_queue = reinterpret_cast<PFN_vkGetDeviceQueue>(get_device(device, "vkGetDeviceQueue"));
  require(get_queue != nullptr, RefusalCode::FormatUnsupported, "vkGetDeviceQueue absent");
  // La description du lecteur publie sa file via compute. VkContext a déjà validé ce choix,
  // et NCNN vérifie à nouveau la famille, l'indice et le handle pendant l'adoption.
  VkQueue queue = VK_NULL_HANDLE;
  get_queue(device, vk.compute.family, vk.compute.index, &queue);
  require(queue != VK_NULL_HANDLE, RefusalCode::FormatUnsupported, "file Vulkan non créée");

  auto lease = std::make_unique<Lease>();
  const std::scoped_lock lock(adoption.mutex);
  if (adoption.leases != 0) {
    const auto& previous = adoption.context;
    require(previous.device == device && previous.instance == instance &&
                previous.physical_device == physical && previous.queue == queue &&
                previous.queue_family == vk.compute.family && previous.queue_index == vk.compute.index &&
                previous.queue_context == vk.queue_context && previous.lock_queue == vk.lock_queue &&
                previous.unlock_queue == vk.unlock_queue &&
                get == render_get_proc.load(std::memory_order_acquire),
            RefusalCode::FormatUnsupported, "un autre contexte Vulkan est encore emprunté par NCNN");
  } else {
    VkPhysicalDeviceProperties properties{};
    get_props(physical, &properties);
    constexpr std::uint64_t largest = std::uint64_t{28} * kDensePlane * sizeof(float);
    require(properties.limits.maxStorageBufferRange >= largest, RefusalCode::FormatUnsupported,
            "portée Vulkan insuffisante pour X4");
    const ncnn::BorrowedVulkanContext context{.get_instance_proc_addr = ncnn_get_proc,
                                              .instance = instance,
                                              .physical_device = physical,
                                              .device = device,
                                              .queue = queue,
                                              .api_version = vk.api_version,
                                              .queue_family = vk.compute.family,
                                              .queue_index = vk.compute.index,
                                              .storage_buffer_16_bit_access = VK_TRUE,
                                              .uniform_and_storage_buffer_16_bit_access = VK_FALSE,
                                              .shader_float16 = VK_FALSE,
                                              .queue_context = vk.queue_context,
                                              .lock_queue = vk.lock_queue,
                                              .unlock_queue = vk.unlock_queue};
    render_get_proc.store(get, std::memory_order_release);
    render_submit.store(submit, std::memory_order_release);
    if (ncnn::adopt_gpu_instance(context) != 0) {
      render_submit.store(nullptr, std::memory_order_release);
      render_get_proc.store(nullptr, std::memory_order_release);
      reject(RefusalCode::FormatUnsupported, "adoption du VkDevice refusée par NCNN");
    }
    auto* handle = ncnn::get_gpu_device(0);
    if (!handle || !handle->is_valid() || handle->vkdevice() != device) {
      ncnn::destroy_gpu_instance();
      render_submit.store(nullptr, std::memory_order_release);
      render_get_proc.store(nullptr, std::memory_order_release);
      reject(RefusalCode::FormatUnsupported, "NCNN n'utilise pas le VkDevice du lecteur");
    }
    adoption.context = context;
    adoption.device = handle;
    adoption.limits = properties.limits;
  }
  ++adoption.leases;
  lease->device = adoption.device;
  lease->limits = adoption.limits;
  return lease;
}

bool matches(const ncnn::VkMat& mat, const FusedDims& shape, std::size_t scalar_bytes) {
  return !mat.empty() && mat.n == 1 && mat.dims == 3 && mat.w == shape.width && mat.h == shape.height &&
         (mat.elempack == 1 || mat.elempack == 4) && mat.c * mat.elempack == shape.channels &&
         mat.elemsize == scalar_bytes * static_cast<std::size_t>(mat.elempack) &&
         mat.cstep >= static_cast<std::size_t>(shape.width) * static_cast<std::size_t>(shape.height) &&
         mat.cstep <= std::numeric_limits<std::uint32_t>::max() / static_cast<unsigned>(mat.c);
}

std::uint32_t stride(const ncnn::VkMat& mat) {
  return static_cast<std::uint32_t>(mat.cstep);
}

ncnn::VkMat allocate(const FusedDims& view, ncnn::VkAllocator& allocator) {
  ncnn::VkMat buffer(view.width, view.height, view.channels, sizeof(float), 1, &allocator);
  require(matches(buffer, view, sizeof(float)), RefusalCode::GpuMemoryExhausted,
          "allocation d'un intermédiaire FP32 refusée");
  return buffer;
}

ncnn::VkMat external(const Tensor& tensor, int channels, ncnn::VkBufferMemory& view,
                     const VkPhysicalDeviceLimits& limits) {
  const auto bytes = dense_tensor_bytes(TensorType::F16, tensor.shape);
  require(bytes <= limits.maxStorageBufferRange && limits.minStorageBufferOffsetAlignment > 0 &&
              tensor.offset % limits.minStorageBufferOffsetAlignment == 0 &&
              tensor.offset <= std::numeric_limits<std::size_t>::max() - bytes,
          RefusalCode::InputMismatch, "décalage ou portée Vulkan d'un tenseur FP16 invalide");
  view = {};
  view.buffer = reinterpret_cast<VkBuffer>(tensor.handle);
  view.offset = static_cast<std::size_t>(tensor.offset);
  view.capacity = static_cast<std::size_t>(bytes);
  view.stage_flags = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
  ncnn::VkMat mat(kWidth, kHeight, channels, &view, sizeof(std::uint16_t), 1, nullptr);
  require(mat.cstep == kDensePlane && mat.buffer_capacity() == bytes, RefusalCode::InputMismatch,
          "présentation NCNN du tampon FP16 non dense");
  return mat;
}

class Shader {
 public:
  Shader(const ncnn::VulkanDevice* gpu, const fs::path& path, int bindings, int specs, int push, int x = 32,
         int y = 8)
      : device_(gpu), block_x_(x), block_y_(y) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto size = file.tellg();
    require(size >= 20 && size <= 4 * 1024 * 1024 && size % 4 == 0, RefusalCode::FormatUnsupported,
            "taille SPIR-V incorrecte");
    words_.resize(static_cast<std::size_t>(size) / sizeof(words_[0]));
    file.seekg(0);
    ncnn::ShaderInfo info{};
    require(static_cast<bool>(file.read(reinterpret_cast<char*>(words_.data()), size)) &&
                words_.front() == 0x07230203 &&
                ncnn::resolve_shader_info(words_.data(), words_.size() * sizeof(words_[0]), info) == 0 &&
                info.binding_count == bindings && info.specialization_count == specs &&
                info.push_constant_count == push &&
                std::all_of(info.binding_types, info.binding_types + bindings,
                            [](int kind) { return kind == 1; }),
            RefusalCode::FormatUnsupported, "interface SPIR-V incorrecte");
  }

  const ncnn::Pipeline* prepare(const std::vector<std::uint32_t>& specs) {
    const auto found = std::ranges::find(pipelines_, specs, &Specialization::words);
    if (found != pipelines_.end()) return found->pipeline.get();
    auto pipeline = std::make_unique<ncnn::Pipeline>(device_);
    pipeline->set_local_size_xyz(block_x_, block_y_, 1);
    std::vector<ncnn::vk_specialization_type> constants(specs.size());
    for (std::size_t i = 0; i < specs.size(); ++i) constants[i].u32 = specs[i];
    require(pipeline->create(words_.data(), words_.size() * sizeof(words_[0]), constants) == 0,
            RefusalCode::VulkanCallFailed, "création du pipeline Slang refusée");
    pipelines_.push_back({specs, std::move(pipeline)});
    return pipelines_.back().pipeline.get();
  }

  void record(ncnn::VkCompute& cmd, const std::vector<ncnn::VkMat>& bindings, FusedDims grid,
              const std::vector<std::uint32_t>& specs, std::span<const std::uint32_t> push = {}) {
    const auto* pipeline = prepare(specs);
    std::vector<ncnn::vk_constant_type> constants(push.size());
    for (std::size_t i = 0; i < push.size(); ++i) constants[i].u32 = push[i];
    ncnn::VkMat launch;
    launch.w = grid.width;
    launch.h = grid.height;
    launch.c = grid.channels;
    const auto before = cmd.pending_dispatch_total();
    cmd.record_pipeline(pipeline, bindings, constants, launch);
    require(cmd.pending_dispatch_total() > before, RefusalCode::VulkanCallFailed, "dispatch Slang absent");
  }

 private:
  struct Specialization {
    std::vector<std::uint32_t> words;
    std::unique_ptr<ncnn::Pipeline> pipeline;
  };
  const ncnn::VulkanDevice* device_;
  int block_x_;
  int block_y_;
  std::vector<std::uint32_t> words_;
  std::vector<Specialization> pipelines_;
};

void audit(const ncnn::Net& net, const ncnn::VulkanDevice* device) {
  require(net.opt.use_vulkan_compute && net.vulkan_device() == device && net.input_names().size() == 1 &&
              net.output_names().size() == 1 && std::string_view(net.input_names()[0]) == "in0" &&
              std::string_view(net.output_names()[0]) == "out0",
          RefusalCode::FormatUnsupported, "port NCNN Vulkan incorrect");
  for (const auto* layer : net.layers()) {
    require(layer && (layer->type == "Input" ||
                      (layer->support_vulkan && layer->vkdev == device && (layer->featmask & (1 << 4)) == 0)),
            RefusalCode::FormatUnsupported, "couche NCNN sans chemin Vulkan");
  }
}

std::unique_ptr<ncnn::Net> load_net(const ncnn::VulkanDevice* device, const fs::path& path,
                                    ncnn::VkAllocator& blob, ncnn::VkAllocator& staging) {
  auto net = std::make_unique<ncnn::Net>();
  auto& opt = net->opt;
  opt.num_threads = 1;
  opt.use_vulkan_compute = true;
  opt.use_packing_layout = false;
  opt.use_fp16_storage = opt.use_fp16_packed = opt.use_fp16_arithmetic = opt.use_fp16_uniform = false;
  opt.use_bf16_storage = opt.use_bf16_packed = false;
  opt.use_int8_inference = opt.use_int8_storage = opt.use_int8_packed = opt.use_int8_arithmetic =
      opt.use_int8_uniform = false;
  opt.blob_vkallocator = opt.workspace_vkallocator = &blob;
  opt.staging_vkallocator = &staging;
  net->set_vulkan_device(device);
  require(net->load_param((path / "model.param").c_str()) == 0, RefusalCode::FormatUnsupported,
          "chargement des paramètres NCNN refusé");
  audit(*net, device);
  require(net->load_model((path / "model.bin").c_str()) == 0, RefusalCode::FormatUnsupported,
          "chargement des poids NCNN refusé");
  audit(*net, device);
  return net;
}

ncnn::VkMat infer(const ncnn::Net& net, const ncnn::VkMat& input, FusedDims shape, ncnn::VkCompute& cmd) {
  auto extractor = net.create_extractor();
  require(extractor.input("in0", input) == 0, RefusalCode::InputMismatch, "entrée NCNN refusée");
  ncnn::VkMat result;
  const int status = extractor.extract("out0", result, cmd);
  if (forbidden_submit && *forbidden_submit)
    reject(RefusalCode::FormatUnsupported, "soumission implicite NCNN refusée");
  require(status == 0 && matches(result, shape, sizeof(float)), RefusalCode::VulkanCallFailed,
          "sortie NCNN invalide");
  return result;
}

struct Work {
  explicit Work(const ncnn::VulkanDevice* device) : cmd(device) {}
  std::array<ncnn::VkBufferMemory, 3> borrowed{};
  std::array<ncnn::VkMat, 2> images;
  std::array<ncnn::VkMat, 2> encoded;
  std::array<ncnn::VkMat, 5> x;
  std::array<ncnn::VkMat, 5> y;
  ncnn::VkCompute cmd;  // attend la fence avant la destruction des vues et des intermédiaires
};

class MotionDevice final : public Device {
 public:
  MotionDevice(std::unique_ptr<Lease> lease, const fs::path& package)
      : lease_(std::move(lease)),
        blob_(lease_->device),
        staging_(lease_->device),
        cast_(lease_->device, package / "shaders/pair_rgb_to_f32.spv", 2, 5, 0),
        entry_(lease_->device, package / "shaders/rife_entry_ncnn_f32.spv", 4, 9, 0),
        glue_(lease_->device, package / "shaders/glue-1-storage.spv", 8, 0, 22, 8, 8),
        finish_(lease_->device, package / "shaders/finish-motion-x32-y32.spv", 4, 0, 9) {
    // Ce pipeline peut demander une longue compilation pilote à froid. Le chargement du moteur
    // la termine avant d'ouvrir la lecture. Les quatre blocs partagent la même spécialisation vide.
    glue_.prepare({});
    for (const auto* name : {"Reshape", "Crop", "Padding"}) {
      const std::unique_ptr<ncnn::Layer> layer(ncnn::create_layer_vulkan(name));
      require(layer && layer->support_vulkan, RefusalCode::FormatUnsupported,
              "couverture interne du SDK NCNN incomplète");
    }
    nets_[0] = load_net(lease_->device, package / "encode", blob_, staging_);
    for (std::size_t k = 0; k < kPlan.reduce.size(); ++k)
      nets_[k + 1] = load_net(lease_->device, package / ("bloc" + std::to_string(k)), blob_, staging_);
  }

  Status submit(const Tensor& pair, const std::array<Tensor, 2>& outputs, Reuse reuse, Point ready,
                Point done) override {
    try {
      retire();
      auto work = std::make_unique<Work>(lease_->device);
      bool attempted = false;
      {
        const RecordingOnly guard(attempted);
        record(*work, pair, outputs, reuse);
      }
      require(!attempted, RefusalCode::FormatUnsupported, "soumission implicite NCNN refusée");
      const ncnn::VkComputeTimelinePoint wait{reinterpret_cast<VkSemaphore>(ready.semaphore), ready.value};
      const ncnn::VkComputeTimelinePoint signal{reinterpret_cast<VkSemaphore>(done.semaphore), done.value};
      // La place et toutes les références sont acquises avant l'unique soumission.
      pending_.push_back(std::move(work));
      auto& issued = *pending_.back();
      const auto result = issued.cmd.submit_async(ready.semaphore && ready.value ? &wait : nullptr, signal);
      if (result != VK_SUCCESS) {
        pending_.pop_back();
        die_on_vk_error(result, "VkCompute::submit_async");
      }
      encoded_ = issued.encoded;
      last_pair_ = pair;
      return {};
    } catch (const Refusal& failure) {
      invalidate();
      return std::unexpected(failure);
    } catch (const std::bad_alloc&) {
      invalidate();
      return std::unexpected(Refusal{RefusalCode::GpuMemoryExhausted, "RIFE 4.25 NCNN : allocation refusée"});
    }
  }

  void invalidate() override {
    encoded_ = {};
    last_pair_ = {};
  }

 private:
  void retire() {
    while (!pending_.empty()) {
      auto status = pending_.front()->cmd.wait_async(0);
      if (status == VK_TIMEOUT && pending_.size() < kMaxPending) return;
      if (status == VK_TIMEOUT) status = pending_.front()->cmd.wait_async(kWaitNs);
      die_on_vk_error(status, "VkCompute::wait_async");
      pending_.pop_front();
    }
  }

  void record(Work& work, const Tensor& input, const std::array<Tensor, 2>& outputs, Reuse reuse) {
    const auto pair = external(input, 11, work.borrowed[0], lease_->limits);
    const auto flow = external(outputs[0], 4, work.borrowed[1], lease_->limits);
    const auto mask = external(outputs[1], 1, work.borrowed[2], lease_->limits);
    const bool ready = !encoded_[0].empty() && !encoded_[1].empty();
    const bool follows = ready && reuse == Reuse::Follows;
    const bool times = ready && reuse == Reuse::Times && input.handle == last_pair_.handle &&
                       input.offset == last_pair_.offset;
    if (times) work.encoded = encoded_;
    if (follows) work.encoded[0] = encoded_[1];
    for (std::size_t i = 0; i < work.encoded.size(); ++i) {
      if (!work.encoded[i].empty()) continue;
      auto& image = work.images[i];
      image = allocate(kRgb, blob_);
      cast_.record(work.cmd, {pair, image}, kRgb,
                   {kWidth, kHeight, stride(pair), static_cast<std::uint32_t>(3 * i), stride(image)});
      work.encoded[i] = infer(*nets_[0], image, kEncoding, work.cmd);
    }
    const auto& a = work.encoded[0];
    const auto& b = work.encoded[1];
    require(a.elempack == b.elempack, RefusalCode::InputMismatch, "encodages de la paire incompatibles");
    const auto pack_a = static_cast<std::uint32_t>(a.elempack);
    const auto pack_b = static_cast<std::uint32_t>(b.elempack);
    for (int k = 0; k < kPlan.blocks; ++k) {
      const auto index = static_cast<std::size_t>(k);
      const auto shape = kernels::rife_fused_x(kPlan, k, kHeight, kWidth);
      auto& x = work.x[index];
      x = allocate(shape, blob_);
      const FusedDims dispatch{1, shape.height, shape.width};
      if (k == 0) {
        entry_.record(work.cmd, {pair, a, b, x}, dispatch,
                      {kWidth, kHeight, 8, stride(pair), stride(a), stride(b), stride(x), pack_a, pack_b});
      } else {
        std::vector<ncnn::VkMat> bindings{pair, a, b};
        std::array<std::uint32_t, 22> fields{kWidth,
                                             kHeight,
                                             static_cast<std::uint32_t>(kPlan.reduce[index]),
                                             static_cast<std::uint32_t>(k),
                                             stride(pair),
                                             stride(a),
                                             stride(b),
                                             stride(x),
                                             pack_a == 4 ? 4U : 0U,
                                             0};
        for (std::size_t i = 0; i < 4; ++i) {
          // Les descripteurs inactifs doivent rester valides.
          const auto& source = work.y[i < index ? i : 0];
          bindings.push_back(source);
          fields[10 + i] = static_cast<std::uint32_t>(kPlan.reduce[i]);
          fields[14 + i] = source.elempack == 4 ? 4U : 0U;
          fields[18 + i] = stride(source);
        }
        bindings.push_back(x);
        glue_.record(work.cmd, bindings, dispatch, {}, fields);
      }
      work.y[index] = infer(*nets_[index + 1], x, kernels::rife_fused_y(kPlan, k, kHeight, kWidth), work.cmd);
    }
    const auto& last_x = work.x.back();
    const auto& last_y = work.y.back();
    const std::array<std::uint32_t, 9> fields{kWidth,
                                              kHeight,
                                              stride(last_x),
                                              stride(last_y),
                                              stride(flow),
                                              0,
                                              0,
                                              1,
                                              static_cast<std::uint32_t>(last_y.elempack)};
    finish_.record(work.cmd, {last_x, last_y, flow, mask}, {1, kHeight, kWidth}, {}, fields);
  }

  std::unique_ptr<Lease> lease_;
  ncnn::VkBlobAllocator blob_;
  ncnn::VkStagingAllocator staging_;
  std::array<std::unique_ptr<ncnn::Net>, 6> nets_;
  Shader cast_, entry_, glue_, finish_;
  std::array<ncnn::VkMat, 2> encoded_;
  Tensor last_pair_{};
  std::deque<std::unique_ptr<Work>> pending_;
};

}  // namespace

std::expected<std::unique_ptr<Device>, Refusal> open(const fs::path& package, const GpuDevice& render) {
  try {
    return std::make_unique<MotionDevice>(acquire(render), package);
  } catch (const Refusal& failure) {
    return std::unexpected(failure);
  } catch (const std::bad_alloc&) {
    return std::unexpected(Refusal{RefusalCode::GpuMemoryExhausted, "RIFE 4.25 NCNN : allocation refusée"});
  }
}

}  // namespace kirari::gpu::vk::rife_ncnn
