// MNN 3.6.2 Buffer : audit, service descriptif et diagnostic de l'entrée (Linux).
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <dlfcn.h>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <MNN/Interpreter.hpp>
#include <MNN/Tensor.hpp>
#define MNN_VULKAN
#include <MNN/MNNSharedContext.h>

namespace {
void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

int integer(const char* text, int lower, int upper) {
  std::size_t used{};
  const auto value = std::stoll(text, &used, 0);
  require(text[used] == '\0' && value >= lower && value <= upper, "entier hors contrat");
  return static_cast<int>(value);
}

std::size_t elements(const std::vector<int>& shape) {
  std::uint64_t result = 1;
  for (auto value : shape) {
    require(value > 0 && value <= 4096, "shape hors contrat");
    result *= static_cast<unsigned>(value);
    require(result <= 64ULL * 1024 * 1024, "tenseur trop grand");
  }
  return static_cast<std::size_t>(result);
}

float lift(std::uint16_t value) {
  const int exponent = (value >> 10) & 31;
  const int fraction = value & 1023;
  require(exponent != 31, "entrée FP16 non finie");
  const auto magnitude = exponent ? std::ldexp(static_cast<float>(1024 + fraction), exponent - 25)
                                  : std::ldexp(static_cast<float>(fraction), -24);
  return value & 0x8000 ? -magnitude : magnitude;
}

std::string json_string(std::string_view text) {
  std::string result = "\"";
  for (char ch : text) {
    if (ch == '"' || ch == '\\') result += '\\';
    require(static_cast<unsigned char>(ch) >= 0x20, "nom device non imprimable");
    result += ch;
  }
  return result + '"';
}

struct CloseFile {
  void operator()(std::FILE* file) const noexcept { (void)std::fclose(file); }
};

class VulkanOwner {
public:
  VulkanOwner() = default;
  VulkanOwner(const VulkanOwner&) = delete;
  VulkanOwner& operator=(const VulkanOwner&) = delete;
  ~VulkanOwner() {
    if (context.pDevice) {
      if (wait_idle_) (void)wait_idle_(context.pDevice);
      if (destroy_device_) destroy_device_(context.pDevice, nullptr);
    }
    if (context.pInstance && destroy_instance_) destroy_instance_(context.pInstance, nullptr);
    if (loader_) dlclose(loader_);
  }

  void init(int index, std::uint32_t vendor, const std::string& exact_name) {
    // Résolution explicite par handle, sans collision avec les variables de fonction
    // du wrapper Vulkan interne de MNN.
    loader_ = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    require(loader_ != nullptr, "loader Vulkan indisponible");
    get_instance_proc_ = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(loader_, "vkGetInstanceProcAddr"));
    require(get_instance_proc_ != nullptr, "vkGetInstanceProcAddr indisponible");
    auto create_instance = instance_proc<PFN_vkCreateInstance>("vkCreateInstance");
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "Kirari MNN audit";
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo instance_info{};
    instance_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instance_info.pApplicationInfo = &app;
    require(create_instance(&instance_info, nullptr, &context.pInstance) == VK_SUCCESS,
            "création instance Vulkan refusée");
    destroy_instance_ = instance_proc<PFN_vkDestroyInstance>("vkDestroyInstance");
    const auto enumerate = instance_proc<PFN_vkEnumeratePhysicalDevices>("vkEnumeratePhysicalDevices");
    const auto properties_fn = instance_proc<PFN_vkGetPhysicalDeviceProperties>("vkGetPhysicalDeviceProperties");
    const auto features_fn = instance_proc<PFN_vkGetPhysicalDeviceFeatures>("vkGetPhysicalDeviceFeatures");
    const auto queue_fn = instance_proc<PFN_vkGetPhysicalDeviceQueueFamilyProperties>("vkGetPhysicalDeviceQueueFamilyProperties");
    const auto create_device = instance_proc<PFN_vkCreateDevice>("vkCreateDevice");
    get_device_proc_ = instance_proc<PFN_vkGetDeviceProcAddr>("vkGetDeviceProcAddr");

    std::uint32_t count{};
    require(enumerate(context.pInstance, &count, nullptr) == VK_SUCCESS && count && count <= 128,
            "aucun device Vulkan");
    std::vector<VkPhysicalDevice> devices(count);
    require(enumerate(context.pInstance, &count, devices.data()) == VK_SUCCESS &&
            static_cast<std::uint32_t>(index) < count, "index GPU indisponible");
    context.pPhysicalDevice = devices[static_cast<std::size_t>(index)];
    properties_fn(context.pPhysicalDevice, &properties);
    require(properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
            properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,
            "dispositif CPU ou virtuel interdit");
    require(properties.vendorID == vendor && exact_name == properties.deviceName,
            "identité Vulkan différente");
    require(properties.apiVersion >= VK_API_VERSION_1_1, "Vulkan 1.1 requis");

    queue_fn(context.pPhysicalDevice, &count, nullptr);
    require(count && count <= 128, "familles de files indisponibles");
    std::vector<VkQueueFamilyProperties> queues(count);
    queue_fn(context.pPhysicalDevice, &count, queues.data());
    std::uint32_t family = count;
    for (std::uint32_t i = 0; i < count; ++i) {
      if (queues[i].queueCount && (queues[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
        family = i;
        break;
      }
    }
    require(family < count, "aucune file compute");
    context.iQueueFamilyIndex = family;
    VkPhysicalDeviceFeatures supported{};
    features_fn(context.pPhysicalDevice, &supported);
    require(supported.shaderStorageImageWriteWithoutFormat, "feature Vulkan requise par MNN absente");
    VkPhysicalDeviceFeatures enabled{};
    enabled.shaderStorageImageWriteWithoutFormat = VK_TRUE;
    // Ni FP16 ni cooperative matrix activés ; Precision_High MNN doit rester FP32.
    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queue_info{};
    queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_info.queueFamilyIndex = family;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &priority;
    VkDeviceCreateInfo device_info{};
    device_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;
    device_info.pEnabledFeatures = &enabled;
    require(create_device(context.pPhysicalDevice, &device_info, nullptr, &context.pDevice) == VK_SUCCESS,
            "création VkDevice refusée");
    destroy_device_ = device_proc<PFN_vkDestroyDevice>("vkDestroyDevice");
    wait_idle_ = device_proc<PFN_vkDeviceWaitIdle>("vkDeviceWaitIdle");
    const auto get_queue = device_proc<PFN_vkGetDeviceQueue>("vkGetDeviceQueue");
    get_queue(context.pDevice, family, 0, &context.pQueue);
    require(context.pQueue != VK_NULL_HANDLE, "file Vulkan nulle");
  }

  void wait() const {
    require(wait_idle_ && wait_idle_(context.pDevice) == VK_SUCCESS, "attente Vulkan échouée");
  }
  template <typename T> T proc(const char* name) const { return device_proc<T>(name); }
  VkPhysicalDeviceMemoryProperties memory_properties() const {
    VkPhysicalDeviceMemoryProperties result{};
    instance_proc<PFN_vkGetPhysicalDeviceMemoryProperties>("vkGetPhysicalDeviceMemoryProperties")(
        context.pPhysicalDevice, &result);
    return result;
  }
  MNNVulkanContext context{};
  VkPhysicalDeviceProperties properties{};

private:
  template <typename T> T instance_proc(const char* name) const {
    const auto fn = reinterpret_cast<T>(get_instance_proc_(context.pInstance, name));
    require(fn != nullptr, "fonction Vulkan instance indisponible");
    return fn;
  }
  template <typename T> T device_proc(const char* name) const {
    const auto fn = reinterpret_cast<T>(get_device_proc_(context.pDevice, name));
    require(fn != nullptr, "fonction Vulkan device indisponible");
    return fn;
  }
  void* loader_{};
  PFN_vkGetInstanceProcAddr get_instance_proc_{};
  PFN_vkGetDeviceProcAddr get_device_proc_{};
  PFN_vkDestroyInstance destroy_instance_{};
  PFN_vkDestroyDevice destroy_device_{};
  PFN_vkDeviceWaitIdle wait_idle_{};
};

MNNVulkanTensorContent check_buffer(const MNN::Tensor* tensor, std::size_t logical, bool audited) {
  require(tensor && tensor->deviceId() != 0, "tenseur MNN device nul");
  const auto type = tensor->getType();
  require(type.code == halide_type_float && type.bits == 32 && type.lanes == 1, "ABI tensor non FP32");
  MNNVulkanTensorContent content{};
  require(tensor->getDeviceInfo(&content, MNN_FORWARD_VULKAN), "endpoint non Vulkan");
  require(content.buffer != VK_NULL_HANDLE, "VkBuffer nul");
  // Le champ realType n'est renseigné que par le build d'audit. Le build timing
  // upstream utilise la preuve de la jumelle auditée, et confirme taille/types.
  if (audited)
    require(content.realType.code == halide_type_float && content.realType.bits == 32 &&
            content.realType.lanes == 1, "stockage Vulkan non FP32 attesté");
  const auto element_count = static_cast<std::uint64_t>(tensor->elementSize());
  require(element_count >= logical && content.size == ((element_count + 3) / 4) * 4 * sizeof(float),
          "taille VkBuffer différente du contrat d'allocation MNN");
  return content;
}

// Tampon FP32 immuable appartenant à notre contexte, jamais au pool MNN.
// MNN 3.6.2 alloue son pool de session avec TRANSFER_SRC|DST (VulkanRuntime.cpp).
// Le même VkDevice ET la même file sont utilisés par chaque appel MNN.
class ResidentReset {
public:
  explicit ResidentReset(const VulkanOwner& owner) : owner_(owner) {}
  ResidentReset(const ResidentReset&) = delete;
  ResidentReset& operator=(const ResidentReset&) = delete;
  ~ResidentReset() {
    if (fence_) {
      try { owner_.wait(); } catch (...) { /* device perdu : libération des objets */ }
    }
    if (fence_) owner_.proc<PFN_vkDestroyFence>("vkDestroyFence")(device(), fence_, nullptr);
    if (pool_) owner_.proc<PFN_vkDestroyCommandPool>("vkDestroyCommandPool")(device(), pool_, nullptr);
    if (buffer_) owner_.proc<PFN_vkDestroyBuffer>("vkDestroyBuffer")(device(), buffer_, nullptr);
    if (memory_) owner_.proc<PFN_vkFreeMemory>("vkFreeMemory")(device(), memory_, nullptr);
  }
  void init(const MNNVulkanTensorContent& input) {
    require(input.buffer && input.size && input.size % 4 == 0 && input.offset % 4 == 0,
            "range entrée copy inadmissible");
    original_ = input;
    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = input.size;
    info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    require(owner_.proc<PFN_vkCreateBuffer>("vkCreateBuffer")(device(), &info, nullptr, &buffer_) == VK_SUCCESS,
            "tampon résident D2D refusé");
    VkMemoryRequirements req{};
    owner_.proc<PFN_vkGetBufferMemoryRequirements>("vkGetBufferMemoryRequirements")(device(), buffer_, &req);
    const auto props = owner_.memory_properties();
    uint32_t index = props.memoryTypeCount;
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
      if ((req.memoryTypeBits & (uint32_t{1} << i)) &&
          (props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
        index = i;
        break;
      }
    }
    require(index < props.memoryTypeCount, "mémoire device-local D2D absente");
    VkMemoryAllocateInfo alloc{};
    alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc.allocationSize = req.size;
    alloc.memoryTypeIndex = index;
    require(owner_.proc<PFN_vkAllocateMemory>("vkAllocateMemory")(device(), &alloc, nullptr, &memory_) == VK_SUCCESS,
            "allocation résidence D2D refusée");
    require(owner_.proc<PFN_vkBindBufferMemory>("vkBindBufferMemory")(device(), buffer_, memory_, 0) == VK_SUCCESS,
            "bind résidence D2D refusé");
    require(buffer_ != input.buffer, "backing résidence non distinct");
    VkCommandPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_info.queueFamilyIndex = owner_.context.iQueueFamilyIndex;
    require(owner_.proc<PFN_vkCreateCommandPool>("vkCreateCommandPool")(device(), &pool_info, nullptr, &pool_) ==
            VK_SUCCESS, "command pool résidence refusé");
    VkCommandBufferAllocateInfo cmd_info{};
    cmd_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cmd_info.commandPool = pool_;
    cmd_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cmd_info.commandBufferCount = 1;
    require(owner_.proc<PFN_vkAllocateCommandBuffers>("vkAllocateCommandBuffers")(device(), &cmd_info, &cmd_) ==
            VK_SUCCESS, "command buffer résidence refusé");
    VkFenceCreateInfo fence_info{};
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    require(owner_.proc<PFN_vkCreateFence>("vkCreateFence")(device(), &fence_info, nullptr, &fence_) == VK_SUCCESS,
            "fence résidence refusée");
    record(true);
    submit(); // snapshot de l'unique upload avant tout calcul MNN.
    require(owner_.proc<PFN_vkResetCommandBuffer>("vkResetCommandBuffer")(cmd_, 0) == VK_SUCCESS,
            "reset command buffer résidence refusé");
    record(false); // copie de remise à neuf, réutilisée par chaque invocation.
  }
  void restore(const MNNVulkanTensorContent& current) {
    require(current.buffer == original_.buffer && current.offset == original_.offset &&
            current.size == original_.size, "range MNN modifiée : pas de copie sur adresse obsolète");
    submit();
    ++resets_;
  }
  uint32_t resets() const { return resets_; }
private:
  VkDevice device() const { return owner_.context.pDevice; }
  void record(bool snapshot) {
    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    require(owner_.proc<PFN_vkBeginCommandBuffer>("vkBeginCommandBuffer")(cmd_, &begin) == VK_SUCCESS,
            "begin résidence refusé");
    const auto barrier = owner_.proc<PFN_vkCmdPipelineBarrier>("vkCmdPipelineBarrier");
    VkMemoryBarrier before{};
    before.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    before.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    before.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier(cmd_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &before,
            0, nullptr, 0, nullptr);
    VkBufferCopy part{};
    part.srcOffset = snapshot ? original_.offset : 0;
    part.dstOffset = snapshot ? 0 : original_.offset;
    part.size = original_.size;
    owner_.proc<PFN_vkCmdCopyBuffer>("vkCmdCopyBuffer")(
        cmd_, snapshot ? original_.buffer : buffer_, snapshot ? buffer_ : original_.buffer, 1, &part);
    VkMemoryBarrier after{};
    after.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    after.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    after.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    barrier(cmd_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &after,
            0, nullptr, 0, nullptr);
    require(owner_.proc<PFN_vkEndCommandBuffer>("vkEndCommandBuffer")(cmd_) == VK_SUCCESS,
            "end résidence refusé");
  }
  void submit() {
    require(owner_.proc<PFN_vkResetFences>("vkResetFences")(device(), 1, &fence_) == VK_SUCCESS,
            "reset fence résidence refusé");
    VkSubmitInfo submit_info{};
    submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit_info.commandBufferCount = 1;
    submit_info.pCommandBuffers = &cmd_;
    require(owner_.proc<PFN_vkQueueSubmit>("vkQueueSubmit")(owner_.context.pQueue, 1, &submit_info, fence_) ==
            VK_SUCCESS, "submit résidence refusé");
    require(owner_.proc<PFN_vkWaitForFences>("vkWaitForFences")(device(), 1, &fence_, VK_TRUE, UINT64_MAX) ==
            VK_SUCCESS, "attente résidence refusée");
  }
  const VulkanOwner& owner_;
  MNNVulkanTensorContent original_{};
  VkBuffer buffer_ = VK_NULL_HANDLE;
  VkDeviceMemory memory_ = VK_NULL_HANDLE;
  VkCommandPool pool_ = VK_NULL_HANDLE;
  VkCommandBuffer cmd_ = VK_NULL_HANDLE;
  VkFence fence_ = VK_NULL_HANDLE;
  uint32_t resets_ = 0;
};

int run(int argc, char** argv) {
  const bool audited_reset = argc == 12 && std::string_view(argv[1]) == "--require-gpu-d2d-audit";
  const bool timing_reset = argc == 14 && std::string_view(argv[1]) == "--require-gpu-d2d-timing";
  const bool audited = audited_reset || (argc == 12 && std::string_view(argv[1]) == "--require-gpu");
  const bool timing = timing_reset || (argc == 14 && std::string_view(argv[1]) == "--require-gpu-timing");
  const bool reset_input = audited_reset || timing_reset;
  const bool diagnostic = argc == 12 && std::string_view(argv[1]) == "--diagnose-resident";
  require(audited || timing || diagnostic,
          "usage: mnn_vulkan --require-gpu INDEX VENDOR NOM MODEL C H W OUT_C OUT_H OUT_W; "
          "ou --require-gpu-timing ... WARMUPS REPS");
  const int warmups = timing ? integer(argv[12], 1, 10) : 0;
  const int reps = timing ? integer(argv[13], 0, 30) : 0;
  static_assert(std::endian::native == std::endian::little);
  const int index = integer(argv[2], 0, 127);
  const auto vendor = static_cast<std::uint32_t>(integer(argv[3], 1, 65535));
  const std::string name = argv[4];
  require(!name.empty(), "nom exact requis");
  const std::vector<int> input_shape{1, integer(argv[6], 1, 4096), integer(argv[7], 1, 4096), integer(argv[8], 1, 4096)};
  const std::vector<int> output_shape{1, integer(argv[9], 1, 4096), integer(argv[10], 1, 4096), integer(argv[11], 1, 4096)};
  const auto in_count = elements(input_shape), out_count = elements(output_shape);
  std::vector<std::uint16_t> half(in_count);
  std::cin.read(reinterpret_cast<char*>(half.data()), static_cast<std::streamsize>(in_count * 2));
  require(static_cast<bool>(std::cin) && std::cin.peek() == std::char_traits<char>::eof(),
          "octets stdin FP16 différents");
  // Valider avant d'ouvrir le GPU.
  require(std::none_of(half.begin(), half.end(), [](auto h) { return ((h >> 10) & 31) == 31; }),
          "entrée FP16 non finie");

  const int binary_fd = dup(STDOUT_FILENO);
  require(binary_fd >= 0 && dup2(STDERR_FILENO, STDOUT_FILENO) >= 0, "isolation sortie binaire refusée");
  std::unique_ptr<std::FILE, CloseFile> binary(fdopen(binary_fd, "wb"));
  require(static_cast<bool>(binary), "flux binaire refusé");

  VulkanOwner owner;
  owner.init(index, vendor, name);
  std::unique_ptr<MNN::Interpreter> net(MNN::Interpreter::createFromFile(argv[5]));
  require(static_cast<bool>(net), "MNN n'a pas ouvert le graphe");
  net->setSessionMode(MNN::Interpreter::Session_Release);
  net->setSessionMode(MNN::Interpreter::Session_Input_Inside);
  net->setSessionMode(MNN::Interpreter::Session_Output_Inside);
  net->setSessionMode(MNN::Interpreter::Session_Backend_Fix);
  net->setSessionMode(MNN::Interpreter::Session_Codegen_Disable);
  MNN::BackendConfig backend;
  backend.precision = MNN::BackendConfig::Precision_High;
  backend.sharedContext = &owner.context;
  MNN::ScheduleConfig schedule;
  schedule.type = MNN_FORWARD_VULKAN;
  // MNN crée de toute façon un secondaire CPU ; l'instrumentation refuse chaque
  // commande effective qui l'utilise, pas seulement un nom de backend.
  schedule.backupType = MNN_FORWARD_CPU;
  schedule.mode = MNN_GPU_TUNING_NONE | MNN_GPU_RECORD_BATCH;
  schedule.backendConfig = &backend;
  auto* session = net->createSession(schedule);
  require(session != nullptr, "création session Vulkan refusée");
  auto check_main = [&] {
    int types[2] = {-1, -1};
    require(net->getSessionInfo(session, MNN::Interpreter::BACKENDS, types) &&
            types[0] == MNN_FORWARD_VULKAN, "backend principal non Vulkan");
  };
  check_main();
  const auto& inputs = net->getSessionInputAll(session);
  const auto& outputs = net->getSessionOutputAll(session);
  require(inputs.size() == 1 && outputs.size() == 1, "ABI non scalaire");
  auto* input = inputs.begin()->second;
  auto* output = outputs.begin()->second;
  require(input && output && input->shape() == input_shape && output->shape() == output_shape,
          "shape MNN différente");
  const auto input_device = check_buffer(input, in_count, audited);
  (void)check_buffer(output, out_count, audited);
  std::unique_ptr<MNN::Tensor> host_in(MNN::Tensor::create<float>(input_shape, nullptr, MNN::Tensor::CAFFE));
  std::unique_ptr<MNN::Tensor> host_out(MNN::Tensor::create<float>(output_shape, nullptr, MNN::Tensor::CAFFE));
  require(host_in && host_out && host_in->host<float>() && host_out->host<float>() &&
          static_cast<std::size_t>(host_in->elementSize()) == in_count &&
          static_cast<std::size_t>(host_out->elementSize()) == out_count, "host NCHW incorrect");
  std::transform(half.begin(), half.end(), host_in->host<float>(), lift);
  require(input->copyFromHostTensor(host_in.get()), "upload Vulkan refusé");
  owner.wait();
  std::unique_ptr<ResidentReset> reset;
  if (reset_input) {
    reset = std::make_unique<ResidentReset>(owner);
    reset->init(input_device);
  }
  std::vector<double> host_service;
  if (diagnostic) {
    // Diagnostic distinct, jamais chronométré. Le readback de l'entrée
    // vérifie l'hypothèse d'un tampon d'entrée session recyclé en activation.
    std::unique_ptr<MNN::Tensor> snapshot(MNN::Tensor::create<float>(input_shape, nullptr, MNN::Tensor::CAFFE));
    require(snapshot && snapshot->host<float>(), "snapshot entrée impossible");
    const auto initial_output = check_buffer(output, out_count, false);
    const bool same_buffer = input_device.buffer == initial_output.buffer;
    const bool overlap = same_buffer && input_device.offset < initial_output.offset + initial_output.size
        && initial_output.offset < input_device.offset + input_device.size;
    std::cerr << "KIRARI_MNN_RESIDENCE_ALIAS {\"same_backing_vkbuffer\":" << (same_buffer ? "true" : "false")
              << ",\"endpoint_ranges_overlap\":" << (overlap ? "true" : "false") << "}\n";
    auto inspect_input = [&](int completed) {
      require(input->copyToHostTensor(snapshot.get()), "readback entrée diagnostic refusé");
      owner.wait();
      const float* ptr = snapshot->host<float>();
      const float* expected = host_in->host<float>();
      std::uint64_t hash = 14695981039346656037ULL; // FNV-1a, empreinte diagnostique non cryptographique.
      std::size_t changed{};
      double max_abs{};
      std::size_t non_finite{};
      for (std::size_t i = 0; i < in_count; ++i) {
        auto bits = std::bit_cast<std::uint32_t>(ptr[i]);
        changed += bits != std::bit_cast<std::uint32_t>(expected[i]);
        for (int j = 0; j < 4; ++j) {
          hash ^= (bits >> (8 * j)) & 0xffU;
          hash *= 1099511628211ULL;
        }
        if (std::isfinite(ptr[i])) max_abs = std::max(max_abs, std::abs(static_cast<double>(ptr[i]) - expected[i]));
        else ++non_finite;
      }
      const auto now = check_buffer(input, in_count, false);
      std::cerr << "KIRARI_MNN_RESIDENCE_INPUT {\"completed_runs\":" << completed
                << ",\"fnv1a64_raw_le\":\"" << std::hex << hash << std::dec
                << "\",\"changed_elements_vs_upload\":" << changed << ",\"non_finite\":" << non_finite
                << ",\"max_abs_finite\":" << max_abs << ",\"same_range_as_initial\":"
                << (now.buffer == input_device.buffer && now.offset == input_device.offset && now.size == input_device.size
                    ? "true" : "false") << "}\n";
    };
    inspect_input(0);
    for (int i = 1; i <= 2; ++i) {
      require(net->runSession(session) == MNN::NO_ERROR, "run diagnostic refusé");
      owner.wait();
      inspect_input(i);
    }
  } else if (audited) {
    // Les logs du dispatcher sont exigés par la garde Python.
    std::cerr << "KIRARI_MNN_EXPLICIT_RUN_BEGIN\n";
    for (int i = 0; i < (audited_reset ? 2 : 1); ++i) {
      if (reset) reset->restore(check_buffer(input, in_count, true));
      require(net->runSession(session) == MNN::NO_ERROR, "commande Vulkan MNN refusée");
      owner.wait();
    }
    std::cerr << "KIRARI_MNN_EXPLICIT_RUN_END\n";
  } else {
    // Build Buffer upstream non instrumenté, même contexte/route. Pas de transfert
    // ni création de session entre warmup et mesures ; le device est exclusif.
    auto invoke = [&] {
      if (reset) reset->restore(check_buffer(input, in_count, false));
      require(net->runSession(session) == MNN::NO_ERROR, "commande Vulkan MNN refusée");
      owner.wait();
    };
    for (int i = 0; i < warmups; ++i) invoke();
    for (int i = 0; i < reps; ++i) {
      const auto start = std::chrono::steady_clock::now();
      invoke();
      host_service.push_back(std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - start).count());
    }
  }
  check_main();
  const auto output_device = check_buffer(output, out_count, audited);
  require(output->copyToHostTensor(host_out.get()), "download Vulkan refusé");
  owner.wait();
  const auto* values = host_out->host<float>();
  require(std::all_of(values, values + out_count, [](float value) { return std::isfinite(value); }),
          "sortie non finie");
  require(std::fwrite(values, sizeof(float), out_count, binary.get()) == out_count &&
          std::fflush(binary.get()) == 0, "sortie binaire refusée");
  std::cerr << "KIRARI_MNN_VULKAN_RESULT {\"device\":" << json_string(owner.properties.deviceName)
            << ",\"vendor\":" << owner.properties.vendorID << ",\"device_id\":" << owner.properties.deviceID
            << ",\"driver_version\":" << owner.properties.driverVersion
            << ",\"device_index\":" << index << ",\"queue_family\":" << owner.context.iQueueFamilyIndex
            << ",\"backend\":\"Vulkan\",\"main_forward_type\":7,\"version\":\"" << MNN::getVersion()
            << "\",\"precision\":\"fp32\",\"tuning\":\"none\",\"record_batch\":true"
            << ",\"device_input_bits\":" << (audited ? static_cast<int>(input_device.realType.bits) : 32)
            << ",\"device_output_bits\":" << (audited ? static_cast<int>(output_device.realType.bits) : 32)
            << ",\"input_buffer_size\":" << input_device.size << ",\"input_buffer_offset\":" << input_device.offset
            << ",\"output_buffer_size\":" << output_device.size << ",\"output_buffer_offset\":" << output_device.offset
            << ",\"input_dimension_type\":" << static_cast<int>(input->getDimensionType())
            << ",\"output_dimension_type\":" << static_cast<int>(output->getDimensionType())
            << ",\"explicit_h2d_count\":1,\"explicit_d2h_count\":" << (diagnostic ? 4 : 1)
            << ",\"logical_h2d_bytes\":" << in_count * 4
            << ",\"logical_d2h_bytes\":" << (out_count + (diagnostic ? 3 * in_count : 0)) * 4
            << ",\"diagnostic_input_snapshots\":" << (diagnostic ? 3 : 0)
            << ",\"d2d_reset\":" << (reset ? "true" : "false")
            << ",\"d2d_snapshot_count\":" << (reset ? 1 : 0)
            << ",\"d2d_reset_count\":" << (reset ? reset->resets() : 0)
            << ",\"logical_d2d_bytes\":" << (reset ? (uint64_t(1) + reset->resets()) * input_device.size : 0)
            << ",\"timing_uninstrumented\":" << (timing ? "true" : "false")
            << ",\"warmups\":" << warmups << ",\"host_service_ms_resident\":[";
  for (std::size_t i = 0; i < host_service.size(); ++i) {
    if (i) std::cerr << ',';
    std::cerr << host_service[i];
  }
  std::cerr << "]}\n";
  require(net->releaseSession(session), "libération session refusée");
  net.reset();
  return 0;
}
} // namespace

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << "ECHEC MNN VULKAN: " << error.what() << '\n';
    return 2;
  }
}
