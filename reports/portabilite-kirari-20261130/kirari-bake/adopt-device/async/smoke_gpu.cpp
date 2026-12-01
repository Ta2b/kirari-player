#include "../../kirari_context_probe.h"
#include "../kirari_adopt.h"

// Préfixe de zero_copy_probe.cpp, généré par build_smoke.sh.
#include "zero_copy_fixture.inc"

namespace {

class Timeline {
 public:
  explicit Timeline(const kirari::GpuDevice& render) {
    const auto& vk = *render.vulkan;
    device_ = static_cast<VkDevice>(vk.device);
    const auto get_instance_proc = reinterpret_cast<PFN_vkGetInstanceProcAddr>(vk.get_instance_proc_addr);
    const auto proc = reinterpret_cast<PFN_vkGetDeviceProcAddr>(
        get_instance_proc(static_cast<VkInstance>(vk.instance), "vkGetDeviceProcAddr"));
    require(proc, "chargeur des commandes Vulkan du lecteur indisponible");
    const auto create = reinterpret_cast<PFN_vkCreateSemaphore>(proc(device_, "vkCreateSemaphore"));
    destroy_ = reinterpret_cast<PFN_vkDestroySemaphore>(proc(device_, "vkDestroySemaphore"));
    counter_ = reinterpret_cast<GetCounter>(proc(device_, "vkGetSemaphoreCounterValue"));
    require(create && destroy_ && counter_, "commandes de sémaphore timeline indisponibles");

#if defined(VK_VERSION_1_2)
    const VkSemaphoreTypeCreateInfo timeline{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, nullptr,
                                             VK_SEMAPHORE_TYPE_TIMELINE, 0};
#else
    // SimpleVK n'expose que les structures historiques. Le VkDevice appartient à Kirari.
    struct TimelineTypeInfo {
      VkStructureType type;
      const void* next;
      std::uint32_t semaphore_type;
      std::uint64_t initial_value;
    };
    const TimelineTypeInfo timeline{static_cast<VkStructureType>(1000207002), nullptr, 1, 0};
#endif
    const VkSemaphoreCreateInfo create_info{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &timeline, 0};
    require(create(device_, &create_info, nullptr, &semaphore_) == VK_SUCCESS,
            "création du sémaphore timeline impossible");
  }

  Timeline(const Timeline&) = delete;
  Timeline& operator=(const Timeline&) = delete;
  ~Timeline() { destroy_(device_, semaphore_, nullptr); }

  ncnn::VkComputeTimelinePoint at(std::uint64_t value) const { return {semaphore_, value}; }

  std::uint64_t value() const {
    std::uint64_t result = 0;
    require(counter_(device_, semaphore_, &result) == VK_SUCCESS, "lecture du compteur timeline impossible");
    return result;
  }

 private:
  using GetCounter = VkResult(VKAPI_PTR*)(VkDevice, VkSemaphore, std::uint64_t*);
  VkDevice device_{};
  VkSemaphore semaphore_{};
  PFN_vkDestroySemaphore destroy_{};
  GetCounter counter_{};
};

void run_async(const ncnn::VulkanDevice* device, const kirari::GpuDevice& render,
               const std::vector<std::uint32_t>& shader) {
  // Les trois commandes sont déclarées après tous leurs propriétaires et se détruisent en premier.
  ncnn::VkBlobAllocator blob(device);
  ncnn::VkStagingAllocator staging(device);
  auto opt = fp32_options();
  opt.blob_vkallocator = &blob;
  opt.workspace_vkallocator = &blob;
  opt.staging_vkallocator = &staging;
  const ncnn::VkMat guard(4, sizeof(float), 1, &blob);
  const ncnn::VkMat input(kWidth, kHeight, kChannels, sizeof(float), 1, &blob);
  require(!guard.empty() && !input.empty() && input.buffer() == guard.buffer() &&
              input.buffer_offset() > guard.buffer_offset() && input.cstep > kPlane && input.cstep % 4 == 0,
          "sous-allocation FP32 avec bourrage des plans indisponible");
  ncnn::Pipeline producer(device), consumer(device);
  create_stage(producer, shader, static_cast<std::uint32_t>(input.cstep), false);
  create_stage(consumer, shader, static_cast<std::uint32_t>(input.cstep), true);

  require(ncnn::layer_to_index("ReLU") >= 0, "couche ReLU indisponible");
  ncnn::Net net;
  net.opt = opt;
  net.set_vulkan_device(device);
  require(net.load_param_mem("7767517\n2 2\nInput input 0 1 in\nReLU relu 1 1 in out\n") == 0,
          "chargement du graphe NCNN impossible");
  const unsigned char no_weights[] = {0, 0, 0, 0};
  const unsigned char* weights = no_weights;
  const ncnn::DataReaderFromMemory reader(weights);
  require(net.load_model(reader) == 0, "initialisation du graphe NCNN impossible");
  auto extractor = net.create_extractor();
  ncnn::VkMat cached, produced;
  ncnn::VkMat dispatch;
  dispatch.w = static_cast<int>(input.cstep) * kChannels;
  dispatch.h = 1;
  dispatch.c = 1;

  Timeline timeline(render);
  const auto a_ready = timeline.at(1);
  const auto cached_ready = timeline.at(2);
  const auto post_ready = timeline.at(3);
  ncnn::VkCompute pre(device), inference(device), post(device);
  pre.record_pipeline(&producer, {input}, {}, dispatch);
  require(pre.pending_dispatch_total() > 0 && pre.submit_async(nullptr, a_ready) == VK_SUCCESS,
          "soumission asynchrone du producteur impossible");

  require(extractor.input("in", input) == 0 && extractor.extract("out", produced, inference) == 0 &&
              inference.pending_dispatch_total() > 0,
          "enregistrement de ReLU Vulkan impossible");
  require(!produced.empty() && produced.cstep == input.cstep &&
              (produced.buffer() != input.buffer() || produced.buffer_offset() != input.buffer_offset()),
          "résultat de l'extracteur incompatible");
  cached = produced;
  require(inference.submit_async(&a_ready, cached_ready) == VK_SUCCESS && inference.reset() != 0,
          "soumission ou garde asynchrone de ReLU impossible");
  // Éliminer la vue éphémère. Le slot conserve le cache, l'extracteur, les pipelines, l'allocateur et le
  // sémaphore.
  produced.release();
  require(!cached.empty(), "le slot a perdu sa vue en vol");
  post.record_pipeline(&consumer, {cached}, {}, dispatch);
  require(post.pending_dispatch_total() > 0 && post.submit_async(&cached_ready, post_ready) == VK_SUCCESS,
          "soumission asynchrone du consommateur impossible");

  // Première attente CPU après les trois soumissions. Lecture hôte réservée au contrôle.
  constexpr std::uint64_t kWaitNs = 5'000'000'000ULL;
  require(post.wait_async(kWaitNs) == VK_SUCCESS && timeline.value() == 3 &&
              inference.wait_async(kWaitNs) == VK_SUCCESS && pre.wait_async(kWaitNs) == VK_SUCCESS,
          "fences ou compteur timeline non retirés");
  ncnn::Mat output;
  ncnn::VkCompute readback(device);
  readback.record_clone(cached, output, opt);
  require(readback.submit_and_wait() == 0, "lecture Vulkan impossible");
  verify_output(output);
  std::cout << "async_submits=3 timeline=0->1->2->3 cache_retenu=1 oracle_exact=" << kPlane * kChannels
            << " readback_test=1 cstep=" << cached.cstep << " cache_offset=" << cached.buffer_offset()
            << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  using namespace kirari::ncnn_portable;
  try {
    require(argc == 2 || (argc == 3 && std::string_view(argv[2]) == "--verify-spv"),
            "usage : smoke_gpu zero_copy_stage.spv [--verify-spv]");
    const auto shader = read_shader(argv[1]);
    if (argc == 3) {
      std::cout << "interface Slang/NCNN vérifiée sur CPU\n";
      return 0;
    }
    const KirariContextProbe host;
    const auto& render = host.render();
    require(render.pci_vendor == kirari::pci::kNvidia && render.name == "NVIDIA GeForce RTX 4070 Ti",
            "appareil de la sonde différent de la RTX cible");
    {
      const auto adopted = adopt_context(render, {}, QueueUse::Exclusive);
      require(adopted.has_value(), "adoption du contexte de calcul impossible");
      struct BorrowedInstance {
        ~BorrowedInstance() { ncnn::destroy_gpu_instance(); }
      } instance;
      run_async(*adopted, render, shader);
    }
    host.prove_queue_alive();
    std::cout << "device=borrowed_kirari_vkdevice file_kirari_valide_apres_arret_ncnn=1\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
