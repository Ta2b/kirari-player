#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <ncnn/command.h>
#include <ncnn/datareader.h>
#include <ncnn/gpu.h>
#include <ncnn/net.h>
#include <stdexcept>
#include <string_view>

#include "../adopt-device/kirari_adopt.h"
#include "native_context.h"

namespace {
using namespace kirari;
using namespace kirari::bake::join;
constexpr int kWidth = 7, kHeight = 5, kChannels = 3;
constexpr std::size_t kPlane = kWidth * kHeight;
constexpr std::uint64_t kShort = 10'000'000, kLong = 5'000'000'000;

void require(bool ok, std::string_view message) {
  if (!ok) throw std::runtime_error(std::string(message));
}

VulkanImageAccess image(std::uintptr_t sem, std::uint64_t ready, std::uint32_t family) {
  return {.semaphore = sem,
          .wait_value = ready,
          .signal_value = ready + 1,
          .state = {.layout = kGeneral, .queue_family = family}};
}

void preflight() {
  const auto left = image(1, 2, 7);
  const auto right = image(2, 6, kConcurrent);
  RingSlotDesc ring{};
  ring.index = 3;
  ring.generation = 5;
  ring.width = kWidth;
  ring.height = kHeight;
  ring.semaphore = 3;
  const SlotFree reserved{.slot = 3, .semaphore_value = 4, .generation = 5};
  const VulkanImageState general{.layout = kGeneral, .queue_family = kConcurrent};
  const auto make = [&](VulkanImageAccess a, VulkanImageAccess b, SlotFree slot, VulkanImageState state,
                        Point join = {4, 1},
                        Point done = {5, 1}) { return plan(a, b, ring, slot, state, 7, join, done); };
  auto valid = make(left, right, reserved, general);
  require(valid && valid->waits[0].value == 2 && valid->waits[1].value == 6 && valid->waits[2].value == 4 &&
              valid->published[0].value == 5 && valid->published[1].value == 3 &&
              valid->published[2].value == 7 && valid->retired.value == 6,
          "plan de valeurs invalide");

  auto stale = reserved;
  ++stale.generation;
  auto odd = reserved;
  ++odd.semaphore_value;
  auto foreign = left;
  foreign.state.queue_family = 8;
  auto undefined = right;
  undefined.state.layout = 0;
  auto bad_signal = right;
  ++bad_signal.signal_value;
  auto alias = right;
  alias.semaphore = left.semaphore;
  require(!make(left, right, stale, general) && !make(left, right, odd, general) &&
              !make(foreign, right, reserved, general) && !make(left, undefined, reserved, general) &&
              !make(left, bad_signal, reserved, general) && !make(left, alias, reserved, general) &&
              !make(left, right, reserved, {.layout = 0, .queue_family = kConcurrent}) &&
              !make(left, right, reserved, general, {3, 1}) && !make(left, right, reserved, general, {4, 0}),
          "un mauvais slot, état ou point timeline a été accepté");
}

ncnn::Mat frame(bool right) {
  ncnn::Mat value(kWidth, kHeight, kChannels, sizeof(float), 1);
  require(!value.empty() && value.cstep > kPlane, "image hôte pack1 rembourrée attendue");
  auto* all = static_cast<float*>(value.data);
  std::fill_n(all, value.total(), -999.0F);
  for (int c = 0; c < kChannels; ++c) {
    auto* plane = static_cast<float*>(value.channel(c).data);
    for (std::size_t pixel = 0; pixel < kPlane; ++pixel)
      plane[pixel] = right ? static_cast<float>(pixel % 7) - 3.0F
                           : static_cast<float>(pixel % 17) + static_cast<float>(c) - 8.0F;
  }
  return value;
}

BufferRange view(const ncnn::VkMat& m, std::size_t stride) {
  require(!m.empty() && m.w == kWidth && m.h == kHeight && m.c == kChannels && m.dims == 3 &&
              m.elemsize == sizeof(float) && m.elempack == 1 && m.cstep == stride,
          "vue NCNN différente du contrat planaire");
  const auto bytes = stride * kChannels * sizeof(float);
  require(m.buffer_capacity() >= bytes, "capacité de vue NCNN insuffisante");
  return {reinterpret_cast<std::uintptr_t>(m.buffer()), m.buffer_offset(), bytes};
}

// En cas d'exception, ouvrir les portes réservées au faux producteur avant la destruction
// de VkCompute, qui doit pouvoir retirer son fence. Ne jamais dépasser une valeur déjà acquise.
struct ReleaseTestGates {
  NativeContext& host;
  std::array<Point, 4> gates;
  bool active = true;
  ~ReleaseTestGates() {
    if (!active) return;
    try {
      for (const auto& gate : gates)
        if (host.counter(gate) < gate.value) host.signal(gate);
      if (!host.drain()) std::terminate();
    } catch (...) {
      std::terminate();
    }
  }
};

void run(NativeContext& host, const ncnn::VulkanDevice* device) {
  ncnn::VkBlobAllocator blob(device);
  ncnn::VkStagingAllocator staging(device);
  ncnn::Option opt;
  opt.use_vulkan_compute = true;
  opt.use_packing_layout = false;
  opt.use_fp16_storage = false;
  opt.use_fp16_packed = false;
  opt.use_fp16_arithmetic = false;
  opt.use_bf16_storage = false;
  opt.use_bf16_packed = false;
  opt.use_int8_inference = false;
  opt.blob_vkallocator = &blob;
  opt.workspace_vkallocator = &blob;
  opt.staging_vkallocator = &staging;
  const auto a = frame(false), b = frame(true);
  ncnn::VkMat gpu_a, gpu_b;
  {
    ncnn::VkCompute setup(device);
    setup.record_clone(a, gpu_a, opt);
    setup.record_clone(b, gpu_b, opt);
    require(setup.submit_and_wait() == 0, "envoi des fixtures impossible");
  }
  const ncnn::VkMat slot(kWidth, kHeight, kChannels, sizeof(float), 1, &blob);
  const auto slot_view = view(slot, a.cstep);
  require(slot_view.offset > 0, "sous-allocation non nulle attendue");
  const auto download = host.test_output(slot_view.bytes);

  ncnn::Net net;
  net.opt = opt;
  net.set_vulkan_device(device);
  require(net.load_param_mem("7767517\n4 4\nInput a 0 1 left\nInput b 0 1 right\n"
                             "BinaryOp sum 2 1 left right sum 0=0\nReLU positive 1 1 sum out\n") == 0,
          "chargement de la paire GPU impossible");
  const unsigned char no_weights[] = {0, 0, 0, 0};
  const unsigned char* weights = no_weights;
  const ncnn::DataReaderFromMemory reader(weights);
  require(net.load_model(reader) == 0, "initialisation des couches impossible");
  auto extractor = net.create_extractor();
  ncnn::VkMat cached, ephemeral;
  ncnn::VkCompute inference(device);
  require(extractor.input("left", gpu_a) == 0 && extractor.input("right", gpu_b) == 0 &&
              extractor.extract("out", ephemeral, inference) == 0 && inference.pending_dispatch_total() >= 2,
          "la paire n'a pas enregistré ses calculs Vulkan");
  cached = ephemeral;
  const auto result_view = view(cached, a.cstep);
  ephemeral.release();

  const auto family = host.render().vulkan->compute.family;
  const auto left = image(host.timeline(), 2, family);
  const auto right = image(host.timeline(), 6, kConcurrent);
  RingSlotDesc desc{};
  desc.index = 1;
  desc.generation = 3;
  desc.width = kWidth;
  desc.height = kHeight;
  desc.semaphore = host.timeline();
  const SlotFree free{.slot = 1, .semaphore_value = 4, .generation = 3};
  const auto recipe = plan(left, right, desc, free, {.layout = kGeneral, .queue_family = kConcurrent}, family,
                           {host.timeline(), 1}, {host.timeline(), 1});
  require(recipe.has_value(), "plan de la sonde invalide");
  const Point present{host.timeline(), 1};
  ReleaseTestGates cleanup{host, {recipe->waits[0], recipe->waits[1], recipe->waits[2], present}};
  const auto before = host.submission_locks();

  // Les VkCompute qui suivent une jointure ne peuvent voir son signal qu'après le flush natif.
  host.join(recipe->waits, std::span(&recipe->joined, 1));
  const ncnn::VkComputeTimelinePoint begin{reinterpret_cast<VkSemaphore>(recipe->joined.semaphore),
                                           recipe->joined.value};
  const ncnn::VkComputeTimelinePoint done{reinterpret_cast<VkSemaphore>(recipe->ncnn_done.semaphore),
                                          recipe->ncnn_done.value};
  require(inference.submit_async(&begin, done) == VK_SUCCESS && inference.reset() != 0,
          "soumission asynchrone ou verrou d'enregistreur en défaut");
  host.copy(result_view, slot_view, std::span(&recipe->ncnn_done, 1), recipe->published);
  const std::array ready{recipe->published[0], present};
  host.copy(slot_view, download, ready, std::span(&recipe->retired, 1));
  require(host.submission_locks() - before == 4, "les quatre soumissions ne partagent pas le verrou");

  for (const auto& point : recipe->waits) {
    require(!host.wait_for(recipe->joined, kShort) && inference.wait_async(0) == VK_TIMEOUT &&
                !host.wait_for(recipe->published[0], 0),
            "la jointure s'est ouverte avec un point manquant");
    host.signal(point);
  }
  require(host.wait_for(recipe->published[0], kLong) && inference.wait_async(kLong) == VK_SUCCESS &&
              host.wait_for(recipe->published[1], kLong) && host.wait_for(recipe->published[2], kLong) &&
              host.counter(recipe->published[1]) == left.signal_value &&
              host.counter(recipe->published[2]) == right.signal_value &&
              host.counter(recipe->retired) == recipe->published[0].value &&
              !host.wait_for(recipe->retired, kShort) && !cached.empty(),
          "point de sortie ou vie du slot avant présentation incorrects");
  host.signal(present);
  require(host.wait_for(recipe->retired, kLong) && host.counter(recipe->retired) == recipe->retired.value,
          "le consommateur n'a pas rendu le slot");
  const auto bytes = host.mapped();
  require(bytes.size() == slot_view.bytes, "lecture retenue incomplète");
  for (int c = 0; c < kChannels; ++c) {
    const auto* ap = static_cast<const float*>(a.channel(c).data);
    const auto* bp = static_cast<const float*>(b.channel(c).data);
    for (std::size_t pixel = 0; pixel < kPlane; ++pixel) {
      float got = 0.0F;
      const auto offset = (static_cast<std::size_t>(c) * a.cstep + pixel) * sizeof(float);
      std::memcpy(&got, bytes.data() + offset, sizeof(float));
      require(got == std::max(0.0F, ap[pixel] + bp[pixel]), "oracle de la paire différent");
    }
  }
  cleanup.active = false;
  std::cout << "attentes_distinctes=3 ponts_natifs=3 asynchrone_ncnn=1 oracle_exact=" << kPlane * kChannels
            << " slot=4->5->6 cstep=" << a.cstep << " slot_offset=" << slot_view.offset << '\n';
}
}  // namespace

int main(int argc, char** argv) try {
  require(argc == 2, "usage : timeline_join --preflight | --local-authorized");
  preflight();
  const std::string_view mode(argv[1]);
  if (mode == "--preflight") {
    std::cout << "contrat CPU exact; 9 refus; aucun Vulkan\n";
    return 0;
  }
  require(mode == "--local-authorized", "autorisation explicite requise");
  NativeContext host;
  {
    using namespace kirari::ncnn_portable;
    const auto adopted = adopt_context(host.render(), {}, QueueUse::Shared);
    if (!adopted) throw std::runtime_error(std::string(adopted.error()));
    struct Instance {
      ~Instance() { ncnn::destroy_gpu_instance(); }
    } instance;
    run(host, *adopted);
  }
  host.check_queue_after_ncnn(5);
  std::cout << "verrou_partage=1 file_kirari_apres_ncnn=1\n";
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
