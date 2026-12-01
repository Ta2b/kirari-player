// Banc de convolution C64 et de SPAN Balanced sur Vulkan.
#include "pipeline_stats.h"
#include "slang_span/network.h"

namespace {
using namespace c64;
struct Options {
  fs::path activation, weights, output, directory, external;
  U w, h, iterations;
  bool generic;
  fs::path stats;
  U tile_w = 16, tile_h = 4;
  U taps = 9;
};
struct Run {
  Device& gpu;
  VkDevice d;
  Buffer data, staging;
  VkShaderModule shader{};
  VkDescriptorSetLayout set_layout{};
  VkDescriptorPool pool{};
  VkDescriptorSet set{};
  VkPipelineLayout layout{};
  VkPipeline pipeline{};
  VkCommandPool commands{};
  VkCommandBuffer cmd{};
  VkQueryPool queries{};
  std::array<VkDeviceSize, 4> offsets{}, sizes{};
  VkDeviceSize bytes{};
  explicit Run(Device& dev) : gpu(dev), d(dev.device), data(d), staging(d) {}
  ~Run() {
    vkDeviceWaitIdle(d);
    vkDestroyQueryPool(d, queries, nullptr);
    vkDestroyCommandPool(d, commands, nullptr);
    vkDestroyPipeline(d, pipeline, nullptr);
    vkDestroyPipelineLayout(d, layout, nullptr);
    vkDestroyDescriptorPool(d, pool, nullptr);
    vkDestroyDescriptorSetLayout(d, set_layout, nullptr);
    vkDestroyShaderModule(d, shader, nullptr);
  }
  void init(const Options&, const fs::path&, U);
  void execute(const Options&);
};

void Run::init(const Options& o, const fs::path& spv, U local_size) {
  sizes = {VkDeviceSize(o.w) * o.h * 128, VkDeviceSize(o.taps) * 64 * 64 * 2, 256,
           VkDeviceSize(o.w) * o.h * 128};
  const auto align = std::max<VkDeviceSize>(4, gpu.props.limits.minStorageBufferOffsetAlignment);
  for (U i = 0; i < sizes.size(); ++i) {
    offsets[i] = (bytes + align - 1) / align * align;
    bytes = offsets[i] + sizes[i];
    require(sizes[i] <= gpu.props.limits.maxStorageBufferRange, "tampon trop grand pour cette carte");
  }
  data.create(gpu, bytes, false);
  staging.create(gpu, bytes, true);
  auto image = read(o.activation);
  auto w = read(o.weights);
  require(image.size() == 960 * 540 * 128 && w.size() == sizes[1] + sizes[2],
          "capture 960×540×64 ou poids KRSC/biais incorrects");
  void* mapped;
  ck(vkMapMemory(d, staging.memory, 0, bytes, 0, &mapped));
  auto* dst = static_cast<std::byte*>(mapped);
  for (U y = 0; y < o.h; ++y) std::memcpy(dst + y * o.w * 128, image.data() + y * 960 * 128, o.w * 128);
  std::memcpy(dst + offsets[1], w.data(), sizes[1]);
  std::memcpy(dst + offsets[2], w.data() + sizes[1], sizes[2]);
  vkUnmapMemory(d, staging.memory);
  const auto code = read(spv);
  require(code.size() % 4 == 0, "taille SPIR-V incorrecte");
  VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  si.codeSize = code.size();
  si.pCode = reinterpret_cast<const U*>(code.data());
  ck(vkCreateShaderModule(d, &si, nullptr, &shader));
  std::array<VkDescriptorSetLayoutBinding, 4> bind{};
  for (U i = 0; i < bind.size(); ++i)
    bind[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  li.bindingCount = bind.size();
  li.pBindings = bind.data();
  ck(vkCreateDescriptorSetLayout(d, &li, nullptr, &set_layout));
  VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4};
  VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  pi.maxSets = pi.poolSizeCount = 1;
  pi.pPoolSizes = &ps;
  ck(vkCreateDescriptorPool(d, &pi, nullptr, &pool));
  VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  da.descriptorPool = pool;
  da.descriptorSetCount = 1;
  da.pSetLayouts = &set_layout;
  ck(vkAllocateDescriptorSets(d, &da, &set));
  std::array<VkDescriptorBufferInfo, 4> info;
  std::array<VkWriteDescriptorSet, 4> writes{};
  for (U i = 0; i < writes.size(); ++i) {
    info[i] = {data.buffer, offsets[i], sizes[i]};
    writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set,      i,      0, 1,
                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,      nullptr, &info[i], nullptr};
  }
  vkUpdateDescriptorSets(d, writes.size(), writes.data(), 0, nullptr);
  VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, 8};
  VkPipelineLayoutCreateInfo plc{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  plc.setLayoutCount = plc.pushConstantRangeCount = 1;
  plc.pSetLayouts = &set_layout;
  plc.pPushConstantRanges = &range;
  ck(vkCreatePipelineLayout(d, &plc, nullptr, &layout));
  VkSpecializationMapEntry entry{31, 0, sizeof(local_size)};
  VkSpecializationInfo spec{1, &entry, sizeof(local_size), &local_size};
  VkComputePipelineCreateInfo pc{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  if (!o.stats.empty())
    pc.flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR |
               VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
  pc.layout = layout;
  pc.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  pc.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  pc.stage.module = shader;
  pc.stage.pName = "main";
  pc.stage.pSpecializationInfo = &spec;
  ck(vkCreateComputePipelines(d, VK_NULL_HANDLE, 1, &pc, nullptr, &pipeline));
  VkCommandPoolCreateInfo ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  ci.queueFamilyIndex = gpu.family;
  ck(vkCreateCommandPool(d, &ci, nullptr, &commands));
  VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  ai.commandPool = commands;
  ai.commandBufferCount = 1;
  ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  ck(vkAllocateCommandBuffers(d, &ai, &cmd));
  VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
  qi.queryCount = 2 * o.iterations;
  ck(vkCreateQueryPool(d, &qi, nullptr, &queries));
}

void Run::execute(const Options& o) {
  VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  ck(vkBeginCommandBuffer(cmd, &begin));
  vkCmdResetQueryPool(cmd, queries, 0, 2 * o.iterations);
  VkBufferCopy upload{0, 0, offsets[2] + sizes[2]};
  vkCmdCopyBuffer(cmd, staging.buffer, data.buffer, 1, &upload);
  vkCmdFillBuffer(cmd, data.buffer, offsets[3], sizes[3], 0x7e007e00);
  barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
  const std::array extent{o.w, o.h};
  vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, extent.data());
  const U warmup = std::min<U>(8, o.iterations);
  for (U i = 0; i < warmup + o.iterations; ++i) {
    const auto q = 2 * (i - warmup);
    if (i >= warmup) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, queries, q);
    vkCmdDispatch(cmd, (o.w + o.tile_w - 1) / o.tile_w, (o.h + o.tile_h - 1) / o.tile_h, 1);
    if (i >= warmup) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, queries, q + 1);
    barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
  }
  barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
          VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
  VkBufferCopy download{offsets[3], offsets[3], sizes[3]};
  vkCmdCopyBuffer(cmd, data.buffer, staging.buffer, 1, &download);
  barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT,
          VK_ACCESS_HOST_READ_BIT);
  ck(vkEndCommandBuffer(cmd));
  VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &cmd;
  ck(vkQueueSubmit(gpu.queue, 1, &submit, VK_NULL_HANDLE));
  ck(vkQueueWaitIdle(gpu.queue));
  std::vector<std::uint64_t> t(2 * o.iterations);
  ck(vkGetQueryPoolResults(d, queries, 0, t.size(), t.size() * sizeof(t[0]), t.data(), sizeof(t[0]),
                           VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
  const auto mask =
      gpu.timestamp_bits < 64 ? (std::uint64_t{1} << gpu.timestamp_bits) - 1 : ~std::uint64_t{0};
  std::cout << "resident_bytes\t" << bytes << "\nstaging_bytes\t" << bytes << '\n';
  for (U i = 0; i < o.iterations; ++i)
    std::cout << "gpu_us\t"
              << ((t[2 * i + 1] - t[2 * i]) & mask) * double(gpu.props.limits.timestampPeriod) / 1000.
              << '\n';
  void* mapped;
  ck(vkMapMemory(d, staging.memory, 0, bytes, 0, &mapped));
  std::ofstream out(o.output, std::ios::binary);
  out.write(reinterpret_cast<const char*>(mapped) + offsets[3], static_cast<std::streamsize>(sizes[3]));
  require(out.good(), "écriture du résultat impossible");
  vkUnmapMemory(d, staging.memory);
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc > 1 && std::string_view(argv[1]) == "--balanced") {
    const bool profile_stages = argc == 7 && std::string_view(argv[6]) == "--stages";
    require(argc == 6 || profile_stages, "c64 --balanced PAQUET ENTREE SORTIE ITERATIONS [--stages]");
    return balanced::run(argv, profile_stages);
  }
  if (argc < 8)
    throw std::invalid_argument(
        "c64 CAPTURE POIDS SORTIE W H ITERATIONS DOSSIER_SPV [--generic|--spirv FICHIER] [--stats DOSSIER] "
        "[--taps 9|12]");
  Options o{argv[1],
            argv[2],
            argv[3],
            argv[7],
            {},
            dimension(argv[4], 960),
            dimension(argv[5], 540),
            dimension(argv[6], 200),
            false,
            {}};
  for (int i = 8; i < argc; ++i) {
    const std::string option = argv[i];
    if (option == "--generic")
      o.generic = true;
    else if (option == "--spirv" && ++i < argc)
      o.external = argv[i];
    else if (option == "--tile" && i + 2 < argc) {
      o.tile_w = dimension(argv[++i], 64);
      o.tile_h = dimension(argv[++i], 8);
    } else if (option == "--taps" && ++i < argc) {
      o.taps = dimension(argv[i], 12);
      require(o.taps == 9 || o.taps == 12, "le banc accepte 9 ou 12 rangées de poids");
    } else if (option == "--stats" && ++i < argc)
      o.stats = argv[i];
    else
      throw std::invalid_argument("option de shader incorrecte");
  }
  require(!o.generic || o.external.empty(), "choisir GLSL générique ou SPV externe");
  require(o.taps == 9 || !o.external.empty(), "les poids transformés exigent un shader externe");
  Device gpu;
  gpu.open(o.generic, !o.external.empty(), !o.stats.empty());
  const auto selected =
      o.external.empty()
          ? o.directory / (gpu.tile_n ? "c64-" + std::to_string(gpu.tile_n) + ".spv" : "c64-generic.spv")
          : o.external;
  std::cout << "device\t" << gpu.props.deviceName << "\nsubgroup\t" << gpu.subgroup << "\nN\t" << gpu.tile_n
            << "\nshader\t" << selected.string() << '\n';
  Run run(gpu);
  run.init(o, selected, gpu.tile_n ? 4 * gpu.subgroup : 128);
  if (o.stats.empty())
    run.execute(o);
  else
    print_pipeline_stats(gpu.device, run.pipeline, o.stats);
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
