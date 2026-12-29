// vklab: times dispatches of one compute SPIR-V module on the first device.
// vkc FILE.spv [--sg N] [--full] [--spec id=value]... [--ir] : --ir also prints the internal representations.
#include <vulkan/vulkan.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
#define CHECK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { std::fprintf(stderr, "%s: %d\n", #x, r_); std::exit(1); } } while (0)
int main(int argc, char** argv) {
  std::string file; unsigned sg = 0; bool full = false, ir = false; unsigned bindings = 10; const char* name = ""; unsigned gx = 1, gy = 1, count = 8, runs = 15; bool barrier = true; std::vector<unsigned> pushed; std::vector<size_t> mb;
  std::vector<VkSpecializationMapEntry> entries; std::vector<unsigned> values;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--sg") sg = std::atoi(argv[++i]);
    else if (a == "--full") full = true;
    else if (a == "--ir") ir = true;
    else if (a == "--bindings") bindings = std::atoi(argv[++i]);
    else if (a == "--push") { std::string v = argv[++i]; for (char* p = v.data(); *p;) { pushed.push_back(std::strtoul(p, &p, 0)); if (*p) ++p; } }
    else if (a == "--groups") { gx = std::atoi(argv[++i]); gy = std::atoi(argv[++i]); }
    else if (a == "--count") count = std::atoi(argv[++i]);
    else if (a == "--runs") runs = std::atoi(argv[++i]);
    else if (a == "--free") barrier = false;
    else if (a == "--name") name = argv[++i];
    else if (a == "--spec") { std::string s = argv[++i]; auto e = s.find('='); entries.push_back({(unsigned)std::atoi(s.c_str()), (unsigned)(values.size() * 4), 4});
      std::string v = s.substr(e + 1); if (v.find('.') != std::string::npos) { float f = std::strtof(v.c_str(), nullptr); unsigned u; std::memcpy(&u, &f, 4); values.push_back(u); } else values.push_back((unsigned)std::strtoul(v.c_str(), nullptr, 0)); }
    else file = a;
  }
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &app;
  VkInstance inst; CHECK(vkCreateInstance(&ici, nullptr, &inst));
  unsigned n = 1; VkPhysicalDevice pd; VkResult r = vkEnumeratePhysicalDevices(inst, &n, &pd); if (n == 0 || (r != VK_SUCCESS && r != VK_INCOMPLETE)) { std::puts("no device"); return 1; }
  VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(pd, &props);
  unsigned en = 0; vkEnumerateDeviceExtensionProperties(pd, nullptr, &en, nullptr); std::vector<VkExtensionProperties> ex(en); vkEnumerateDeviceExtensionProperties(pd, nullptr, &en, ex.data());
  auto has = [&](const char* s) { for (auto& e : ex) if (!std::strcmp(e.extensionName, s)) return true; return false; };
  std::vector<const char*> on; for (const char* s : {"VK_KHR_pipeline_executable_properties", "VK_KHR_cooperative_matrix", "VK_KHR_workgroup_memory_explicit_layout"}) if (has(s)) on.push_back(s);
  VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
  VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES}; f12.pNext = &f13;
  VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES}; f11.pNext = &f12;
  VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR fx{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR}; fx.pNext = &f11;
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR fc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR}; fc.pNext = &fx;
  VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2}; f2.pNext = &fc;
  vkGetPhysicalDeviceFeatures2(pd, &f2); f2.features.robustBufferAccess = 0;
  float prio = 1; VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; { unsigned qn = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, nullptr); std::vector<VkQueueFamilyProperties> qp(qn); vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, qp.data()); for (unsigned k = 0; k < qn; ++k) if ((qp[k].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(qp[k].queueFlags & VK_QUEUE_GRAPHICS_BIT)) { q.queueFamilyIndex = k; break; } } q.queueCount = 1; q.pQueuePriorities = &prio;
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dci.pNext = &f2; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &q; dci.enabledExtensionCount = on.size(); dci.ppEnabledExtensionNames = on.data();
  VkDevice dev; CHECK(vkCreateDevice(pd, &dci, nullptr, &dev));
  std::ifstream in(file, std::ios::binary); std::vector<char> code((std::istreambuf_iterator<char>(in)), {});
  VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; sm.codeSize = code.size(); sm.pCode = (const uint32_t*)code.data();
  VkShaderModule mod; CHECK(vkCreateShaderModule(dev, &sm, nullptr, &mod));
  std::vector<VkDescriptorSetLayoutBinding> lb; for (unsigned i = 0; i < bindings; ++i) lb.push_back({i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
  VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; li.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR; li.flags = 0; li.bindingCount = lb.size(); li.pBindings = lb.data();
  VkDescriptorSetLayout sl; CHECK(vkCreateDescriptorSetLayout(dev, &li, nullptr, &sl));
  const unsigned push = pushed.size() * 4; VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, push};
  VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; pl.setLayoutCount = 1; pl.pSetLayouts = &sl; pl.pushConstantRangeCount = push ? 1 : 0; pl.pPushConstantRanges = &pr;
  VkPipelineLayout layout; CHECK(vkCreatePipelineLayout(dev, &pl, nullptr, &layout));
  VkSpecializationInfo si{(unsigned)entries.size(), entries.data(), values.size() * 4, values.data()};
  VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO}; rs.requiredSubgroupSize = sg;
  VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO}; ci.flags = has("VK_KHR_pipeline_executable_properties") ? VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR | (ir ? VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR : 0) : 0;
  ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}; ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; ci.stage.module = mod; ci.stage.pName = "main"; ci.stage.pSpecializationInfo = &si; ci.stage.pNext = sg ? &rs : nullptr; ci.stage.flags = full ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT : 0; ci.layout = layout;
  VkPipeline p; CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &p));
  // Buffers: 0, 5 and 4 take turns among three tensors; the others are small.
  VkQueue queue; vkGetDeviceQueue(dev, q.queueFamilyIndex, 0, &queue);
  VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
  auto make = [&](size_t bytes) { VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bi.size = bytes; bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT; VkBuffer b; CHECK(vkCreateBuffer(dev, &bi, nullptr, &b));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, b, &mr); unsigned t = 0; for (unsigned k = 0; k < mp.memoryTypeCount; ++k) if ((mr.memoryTypeBits >> k & 1) && (mp.memoryTypes[k].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) { t = k; break; }
    VkMemoryAllocateInfo ma{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; ma.allocationSize = mr.size; ma.memoryTypeIndex = t; VkDeviceMemory m; CHECK(vkAllocateMemory(dev, &ma, nullptr, &m)); CHECK(vkBindBufferMemory(dev, b, m, 0)); return b; };
  const size_t big = 80u << 20, small = 2u << 20; VkBuffer t3[3] = {make(big), make(big), make(big)}; VkBuffer sm4 = make(small);
  VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3 * bindings}; VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dp.maxSets = 3; dp.poolSizeCount = 1; dp.pPoolSizes = &ps; VkDescriptorPool pool; CHECK(vkCreateDescriptorPool(dev, &dp, nullptr, &pool));
  VkDescriptorSet sets[3]; for (unsigned k = 0; k < 3; ++k) { VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; da.descriptorPool = pool; da.descriptorSetCount = 1; da.pSetLayouts = &sl; CHECK(vkAllocateDescriptorSets(dev, &da, &sets[k]));
    for (unsigned b = 0; b < bindings; ++b) { VkDescriptorBufferInfo bi{b == 0 ? t3[k] : b == 5 ? t3[(k + 1) % 3] : b == 4 ? t3[(k + 2) % 3] : sm4, 0, VK_WHOLE_SIZE}; VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}; w.dstSet = sets[k]; w.dstBinding = b; w.descriptorCount = 1; w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w.pBufferInfo = &bi; vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr); } }
  VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO}; qi.queryType = VK_QUERY_TYPE_TIMESTAMP; qi.queryCount = 2 * runs; VkQueryPool qp; CHECK(vkCreateQueryPool(dev, &qi, nullptr, &qp));
  VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cp.queueFamilyIndex = q.queueFamilyIndex; VkCommandPool cpool; CHECK(vkCreateCommandPool(dev, &cp, nullptr, &cpool));
  VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; ca.commandPool = cpool; ca.commandBufferCount = 1; VkCommandBuffer cb; CHECK(vkAllocateCommandBuffers(dev, &ca, &cb));
  VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; CHECK(vkBeginCommandBuffer(cb, &cbi));
  vkCmdResetQueryPool(cb, qp, 0, 2 * runs); for (VkBuffer b : {t3[0], t3[1], t3[2], sm4}) vkCmdFillBuffer(cb, b, 0, VK_WHOLE_SIZE, 0x1c001c00u);
  VkMemoryBarrier mb1{VK_STRUCTURE_TYPE_MEMORY_BARRIER}; mb1.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT; mb1.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  auto wait = [&] { vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb1, 0, nullptr, 0, nullptr); };
  vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p); if (push) vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push, pushed.data());
  for (unsigned r2 = 0; r2 < runs; ++r2) { wait(); vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 2 * r2);
    for (unsigned k = 0; k < count; ++k) { if (k && barrier) wait(); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &sets[k % 3], 0, nullptr); vkCmdDispatch(cb, gx, gy, 1); }
    wait(); vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 2 * r2 + 1); }
  CHECK(vkEndCommandBuffer(cb)); VkSubmitInfo su{VK_STRUCTURE_TYPE_SUBMIT_INFO}; su.commandBufferCount = 1; su.pCommandBuffers = &cb; CHECK(vkQueueSubmit(queue, 1, &su, VK_NULL_HANDLE)); CHECK(vkQueueWaitIdle(queue));
  std::vector<unsigned long long> ts(2 * runs); CHECK(vkGetQueryPoolResults(dev, qp, 0, 2 * runs, ts.size() * 8, ts.data(), 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
  std::vector<double> us; for (unsigned k = 0; k < runs; ++k) us.push_back((ts[2 * k + 1] - ts[2 * k]) * props.limits.timestampPeriod / 1000.0 / count);
  std::sort(us.begin(), us.end()); std::printf("%-28s median %8.2f us  min %8.2f  max %8.2f per dispatch\n", name, us[us.size() / 2], us[0], us.back());
  return 0;
}
