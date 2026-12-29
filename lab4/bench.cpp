// bench FILE [SECONDS]: times the shaders of FILE, one a line, in turns on the first device, the card kept busy from
// start to end. The cycles are those of the clock at which mma16, the reference, keeps its products every 16 cycles.
#include <vulkan/vulkan.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>
#define CHECK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { std::fprintf(stderr, "%s: %d\n", #x, r_); std::exit(1); } } while (0)
struct Shot { std::string name; VkPipeline p; VkPipelineLayout layout; VkDescriptorSet sets[27]; VkPipeline first; int block; unsigned gz; std::vector<unsigned> pushed; unsigned gx, gy, count; bool barrier; unsigned bands, height, ring; std::vector<double> us, cycles; };
int main(int argc, char** argv) {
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
  VkQueue queue; vkGetDeviceQueue(dev, q.queueFamilyIndex, 0, &queue);
  VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
  auto make = [&](size_t bytes) { VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bi.size = bytes; bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT; VkBuffer b; CHECK(vkCreateBuffer(dev, &bi, nullptr, &b));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, b, &mr); unsigned t = 0; for (unsigned k = 0; k < mp.memoryTypeCount; ++k) if ((mr.memoryTypeBits >> k & 1) && (mp.memoryTypes[k].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) { t = k; break; }
    VkMemoryAllocateInfo ma{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; ma.allocationSize = mr.size; VkMemoryAllocateFlagsInfo fl{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO}; fl.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT; ma.pNext = &fl; ma.memoryTypeIndex = t; VkDeviceMemory m; CHECK(vkAllocateMemory(dev, &ma, nullptr, &m)); CHECK(vkBindBufferMemory(dev, b, m, 0)); return b; };
  const size_t big = 80u << 20, small = 2u << 20; VkBuffer t3[3] = {make(big), make(big), make(big)}; VkBuffer sm4 = make(small);
  // @4: 0, 1, 2...; @5: the jobs of an attention, windows of wt tiles by groups of four.
  auto host = [&](size_t bytes, auto fill) { VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bi.size = bytes; bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT; VkBuffer b; CHECK(vkCreateBuffer(dev, &bi, nullptr, &b));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, b, &mr); int t = -1; for (unsigned pass = 0; pass < 2 && t < 0; ++pass) for (unsigned k = 0; k < mp.memoryTypeCount; ++k) { unsigned want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | (pass ? 0 : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT); if ((mr.memoryTypeBits >> k & 1) && (mp.memoryTypes[k].propertyFlags & want) == want) { t = k; break; } }
    VkMemoryAllocateFlagsInfo fl{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO}; fl.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT; VkMemoryAllocateInfo ma{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; ma.pNext = &fl; ma.allocationSize = mr.size; ma.memoryTypeIndex = t; VkDeviceMemory m; CHECK(vkAllocateMemory(dev, &ma, nullptr, &m)); CHECK(vkBindBufferMemory(dev, b, m, 0)); unsigned* d; CHECK(vkMapMemory(dev, m, 0, VK_WHOLE_SIZE, 0, (void**)&d)); fill(d, bytes / 4); vkUnmapMemory(dev, m); return b; };
  VkBuffer iota = host(1u << 20, [](unsigned* d, size_t n) { for (size_t k = 0; k < n; ++k) d[k] = k; });
  auto make_jobs = [&](unsigned wt) { return host(1u << 16, [&](unsigned* d, size_t n) { const unsigned per = (wt + 3) / 4; for (size_t k = 0; k < n / 4; ++k) { const unsigned w = k / per, q = k % per * 4; d[4 * k] = w * wt + q; d[4 * k + 1] = std::min(4u, wt - q); d[4 * k + 2] = w * wt; d[4 * k + 3] = wt * 32 - 16; } }); };

  std::vector<Shot> shots; std::ifstream list(argv[1]); std::string row;
  while (std::getline(list, row)) {
    std::istringstream words(row); std::vector<std::string> args; for (std::string w; words >> w;) args.push_back(w);
    if (args.empty() || args[0][0] == '#') continue;
    std::string file, name; unsigned sg = 0; bool full = false, ir = false; unsigned bindings = 10; unsigned gx = 1, gy = 1, count = 8, runs = 15; bool barrier = true; unsigned bands = 0, height = 0, ring = 0, gz = 1; int block = 0; std::vector<unsigned> pushed; std::vector<std::pair<unsigned, unsigned>> addr; unsigned wt = 8;
    std::vector<VkSpecializationMapEntry> entries; std::vector<unsigned> values;
    for (size_t i = 0; i < args.size(); ++i) { std::string a = args[i];
    if (a == "--sg") sg = std::atoi(args[++i].c_str());
    else if (a == "--full") full = true;
    else if (a == "--ir") ir = true;
    else if (a == "--bindings") bindings = std::atoi(args[++i].c_str());
    else if (a == "--push") { std::string v = args[++i].c_str(); for (char* p = v.data(); *p;) { if (*p == '@') { addr.push_back({(unsigned)pushed.size(), (unsigned)(p[1] - '0')}); pushed.push_back(0); pushed.push_back(0); p += 2; if (*p) ++p; continue; } pushed.push_back(std::strtoul(p, &p, 0)); if (*p) ++p; } }
    else if (a == "--groups") { gx = std::atoi(args[++i].c_str()); gy = std::atoi(args[++i].c_str()); }
    else if (a == "--count") count = std::atoi(args[++i].c_str());
    else if (a == "--runs") runs = std::atoi(args[++i].c_str());
    else if (a == "--window") wt = std::atoi(args[++i].c_str());
    else if (a == "--free") barrier = false;
    else if (a == "--block") block = std::atoi(args[++i].c_str());
    else if (a == "--gz") gz = std::atoi(args[++i].c_str());
    else if (a == "--bands") { bands = std::atoi(args[++i].c_str()); height = std::atoi(args[++i].c_str()); ring = std::atoi(args[++i].c_str()); }
    else if (a == "--name") name = args[++i];
    else if (a == "--spec") { std::string s = args[++i].c_str(); auto e = s.find('='); entries.push_back({(unsigned)std::atoi(s.c_str()), (unsigned)(values.size() * 4), 4});
      std::string v = s.substr(e + 1); if (v.find('.') != std::string::npos) { float f = std::strtof(v.c_str(), nullptr); unsigned u; std::memcpy(&u, &f, 4); values.push_back(u); } else values.push_back((unsigned)std::strtoul(v.c_str(), nullptr, 0)); }
    else file = a; }
    VkBuffer jobs = make_jobs(wt);
  for (auto [where, k] : addr) { VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO}; ai.buffer = k < 3 ? t3[k] : k == 3 ? sm4 : k == 4 ? iota : jobs; const VkDeviceAddress at = vkGetBufferDeviceAddress(dev, &ai); std::memcpy(&pushed[where], &at, 8); }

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
  VkPipeline first = p; if (block) { for (auto& e : entries) if (e.constantID == 29) values[e.offset / 4] = 0; CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &first)); }

  VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 27 * bindings}; VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dp.maxSets = 27; dp.poolSizeCount = 1; dp.pPoolSizes = &ps; VkDescriptorPool pool; CHECK(vkCreateDescriptorPool(dev, &dp, nullptr, &pool));
  VkDescriptorSet sets[27]; for (unsigned k = 0; k < 27; ++k) { VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; da.descriptorPool = pool; da.descriptorSetCount = 1; da.pSetLayouts = &sl; CHECK(vkAllocateDescriptorSets(dev, &da, &sets[k]));
    for (unsigned b = 0; b < bindings; ++b) { VkDescriptorBufferInfo bi{b == 0 ? t3[k % 3] : b == 5 ? t3[k / 3 % 3] : b == 4 ? t3[k / 9] : sm4, 0, VK_WHOLE_SIZE}; VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}; w.dstSet = sets[k]; w.dstBinding = b; w.descriptorCount = 1; w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w.pBufferInfo = &bi; vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr); } }

    Shot shot{name.empty() ? file : name, p, layout, {}, first, block, gz, pushed, gx, gy, count, barrier, bands, height, ring, {}, {}}; std::copy(sets, sets + 27, shot.sets); shots.push_back(shot);
  }
  // Layer k: in turn on three buffers; block 1: a block reads s, writes t, then reads t and s and writes a third buffer; block 2: writes it in the place of s.
  auto bind = [&](VkCommandBuffer c, const Shot& x, unsigned k) { unsigned in = k % 3, out = (k + 1) % 3, other = (k + 2) % 3;
    if (x.block == 1) { const unsigned u = k / 2, s = (2 * u) % 3, t = (s + 1) % 3; in = k % 2 ? t : s; out = k % 2 ? (s + 2) % 3 : t; other = s; }
    if (x.block == 2) { in = k % 2; out = 1 - in; other = 0; }
    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, x.block && k % 2 == 0 ? x.first : x.p); vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, x.layout, 0, 1, &x.sets[in + 3 * out + 9 * other], 0, nullptr); };
  const unsigned n_ = shots.size();
  VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cp.queueFamilyIndex = q.queueFamilyIndex; VkCommandPool cpool; CHECK(vkCreateCommandPool(dev, &cp, nullptr, &cpool));
  constexpr unsigned kFlight = 3; VkCommandBuffer cb[kFlight + 1]; VkQueryPool qp[kFlight]; VkFence fence[kFlight + 1];
  VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; ca.commandPool = cpool; ca.commandBufferCount = kFlight + 1; CHECK(vkAllocateCommandBuffers(dev, &ca, cb));
  VkMemoryBarrier mb1{VK_STRUCTURE_TYPE_MEMORY_BARRIER}; mb1.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT; mb1.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; cbi.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
  VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; for (auto& f : fence) CHECK(vkCreateFence(dev, &fi, nullptr, &f));
  auto wait = [&](VkCommandBuffer c) { vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb1, 0, nullptr, 0, nullptr); };
  auto submit = [&](VkCommandBuffer c, VkFence f) { VkSubmitInfo su{VK_STRUCTURE_TYPE_SUBMIT_INFO}; su.commandBufferCount = 1; su.pCommandBuffers = &c; CHECK(vkQueueSubmit(queue, 1, &su, f)); };
  CHECK(vkBeginCommandBuffer(cb[kFlight], &cbi)); for (VkBuffer b : {t3[0], t3[1], t3[2], sm4}) vkCmdFillBuffer(cb[kFlight], b, 0, VK_WHOLE_SIZE, 0x1c001c00u); CHECK(vkEndCommandBuffer(cb[kFlight])); submit(cb[kFlight], fence[kFlight]); CHECK(vkWaitForFences(dev, 1, &fence[kFlight], 1, ~0ull));
  for (unsigned f = 0; f < kFlight; ++f) {
    VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO}; qi.queryType = VK_QUERY_TYPE_TIMESTAMP; qi.queryCount = 2 * n_; CHECK(vkCreateQueryPool(dev, &qi, nullptr, &qp[f]));
    CHECK(vkBeginCommandBuffer(cb[f], &cbi)); vkCmdResetQueryPool(cb[f], qp[f], 0, 2 * n_);
    for (unsigned s = 0; s < n_; ++s) { Shot& x = shots[s]; vkCmdBindPipeline(cb[f], VK_PIPELINE_BIND_POINT_COMPUTE, x.p); if (!x.pushed.empty()) vkCmdPushConstants(cb[f], x.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, x.pushed.size() * 4, x.pushed.data());
      wait(cb[f]); vkCmdWriteTimestamp(cb[f], VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp[f], 2 * s);
      // In waves (net/waves.h): each band of rows through every layer, four rows behind the one before it.
      if (x.bands) { const unsigned band = (x.height + x.count + x.bands - 1) / x.bands / 4 * 4 + 4; bool first = true;
        for (unsigned b = 0; b < x.bands; ++b) for (unsigned k = 0; k < x.count; ++k) { auto in = [&](long v) { return (unsigned)std::clamp(v - long(k), 0l, (long)x.height); }; std::vector<unsigned> p = x.pushed; p[0] = in(long(b) * band); p[1] = b + 1 == x.bands ? x.height : in(long(b + 1) * band);
          if (p[0] >= p[1]) continue; for (unsigned t : {3u, 6u, 9u, 12u}) p[t] = x.ring; if (!first) wait(cb[f]); first = false; vkCmdPushConstants(cb[f], x.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, p.size() * 4, p.data());
          bind(cb[f], x, k); vkCmdDispatch(cb[f], x.gx, (p[1] - p[0] + 3) / 4, x.gz); } }
      else for (unsigned k = 0; k < x.count; ++k) { if (k && x.barrier) wait(cb[f]); bind(cb[f], x, k); vkCmdDispatch(cb[f], x.gx, x.gy, x.gz); }
      wait(cb[f]); vkCmdWriteTimestamp(cb[f], VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp[f], 2 * s + 1); }
    CHECK(vkEndCommandBuffer(cb[f])); }
  const double seconds = argc > 2 ? std::atof(argv[2]) : 8.0; const auto start = std::chrono::steady_clock::now(); unsigned rounds = 0;
  for (unsigned r = 0;; ++r) { const unsigned f = r % kFlight; const double at = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (r >= kFlight) { CHECK(vkWaitForFences(dev, 1, &fence[f], 1, ~0ull)); CHECK(vkResetFences(dev, 1, &fence[f]));
      std::vector<unsigned long long> ts(2 * n_); CHECK(vkGetQueryPoolResults(dev, qp[f], 0, 2 * n_, ts.size() * 8, ts.data(), 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
      if (at > 0.3 * seconds) { ++rounds; std::vector<double> us(n_); for (unsigned s = 0; s < n_; ++s) us[s] = (ts[2 * s + 1] - ts[2 * s]) * props.limits.timestampPeriod / 1000.0 / shots[s].count;
        const double mhz = 2048000.0 / us[0]; for (unsigned s = 0; s < n_; ++s) { shots[s].us.push_back(us[s]); shots[s].cycles.push_back(us[s] * mhz); } } }
    if (at > seconds) break; submit(cb[f], fence[f]); }
  CHECK(vkDeviceWaitIdle(dev));
  std::printf("%u rounds; first line: mma16, MHz = 2048000 / us\n", rounds);
  for (Shot& x : shots) { std::sort(x.us.begin(), x.us.end()); std::sort(x.cycles.begin(), x.cycles.end()); const size_t m = x.us.size() / 2; std::printf("%-30s median %8.2f us  p10 %8.2f  p90 %8.2f  %9.1f kcycles\n", x.name.c_str(), x.us[m], x.us[x.us.size() / 10], x.us[x.us.size() * 9 / 10], x.cycles[m] / 1000); }
  return 0;
}
