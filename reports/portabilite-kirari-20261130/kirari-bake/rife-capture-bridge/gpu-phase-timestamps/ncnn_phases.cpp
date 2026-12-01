#include <array>
#include <bitset>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <mutex>
#include <ncnn/command.h>
#include <ncnn/gpu.h>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "phase_plan.h"

namespace {

constexpr std::uint32_t kSlots = 256;
constexpr std::uint32_t kBaseQueries = 3;
constexpr std::uint32_t kQueriesPerSlot = kBaseQueries + kKirariNcnnMaxPhases;

struct Phase {
  std::array<char, 32> name{};
  std::uint64_t groups = 0;
};

struct Plan {
  const void* owner = nullptr;
  std::uint32_t count = 0;
  std::array<Phase, kKirariNcnnMaxPhases> phases;
};

struct Marks {
  std::uint64_t signal = 0;
  std::uint64_t wait = 0;
  std::uint64_t expected_groups = 0;
  std::uint64_t seen_groups = 0;
  std::uint64_t last_groups = 0;
  std::uint32_t index = 0;
  std::uint32_t dispatches = 0;
  std::uint32_t written = 0;
  Plan plan{};
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  bool ended = false;
  bool tail = false;
};

struct State {
  PFN_vkGetInstanceProcAddr get_instance = nullptr;
  VkDevice device = VK_NULL_HANDLE;
  VkQueryPool pool = VK_NULL_HANDLE;
  float timestamp_period = 0;
  std::uint64_t timestamp_mask = 0;
  PFN_vkBeginCommandBuffer begin = nullptr;
  PFN_vkEndCommandBuffer end = nullptr;
  PFN_vkCmdDispatch dispatch = nullptr;
  PFN_vkCmdResetQueryPool reset_query = nullptr;
  PFN_vkCmdWriteTimestamp timestamp = nullptr;
  PFN_vkGetQueryPoolResults read_query = nullptr;
  PFN_vkDestroyQueryPool destroy_pool = nullptr;
  std::mutex mutex;
  std::bitset<kSlots> used;
  std::unordered_map<const ncnn::VkCompute*, Marks> pending;
};

State state;
thread_local Marks* active = nullptr;
thread_local Plan awaiting;

void warning(const char* message, std::uint64_t signal = 0) {
  std::fprintf(stderr, "vk-phase warning=%s signal=%" PRIu64 "\n", message, signal);
}

template <typename Function>
Function next(const char* name) {
  const auto address = dlsym(RTLD_NEXT, name);
  if (!address) {
    warning(name);
    std::_Exit(127);
  }
  return reinterpret_cast<Function>(address);
}

std::uint32_t first_query(const Marks& sample) {
  return sample.index * kQueriesPerSlot;
}

VKAPI_ATTR VkResult VKAPI_CALL begin(VkCommandBuffer cmd, const VkCommandBufferBeginInfo* info) {
  const auto status = state.begin(cmd, info);
  if (status == VK_SUCCESS && active && !active->cmd) {
    active->cmd = cmd;
    const auto first = first_query(*active);
    state.reset_query(cmd, state.pool, first, kBaseQueries + active->plan.count);
    state.timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, state.pool, first);
  }
  return status;
}

VKAPI_ATTR void VKAPI_CALL dispatch(VkCommandBuffer cmd, std::uint32_t x, std::uint32_t y, std::uint32_t z) {
  if (active && cmd == active->cmd) {
    const auto groups = std::uint64_t{x} * y * z;
    active->seen_groups += groups;
    active->last_groups = groups;
    ++active->dispatches;
    // Pour le rejeu, la dernière grille est le warp. Le total publié par NCNN permet de la reconnaître.
    if (!active->tail && active->seen_groups == active->expected_groups) {
      state.timestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, state.pool, first_query(*active) + 2);
      active->tail = true;
    }
  }
  state.dispatch(cmd, x, y, z);
  if (active && cmd == active->cmd && active->written < active->plan.count &&
      active->seen_groups == active->plan.phases[active->written].groups) {
    state.timestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, state.pool,
                    first_query(*active) + kBaseQueries + active->written);
    ++active->written;
  }
}

VKAPI_ATTR VkResult VKAPI_CALL end(VkCommandBuffer cmd) {
  if (active && cmd == active->cmd) {
    state.timestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, state.pool, first_query(*active) + 1);
    active->ended = true;
  }
  return state.end(cmd);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL ncnn_gipa(VkInstance instance, const char* name) {
  const auto raw = state.get_instance(instance, name);
  if (!raw) return nullptr;
  if (std::strcmp(name, "vkBeginCommandBuffer") == 0) return reinterpret_cast<PFN_vkVoidFunction>(&begin);
  if (std::strcmp(name, "vkEndCommandBuffer") == 0) return reinterpret_cast<PFN_vkVoidFunction>(&end);
  if (std::strcmp(name, "vkCmdDispatch") == 0) return reinterpret_cast<PFN_vkVoidFunction>(&dispatch);
  return raw;
}

bool initialize(const ncnn::BorrowedVulkanContext& context) {
  const auto get = context.get_instance_proc_addr;
  if (!get || !context.device || state.pool) return false;
  const auto at = [&](const char* name) { return get(context.instance, name); };
  const auto get_queue_families = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
      at("vkGetPhysicalDeviceQueueFamilyProperties"));
  const auto get_properties =
      reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(at("vkGetPhysicalDeviceProperties"));
  const auto get_device = reinterpret_cast<PFN_vkGetDeviceProcAddr>(at("vkGetDeviceProcAddr"));
  if (!get_queue_families || !get_properties || !get_device) return false;
  VkPhysicalDeviceProperties properties{};
  get_properties(context.physical_device, &properties);
  std::uint32_t count = 0;
  get_queue_families(context.physical_device, &count, nullptr);
  if (context.queue_family >= count) return false;
  std::vector<VkQueueFamilyProperties> families(count);
  get_queue_families(context.physical_device, &count, families.data());
  if (context.queue_family >= count) return false;
  const auto bits = families[context.queue_family].timestampValidBits;
  if (bits == 0 || bits > 64 || properties.limits.timestampComputeAndGraphics == VK_FALSE ||
      properties.limits.timestampPeriod <= 0)
    return false;

  const auto dev = [&](const char* name) { return get_device(context.device, name); };
  const auto create = reinterpret_cast<PFN_vkCreateQueryPool>(dev("vkCreateQueryPool"));
  state.destroy_pool = reinterpret_cast<PFN_vkDestroyQueryPool>(dev("vkDestroyQueryPool"));
  state.read_query = reinterpret_cast<PFN_vkGetQueryPoolResults>(dev("vkGetQueryPoolResults"));
  state.reset_query = reinterpret_cast<PFN_vkCmdResetQueryPool>(dev("vkCmdResetQueryPool"));
  state.timestamp = reinterpret_cast<PFN_vkCmdWriteTimestamp>(dev("vkCmdWriteTimestamp"));
  state.begin = reinterpret_cast<PFN_vkBeginCommandBuffer>(at("vkBeginCommandBuffer"));
  state.end = reinterpret_cast<PFN_vkEndCommandBuffer>(at("vkEndCommandBuffer"));
  state.dispatch = reinterpret_cast<PFN_vkCmdDispatch>(at("vkCmdDispatch"));
  if (!create || !state.destroy_pool || !state.read_query || !state.reset_query || !state.timestamp ||
      !state.begin || !state.end || !state.dispatch)
    return false;
  const VkQueryPoolCreateInfo info{.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                                   .pNext = nullptr,
                                   .flags = 0,
                                   .queryType = VK_QUERY_TYPE_TIMESTAMP,
                                   .queryCount = kSlots * kQueriesPerSlot,
                                   .pipelineStatistics = 0};
  if (create(context.device, &info, nullptr, &state.pool) != VK_SUCCESS) return false;
  state.get_instance = get;
  state.device = context.device;
  state.timestamp_period = properties.limits.timestampPeriod;
  state.timestamp_mask =
      bits == 64 ? std::numeric_limits<std::uint64_t>::max() : (std::uint64_t{1} << bits) - 1;
  std::fprintf(stderr, "vk-phase timing_ready=1 queue_family=%" PRIu32 " bits=%" PRIu32 " ns_per_tick=%.9g\n",
               context.queue_family, bits, static_cast<double>(state.timestamp_period));
  return true;
}

std::uint64_t elapsed_ticks(std::uint64_t after, std::uint64_t before) {
  return (after - before) & state.timestamp_mask;
}

double microseconds(std::uint64_t ticks) {
  return static_cast<double>(ticks) * static_cast<double>(state.timestamp_period) / 1000;
}

void harvest_blocks(const Marks& sample, std::uint64_t begin_tick, std::uint64_t end_tick) {
  const auto count = sample.plan.count;
  if (count == 0) return;
  if (sample.written != count || sample.seen_groups != sample.expected_groups) {
    warning("frontiere_de_bloc_non_observee", sample.signal);
    return;
  }
  std::array<std::uint64_t, kKirariNcnnMaxPhases> block_ticks{};
  const auto status = state.read_query(state.device, state.pool, first_query(sample) + kBaseQueries, count,
                                       block_ticks.size() * sizeof(block_ticks.front()), block_ticks.data(),
                                       sizeof(block_ticks.front()), VK_QUERY_RESULT_64_BIT);
  if (status != VK_SUCCESS) {
    warning("horodatage_de_bloc_indisponible_apres_fence", sample.signal);
    return;
  }
  const auto total = elapsed_ticks(end_tick, begin_tick);
  std::uint64_t previous = 0;
  for (std::uint32_t i = 0; i < count; ++i) {
    const auto offset = elapsed_ticks(block_ticks[i], begin_tick);
    if (offset > total || offset < previous) {
      warning("horodatages_de_bloc_non_ordonnes", sample.signal);
      return;
    }
    previous = offset;
  }
  std::uint64_t previous_tick = begin_tick, previous_groups = 0;
  for (std::uint32_t i = 0; i < count; ++i) {
    const auto& phase = sample.plan.phases[i];
    std::fprintf(stderr,
                 "vk-phase-block signal=%" PRIu64 " name=%s first_groups=%" PRIu64 " last_groups=%" PRIu64
                 " first_tick=%" PRIu64 " last_tick=%" PRIu64 " gpu_us=%.3f\n",
                 sample.signal, phase.name.data(), previous_groups, phase.groups, previous_tick,
                 block_ticks[i], microseconds(elapsed_ticks(block_ticks[i], previous_tick)));
    previous_tick = block_ticks[i];
    previous_groups = phase.groups;
  }
}

void harvest(const Marks& sample) {
  if (!sample.ended) {
    warning("enregistrement_non_observe", sample.signal);
    return;
  }
  const bool tail = sample.tail && sample.seen_groups == sample.expected_groups;
  if (sample.seen_groups != sample.expected_groups) warning("total_groupes_different", sample.signal);
  std::array<std::uint64_t, kBaseQueries> ticks{};
  const std::uint32_t count = tail ? kBaseQueries : 2;
  const auto status = state.read_query(state.device, state.pool, first_query(sample), count, sizeof(ticks),
                                       ticks.data(), sizeof(ticks.front()), VK_QUERY_RESULT_64_BIT);
  if (status != VK_SUCCESS) {
    warning("horodatage_indisponible_apres_fence", sample.signal);
    return;
  }
  const double total = microseconds(elapsed_ticks(ticks[1], ticks[0]));
  // Les stages de timestamps peuvent produire des marques concurrentes ; ne crédite la scission qu'ordonnée.
  const double prefix = tail ? microseconds(elapsed_ticks(ticks[2], ticks[0])) : -1;
  const bool split = tail && prefix <= total;
  std::fprintf(stderr,
               "vk-phase signal=%" PRIu64 " wait=%" PRIu64 " groups=%" PRIu64 " dispatches=%" PRIu32
               " last_groups=%" PRIu64 " first_tick=%" PRIu64 " last_tick=%" PRIu64 " planned_blocks=%" PRIu32
               " gpu_us=%.3f prefix_us=%.3f tail_us=%.3f\n",
               sample.signal, sample.wait, sample.seen_groups, sample.dispatches, sample.last_groups,
               ticks[0], ticks[1], sample.plan.count, total, split ? prefix : -1,
               split ? total - prefix : -1);
  harvest_blocks(sample, ticks[0], ticks[1]);
}

}  // namespace

extern "C" __attribute__((visibility("default"))) int kirari_ncnn_phase_plan(
    const void* compute, const KirariNcnnPhaseBoundary* marks, std::uint32_t count) noexcept {
  if (!compute || !marks || count == 0 || count > kKirariNcnnMaxPhases) return -1;
  Plan plan{.owner = compute, .count = count, .phases = {}};
  std::uint64_t previous = 0;
  for (std::uint32_t i = 0; i < count; ++i) {
    if (!marks[i].name || marks[i].after_groups <= previous) return -1;
    const std::string_view name = marks[i].name;
    auto& phase = plan.phases[i];
    if (name.empty() || name.size() >= phase.name.size() ||
        name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") !=
            std::string_view::npos)
      return -1;
    std::memcpy(phase.name.data(), name.data(), name.size());
    phase.groups = marks[i].after_groups;
    previous = phase.groups;
  }
  awaiting = plan;
  return 0;
}

namespace ncnn {

int adopt_gpu_instance(const BorrowedVulkanContext& context) {
  using Fn = int (*)(const BorrowedVulkanContext&);
  static const auto real = next<Fn>("_ZN4ncnn18adopt_gpu_instanceERKNS_21BorrowedVulkanContextE");
  if (!initialize(context)) {
    warning("requetes_timestamp_indisponibles");
    return real(context);
  }
  auto delegated = context;
  delegated.get_instance_proc_addr = ncnn_gipa;
  const int result = real(delegated);
  if (result != 0) {
    state.destroy_pool(state.device, state.pool, nullptr);
    state.pool = VK_NULL_HANDLE;
  }
  return result;
}

VkResult VkCompute::submit_async(const VkComputeTimelinePoint* wait, const VkComputeTimelinePoint& signal) {
  using Fn = VkResult (*)(VkCompute*, const VkComputeTimelinePoint*, const VkComputeTimelinePoint&);
  static const auto real = next<Fn>("_ZN4ncnn9VkCompute12submit_asyncEPKNS_22VkComputeTimelinePointERS2_");
  if (!state.pool || active) return real(this, wait, signal);
  Marks sample{.signal = signal.value,
               .wait = wait ? wait->value : 0,
               .expected_groups = pending_dispatch_total(),
               .index = kSlots};
  if (awaiting.owner == this) {
    sample.plan = std::exchange(awaiting, {});
    if (sample.plan.phases[sample.plan.count - 1].groups > sample.expected_groups) {
      warning("plan_plus_long_que_la_soumission", sample.signal);
      sample.plan = {};
    }
  }
  {
    const std::lock_guard lock(state.mutex);
    for (std::uint32_t i = 0; i < kSlots; ++i) {
      if (!state.used.test(i)) {
        state.used.set(i);
        sample.index = i;
        break;
      }
    }
  }
  if (sample.index == kSlots) {
    warning("pool_timestamp_plein", sample.signal);
    return real(this, wait, signal);
  }
  active = &sample;
  const auto result = real(this, wait, signal);
  active = nullptr;
  const std::lock_guard lock(state.mutex);
  if (result == VK_SUCCESS && sample.cmd) {
    const auto [_, inserted] = state.pending.emplace(this, sample);
    if (!inserted) warning("soumission_precedente_non_retraitee", sample.signal);
  } else {
    state.used.reset(sample.index);
    if (result == VK_SUCCESS) warning("command_buffer_non_observe", sample.signal);
  }
  return result;
}

VkResult VkCompute::wait_async(std::uint64_t timeout_ns) {
  using Fn = VkResult (*)(VkCompute*, std::uint64_t);
  static const auto real = next<Fn>("_ZN4ncnn9VkCompute10wait_asyncEm");
  const auto result = real(this, timeout_ns);
  if (result != VK_SUCCESS || !state.pool) return result;
  const std::lock_guard lock(state.mutex);
  if (const auto found = state.pending.find(this); found != state.pending.end()) {
    harvest(found->second);
    state.used.reset(found->second.index);
    state.pending.erase(found);
  }
  return result;
}

void destroy_gpu_instance() {
  static const auto real = next<void (*)()>("_ZN4ncnn20destroy_gpu_instanceEv");
  real();
  if (!state.pool) return;
  const std::lock_guard lock(state.mutex);
  if (state.used.none()) {
    state.destroy_pool(state.device, state.pool, nullptr);
  } else {
    warning("pool_timestamp_conserve_soumissions_non_retraitees");
  }
  state.pending.clear();
  state.used.reset();
  state.pool = VK_NULL_HANDLE;
}

}  // namespace ncnn
