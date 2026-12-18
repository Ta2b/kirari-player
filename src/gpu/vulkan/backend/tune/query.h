// Timestamp queries of the network engine, shared by the autotuner (duration of a single kernel) and the
// dispatch profile (tune/profile.h): functions loaded outside the base's tables, compute queue support, pool
// destroyed with its object.
#pragma once

#include <cstdint>

#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/refuse.h"
#include "gpu/vulkan/compute/vulkan.h"

namespace kirari::gpu::vk::net {

// Timestamp query functions, outside the base's tables.
struct QueryFunctions {
  PFN_vkCreateQueryPool create = nullptr;
  PFN_vkDestroyQueryPool destroy = nullptr;
  PFN_vkCmdResetQueryPool reset = nullptr;
  PFN_vkCmdWriteTimestamp write = nullptr;
  PFN_vkGetQueryPoolResults results = nullptr;
};

QueryFunctions query_functions(const VkContext& context);

// What the compute queue offers for timestamps: period of a tick in nanoseconds and number of valid bits of a
// timestamp. period_ns is 0 without timestamps (queue without valid bits, functions missing).
struct TimestampSupport {
  double period_ns = 0.0;
  std::uint32_t valid_bits = 0;
};
TimestampSupport timestamp_support(const VkContext& context);

// Timestamp period of the compute queue in nanoseconds; 0 without timestamps.
double timestamp_period(const VkContext& context);

// Duration in nanoseconds between two timestamps of valid_bits bits (the counter can wrap between the two:
// the difference is taken modulo 2^valid_bits).
double ticks_to_ns(std::uint64_t begin, std::uint64_t end, const TimestampSupport& support);

// Pool of count queries, destroyed with the object.
class QueryPool {
 public:
  QueryPool(const VkContext& context, QueryFunctions fn, std::uint32_t count)
      : context_(context), fn_(fn), count_(count) {}
  QueryPool(const QueryPool&) = delete;
  QueryPool& operator=(const QueryPool&) = delete;
  QueryPool(QueryPool&&) = delete;
  QueryPool& operator=(QueryPool&&) = delete;
  ~QueryPool();
  Done create();
  VkQueryPool handle() const { return pool_; }
  std::uint32_t count() const { return count_; }
  const QueryFunctions& fn() const { return fn_; }

 private:
  const VkContext& context_;
  QueryFunctions fn_;
  std::uint32_t count_;
  VkQueryPool pool_ = VK_NULL_HANDLE;
};

}  // namespace kirari::gpu::vk::net
