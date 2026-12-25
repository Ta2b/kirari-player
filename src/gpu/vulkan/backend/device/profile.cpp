#include "gpu/vulkan/backend/device/profile.h"

#include <algorithm>
#include <format>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/net/conv_matrix.h"
#include "gpu/vulkan/backend/net/conv_resident.h"

namespace kirari::gpu::vk {
namespace {

// VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT / _E5M2_EXT (VK_EXT_shader_float8), missing from older headers: values of
// the extension.
constexpr auto kComponentFloat8E4M3 = static_cast<VkComponentTypeKHR>(1000491002);
constexpr auto kComponentFloat8E5M2 = static_cast<VkComponentTypeKHR>(1000491003);

std::string_view component(VkComponentTypeKHR type) {
  if (type == kComponentFloat8E4M3) return "e4m3";
  if (type == kComponentFloat8E5M2) return "e5m2";
  switch (type) {
    case VK_COMPONENT_TYPE_FLOAT16_KHR:
      return "f16";
    case VK_COMPONENT_TYPE_FLOAT32_KHR:
      return "f32";
    case VK_COMPONENT_TYPE_SINT8_KHR:
      return "s8";
    case VK_COMPONENT_TYPE_UINT8_KHR:
      return "u8";
    case VK_COMPONENT_TYPE_SINT32_KHR:
      return "s32";
    case VK_COMPONENT_TYPE_UINT32_KHR:
      return "u32";
    default:
      return "?";
  }
}

// One m × 16 × 16 tile per subgroup, A and B of type inputs, sums and result of type sums.
bool offers_tile(std::span<const VkCooperativeMatrixPropertiesKHR> properties, VkComponentTypeKHR inputs,
                 VkComponentTypeKHR sums, std::uint32_t m = 16) {
  return std::ranges::any_of(properties, [&](const VkCooperativeMatrixPropertiesKHR& p) {
    return p.MSize == m && p.NSize == 16 && p.KSize == 16 && p.AType == inputs && p.BType == inputs &&
           p.CType == sums && p.ResultType == sums && p.scope == VK_SCOPE_SUBGROUP_KHR;
  });
}

MatrixTiles query_matrix_tiles(const VkContext& context) {
  const auto query = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
      context.get_instance_proc_addr()(context.instance(),
                                       "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
  if (query == nullptr) return {};
  std::uint32_t count = 0;
  if (query(context.physical_device(), &count, nullptr) != VK_SUCCESS || count == 0) return {};
  std::vector<VkCooperativeMatrixPropertiesKHR> properties(
      count, VkCooperativeMatrixPropertiesKHR{.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
  if (query(context.physical_device(), &count, properties.data()) != VK_SUCCESS) return {};
  properties.resize(count);
  return matrix_tiles(properties);
}

}  // namespace

MatrixTiles matrix_tiles(std::span<const VkCooperativeMatrixPropertiesKHR> properties) {
  const auto tile = [&](VkComponentTypeKHR sums, std::uint32_t m) {
    return offers_tile(properties, VK_COMPONENT_TYPE_FLOAT16_KHR, sums, m);
  };
  // All the driver's tiles in the log ("8×8×16 f16→f32" of the Arc A, which no kernel tiles), rather than
  // assuming 16 × 16 × 16.
  std::string shapes;
  for (const VkCooperativeMatrixPropertiesKHR& p : properties) {
    if (p.scope != VK_SCOPE_SUBGROUP_KHR) continue;
    const std::string shape =
        std::format("{}×{}×{} {}→{}", p.MSize, p.NSize, p.KSize, component(p.AType), component(p.ResultType));
    if (shapes.find(shape) == std::string::npos) shapes += (shapes.empty() ? "" : ", ") + shape;
  }
  return {.f32_sums = tile(VK_COMPONENT_TYPE_FLOAT32_KHR, 16),
          .f16_sums = tile(VK_COMPONENT_TYPE_FLOAT16_KHR, 16),
          .f8_e4m3 = offers_tile(properties, kComponentFloat8E4M3, VK_COMPONENT_TYPE_FLOAT32_KHR),
          .m8_f32_sums = tile(VK_COMPONENT_TYPE_FLOAT32_KHR, 8),
          .shapes = std::move(shapes)};
}

DeviceProfile profile_device(const VkContext& context) {
  const DeviceCaps& caps = context.caps();
  DeviceProfile profile;
  profile.family = detect_family(caps.vendor_id, caps.device_id, caps.type == VK_PHYSICAL_DEVICE_TYPE_CPU,
                                 caps.device_name);
  profile.driver = driver_kind(caps.driver_name);
  const Features& f = caps.enabled;
  const bool matrix_features = f.cooperative_matrix && f.vulkan_memory_model && f.storage_buffer_16bit &&
                               f.shader_float16 && caps.subgroup_size > 0;
  const MatrixTiles tiles = matrix_features ? query_matrix_tiles(context) : MatrixTiles{};
  profile.family = family_from_tiles(profile.family, caps.device_name, tiles.f32_sums, tiles.f8_e4m3);
  profile.matrix_hardware = tiles.f32_sums;
  profile.matrix_shapes = tiles.shapes;
  profile.matrix_allowed = matrix_units_allowed(profile.family, profile.driver);
  profile.matrix_unlisted = matrix_units_unlisted(profile.family, profile.driver);
  const bool offered = profile.matrix_hardware && profile.matrix_allowed;
  const bool sized = f.subgroup_size_control && f.compute_full_subgroups;
  // 8 × 16 × 16 tiles (coopmat_m8): only where the 16 × 16 × 16 tile is missing (nothing changes elsewhere),
  // and where subgroups of 16 can be required (net/conv_m8.h).
  const bool m8 = tiles.m8_f32_sums && !tiles.f32_sums && profile.matrix_allowed && sized &&
                  caps.min_subgroup_size <= 16 && caps.max_subgroup_size >= 16;
  profile.target = net::Target{.f16_storage = f.storage_buffer_16bit,
                               .f16_math = f.storage_buffer_16bit && f.shader_float16,
                               .matrix_units = offered,
                               .matrix_first = offered && !profile.matrix_unlisted,
                               .matrix_f16_acc = offered && tiles.f16_sums,
                               .matrix_m8 = m8,
                               .matrix_f16_sums_wide = offered && profile.family == GpuFamily::AmdRdna3,
                               .direct_two_pixels = profile.family == GpuFamily::IntelXeLp ||
                                                    profile.family == GpuFamily::IntelXeLpg ||
                                                    profile.family == GpuFamily::IntelAlchemist,
                               .nvidia_tiles = profile.driver == DriverKind::NvidiaProprietary,
                               .subgroup_size = caps.subgroup_size,
                               // Size required only with full subgroups guaranteed.
                               .subgroup_min = sized ? caps.min_subgroup_size : 0,
                               .subgroup_max = sized ? caps.max_subgroup_size : 0,
                               .max_push_constants = caps.max_push_constants,
                               .max_shared_memory = caps.max_shared_memory,
                               .max_workgroup_invocations = caps.max_workgroup_invocations,
                               .max_workgroup_count_x = caps.max_workgroup_count[0],
                               .storage_alignment = static_cast<std::uint32_t>(
                                   std::max<VkDeviceSize>(caps.min_storage_buffer_alignment, 4))};
  // driverVersion is encoded differently by each vendor: it goes in raw, with a readable driverInfo.
  profile.stable_key = std::format("{:04x}:{:04x}:{}", caps.vendor_id, caps.device_id, caps.driver_name);
  profile.driver_build = std::format("{}:{:08x}", caps.driver_info, caps.driver_version);
  profile.key = std::format("{}:{}", profile.stable_key, profile.driver_build);
  return profile;
}

void drop_matrices(DeviceProfile& profile) {
  profile.matrix_hardware = false;
  profile.matrix_shapes.clear();
  net::Target& t = profile.target;
  t.matrix_units = t.matrix_first = t.matrix_f16_acc = t.matrix_m8 = t.matrix_f16_sums_wide = false;
  profile.stable_key += ":sans-matrices";
  profile.key += ":sans-matrices";
}

bool drop_matrix_m8(DeviceProfile& profile) {
  if (!profile.target.matrix_m8) return false;
  profile.target.matrix_m8 = false;
  profile.stable_key += ":sans-m8";
  profile.key += ":sans-m8";
  return true;
}

bool allow_weights_columns(DeviceProfile& profile) {
  if (!matrix_b_columns_suited(profile.family) || !profile.target.matrix_units) return false;
  profile.target.weights_columns = true;
  profile.stable_key += ":poids-colonnes";
  profile.key += ":poids-colonnes";
  return true;
}

void set_lowering_recipe(DeviceProfile& profile, bool net::Target::* flag, std::string_view suffix) {
  profile.target.*flag = true;
  const std::string tail = std::format(":{}", suffix);
  profile.stable_key += tail;
  profile.key += tail;
}

void take_lowering_recipes(DeviceProfile& profile) {
  if (!profile.target.matrix_units) return;
  set_lowering_recipe(profile, &net::Target::store16, "ecritures-16o");
  set_lowering_recipe(profile, &net::Target::tile_weights, "poids-tuiles");
  if (cn_wino_first_suited(profile.family))
    set_lowering_recipe(profile, &net::Target::wino_cn, "wino-cn-hors64");
}

bool take_f16_dot2(DeviceProfile& profile, bool extension, bool glsl) {
  if (!profile.target.f16_math || (!extension && !glsl)) return false;
  set_lowering_recipe(profile, &net::Target::f16_dot2, "dot2-f16");
  if (glsl) set_lowering_recipe(profile, &net::Target::f16_dot2_glsl, "glsl");
  return true;
}

bool take_resident(DeviceProfile& profile, bool subgroup_shuffle, bool forced) {
  const net::Target& t = profile.target;
  const bool seen = profile.driver == DriverKind::Radv || profile.driver == DriverKind::NvidiaProprietary;
  if (!seen && !forced) return false;
  if (!subgroup_shuffle || t.matrix_units || !t.f16_math || net::detail::resident_lanes(t) == 0) return false;
  set_lowering_recipe(profile, &net::Target::resident, "resident");
  return true;
}

bool take_lane_wino(DeviceProfile& profile, bool forced) {
  const net::Target& t = profile.target;
  if (profile.driver != DriverKind::Radv && !forced) return false;
  if (t.matrix_units || !t.f16_math || net::detail::resident_lanes(t) == 0) return false;
  set_lowering_recipe(profile, &net::Target::lane_wino, "wino-voies");
  return true;
}

bool take_matrix_wino(DeviceProfile& profile, bool forced) {
  net::Target& t = profile.target;
  if (profile.driver != DriverKind::Radv && !forced) return false;
  if (!t.matrix_units || !t.f16_math || net::detail::matrix_subgroup(t) != 32) return false;
  t.matrix_b_columns = matrix_b_columns_suited(profile.family);
  set_lowering_recipe(profile, &net::Target::matrix_wino, "wino-matrices");
  return true;
}

void set_f16p_flush(DeviceProfile& profile, std::uint32_t channels) {
  profile.target.f16p_flush = channels;
  const std::string suffix = std::format(":vidage-f16p-{}", channels);
  profile.stable_key += suffix;
  profile.key += suffix;
}

}  // namespace kirari::gpu::vk
