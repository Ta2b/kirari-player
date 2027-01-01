#include "gpu/vulkan/backend/device/profile.h"

#include <algorithm>
#include <format>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/net/conv_matrix.h"
#include "gpu/vulkan/backend/net/conv_relay.h"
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

// One m × n × k tile per subgroup, A and B of type inputs, sums and result of type sums.
bool offers_tile(std::span<const VkCooperativeMatrixPropertiesKHR> properties, VkComponentTypeKHR inputs,
                 VkComponentTypeKHR sums, std::uint32_t m = 16, std::uint32_t n = 16, std::uint32_t k = 16) {
  return std::ranges::any_of(properties, [&](const VkCooperativeMatrixPropertiesKHR& p) {
    return p.MSize == m && p.NSize == n && p.KSize == k && p.AType == inputs && p.BType == inputs &&
           p.CType == sums && p.ResultType == sums && p.scope == VK_SCOPE_SUBGROUP_KHR;
  });
}

// The kernels of DeviceProfile::matrix_lanes have a subgroup wait for another of its group, which NVIDIA's
// processors from Turing on let advance side by side; their tiles go round in up to 48 KB of shared memory.
bool lanes_offered(const DeviceProfile& profile, const DeviceCaps& caps, const MatrixTiles& tiles) {
  const Features& f = caps.enabled;
  const bool family = profile.family == GpuFamily::NvidiaTuring ||
                      profile.family == GpuFamily::NvidiaAmpere || profile.family == GpuFamily::NvidiaAda ||
                      profile.family == GpuFamily::NvidiaBlackwell;
  return family && profile.driver == DriverKind::NvidiaProprietary && tiles.f16_sums && tiles.s8_s32_sums &&
         f.shader_int8 && f.buffer_device_address && f.subgroup_size_control && f.compute_full_subgroups &&
         caps.min_subgroup_size <= 32 && caps.max_subgroup_size >= 32 && caps.compute_units > 0 &&
         caps.max_shared_memory >= 48U * 1024U && caps.max_workgroup_invocations >= 512;
}

// Eight subgroups to a group, tiles and half columns in up to 42 KB of shared memory.
MatrixColumns columns_offered(const DeviceProfile& profile, const DeviceCaps& caps) {
  const Features& f = caps.enabled;
  if (!profile.matrix_hardware || !profile.matrix_allowed || profile.matrix_lanes ||
      !f.buffer_device_address || !f.subgroup_size_control || !f.compute_full_subgroups ||
      !caps.subgroup_shuffle || caps.min_subgroup_size > 32 || caps.max_subgroup_size < 32 ||
      caps.max_shared_memory < 48U * 1024U || caps.max_workgroup_invocations < 256)
    return MatrixColumns::None;
  return profile.driver == DriverKind::Radv && profile.family == GpuFamily::AmdRdna4 ? MatrixColumns::Held
                                                                                     : MatrixColumns::Stored;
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
  const auto tile = [&](VkComponentTypeKHR sums, std::uint32_t m, std::uint32_t n, std::uint32_t k = 16) {
    return offers_tile(properties, VK_COMPONENT_TYPE_FLOAT16_KHR, sums, m, n, k);
  };
  constexpr auto kFloat = VK_COMPONENT_TYPE_FLOAT32_KHR, kHalf = VK_COMPONENT_TYPE_FLOAT16_KHR;
  // All the driver's tiles in the log, rather than assuming 16 × 16 × 16.
  std::string shapes;
  for (const VkCooperativeMatrixPropertiesKHR& p : properties) {
    if (p.scope != VK_SCOPE_SUBGROUP_KHR) continue;
    const std::string shape =
        std::format("{}×{}×{} {}→{}", p.MSize, p.NSize, p.KSize, component(p.AType), component(p.ResultType));
    if (shapes.find(shape) == std::string::npos) shapes += (shapes.empty() ? "" : ", ") + shape;
  }
  return {.f32_sums = tile(kFloat, 16, 16),
          .f16_sums = tile(kHalf, 16, 16),
          .s8_s32_sums =
              offers_tile(properties, VK_COMPONENT_TYPE_SINT8_KHR, VK_COMPONENT_TYPE_SINT32_KHR, 16, 16, 32),
          .s8_columns = offers_tile(properties, VK_COMPONENT_TYPE_SINT8_KHR, VK_COMPONENT_TYPE_SINT32_KHR),
          .f8_e4m3 = offers_tile(properties, kComponentFloat8E4M3, kFloat),
          .m8_columns = tile(kFloat, 8, 16) ? 16U : (tile(kFloat, 8, 8) ? 8U : 0U),
          .f16_thin = tile(kHalf, 16, 8) && tile(kHalf, 16, 8, 8),
          .by_eight = tile(kFloat, 16, 8, 8) && tile(kHalf, 16, 8, 8),
          .shapes = std::move(shapes)};
}

namespace {

// What names the card from one driver build to the next: its timings and its recipes are kept under it.
std::string stable_key_of(const DeviceCaps& caps, DriverKind driver) {
  std::string key = std::format("{:04x}:{:04x}:{}", caps.vendor_id, caps.device_id, caps.driver_name);
  // KosmicKrisp gives the same device to every chip: a home folder moved to another Mac brings its timings.
  if (driver == DriverKind::KosmicKrisp) key += std::format(":{}", caps.device_name);
  return key;
}

bool few_registers(DriverKind driver) {
  return driver == DriverKind::IntelMesa || driver == DriverKind::IntelWindows ||
         driver == DriverKind::KosmicKrisp;
}

}  // namespace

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
  profile.matrix_lanes = lanes_offered(profile, caps, tiles);
  profile.matrix_columns = columns_offered(profile, caps);
  profile.matrix_bytes = profile.matrix_columns == MatrixColumns::Held && tiles.s8_columns && f.shader_int8;
  const bool sized = f.subgroup_size_control && f.compute_full_subgroups;
  if (!tiles.f32_sums && profile.matrix_allowed && sized && caps.min_subgroup_size <= tiles.m8_columns &&
      tiles.m8_columns <= caps.max_subgroup_size)
    profile.matrix_m8_lanes = tiles.m8_columns;
  profile.matrix_thin =
      offered && tiles.f16_thin && caps.subgroup_shuffle && profile.driver == DriverKind::NvidiaProprietary;
  profile.target = net::Target{
      .f16_storage = f.storage_buffer_16bit,
      // Pascal runs float16 at 1/64 of the speed of float, where its driver lists it.
      .f16_math = f.storage_buffer_16bit && f.shader_float16 && profile.family != GpuFamily::NvidiaPascal,
      .matrix_units = offered,
      .matrix_first = offered && !profile.matrix_unlisted,
      .matrix_f16_acc = offered && tiles.f16_sums,
      .matrix_f16_sums_wide = offered && profile.family == GpuFamily::AmdRdna3,
      .matrix_by_eight = offered && tiles.by_eight && profile.family == GpuFamily::NvidiaTuring,
      .matrix_lanes = offered && profile.matrix_lanes,
      .direct_two_pixels = profile.family == GpuFamily::IntelXeLp ||
                           profile.family == GpuFamily::IntelXeLpg ||
                           profile.family == GpuFamily::IntelAlchemist,
      .few_registers = few_registers(profile.driver),
      .nvidia_tiles = profile.driver == DriverKind::NvidiaProprietary,
      .subgroup_size = caps.subgroup_size,
      // Size required only with full subgroups guaranteed.
      .subgroup_min = sized ? caps.min_subgroup_size : 0,
      .subgroup_max = sized ? caps.max_subgroup_size : 0,
      .max_push_constants = caps.max_push_constants,
      .max_shared_memory = caps.max_shared_memory,
      .compute_units = caps.compute_units,
      .max_workgroup_invocations = caps.max_workgroup_invocations,
      .max_workgroup_count_x = caps.max_workgroup_count[0],
      .storage_alignment =
          static_cast<std::uint32_t>(std::max<VkDeviceSize>(caps.min_storage_buffer_alignment, 4))};
  profile.target.matrix_i8_columns = profile.matrix_bytes;
  profile.target.integer_dot_product = f.integer_dot_product && f.shader_int8;
  // driverVersion is encoded differently by each vendor: it goes in raw, with a readable driverInfo.
  profile.stable_key = stable_key_of(caps, profile.driver);
  profile.driver_build = std::format("{}:{:08x}", caps.driver_info, caps.driver_version);
  profile.key = std::format("{}:{}", profile.stable_key, profile.driver_build);
  return profile;
}

void drop_matrices(DeviceProfile& profile) {
  profile.matrix_hardware = false;
  profile.matrix_lanes = false;
  profile.matrix_columns = MatrixColumns::None;
  profile.matrix_bytes = false;
  profile.matrix_shapes.clear();
  net::Target& t = profile.target;
  t.matrix_units = t.matrix_first = t.matrix_f16_acc = t.matrix_f16_sums_wide = t.matrix_by_eight = false;
  t.matrix_lanes = false;
  t.matrix_i8_columns = false;
  profile.matrix_m8_lanes = t.matrix_m8 = 0;
  profile.matrix_thin = false;
  profile.stable_key += ":sans-matrices";
  profile.key += ":sans-matrices";
}

bool allow_weights_columns(DeviceProfile& profile) {
  if (!matrix_b_columns_suited(profile.family) || !profile.target.matrix_units) return false;
  profile.target.weights_columns = true;
  profile.stable_key += ":poids-colonnes";
  profile.key += ":poids-colonnes";
  return true;
}

namespace {

// Artifacts and measurements apart from those of the card without what suffix names.
void separate_keys(DeviceProfile& profile, std::string_view suffix) {
  const std::string tail = std::format(":{}", suffix);
  profile.stable_key += tail;
  profile.key += tail;
}

}  // namespace

void set_lowering_recipe(DeviceProfile& profile, bool net::Target::* flag, std::string_view suffix) {
  profile.target.*flag = true;
  separate_keys(profile, suffix);
}

void take_lowering_recipes(DeviceProfile& profile) {
  if (!profile.target.matrix_units) return;
  set_lowering_recipe(profile, &net::Target::store16, "ecritures-16o");
  set_lowering_recipe(profile, &net::Target::tile_weights, "poids-tuiles");
  if (cn_wino_first_suited(profile.family))
    set_lowering_recipe(profile, &net::Target::wino_cn, "wino-cn-hors64");
}

bool take_f16_dot2(DeviceProfile& profile, bool extension, bool glsl) {
  glsl = glsl || (!extension && profile.driver == DriverKind::KosmicKrisp);
  if (!profile.target.f16_math || (!extension && !glsl)) return false;
  set_lowering_recipe(profile, &net::Target::f16_dot2, "dot2-f16");
  if (glsl) set_lowering_recipe(profile, &net::Target::f16_dot2_glsl, "glsl");
  return true;
}

bool take_resident(DeviceProfile& profile, bool subgroup_shuffle, bool forced) {
  const net::Target& t = profile.target;
  const bool seen = profile.driver == DriverKind::Radv || profile.driver == DriverKind::NvidiaProprietary ||
                    profile.driver == DriverKind::KosmicKrisp;
  if (!seen && !forced) return false;
  if (!subgroup_shuffle || t.matrix_units || !t.f16_math || net::detail::resident_lanes(t) == 0) return false;
  set_lowering_recipe(profile, &net::Target::resident, "resident");
  return true;
}

bool take_resident_floats(DeviceProfile& profile, bool forced) {
  const net::Target& t = profile.target;
  if (profile.driver != DriverKind::NvidiaProprietary && !forced) return false;
  if (t.matrix_units || t.f16_math || !t.f16_storage) return false;
  set_lowering_recipe(profile, &net::Target::resident_floats, "resident-floats");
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
  t.matrix_float_pace = profile.family == GpuFamily::AmdRdna3;
  t.matrix_columns_held = profile.matrix_columns == MatrixColumns::Held;
  t.matrix_window = true;
  set_lowering_recipe(profile, &net::Target::matrix_wino, "wino-columns-windows");
  return true;
}

bool take_matrix_window(DeviceProfile& profile) {
  const net::Target& t = profile.target;
  if (profile.driver != DriverKind::NvidiaProprietary || t.matrix_window) return false;
  if (!t.matrix_units || !t.f16_math || net::detail::matrix_subgroup(t) != 32) return false;
  set_lowering_recipe(profile, &net::Target::matrix_window, "windows");
  return true;
}

bool take_matrix_resident(DeviceProfile& profile, bool forced) {
  const net::Target& t = profile.target;
  if (profile.driver != DriverKind::NvidiaProprietary && profile.driver != DriverKind::Radv && !forced)
    return false;
  if (!t.matrix_units || !t.f16_math || net::detail::matrix_subgroup(t) != 32) return false;
  set_lowering_recipe(profile, &net::Target::matrix_resident, "matrices-registres");
  return true;
}

bool take_matrix_m8(DeviceProfile& profile, bool forced) {
  if (profile.matrix_m8_lanes == 0 || (profile.driver != DriverKind::IntelMesa && !forced)) return false;
  profile.target.matrix_m8 = profile.matrix_m8_lanes;
  separate_keys(profile, "matrices-8-rangs");
  return true;
}

bool take_relay(DeviceProfile& profile) {
  const net::Target& t = profile.target;
  const bool multiplies = profile.family == GpuFamily::NvidiaTuring
                              ? t.matrix_by_eight
                              : profile.matrix_thin && (profile.family == GpuFamily::NvidiaAmpere ||
                                                        profile.family == GpuFamily::NvidiaAda ||
                                                        profile.family == GpuFamily::NvidiaBlackwell);
  if (!multiplies || profile.driver != DriverKind::NvidiaProprietary) return false;
  if (!t.matrix_units || !t.f16_math || t.subgroup_size != 32 || t.compute_units == 0 ||
      t.max_shared_memory < net::detail::kRelaySharedBytes ||
      t.max_workgroup_invocations < net::detail::kRelayInvocations)
    return false;
  set_lowering_recipe(profile, &net::Target::relay, "poids-en-registres");
  return true;
}

void set_f16p_flush(DeviceProfile& profile, std::uint32_t channels) {
  profile.target.f16p_flush = channels;
  separate_keys(profile, std::format("vidage-f16p-{}", channels));
}

}  // namespace kirari::gpu::vk
