// Généré par kirari_add_spirv(kirari_vk_backend) : ne pas modifier.
#include "kirari_vk_backend_spirv.h"

#include <array>

namespace kirari::gpu::vk::net::spirv {
namespace {

constexpr std::uint32_t k_net_avg_pool[] = {
#include "net_avg_pool.spv.inc"
};
constexpr std::uint32_t k_net_binary[] = {
#include "net_binary.spv.inc"
};
constexpr std::uint32_t k_net_conv[] = {
#include "net_conv.spv.inc"
};
constexpr std::uint32_t k_net_conv_reduce[] = {
#include "net_conv_reduce.spv.inc"
};
constexpr std::uint32_t k_net_conv_transpose[] = {
#include "net_conv_transpose.spv.inc"
};
constexpr std::uint32_t k_net_copy[] = {
#include "net_copy.spv.inc"
};
constexpr std::uint32_t k_net_depth_space[] = {
#include "net_depth_space.spv.inc"
};
constexpr std::uint32_t k_net_grid_sample[] = {
#include "net_grid_sample.spv.inc"
};
constexpr std::uint32_t k_net_pad[] = {
#include "net_pad.spv.inc"
};
constexpr std::uint32_t k_net_reduce_mean[] = {
#include "net_reduce_mean.spv.inc"
};
constexpr std::uint32_t k_net_resize[] = {
#include "net_resize.spv.inc"
};
constexpr std::uint32_t k_net_unary[] = {
#include "net_unary.spv.inc"
};
constexpr std::uint32_t k_ring_load[] = {
#include "ring_load.spv.inc"
};
constexpr std::uint32_t k_ring_store[] = {
#include "ring_store.spv.inc"
};
constexpr std::uint32_t k_net_conv_coopmat_fp8_f16[] = {
#include "net_conv_coopmat_fp8_f16.spv.inc"
};
constexpr std::uint32_t k_net_conv_f16p[] = {
#include "net_conv_f16p.spv.inc"
};
constexpr std::uint32_t k_net_conv_coopmat_f16[] = {
#include "net_conv_coopmat_f16.spv.inc"
};
constexpr std::uint32_t k_net_conv_coopmat_acc16[] = {
#include "net_conv_coopmat_acc16.spv.inc"
};
constexpr std::uint32_t k_net_conv_coopmat_m8_f16[] = {
#include "net_conv_coopmat_m8_f16.spv.inc"
};
constexpr std::uint32_t k_net_conv_coopmat_int8_f16[] = {
#include "net_conv_coopmat_int8_f16.spv.inc"
};
constexpr std::uint32_t k_net_conv_wino_f16[] = {
#include "net_conv_wino_f16.spv.inc"
};
constexpr std::uint32_t k_net_conv_wino_f16p[] = {
#include "net_conv_wino_f16p.spv.inc"
};
constexpr std::uint32_t k_net_avg_pool_f16[] = {
#include "net_avg_pool_f16.spv.inc"
};
constexpr std::uint32_t k_net_binary_f16[] = {
#include "net_binary_f16.spv.inc"
};
constexpr std::uint32_t k_net_conv_f16[] = {
#include "net_conv_f16.spv.inc"
};
constexpr std::uint32_t k_net_conv_reduce_f16[] = {
#include "net_conv_reduce_f16.spv.inc"
};
constexpr std::uint32_t k_net_conv_transpose_f16[] = {
#include "net_conv_transpose_f16.spv.inc"
};
constexpr std::uint32_t k_net_copy_f16[] = {
#include "net_copy_f16.spv.inc"
};
constexpr std::uint32_t k_net_depth_space_f16[] = {
#include "net_depth_space_f16.spv.inc"
};
constexpr std::uint32_t k_net_grid_sample_f16[] = {
#include "net_grid_sample_f16.spv.inc"
};
constexpr std::uint32_t k_net_pad_f16[] = {
#include "net_pad_f16.spv.inc"
};
constexpr std::uint32_t k_net_reduce_mean_f16[] = {
#include "net_reduce_mean_f16.spv.inc"
};
constexpr std::uint32_t k_net_resize_f16[] = {
#include "net_resize_f16.spv.inc"
};
constexpr std::uint32_t k_net_unary_f16[] = {
#include "net_unary_f16.spv.inc"
};
constexpr std::uint32_t k_ring_load_f16[] = {
#include "ring_load_f16.spv.inc"
};
constexpr std::uint32_t k_ring_store_f16[] = {
#include "ring_store_f16.spv.inc"
};

constexpr std::array kShaders{
    SpirvShader{"net_avg_pool", k_net_avg_pool},
    SpirvShader{"net_binary", k_net_binary},
    SpirvShader{"net_conv", k_net_conv},
    SpirvShader{"net_conv_reduce", k_net_conv_reduce},
    SpirvShader{"net_conv_transpose", k_net_conv_transpose},
    SpirvShader{"net_copy", k_net_copy},
    SpirvShader{"net_depth_space", k_net_depth_space},
    SpirvShader{"net_grid_sample", k_net_grid_sample},
    SpirvShader{"net_pad", k_net_pad},
    SpirvShader{"net_reduce_mean", k_net_reduce_mean},
    SpirvShader{"net_resize", k_net_resize},
    SpirvShader{"net_unary", k_net_unary},
    SpirvShader{"ring_load", k_ring_load},
    SpirvShader{"ring_store", k_ring_store},
    SpirvShader{"net_conv_coopmat_fp8_f16", k_net_conv_coopmat_fp8_f16},
    SpirvShader{"net_conv_f16p", k_net_conv_f16p},
    SpirvShader{"net_conv_coopmat_f16", k_net_conv_coopmat_f16},
    SpirvShader{"net_conv_coopmat_acc16", k_net_conv_coopmat_acc16},
    SpirvShader{"net_conv_coopmat_m8_f16", k_net_conv_coopmat_m8_f16},
    SpirvShader{"net_conv_coopmat_int8_f16", k_net_conv_coopmat_int8_f16},
    SpirvShader{"net_conv_wino_f16", k_net_conv_wino_f16},
    SpirvShader{"net_conv_wino_f16p", k_net_conv_wino_f16p},
    SpirvShader{"net_avg_pool_f16", k_net_avg_pool_f16},
    SpirvShader{"net_binary_f16", k_net_binary_f16},
    SpirvShader{"net_conv_f16", k_net_conv_f16},
    SpirvShader{"net_conv_reduce_f16", k_net_conv_reduce_f16},
    SpirvShader{"net_conv_transpose_f16", k_net_conv_transpose_f16},
    SpirvShader{"net_copy_f16", k_net_copy_f16},
    SpirvShader{"net_depth_space_f16", k_net_depth_space_f16},
    SpirvShader{"net_grid_sample_f16", k_net_grid_sample_f16},
    SpirvShader{"net_pad_f16", k_net_pad_f16},
    SpirvShader{"net_reduce_mean_f16", k_net_reduce_mean_f16},
    SpirvShader{"net_resize_f16", k_net_resize_f16},
    SpirvShader{"net_unary_f16", k_net_unary_f16},
    SpirvShader{"ring_load_f16", k_ring_load_f16},
    SpirvShader{"ring_store_f16", k_ring_store_f16},
};

}  // namespace

std::span<const SpirvShader> shaders() {
  return kShaders;
}

std::span<const std::uint32_t> words(std::string_view name) {
  for (const SpirvShader& shader : kShaders) {
    if (shader.name == name) return shader.words;
  }
  return {};
}

}  // namespace kirari::gpu::vk::net::spirv
