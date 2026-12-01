// Généré par kirari_add_spirv(kirari_vk_compute) : ne pas modifier.
#include "kirari_vk_compute_spirv.h"

#include <array>

namespace kirari::gpu::vk::spirv {
namespace {

constexpr std::uint32_t k_deband[] = {
#include "deband.spv.inc"
};
constexpr std::uint32_t k_drba_fused_finish[] = {
#include "drba_fused_finish.spv.inc"
};
constexpr std::uint32_t k_drba_fused_glue[] = {
#include "drba_fused_glue.spv.inc"
};
constexpr std::uint32_t k_drba_fused_post[] = {
#include "drba_fused_post.spv.inc"
};
constexpr std::uint32_t k_drba_fused_pre[] = {
#include "drba_fused_pre.spv.inc"
};
constexpr std::uint32_t k_flow_max[] = {
#include "flow_max.spv.inc"
};
constexpr std::uint32_t k_frame_stats[] = {
#include "frame_stats.spv.inc"
};
constexpr std::uint32_t k_ingest_combine[] = {
#include "ingest_combine.spv.inc"
};
constexpr std::uint32_t k_ingest_combine_planes[] = {
#include "ingest_combine_planes.spv.inc"
};
constexpr std::uint32_t k_output_matrix[] = {
#include "output_matrix.spv.inc"
};
constexpr std::uint32_t k_resample_h[] = {
#include "resample_h.spv.inc"
};
constexpr std::uint32_t k_resample_v[] = {
#include "resample_v.spv.inc"
};
constexpr std::uint32_t k_rgb_pair_diff[] = {
#include "rgb_pair_diff.spv.inc"
};
constexpr std::uint32_t k_rgb_window[] = {
#include "rgb_window.spv.inc"
};
constexpr std::uint32_t k_rgba16_store[] = {
#include "rgba16_store.spv.inc"
};
constexpr std::uint32_t k_rife_constants[] = {
#include "rife_constants.spv.inc"
};
constexpr std::uint32_t k_rife_fused_entry[] = {
#include "rife_fused_entry.spv.inc"
};
constexpr std::uint32_t k_rife_fused_finish[] = {
#include "rife_fused_finish.spv.inc"
};
constexpr std::uint32_t k_rife_fused_glue[] = {
#include "rife_fused_glue.spv.inc"
};
constexpr std::uint32_t k_rife_frames[] = {
#include "rife_frames.spv.inc"
};
constexpr std::uint32_t k_tensor_peak[] = {
#include "tensor_peak.spv.inc"
};
constexpr std::uint32_t k_transfer[] = {
#include "transfer.spv.inc"
};
constexpr std::uint32_t k_pan_global[] = {
#include "pan_global.spv.inc"
};
constexpr std::uint32_t k_warp_blend[] = {
#include "warp_blend.spv.inc"
};
constexpr std::uint32_t k_warp_blend_ring[] = {
#include "warp_blend_ring.spv.inc"
};
constexpr std::uint32_t k_block_diff[] = {
#include "block_diff.spv.inc"
};
constexpr std::uint32_t k_block_diff_planes[] = {
#include "block_diff_planes.spv.inc"
};
constexpr std::uint32_t k_ingest_chroma_h[] = {
#include "ingest_chroma_h.spv.inc"
};
constexpr std::uint32_t k_ingest_chroma_h_planes[] = {
#include "ingest_chroma_h_planes.spv.inc"
};
constexpr std::uint32_t k_output_chroma_v[] = {
#include "output_chroma_v.spv.inc"
};
constexpr std::uint32_t k_scene_diff[] = {
#include "scene_diff.spv.inc"
};
constexpr std::uint32_t k_scene_diff_planes[] = {
#include "scene_diff_planes.spv.inc"
};
constexpr std::uint32_t k_tfix_vk_pool[] = {
#include "tfix_vk_pool.spv.inc"
};
constexpr std::uint32_t k_tfix_vk_pyramid[] = {
#include "tfix_vk_pyramid.spv.inc"
};
constexpr std::uint32_t k_tfix_vk_first[] = {
#include "tfix_vk_first.spv.inc"
};
constexpr std::uint32_t k_tfix_vk_glue[] = {
#include "tfix_vk_glue.spv.inc"
};
constexpr std::uint32_t k_tfix_vk_conf_full[] = {
#include "tfix_vk_conf_full.spv.inc"
};
constexpr std::uint32_t k_tfix_vk_conf[] = {
#include "tfix_vk_conf.spv.inc"
};
constexpr std::uint32_t k_tfix_vk_blend[] = {
#include "tfix_vk_blend.spv.inc"
};
constexpr std::uint32_t k_tfix_vk_half_out[] = {
#include "tfix_vk_half_out.spv.inc"
};
constexpr std::uint32_t k_tfix_vk_flow[] = {
#include "tfix_vk_flow.spv.inc"
};
constexpr std::uint32_t k_yuv_window[] = {
#include "yuv_window.spv.inc"
};
constexpr std::uint32_t k_yuv_window_planes[] = {
#include "yuv_window_planes.spv.inc"
};
constexpr std::uint32_t k_deband_f16[] = {
#include "deband_f16.spv.inc"
};
constexpr std::uint32_t k_drba_fused_finish_f16[] = {
#include "drba_fused_finish_f16.spv.inc"
};
constexpr std::uint32_t k_drba_fused_glue_f16[] = {
#include "drba_fused_glue_f16.spv.inc"
};
constexpr std::uint32_t k_drba_fused_post_f16[] = {
#include "drba_fused_post_f16.spv.inc"
};
constexpr std::uint32_t k_drba_fused_pre_f16[] = {
#include "drba_fused_pre_f16.spv.inc"
};
constexpr std::uint32_t k_flow_max_f16[] = {
#include "flow_max_f16.spv.inc"
};
constexpr std::uint32_t k_frame_stats_f16[] = {
#include "frame_stats_f16.spv.inc"
};
constexpr std::uint32_t k_ingest_combine_f16[] = {
#include "ingest_combine_f16.spv.inc"
};
constexpr std::uint32_t k_ingest_combine_planes_f16[] = {
#include "ingest_combine_planes_f16.spv.inc"
};
constexpr std::uint32_t k_output_matrix_f16[] = {
#include "output_matrix_f16.spv.inc"
};
constexpr std::uint32_t k_resample_h_f16[] = {
#include "resample_h_f16.spv.inc"
};
constexpr std::uint32_t k_resample_v_f16[] = {
#include "resample_v_f16.spv.inc"
};
constexpr std::uint32_t k_rgb_pair_diff_f16[] = {
#include "rgb_pair_diff_f16.spv.inc"
};
constexpr std::uint32_t k_rgb_window_f16[] = {
#include "rgb_window_f16.spv.inc"
};
constexpr std::uint32_t k_rgba16_store_f16[] = {
#include "rgba16_store_f16.spv.inc"
};
constexpr std::uint32_t k_rife_constants_f16[] = {
#include "rife_constants_f16.spv.inc"
};
constexpr std::uint32_t k_rife_fused_entry_f16[] = {
#include "rife_fused_entry_f16.spv.inc"
};
constexpr std::uint32_t k_rife_fused_finish_f16[] = {
#include "rife_fused_finish_f16.spv.inc"
};
constexpr std::uint32_t k_rife_fused_glue_f16[] = {
#include "rife_fused_glue_f16.spv.inc"
};
constexpr std::uint32_t k_rife_frames_f16[] = {
#include "rife_frames_f16.spv.inc"
};
constexpr std::uint32_t k_tensor_peak_f16[] = {
#include "tensor_peak_f16.spv.inc"
};
constexpr std::uint32_t k_transfer_f16[] = {
#include "transfer_f16.spv.inc"
};
constexpr std::uint32_t k_pan_global_f16[] = {
#include "pan_global_f16.spv.inc"
};
constexpr std::uint32_t k_warp_blend_f16[] = {
#include "warp_blend_f16.spv.inc"
};
constexpr std::uint32_t k_warp_blend_ring_f16[] = {
#include "warp_blend_ring_f16.spv.inc"
};

constexpr std::array kShaders{
    SpirvShader{"deband", k_deband},
    SpirvShader{"drba_fused_finish", k_drba_fused_finish},
    SpirvShader{"drba_fused_glue", k_drba_fused_glue},
    SpirvShader{"drba_fused_post", k_drba_fused_post},
    SpirvShader{"drba_fused_pre", k_drba_fused_pre},
    SpirvShader{"flow_max", k_flow_max},
    SpirvShader{"frame_stats", k_frame_stats},
    SpirvShader{"ingest_combine", k_ingest_combine},
    SpirvShader{"ingest_combine_planes", k_ingest_combine_planes},
    SpirvShader{"output_matrix", k_output_matrix},
    SpirvShader{"resample_h", k_resample_h},
    SpirvShader{"resample_v", k_resample_v},
    SpirvShader{"rgb_pair_diff", k_rgb_pair_diff},
    SpirvShader{"rgb_window", k_rgb_window},
    SpirvShader{"rgba16_store", k_rgba16_store},
    SpirvShader{"rife_constants", k_rife_constants},
    SpirvShader{"rife_fused_entry", k_rife_fused_entry},
    SpirvShader{"rife_fused_finish", k_rife_fused_finish},
    SpirvShader{"rife_fused_glue", k_rife_fused_glue},
    SpirvShader{"rife_frames", k_rife_frames},
    SpirvShader{"tensor_peak", k_tensor_peak},
    SpirvShader{"transfer", k_transfer},
    SpirvShader{"pan_global", k_pan_global},
    SpirvShader{"warp_blend", k_warp_blend},
    SpirvShader{"warp_blend_ring", k_warp_blend_ring},
    SpirvShader{"block_diff", k_block_diff},
    SpirvShader{"block_diff_planes", k_block_diff_planes},
    SpirvShader{"ingest_chroma_h", k_ingest_chroma_h},
    SpirvShader{"ingest_chroma_h_planes", k_ingest_chroma_h_planes},
    SpirvShader{"output_chroma_v", k_output_chroma_v},
    SpirvShader{"scene_diff", k_scene_diff},
    SpirvShader{"scene_diff_planes", k_scene_diff_planes},
    SpirvShader{"tfix_vk_pool", k_tfix_vk_pool},
    SpirvShader{"tfix_vk_pyramid", k_tfix_vk_pyramid},
    SpirvShader{"tfix_vk_first", k_tfix_vk_first},
    SpirvShader{"tfix_vk_glue", k_tfix_vk_glue},
    SpirvShader{"tfix_vk_conf_full", k_tfix_vk_conf_full},
    SpirvShader{"tfix_vk_conf", k_tfix_vk_conf},
    SpirvShader{"tfix_vk_blend", k_tfix_vk_blend},
    SpirvShader{"tfix_vk_half_out", k_tfix_vk_half_out},
    SpirvShader{"tfix_vk_flow", k_tfix_vk_flow},
    SpirvShader{"yuv_window", k_yuv_window},
    SpirvShader{"yuv_window_planes", k_yuv_window_planes},
    SpirvShader{"deband_f16", k_deband_f16},
    SpirvShader{"drba_fused_finish_f16", k_drba_fused_finish_f16},
    SpirvShader{"drba_fused_glue_f16", k_drba_fused_glue_f16},
    SpirvShader{"drba_fused_post_f16", k_drba_fused_post_f16},
    SpirvShader{"drba_fused_pre_f16", k_drba_fused_pre_f16},
    SpirvShader{"flow_max_f16", k_flow_max_f16},
    SpirvShader{"frame_stats_f16", k_frame_stats_f16},
    SpirvShader{"ingest_combine_f16", k_ingest_combine_f16},
    SpirvShader{"ingest_combine_planes_f16", k_ingest_combine_planes_f16},
    SpirvShader{"output_matrix_f16", k_output_matrix_f16},
    SpirvShader{"resample_h_f16", k_resample_h_f16},
    SpirvShader{"resample_v_f16", k_resample_v_f16},
    SpirvShader{"rgb_pair_diff_f16", k_rgb_pair_diff_f16},
    SpirvShader{"rgb_window_f16", k_rgb_window_f16},
    SpirvShader{"rgba16_store_f16", k_rgba16_store_f16},
    SpirvShader{"rife_constants_f16", k_rife_constants_f16},
    SpirvShader{"rife_fused_entry_f16", k_rife_fused_entry_f16},
    SpirvShader{"rife_fused_finish_f16", k_rife_fused_finish_f16},
    SpirvShader{"rife_fused_glue_f16", k_rife_fused_glue_f16},
    SpirvShader{"rife_frames_f16", k_rife_frames_f16},
    SpirvShader{"tensor_peak_f16", k_tensor_peak_f16},
    SpirvShader{"transfer_f16", k_transfer_f16},
    SpirvShader{"pan_global_f16", k_pan_global_f16},
    SpirvShader{"warp_blend_f16", k_warp_blend_f16},
    SpirvShader{"warp_blend_ring_f16", k_warp_blend_ring_f16},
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

}  // namespace kirari::gpu::vk::spirv
