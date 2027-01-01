# vk_compute: Vulkan compute base. Loading without linking (VK_NO_PROTOTYPES, tables filled from a
# vkGetInstanceProcAddr), adopted or created context, bounded sub-allocator, pipelines from embedded SPIR-V,
# replayable recordings on a timeline semaphore, and the GLSL kernels of src/kernels/glsl/ (KernelRunner).
# Static library: the Vulkan engine links it.
include(KirariSpirv)

kirari_add_module(vk_compute
  SOURCES
    buffer.cpp
    caps.cpp
    context.cpp
    context_create.cpp
    descriptors.cpp
    functions.cpp
    image.cpp
    kernel_dispatch.cpp
    kernel_runner.cpp
    kernel_types.cpp
    kernels_color.cpp
    kernels_gmfss.cpp
    kernels_gmfss_poses.cpp
    kernels_planes.cpp
  kernels_ring.cpp
    kernels_slice.cpp
    kernels_window.cpp
    library.cpp
    log.cpp
    memory.cpp
    pipeline.cpp
    queue.cpp
    recording.cpp
    refuse.cpp
    spirv_access.cpp
    spirv_rounding.cpp
    sync.cpp
    weights.cpp
  DEPS kirari::core_types kirari::core_os kirari::gpu kirari::kernels kirari::dep::vulkan
  PRIVATE_DEPS kirari::core_log kirari::dep::spdlog ${CMAKE_DL_LIBS})

# No Vulkan prototypes, here as in those who include our headers.
target_compile_definitions(kirari_vk_compute PUBLIC VK_NO_PROTOTYPES)

set(glsl "${PROJECT_SOURCE_DIR}/src/kernels/glsl")
# The networks' tensors in float16: "_f16" variant of the shaders that read or write them.
set(tensor_shaders
  "${glsl}/deband.comp"
  "${glsl}/drba_fused_entry.comp"
  "${glsl}/drba_fused_finish.comp"
  "${glsl}/drba_fused_glue.comp"
  "${glsl}/drba_fused_glue_conv_matrix.comp"
  "${glsl}/drba_fused_pack.comp"
  "${glsl}/flow_max.comp"
  "${glsl}/frame_stats.comp"
  "${glsl}/gmfss_normalize.comp"
  "${glsl}/gmfss_pose_motion.comp"
  "${glsl}/gmfss_pose_ratios.comp"
  "${glsl}/gmfss_splat.comp"
  "${glsl}/gmfss_time.comp"
  "${glsl}/ingest.comp"
  "${glsl}/resample.comp"
  "${glsl}/rgb_pair_diff.comp"
  "${glsl}/rgb_window.comp"
  "${glsl}/rife_constants.comp"
  "${glsl}/rife_fused_entry.comp"
  "${glsl}/rife_fused_finish.comp"
  "${glsl}/rife_fused_finish_conv.comp"
  "${glsl}/rife_fused_finish_matrix.comp"
  "${glsl}/rife_fused_glue.comp"
  "${glsl}/rife_fused_glue_conv.comp"
  "${glsl}/rife_fused_pack.comp"
  "${glsl}/rife_frames.comp"
  "${glsl}/pan_global.comp"
  "${glsl}/ring_load.comp"
  "${glsl}/ring_store.comp"
  "${glsl}/warp_blend.comp"
  "${glsl}/warp_blend_ring.comp")
kirari_add_spirv(kirari_vk_compute
  NAMESPACE kirari::gpu::vk::spirv
  SHADERS
    ${tensor_shaders}
    "${glsl}/drba_fused_motion.comp"
    "${glsl}/drba_fused_reduce.comp"
    "${glsl}/gmflow_attention.comp"
    "${glsl}/gmflow_attention_columns.comp"
    "${glsl}/gmflow_attention_matrix.comp"
    "${glsl}/gmflow_convex.comp"
    "${glsl}/gmflow_global.comp"
    "${glsl}/gmflow_global_columns.comp"
    "${glsl}/gmflow_local_columns.comp"
    "${glsl}/gmflow_global_matrix.comp"
    "${glsl}/gmflow_keys_matrix.comp"
    "${glsl}/gmflow_local.comp"
    "${glsl}/gmflow_mask_input.comp"
    "${glsl}/gmflow_mlp.comp"
    "${glsl}/gmflow_mlp_columns.comp"
    "${glsl}/gmflow_mlp_matrix.comp"
    "${glsl}/gmflow_padding.comp"
    "${glsl}/gmflow_quarter.comp"
    "${glsl}/gmflow_tokens.comp"
    "${glsl}/gmfss_ifnet_entry.comp"
    "${glsl}/gmfss_ifnet_image.comp"
    "${glsl}/gmfss_ifnet_tables.comp"
    "${glsl}/gmfss_ifnet_texels.comp"
    "${glsl}/gmfss_index.comp"
    "${glsl}/gmfss_instant.comp"
    "${glsl}/gmfss_pair_flow.comp"
    "${glsl}/neuflow_look_up.comp"
    "${glsl}/neuflow_mask_input.comp"
    "${glsl}/gmfss_pair_metric.comp"
    "${glsl}/gmfss_pair_metric_input.comp"
    "${glsl}/gmfss_sum_features.comp"
    "${glsl}/gmfss_sum_images.comp"
    "${glsl}/rife_fused_tables.comp"
    "${glsl}/tfix_fused_blend.comp"
    "${glsl}/tfix_fused_carry.comp"
    "${glsl}/tfix_fused_conf.comp"
    "${glsl}/tfix_fused_encoded.comp"
    "${glsl}/tfix_fused_first.comp"
    "${glsl}/tfix_fused_found.comp"
    "${glsl}/tfix_fused_glue.comp"
    "${glsl}/tfix_fused_image.comp"
    "${glsl}/tfix_fused_levels.comp"
  NAMED
    "tfix_fused_blend_half|${glsl}/tfix_fused_blend.comp|KIRARI_HALF_SIZE"
    "warp_blend_halves|${glsl}/warp_blend.comp|KIRARI_TENSOR_F16,KIRARI_HALVES"
    "warp_blend_ring_halves|${glsl}/warp_blend_ring.comp|KIRARI_TENSOR_F16,KIRARI_HALVES"
    "resample_to_f16|${glsl}/resample.comp|KIRARI_TO_F16"
    "resample_from_f16|${glsl}/resample.comp|KIRARI_FROM_F16"
  # Direct read of the planes of a decoded frame (planes.glsl): same source as the read of a buffer.
    "ingest_planes|${glsl}/ingest.comp|KIRARI_FROM_PLANES"
    "ingest_planes_f16|${glsl}/ingest.comp|KIRARI_FROM_PLANES,KIRARI_TENSOR_F16"
  # On Turing: products by eight channels, and eight subgroups to a group rather than four, a processor holding
  # a single group of them.
    "gmflow_attention_matrix_by8|${glsl}/gmflow_attention_matrix.comp|KIRARI_MATRIX_EIGHT,SUBGROUPS=8"
    "gmflow_global_matrix_by8|${glsl}/gmflow_global_matrix.comp|KIRARI_MATRIX_EIGHT,SUBGROUPS=8"
    "gmflow_mlp_matrix_by8|${glsl}/gmflow_mlp_matrix.comp|KIRARI_MATRIX_EIGHT"
  # On RDNA 4: queries and keys compared in 8 bits.
    "gmflow_attention_columns_bytes|${glsl}/gmflow_attention_columns.comp|KIRARI_KEY_BYTES"
    "gmflow_global_columns_bytes|${glsl}/gmflow_global_columns.comp|KIRARI_KEY_BYTES"
    "gmflow_mlp_columns_bytes|${glsl}/gmflow_mlp_columns.comp|KIRARI_MLP_BYTES"
  # GMFSS splat with the native atomic float addition (VK_EXT_shader_atomic_float).
    "gmfss_splat_atomic|${glsl}/gmfss_splat.comp|KIRARI_ATOMIC_FLOAT"
    "gmfss_splat_atomic_f16|${glsl}/gmfss_splat.comp|KIRARI_ATOMIC_FLOAT,KIRARI_TENSOR_F16"
  VARIANT f16
  DEFINES KIRARI_TENSOR_F16
  VARIANT_SHADERS ${tensor_shaders})
