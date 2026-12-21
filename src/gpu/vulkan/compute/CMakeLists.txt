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
    kernels_planes.cpp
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
    sync.cpp
    weights.cpp
  DEPS kirari::core_types kirari::core_os kirari::kernels kirari::dep::vulkan
  PRIVATE_DEPS kirari::core_log kirari::dep::spdlog ${CMAKE_DL_LIBS})

# No Vulkan prototypes, here as in those who include our headers.
target_compile_definitions(kirari_vk_compute PUBLIC VK_NO_PROTOTYPES)

set(glsl "${PROJECT_SOURCE_DIR}/src/kernels/glsl")
# The networks' tensors in float16: "_f16" variant of the shaders that read or write them.
set(tensor_shaders
  "${glsl}/deband.comp"
  "${glsl}/drba_fused_finish.comp"
  "${glsl}/drba_fused_glue.comp"
  "${glsl}/drba_fused_glue_conv_matrix.comp"
  "${glsl}/drba_fused_post.comp"
  "${glsl}/drba_fused_pre.comp"
  "${glsl}/drba_fused_project_matrix.comp"
  "${glsl}/flow_max.comp"
  "${glsl}/frame_stats.comp"
  "${glsl}/gmfss_normalize.comp"
  "${glsl}/gmfss_splat.comp"
  "${glsl}/gmfss_time.comp"
  "${glsl}/ingest_combine.comp"
  "${glsl}/output_matrix.comp"
  "${glsl}/resample_h.comp"
  "${glsl}/resample_v.comp"
  "${glsl}/rgb_pair_diff.comp"
  "${glsl}/rgb_window.comp"
  "${glsl}/rgba16_store.comp"
  "${glsl}/rife_constants.comp"
  "${glsl}/rife_fused_entry.comp"
  "${glsl}/rife_fused_finish.comp"
  "${glsl}/rife_fused_finish_conv.comp"
  "${glsl}/rife_fused_finish_matrix.comp"
  "${glsl}/rife_fused_project_matrix.comp"
  "${glsl}/rife_fused_glue.comp"
  "${glsl}/rife_fused_glue_conv.comp"
  "${glsl}/rife_fused_glue_conv_matrix.comp"
  "${glsl}/rife_fused_pack.comp"
  "${glsl}/rife_frames.comp"
  "${glsl}/transfer.comp"
  "${glsl}/pan_global.comp"
  "${glsl}/warp_blend.comp"
  "${glsl}/warp_blend_ring.comp")
kirari_add_spirv(kirari_vk_compute
  NAMESPACE kirari::gpu::vk::spirv
  SHADERS
    ${tensor_shaders}
    "${glsl}/block_diff.comp"
    "${glsl}/tfix_fused_blend.comp"
    "${glsl}/tfix_fused_conf.comp"
    "${glsl}/tfix_fused_first.comp"
    "${glsl}/tfix_fused_glue.comp"
    "${glsl}/tfix_fused_half_out.comp"
    "${glsl}/tfix_fused_pool.comp"
    "${glsl}/tfix_fused_pyramid.comp"
    "${glsl}/ingest_chroma_h.comp"
    "${glsl}/output_chroma_v.comp"
    "${glsl}/scene_diff.comp"
    "${glsl}/yuv_window.comp"
  # Direct read of the planes of a decoded frame (planes.glsl): same source as the read of a buffer.
  NAMED
    "block_diff_planes|${glsl}/block_diff.comp|KIRARI_FROM_PLANES"
    "ingest_chroma_h_planes|${glsl}/ingest_chroma_h.comp|KIRARI_FROM_PLANES"
    "ingest_combine_planes|${glsl}/ingest_combine.comp|KIRARI_FROM_PLANES"
    "ingest_combine_planes_f16|${glsl}/ingest_combine.comp|KIRARI_FROM_PLANES,KIRARI_TENSOR_F16"
    "scene_diff_planes|${glsl}/scene_diff.comp|KIRARI_FROM_PLANES"
    "yuv_window_planes|${glsl}/yuv_window.comp|KIRARI_FROM_PLANES"
  # GMFSS splat with the native atomic float addition (VK_EXT_shader_atomic_float).
    "gmfss_splat_atomic|${glsl}/gmfss_splat.comp|KIRARI_ATOMIC_FLOAT"
    "gmfss_splat_atomic_f16|${glsl}/gmfss_splat.comp|KIRARI_ATOMIC_FLOAT,KIRARI_TENSOR_F16"
  VARIANT f16
  DEFINES KIRARI_TENSOR_F16
  VARIANT_SHADERS ${tensor_shaders})
