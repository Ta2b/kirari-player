# vk_backend: the Vulkan backend (gpu/backend.h, ABI kBackendAbi) and its chain kernels (gpu/kernel_ops.h) on the
# vk_compute base, plus the network engine: lowering of the lower graphs to the shaders of ../shaders,
# artifacts, autotuner. Static library, tested directly; kirari_backend_vulkan wraps it as a library loaded at
# run time.
include(KirariSpirv)

kirari_add_module(vk_backend
  SOURCES
    nets/drba/encoder.cpp
    nets/drba/end.cpp
    nets/drba/fused_engine.cpp
    nets/drba/glue.cpp
    nets/drba/held.cpp
    nets/drba/textures.cpp
    device/profile.cpp
    device/family.cpp
    io/frames.cpp
    io/gmfss.cpp
    io/gmfss_poses.cpp
    io/image.cpp
    io/kernel_ops.cpp
    io/tensor_copy.cpp
    io/rife_input.cpp
    io/ring.cpp
    io/slice.cpp
    io/stats.cpp
    net/alias.cpp
    net/artifact.cpp
    net/checked_artifacts.cpp
    tune/agreement.cpp
    tune/autotune.cpp
    tune/autotune_lookup.cpp
    tune/deduced.cpp
    tune/preset_lookup.cpp
    tune/presets.cpp
    net/build.cpp
    tune/gate.cpp
    net/engine.cpp
    net/head_split.cpp
    net/hoist.cpp
    net/instance_norm.cpp
    net/lower.cpp
    net/conv_m8.cpp
    net/conv_window.cpp
    net/conv_window_i8.cpp
    net/conv_planes.cpp
    net/conv_rim.cpp
    net/conv_matrix.cpp
    net/conv_matrix_wino.cpp
    net/conv_cn_wino.cpp
    net/conv_gate.cpp
    net/conv_wino_tiles.cpp
    net/conv_depthwise.cpp
    net/conv_resident_matrix.cpp
    net/conv_resident_wino.cpp
    net/conv_held_sums.cpp
    net/conv_float_twins.cpp
    net/conv_separable.cpp
    net/conv_held_stride.cpp
    net/conv_held_wino.cpp
    net/conv_resident.cpp
    net/conv_lane_wino.cpp
    net/conv_relay.cpp
    net/conv_ends.cpp
    net/relay_end.cpp
    net/two_nodes.cpp
    net/wino_conv.cpp
    net/lower_conv.cpp
    net/lower_copy.cpp
    net/lower_reduce.cpp
    net/lower_matrix.cpp
    net/mat_mul_matrix.cpp
    net/lower_strided.cpp
    tune/measure.cpp
    net/params.cpp
    tune/profile.cpp
    tune/query.cpp
    tune/trial_guard.cpp
    tune/wave_choice.cpp
    net/wave_program.cpp
    net/in_place.cpp
    net/waves.cpp
    net/weights.cpp
    sched/queue.cpp
    io/reduce_weights.cpp
    nets/artcnn/backend.cpp
    nets/artcnn/engine.cpp
    nets/artcnn/held.cpp
    nets/artcnn/pack.cpp
    nets/artcnn/pack_matrix.cpp
    nets/artcnn/plan.cpp
    nets/artcnn/race.cpp
    nets/encoder.cpp
    nets/entry.cpp
    nets/kernel_weights.cpp
    nets/launch.cpp
    nets/rife/encoder.cpp
    nets/rife/ends.cpp
    nets/rife/fused_engine.cpp
    nets/rife/glue.cpp
    nets/rife/held.cpp
    nets/rife/textures.cpp
    nets/tfix/encoder.cpp
    nets/tfix/entry.cpp
    nets/tfix/frames.cpp
    nets/tfix/head.cpp
    nets/tfix/steps.cpp
    nets/tfix/fused_engine.cpp
    nets/tfix/backend.cpp
    sched/stage_clock.cpp
    backend.cpp
    nets/drba/backend.cpp
    nets/gmfss/backend.cpp
    nets/gmfss/flow_choice.cpp
    nets/gmfss/flow_steps.cpp
    nets/gmfss/flow_tiles.cpp
    nets/gmfss/flow_weights.cpp
    nets/gmfss/fusion_engine.cpp
    nets/gmfss/gmflow_motion.cpp
    nets/gmfss/gmflow_net.cpp
    nets/gmfss/ifnet.cpp
    nets/gmfss/ifnet_kernels.cpp
    nets/gmfss/matching.cpp
    nets/gmfss/neuflow_motion.cpp
    nets/gmfss/pair_engine.cpp
    nets/gmfss/pair_steps.cpp
    nets/gmfss/pieces.cpp
    nets/gmfss/splats.cpp
    nets/gmfss/tiled_scales.cpp
    nets/gmfss/key_bytes.cpp
    nets/gmfss/transformer.cpp
    nets/gmfss/transformer_columns.cpp
    nets/gmfss/transformer_matrix.cpp
    nets/rife/backend.cpp
  DEPS kirari::vk_compute kirari::gpu kirari::lower kirari::core_types
  PRIVATE_DEPS kirari::core kirari::kernels kirari::onnx kirari::dep::spdlog)

set(shaders "${PROJECT_SOURCE_DIR}/src/gpu/vulkan/shaders")
# An "_f16" variant (float16 tensors allowed) of each network shader.
set(net_shaders
  "${shaders}/net_avg_pool.comp"
  "${shaders}/net_binary.comp"
  "${shaders}/net_conv.comp"
  "${shaders}/net_conv_reduce.comp"
  "${shaders}/net_conv_rim.comp"
  "${shaders}/net_conv_transpose.comp"
  "${shaders}/net_concat.comp"
  "${shaders}/net_copy.comp"
  "${shaders}/net_cum_sum.comp"
  "${shaders}/net_depth_space.comp"
  "${shaders}/net_grid_sample.comp"
  "${shaders}/net_luma_chroma.comp"
  "${shaders}/net_mat_mul.comp"
  "${shaders}/net_normalize.comp"
  "${shaders}/net_pad.comp"
  "${shaders}/net_phase_space.comp"
  "${shaders}/net_reduce.comp"
  "${shaders}/net_resize.comp"
  "${shaders}/net_strided.comp"
  "${shaders}/net_unary.comp")
kirari_add_spirv(kirari_vk_backend
  NAMESPACE kirari::gpu::vk::net::spirv
  SHADERS
    ${net_shaders}
    "${shaders}/net_conv_f16p.comp"
    "${shaders}/net_conv_coopmat_f16.comp"
    "${shaders}/net_conv_coopmat_acc16.comp"
    "${shaders}/net_conv_m8_f16.comp"
    "${shaders}/net_conv_matrix_wino_f16.comp"
    "${shaders}/net_conv_window_f16.comp"
    "${shaders}/net_conv_window_i8.comp"
    "${shaders}/net_conv_window_i8_f16.comp"
    "${shaders}/net_conv_dot4_i8_f16.comp"
    "${shaders}/net_quantize_i8.comp"
    "${shaders}/net_dequantize_i8.comp"
    "${shaders}/net_conv_wino_f16.comp"
    "${shaders}/net_conv_wino_f16p.comp"
    "${shaders}/net_conv_tiled_f16.comp"
    "${shaders}/net_conv_resident_matrix_f16.comp"
    "${shaders}/net_conv_resident_wino_f16.comp"
    "${shaders}/net_conv_held_sums_f16.comp"
    "${shaders}/net_mat_mul_matrix_f16.comp"
    "${shaders}/artcnn_held_head.comp"
    "${shaders}/artcnn_held_tail.comp"
    "${shaders}/net_conv_held_wino_f16.comp"
    "${shaders}/net_conv_held_wino_f16p.comp"
    "${shaders}/net_conv_held_stride_f16p.comp"
    "${shaders}/net_conv_dw_f16.comp"
    "${shaders}/net_conv_depthwise_f16.comp"
    "${shaders}/net_conv_separable_columns.comp"
    "${shaders}/net_conv_separable_f16.comp"
    "${shaders}/net_conv_held_separable_f16p.comp"
    "${shaders}/net_conv_planes_f16.comp"
    "${shaders}/net_instance_norm_f16.comp"
    "${shaders}/drba_fused_encode_rows.comp"
    "${shaders}/drba_fused_found_matrix.comp"
    "${shaders}/drba_fused_glue_held.comp"
    "${shaders}/drba_fused_glue_teams.comp"
    "${shaders}/gmfss_ifnet_entry_matrix.comp"
    "${shaders}/gmfss_ifnet_tables_held.comp"
    "${shaders}/gmfss_ifnet_tables_matrix.comp"
    "${shaders}/rife_fused_encode_matrix.comp"
    "${shaders}/rife_fused_encode_rows.comp"
    "${shaders}/rife_fused_encoding_held.comp"
    "${shaders}/rife_fused_finish_held.comp"
    "${shaders}/rife_fused_glue_held.comp"
    "${shaders}/rife_fused_glue_matrix.comp"
    "${shaders}/rife_fused_motion_matrix.comp"
    "${shaders}/rife_fused_tables_held.comp"
    "${shaders}/rife_fused_tables_matrix.comp"
    "${shaders}/tfix_fused_encode_rows.comp"
    "${shaders}/tfix_fused_entry.comp"
    "${shaders}/tfix_fused_entry_matrix.comp"
    "${shaders}/tfix_fused_head.comp"
    "${shaders}/tfix_fused_head_matrix.comp"
    "${shaders}/tfix_fused_head_teams.comp"
  VARIANT f16
  DEFINES KIRARI_NET_F16
  VARIANT_SHADERS ${net_shaders}
  # The coopmat variant with weights stored by 16 × 16 tiles (net/conv_matrix.h, tuning[7]), a separate module
  # that --profile-dispatches names; the Winograd of the SPAN and ArtCNN bodies, one module per width
  # (net/conv_cn_wino.h, kWinoChannels).
  NAMED
    "net_conv_coopmat_tb_f16|${shaders}/net_conv_coopmat_f16.comp|KIRARI_COOPMAT_TILED_B"
    # Our own kernels on matrices (net/matrix_form.h).
    "net_conv_resident_matrix_f16_by8|${shaders}/net_conv_resident_matrix_f16.comp|KIRARI_MATRIX_EIGHT"
    "net_conv_resident_matrix_acc16|${shaders}/net_conv_resident_matrix_f16.comp|KIRARI_MATRIX_ACC16"
    "net_conv_resident_matrix_acc16_by8|${shaders}/net_conv_resident_matrix_f16.comp|KIRARI_MATRIX_ACC16,KIRARI_MATRIX_EIGHT"
    "net_conv_resident_wino_f16_by8|${shaders}/net_conv_resident_wino_f16.comp|KIRARI_MATRIX_EIGHT"
    "net_conv_held_sums_f16_by8|${shaders}/net_conv_held_sums_f16.comp|KIRARI_MATRIX_EIGHT"
    "net_conv_resident_wino_acc16|${shaders}/net_conv_resident_wino_f16.comp|KIRARI_MATRIX_ACC16"
    "net_conv_resident_wino_acc16_by8|${shaders}/net_conv_resident_wino_f16.comp|KIRARI_MATRIX_ACC16,KIRARI_MATRIX_EIGHT"
    "net_conv_separable_f16_by8|${shaders}/net_conv_separable_f16.comp|KIRARI_MATRIX_EIGHT"
    "drba_fused_encode_rows_by8|${shaders}/drba_fused_encode_rows.comp|KIRARI_MATRIX_EIGHT"
    "drba_fused_found_matrix_by8|${shaders}/drba_fused_found_matrix.comp|KIRARI_MATRIX_EIGHT"
    "drba_fused_glue_teams_by8|${shaders}/drba_fused_glue_teams.comp|KIRARI_MATRIX_EIGHT"
    "gmfss_ifnet_entry_matrix_by8|${shaders}/gmfss_ifnet_entry_matrix.comp|KIRARI_MATRIX_EIGHT"
    "gmfss_ifnet_tables_matrix_by8|${shaders}/gmfss_ifnet_tables_matrix.comp|KIRARI_MATRIX_EIGHT"
    "rife_fused_encode_matrix_by8|${shaders}/rife_fused_encode_matrix.comp|KIRARI_MATRIX_EIGHT"
    "rife_fused_encode_rows_by8|${shaders}/rife_fused_encode_rows.comp|KIRARI_MATRIX_EIGHT"
    "rife_fused_glue_matrix_by8|${shaders}/rife_fused_glue_matrix.comp|KIRARI_MATRIX_EIGHT"
    "rife_fused_motion_matrix_by8|${shaders}/rife_fused_motion_matrix.comp|KIRARI_MATRIX_EIGHT"
    "rife_fused_tables_matrix_by8|${shaders}/rife_fused_tables_matrix.comp|KIRARI_MATRIX_EIGHT"
    "tfix_fused_encode_rows_by8|${shaders}/tfix_fused_encode_rows.comp|KIRARI_MATRIX_EIGHT"
    "tfix_fused_entry_matrix_by8|${shaders}/tfix_fused_entry_matrix.comp|KIRARI_MATRIX_EIGHT"
    "tfix_fused_head_columns|${shaders}/tfix_fused_head_matrix.comp|KIRARI_HEAD_COLUMNS"
    "tfix_fused_head_matrix_by8|${shaders}/tfix_fused_head_matrix.comp|KIRARI_MATRIX_EIGHT"
    "tfix_fused_head_teams_by8|${shaders}/tfix_fused_head_teams.comp|KIRARI_MATRIX_EIGHT"
    "net_conv_coopmat_tb_acc16|${shaders}/net_conv_coopmat_acc16.comp|KIRARI_COOPMAT_TILED_B"
    "net_conv_c16_wino_f16|${shaders}/net_conv_cn_wino_f16.comp|KIRARI_WINO_CHANNELS=16"
    "net_conv_c32_wino_f16|${shaders}/net_conv_cn_wino_f16.comp|KIRARI_WINO_CHANNELS=32"
    "net_conv_c48_wino_f16|${shaders}/net_conv_cn_wino_f16.comp|KIRARI_WINO_CHANNELS=48"
    "net_conv_c64_wino_f16|${shaders}/net_conv_cn_wino_f16.comp|KIRARI_WINO_CHANNELS=64"
    "net_conv_window_acc16|${shaders}/net_conv_window_f16.comp|KIRARI_MATRIX_ACC16"
    "net_conv_matrix_wino_acc16|${shaders}/net_conv_matrix_wino_f16.comp|KIRARI_MATRIX_ACC16"
    "net_mat_mul_matrix_acc16|${shaders}/net_mat_mul_matrix_f16.comp|KIRARI_MATRIX_ACC16"
    # Target::relay: SPAN's blocks with their weights in registers, one module per width (net/conv_relay.h,
    # kRelayChannels) and per form of net/matrix_form.h.
    "net_conv_relay_c48|${shaders}/net_conv_relay.comp|KIRARI_RELAY_CHANNELS=48"
    "net_conv_relay_c64|${shaders}/net_conv_relay.comp|KIRARI_RELAY_CHANNELS=64"
    "net_conv_relay_c48_by8|${shaders}/net_conv_relay.comp|KIRARI_RELAY_CHANNELS=48,KIRARI_MATRIX_EIGHT"
    "net_conv_relay_c64_by8|${shaders}/net_conv_relay.comp|KIRARI_RELAY_CHANNELS=64,KIRARI_MATRIX_EIGHT"
    "net_conv_relay_end_c48|${shaders}/net_conv_relay.comp|KIRARI_RELAY_CHANNELS=48,KIRARI_RELAY_GATE"
    "net_conv_relay_end_c48_by8|${shaders}/net_conv_relay.comp|KIRARI_RELAY_CHANNELS=48,KIRARI_RELAY_GATE,KIRARI_MATRIX_EIGHT"
    "net_conv_relay_c48_planes|${shaders}/net_conv_relay.comp|KIRARI_RELAY_CHANNELS=48,KIRARI_RELAY_PLANES"
    "net_conv_relay_c64_planes|${shaders}/net_conv_relay.comp|KIRARI_RELAY_CHANNELS=64,KIRARI_RELAY_PLANES"
    "net_conv_relay_c48_planes_by8|${shaders}/net_conv_relay.comp|KIRARI_RELAY_CHANNELS=48,KIRARI_RELAY_PLANES,KIRARI_MATRIX_EIGHT"
    "net_conv_relay_c64_planes_by8|${shaders}/net_conv_relay.comp|KIRARI_RELAY_CHANNELS=64,KIRARI_RELAY_PLANES,KIRARI_MATRIX_EIGHT"
    "net_conv_block_end_c48|${shaders}/net_conv_block_end.comp|KIRARI_RELAY_CHANNELS=48"
    "net_conv_block_end_c64|${shaders}/net_conv_block_end.comp|KIRARI_RELAY_CHANNELS=64"
    "net_conv_block_end_c48_by8|${shaders}/net_conv_block_end.comp|KIRARI_RELAY_CHANNELS=48,KIRARI_MATRIX_EIGHT"
    "net_conv_block_end_c64_by8|${shaders}/net_conv_block_end.comp|KIRARI_RELAY_CHANNELS=64,KIRARI_MATRIX_EIGHT"
    # The layers at both ends of these blocks (net/conv_ends.h), by the tensors that they read besides the image.
    "net_conv_ends_c48_s0|${shaders}/net_conv_ends.comp|KIRARI_RELAY_CHANNELS=48,KIRARI_ENDS_SOURCES=0"
    "net_conv_ends_c48_s3|${shaders}/net_conv_ends.comp|KIRARI_RELAY_CHANNELS=48,KIRARI_ENDS_SOURCES=3"
    "net_conv_ends_c64_s0|${shaders}/net_conv_ends.comp|KIRARI_RELAY_CHANNELS=64,KIRARI_ENDS_SOURCES=0"
    "net_conv_ends_c64_s3|${shaders}/net_conv_ends.comp|KIRARI_RELAY_CHANNELS=64,KIRARI_ENDS_SOURCES=3"
    "net_conv_ends_c48_s0_by8|${shaders}/net_conv_ends.comp|KIRARI_RELAY_CHANNELS=48,KIRARI_ENDS_SOURCES=0,KIRARI_MATRIX_EIGHT"
    "net_conv_ends_c48_s3_by8|${shaders}/net_conv_ends.comp|KIRARI_RELAY_CHANNELS=48,KIRARI_ENDS_SOURCES=3,KIRARI_MATRIX_EIGHT"
    "net_conv_ends_c64_s0_by8|${shaders}/net_conv_ends.comp|KIRARI_RELAY_CHANNELS=64,KIRARI_ENDS_SOURCES=0,KIRARI_MATRIX_EIGHT"
    "net_conv_ends_c64_s3_by8|${shaders}/net_conv_ends.comp|KIRARI_RELAY_CHANNELS=64,KIRARI_ENDS_SOURCES=3,KIRARI_MATRIX_EIGHT"
    # The same by columns (Target::matrix_columns_held).
    "net_conv_ends_columns_c48_s0|${shaders}/net_conv_ends_columns.comp|KIRARI_RELAY_CHANNELS=48,KIRARI_ENDS_SOURCES=0"
    "net_conv_ends_columns_c48_s3|${shaders}/net_conv_ends_columns.comp|KIRARI_RELAY_CHANNELS=48,KIRARI_ENDS_SOURCES=3"
    "net_conv_ends_columns_c64_s0|${shaders}/net_conv_ends_columns.comp|KIRARI_RELAY_CHANNELS=64,KIRARI_ENDS_SOURCES=0"
    "net_conv_ends_columns_c64_s3|${shaders}/net_conv_ends_columns.comp|KIRARI_RELAY_CHANNELS=64,KIRARI_ENDS_SOURCES=3"
    # Target::wino_cn (NVIDIA): 96 channels (DistilDRBA's tail), and float sums at each width
    # (kWinoRecipeChannels, kWinoFloatChannels).
    "net_conv_c96_wino_f16|${shaders}/net_conv_cn_wino_f16.comp|KIRARI_WINO_CHANNELS=96"
    "net_conv_c16_wino_f32|${shaders}/net_conv_cn_wino_f16.comp|KIRARI_WINO_CHANNELS=16,KIRARI_WINO_F32"
    "net_conv_c32_wino_f32|${shaders}/net_conv_cn_wino_f16.comp|KIRARI_WINO_CHANNELS=32,KIRARI_WINO_F32"
    "net_conv_c48_wino_f32|${shaders}/net_conv_cn_wino_f16.comp|KIRARI_WINO_CHANNELS=48,KIRARI_WINO_F32"
    "net_conv_c64_wino_f32|${shaders}/net_conv_cn_wino_f16.comp|KIRARI_WINO_CHANNELS=64,KIRARI_WINO_F32"
    "net_conv_c96_wino_f32|${shaders}/net_conv_cn_wino_f16.comp|KIRARI_WINO_CHANNELS=96,KIRARI_WINO_F32"
    # Target::f16_dot2: the tiles with paired float16 products (VK_VALVE_shader_mixed_float_dot_product),
    # outside spirv-opt and spirv-val (KIRARI_SPIRV_UNCHECKED, cmake/KirariSpirv.cmake).
    "net_conv_tiled_dot2_f16|${shaders}/net_conv_tiled_f16.comp|KIRARI_CONV_DOT2"
    "net_conv_dot2_f16|${shaders}/net_conv.comp|KIRARI_NET_F16,KIRARI_CONV_DOT2"
    # The same in ordinary GLSL, for AMD drivers other than RADV (Target::f16_dot2_glsl).
    "net_conv_tiled_dot2g_f16|${shaders}/net_conv_tiled_f16.comp|KIRARI_CONV_DOT2,KIRARI_DOT2_GLSL"
    "net_conv_dot2g_f16|${shaders}/net_conv.comp|KIRARI_NET_F16,KIRARI_CONV_DOT2,KIRARI_DOT2_GLSL"
    # Target::resident: weights kept in the registers of a subgroup (net/conv_resident.h).
    "net_conv_resident_dot2_f16|${shaders}/net_conv_resident_f16.comp|KIRARI_RESIDENT_DOT2"
    "net_conv_resident_dot2g_f16|${shaders}/net_conv_resident_f16.comp|KIRARI_RESIDENT_DOT2,KIRARI_DOT2_GLSL"
    "net_conv_resident_f16p|${shaders}/net_conv_resident_f16.comp|KIRARI_RESIDENT_PACKED"
    # Target::lane_wino: Winograd F(4×4), one tile per lane (net/conv_lane_wino.h).
    "net_conv_lane_wino_dot2_f16|${shaders}/net_conv_lane_wino_f16.comp|KIRARI_LANE_DOT2"
    "net_conv_lane_wino_dot2g_f16|${shaders}/net_conv_lane_wino_f16.comp|KIRARI_LANE_DOT2,KIRARI_DOT2_GLSL"
    "net_conv_lane_wino_f16p|${shaders}/net_conv_lane_wino_f16.comp|KIRARI_LANE_PACKED"
    # The whole of ArtCNN by network width and by sums (nets/artcnn/plan.h); _dot2 outside spirv-opt and
    # spirv-val too.
    "artcnn_c16_dot2|${shaders}/artcnn.comp|KIRARI_ARTCNN_CHANNELS=16,KIRARI_ARTCNN_DOT2"
    "artcnn_c16_f32|${shaders}/artcnn.comp|KIRARI_ARTCNN_CHANNELS=16,KIRARI_ARTCNN_F32"
    "artcnn_c16_f16|${shaders}/artcnn.comp|KIRARI_ARTCNN_CHANNELS=16"
    "artcnn_c32_dot2|${shaders}/artcnn.comp|KIRARI_ARTCNN_CHANNELS=32,KIRARI_ARTCNN_DOT2"
    "artcnn_c32_f32|${shaders}/artcnn.comp|KIRARI_ARTCNN_CHANNELS=32,KIRARI_ARTCNN_F32"
    "artcnn_c32_f16|${shaders}/artcnn.comp|KIRARI_ARTCNN_CHANNELS=32"
    # The same for matrix units, by inputs of a product, with passes of spirv-opt of their own
    # (KIRARI_SPIRV_OPT_TABLES).
    "artcnn_c16_matrix8|${shaders}/artcnn_matrix_c16.comp|KIRARI_ARTCNN_INPUTS=8"
    "artcnn_c16_matrix16|${shaders}/artcnn_matrix_c16.comp|KIRARI_ARTCNN_INPUTS=16"
    "artcnn_c32_matrix8|${shaders}/artcnn_matrix_c32.comp|KIRARI_ARTCNN_INPUTS=8"
    "artcnn_c32_matrix16|${shaders}/artcnn_matrix_c32.comp|KIRARI_ARTCNN_INPUTS=16")

# The library loaded at run time links these static libraries: position-independent code.
set_target_properties(kirari_vk_backend kirari_vk_compute kirari_lower kirari_kernels kirari_core_log kirari_core_os kirari_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

# The library loaded at run time: kirari_backend_vulkan.so (kirari_backend_<name>, without the lib prefix),
# which only exports the entry points of gpu/backend.h. The linked static libraries (spdlog, vk_compute,
# lower…) stay private to the library.
add_library(kirari_backend_vulkan MODULE entry.cpp)
target_link_libraries(kirari_backend_vulkan PRIVATE kirari::vk_backend kirari::core_log kirari::dep::spdlog)
set_target_properties(kirari_backend_vulkan PROPERTIES
  PREFIX ""
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_link_options(kirari_backend_vulkan PRIVATE "LINKER:--exclude-libs,ALL")
  # Under clang, a module built with sanitizers takes their runtime from the executable that loads it: its
  # symbols are undefined at link time (the CI's clang player). gcc links libasan to the module.
  if(NOT (CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND CMAKE_CXX_FLAGS MATCHES "-fsanitize="))
    target_link_options(kirari_backend_vulkan PRIVATE "LINKER:--no-undefined")
  endif()
endif()
kirari_set_warnings(kirari_backend_vulkan)

# Inspection of a model: operators, shapes and memory after the passes; --vulkan describes the graph that the
# Vulkan engine lowers (prepare_graph), hence its place here rather than in lower.
add_executable(kirari_onnx_info tools/onnx_info.cpp)
target_link_libraries(kirari_onnx_info PRIVATE kirari::vk_backend kirari::lower kirari::kernels)
kirari_set_warnings(kirari_onnx_info)
