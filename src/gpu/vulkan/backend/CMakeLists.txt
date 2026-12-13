# vk_backend : le backend Vulkan (gpu/backend.h, ABI 2) et ses noyaux de la chaîne
# (gpu/kernel_ops.h) sur le socle vk_compute, plus le moteur de réseaux : abaissement des graphes
# lower vers les shaders de ../shaders, artefacts, autotuner. Bibliothèque statique, testée
# directement ; kirari_backend_vulkan l'enveloppe en bibliothèque chargée à l'exécution.
include(KirariSpirv)

kirari_add_module(vk_backend
  SOURCES
    nets/drba/fused_engine.cpp
    device/profile.cpp
    device/family.cpp
    io/frames.cpp
    io/gmfss.cpp
    io/image.cpp
    io/kernel_ops.cpp
    io/tensor_copy.cpp
    io/ring.cpp
    io/slice.cpp
    io/stats.cpp
    net/alias.cpp
    net/artifact.cpp
    tune/autotune.cpp
    tune/autotune_lookup.cpp
    tune/deduced.cpp
    tune/preset_lookup.cpp
    tune/presets.cpp
    net/build.cpp
    tune/gate.cpp
    net/engine.cpp
    net/hoist.cpp
    net/lower.cpp
    net/conv_int8.cpp
    net/conv_m8.cpp
    net/conv_matrix.cpp
    net/conv_dot4.cpp
    net/conv_cn_wino.cpp
    net/conv_wino_tiles.cpp
    net/conv_float_twins.cpp
    net/lower_conv.cpp
    net/lower_copy.cpp
    net/lower_reduce.cpp
    net/lower_matrix.cpp
    net/lower_strided.cpp
    tune/measure.cpp
    net/params.cpp
    tune/profile.cpp
    tune/query.cpp
    net/weights.cpp
    sched/queue.cpp
    io/reduce_weights.cpp
    nets/rife/fused_engine.cpp
    nets/tfix/fused_engine.cpp
    nets/tfix/backend.cpp
    sched/stage_clock.cpp
    backend.cpp
    nets/drba/backend.cpp
    nets/rife/backend.cpp
  DEPS kirari::vk_compute kirari::gpu kirari::lower kirari::core_types
  PRIVATE_DEPS kirari::core kirari::kernels kirari::onnx kirari::dep::spdlog)

set(shaders "${PROJECT_SOURCE_DIR}/src/gpu/vulkan/shaders")
# Une variante « _f16 » (tenseurs float16 permis) de chaque shader de réseau.
set(net_shaders
  "${shaders}/net_avg_pool.comp"
  "${shaders}/net_binary.comp"
  "${shaders}/net_conv.comp"
  "${shaders}/net_conv_reduce.comp"
  "${shaders}/net_conv_transpose.comp"
  "${shaders}/net_concat.comp"
  "${shaders}/net_copy.comp"
  "${shaders}/net_cum_sum.comp"
  "${shaders}/net_depth_space.comp"
  "${shaders}/net_grid_sample.comp"
  "${shaders}/net_mat_mul.comp"
  "${shaders}/net_normalize.comp"
  "${shaders}/net_pad.comp"
  "${shaders}/net_phase_space.comp"
  "${shaders}/net_reduce.comp"
  "${shaders}/net_resize.comp"
  "${shaders}/net_strided.comp"
  "${shaders}/net_unary.comp"
  "${shaders}/ring_load.comp"
  "${shaders}/ring_store.comp")
kirari_add_spirv(kirari_vk_backend
  NAMESPACE kirari::gpu::vk::net::spirv
  SHADERS
    ${net_shaders}
    "${shaders}/net_conv_f16p.comp"
    "${shaders}/net_conv_coopmat_f16.comp"
    "${shaders}/net_conv_coopmat_acc16.comp"
    "${shaders}/net_conv_coopmat_m8_f16.comp"
    "${shaders}/net_conv_coopmat_int8_f16.comp"
    "${shaders}/net_conv_dot4_int8_f16.comp"
    "${shaders}/net_conv_wino_f16.comp"
    "${shaders}/net_conv_wino_f16p.comp"
    "${shaders}/net_conv_tiled_f16.comp"
    "${shaders}/net_conv_dw_f16.comp"
  VARIANT f16
  DEFINES KIRARI_NET_F16
  VARIANT_SHADERS ${net_shaders}
  # La variante coopmat aux poids rangés par tuiles de 16 × 16 (net/conv_matrix.h, tuning[7]), un module à
  # part que --profile-dispatches nomme ; le Winograd des corps de SPAN et d'ArtCNN, un module par largeur
  # (net/conv_cn_wino.h, kWinoChannels).
  NAMED
    "net_conv_coopmat_tb_f16|${shaders}/net_conv_coopmat_f16.comp|KIRARI_COOPMAT_TILED_B"
    "net_conv_coopmat_tb_acc16|${shaders}/net_conv_coopmat_acc16.comp|KIRARI_COOPMAT_TILED_B"
    "net_conv_c16_wino_f16|${shaders}/net_conv_cn_wino_f16.comp|KIRARI_WINO_CHANNELS=16"
    "net_conv_c32_wino_f16|${shaders}/net_conv_cn_wino_f16.comp|KIRARI_WINO_CHANNELS=32"
    "net_conv_c48_wino_f16|${shaders}/net_conv_cn_wino_f16.comp|KIRARI_WINO_CHANNELS=48"
    "net_conv_c64_wino_f16|${shaders}/net_conv_cn_wino_f16.comp|KIRARI_WINO_CHANNELS=64"
    # Target::wino_cn (NVIDIA) : 96 canaux (queue de DistilDRBA), et les sommes en float à chaque largeur
    # (kWinoTrialChannels, kWinoFloatChannels).
    "net_conv_c96_wino_f16|${shaders}/net_conv_cn_wino_f16.comp|KIRARI_WINO_CHANNELS=96"
    "net_conv_c16_wino_f32|${shaders}/net_conv_cn_wino_f16.comp|KIRARI_WINO_CHANNELS=16,KIRARI_WINO_F32"
    "net_conv_c32_wino_f32|${shaders}/net_conv_cn_wino_f16.comp|KIRARI_WINO_CHANNELS=32,KIRARI_WINO_F32"
    "net_conv_c48_wino_f32|${shaders}/net_conv_cn_wino_f16.comp|KIRARI_WINO_CHANNELS=48,KIRARI_WINO_F32"
    "net_conv_c64_wino_f32|${shaders}/net_conv_cn_wino_f16.comp|KIRARI_WINO_CHANNELS=64,KIRARI_WINO_F32"
    "net_conv_c96_wino_f32|${shaders}/net_conv_cn_wino_f16.comp|KIRARI_WINO_CHANNELS=96,KIRARI_WINO_F32"
    # Target::f16_dot2 : les tuiles en produits float16 par paires (VK_VALVE_shader_mixed_float_dot_product),
    # hors de spirv-opt et spirv-val (KIRARI_SPIRV_UNCHECKED, cmake/KirariSpirv.cmake).
    "net_conv_tiled_dot2_f16|${shaders}/net_conv_tiled_f16.comp|KIRARI_CONV_DOT2"
    "net_conv_dot2_f16|${shaders}/net_conv.comp|KIRARI_NET_F16,KIRARI_CONV_DOT2"
    "net_conv_wino_dot2_f16|${shaders}/net_conv_wino_f16.comp|KIRARI_CONV_DOT2"
    # Les mêmes en GLSL ordinaire, pour les pilotes AMD autres que RADV (Target::f16_dot2_glsl).
    "net_conv_tiled_dot2g_f16|${shaders}/net_conv_tiled_f16.comp|KIRARI_CONV_DOT2,KIRARI_DOT2_GLSL"
    "net_conv_dot2g_f16|${shaders}/net_conv.comp|KIRARI_NET_F16,KIRARI_CONV_DOT2,KIRARI_DOT2_GLSL"
    "net_conv_wino_dot2g_f16|${shaders}/net_conv_wino_f16.comp|KIRARI_CONV_DOT2,KIRARI_DOT2_GLSL")

# La bibliothèque chargée à l'exécution lie ces bibliothèques statiques : code indépendant de
# la position.
set_target_properties(kirari_vk_backend kirari_vk_compute kirari_lower kirari_kernels kirari_core_log kirari_core_os kirari_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

# La bibliothèque chargée à l'exécution : kirari_backend_vulkan.so (kirari_backend_<nom>, sans
# préfixe lib), qui n'exporte que les points d'entrée de gpu/backend.h. Les bibliothèques
# statiques liées (spdlog, vk_compute, lower…) restent privées à la bibliothèque.
add_library(kirari_backend_vulkan MODULE entry.cpp)
target_link_libraries(kirari_backend_vulkan PRIVATE kirari::vk_backend kirari::core_log kirari::dep::spdlog)
set_target_properties(kirari_backend_vulkan PROPERTIES
  PREFIX ""
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_link_options(kirari_backend_vulkan PRIVATE "LINKER:--exclude-libs,ALL" "LINKER:--no-undefined")
endif()
kirari_set_warnings(kirari_backend_vulkan)

# Inspection d'un modèle : opérateurs, formes et mémoire après les passes ; --vulkan décrit le graphe que
# le moteur Vulkan abaisse (prepare_graph), d'où sa place ici plutôt que dans lower (A44-10).
add_executable(kirari_onnx_info tools/onnx_info.cpp)
target_link_libraries(kirari_onnx_info PRIVATE kirari::vk_backend kirari::lower kirari::kernels)
kirari_set_warnings(kirari_onnx_info)
