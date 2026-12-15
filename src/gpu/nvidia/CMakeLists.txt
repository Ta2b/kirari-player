# kirari_backend_cuda.so : le backend CUDA (gpu/backend.h), chargé à l'exécution. Noyaux natifs seulement,
# sans TensorRT (ADR 0018) : le module se charge sur toute machine qui a le pilote NVIDIA. Il emporte onnx
# (manifestes des réseaux fusionnés) et sa propre copie de spdlog ; ses symboles restent cachés, sauf les trois
# points d'entrée.
add_library(kirari_backend_cuda_kernels STATIC io/deband_kernels.cu nets/drba/kernels.cu nets/drba/tail.cu nets/drba/coarse.cu nets/drba/encoder.cu io/export_kernels.cu
  nets/gmflow/attention_net.cu nets/gmflow/backbone_net.cu nets/gmflow/convex_kernels.cu nets/gmflow/convex_net.cu nets/gmflow/global_kernels.cu nets/gmflow/local_kernels.cu
  nets/gmflow/mlp_net.cu nets/gmflow/scale_kernels.cu nets/gmfss/conv_plan.cu nets/gmfss/conv_shape.cu nets/gmfss/conv_join.cu nets/gmfss/kernels.cu nets/gmfss/splat.cu
  nets/gmfss/ifnet_native.cu nets/gmfss/native_net.cu nets/gmfss/pair_flow_glue.cu nets/gmfss/pair_native_net.cu nets/rife/fused_kernels.cu nets/rife/v1_kernels.cu
  kernels/conv/bench.cu nets/rife/finish.cu nets/rife/glue.cu nets/rife/net.cu kernels/conv/pick.cu
  kernels/conv/weights.cu nets/artcnn/net.cu io/slice_kernels.cu io/stats_kernels.cu
  nets/tfix/tfix_blend_kernels.cu nets/tfix/tfix_fused_kernels.cu nets/tfix/tfix_head.cu nets/tfix/tfix_native_net.cu nets/tfix/tfix_glue_conv.cu kernels/warp/warp.cu)
target_include_directories(kirari_backend_cuda_kernels PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(kirari_backend_cuda_kernels PRIVATE kirari::dep::cudart)
# -lineinfo pour ncu ; ptxas donne les registres de chaque noyau au journal de build, et un
# débordement de registres en mémoire locale est une erreur (io/pixel_kernels.cuh) sous Linux, où le
# PC de référence et la CI le vérifient ; le code de l'appareil est le même sous Windows, où les
# en-têtes de MSVC que lit nvcc ne doivent pas arrêter la release.
# Les avertissements du compilateur hôte : GCC et Clang sous Linux, MSVC sous Windows.
target_compile_options(kirari_backend_cuda_kernels PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --ptxas-options=--verbose,--warn-on-spills>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<PLATFORM_ID:Windows>>>:-Werror=all-warnings -Xcompiler=-Wall,-Wextra>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<PLATFORM_ID:Windows>>:-Xcompiler=/W3>)
set_target_properties(kirari_backend_cuda_kernels PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Le SPAN FP16 natif (nets/span/native16.cu) : Ada et Blackwell grand public, Ampere (mma m16n8k16, ldmatrix
# et cp.async) et Turing (deux mma m16n8k8 et des copies synchrones, native.cuh), avec le PTX de 120 pour une
# carte plus récente. Les capacités à l'exécution restent celles de SpanFp8Net.
function(kirari_span_kernel_target target archs)
  target_include_directories(${target} PRIVATE "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(${target} PRIVATE kirari::gpu_span_fp8 kirari::dep::cudart)
  set_target_properties(${target} PROPERTIES CUDA_ARCHITECTURES "${archs}" POSITION_INDEPENDENT_CODE ON)
  target_compile_options(${target} PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -lineinfo -Xcudafe=--diag_suppress=177
      -Xcudafe=--diag_suppress=550 --ptxas-options=--verbose,--warn-on-spills>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<PLATFORM_ID:Windows>>>:-Werror=all-warnings -Xcompiler=-Wall,-Wextra>
    # CCCL de CUDA 13 exige le préprocesseur conforme de MSVC.
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<PLATFORM_ID:Windows>>:-Xcompiler=/Zc:preprocessor>)
endfunction()

add_library(kirari_backend_span_net STATIC nets/span/net.cpp)
target_include_directories(kirari_backend_span_net PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(kirari_backend_span_net PRIVATE kirari::gpu_span_fp8 kirari::dep::cudart)
set_target_properties(kirari_backend_span_net PROPERTIES POSITION_INDEPENDENT_CODE ON)
kirari_set_warnings(kirari_backend_span_net)
add_library(kirari_backend_span_fp16_kernels STATIC nets/span/native16.cu)
kirari_span_kernel_target(kirari_backend_span_fp16_kernels "75-real;86-real;89-real;120")
target_link_libraries(kirari_backend_span_net PRIVATE kirari_backend_span_fp16_kernels)
# La référence FP16 (nets/span/ref.h) : pour la parité des tests et kirari_span_fp8_run, pas pour le module.
add_library(kirari_backend_span_ref STATIC nets/span/ref.cu)
kirari_span_kernel_target(kirari_backend_span_ref "75-real;86-real;89-real;120")

add_library(kirari_backend_cuda MODULE
  entry.cpp backend.cpp sched/graphs.cpp sched/gpu_timing.cpp sched/activations.cpp sched/lanes.cpp
  io/host_upload.cpp io/ring_slot.cpp io/ingest_chroma.cpp io/export.cpp io/kernel_ops.cpp io/stats.cpp
  nets/drba/engine.cpp nets/drba/backend.cpp nets/gmflow/pair_flow_net.cpp nets/gmflow/transformer_net.cpp
  nets/gmfss/engine.cpp nets/gmfss/pair_engine.cpp nets/gmfss/backend.cpp nets/gmfss/backend_fused.cpp nets/gmfss/backend_pair.cpp
  nets/rife/engine.cpp nets/rife/backend.cpp nets/span/engine.cpp nets/span/backend.cpp nets/artcnn/backend.cpp nets/artcnn/engine.cpp nets/image_key.cpp
  nets/tfix/backend.cpp nets/tfix/tfix_fused_engine.cpp verdict/span_fp8_check.cpp kernels/warp/warp_ops.cpp)
target_include_directories(kirari_backend_cuda PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(kirari_backend_cuda PRIVATE
  kirari::gpu kirari::gpu_span_fp8 kirari::cuda_fused_keys kirari::onnx kirari::core_log kirari::dep::spdlog
  kirari_backend_cuda_kernels kirari_backend_span_net CUDA::cuda_driver ${CMAKE_DL_LIBS})
set_target_properties(kirari_backend_cuda PROPERTIES
  PREFIX "" CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_link_options(kirari_backend_cuda PRIVATE LINKER:--exclude-libs,ALL LINKER:--no-undefined)
endif()
kirari_set_warnings(kirari_backend_cuda)

# Les bibliothèques statiques liées dans un objet partagé doivent être compilées en PIC. onnx
# et les modules qu'il tire sont déclarés après gpu : la propriété se pose à la fin du projet.
function(kirari_backend_cuda_pic)
  foreach(lib kirari_onnx kirari_core kirari_core_log kirari_kernels kirari_gpu_span_fp8 kirari_cuda_fused_keys)
    if(TARGET ${lib})
      set_property(TARGET ${lib} PROPERTY POSITION_INDEPENDENT_CODE ON)
    endif()
  endforeach()
endfunction()
cmake_language(DEFER DIRECTORY "${PROJECT_SOURCE_DIR}" CALL kirari_backend_cuda_pic)

# Outil de contrôle du SPAN FP16 natif : passe des images par le réseau et chronomètre (docs/moteurs.md).
add_executable(kirari_span_fp8_run nets/span/run.cpp)
target_include_directories(kirari_span_fp8_run PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(kirari_span_fp8_run PRIVATE kirari::gpu_span_fp8 kirari::gpu_span_fp8_onnx kirari_backend_span_net
  kirari_backend_span_ref kirari::dep::cudart)
kirari_set_warnings(kirari_span_fp8_run)
