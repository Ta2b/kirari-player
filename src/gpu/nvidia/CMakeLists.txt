# kirari_backend_cuda.so: the CUDA backend (gpu/backend.h), loaded at run time. Native kernels only, without
# TensorRT: the module loads on any machine that has the NVIDIA driver. It carries onnx (manifests of the
# fused networks) and its own copy of spdlog; its symbols stay hidden, except the entry points (entry.cpp).
add_library(kirari_backend_cuda_kernels STATIC io/deband_kernels.cu nets/drba/end.cu nets/drba/frames.cpp nets/drba/glue.cu io/export_kernels.cu
  nets/gmflow/backbone_down.cu nets/gmflow/backbone_net.cu nets/gmflow/backbone_units.cu nets/gmflow/convex_kernels.cu nets/gmflow/convex_net.cu nets/gmflow/global_kernels.cu nets/gmflow/local_kernels.cu
  nets/neuflow/attend.cu nets/neuflow/glue.cu nets/neuflow/look_up.cu nets/neuflow/net.cu nets/neuflow/pointwise.cu
  nets/gmflow/propagation_net.cu nets/gmflow/resident_convex.cu nets/gmflow/resident_global.cu nets/gmflow/resident_transformer.cu nets/gmflow/scale_kernels.cu nets/gmfss/splat.cu
  nets/gmfss/ifnet_image.cu nets/gmfss/native_net.cu nets/gmfss/pair_flow_glue.cu nets/gmfss/pair_native_net.cu nets/gmfss/poses.cu nets/gmfss/resident.cu nets/rife/encoder.cu nets/rife/head.cu
  kernels/conv/down.cu kernels/conv/net.cu kernels/conv/plain.cu kernels/conv/quant_i8.cu kernels/conv/residual.cu kernels/conv/separable.cu kernels/conv/units.cu kernels/texel.cu nets/rife/frames.cpp nets/rife/glue.cu nets/rife/image.cu nets/rife/v1_kernels.cu
  kernels/conv/weights.cu nets/artcnn/net.cu nets/artcnn/pack.cpp nets/artcnn/plan.cpp io/slice_kernels.cu io/stats_kernels.cu
  nets/tfix/assembly.cu nets/tfix/blend.cu nets/tfix/blocks.cpp nets/tfix/confidence.cu nets/tfix/encoder.cu nets/tfix/frame.cu nets/tfix/window.cu kernels/warp/pan.cu kernels/warp/warp.cu)
# Its device code calls the constexpr functions of kernels/conv/strips.h.
set_source_files_properties(kernels/conv/units.cu PROPERTIES COMPILE_OPTIONS --expt-relaxed-constexpr)
target_include_directories(kirari_backend_cuda_kernels PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(kirari_backend_cuda_kernels PRIVATE kirari::dep::cudart)
# -lineinfo for ncu; ptxas gives the registers of each kernel in the build log, and a register spill to local
# memory is an error (io/pixel_kernels.cuh) under Linux, where the reference PC and the CI check it; the
# device code is the same under Windows, where the MSVC headers that nvcc reads must not stop the release. The
# host compiler's warnings: GCC and Clang under Linux, MSVC under Windows.
target_compile_options(kirari_backend_cuda_kernels PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --ptxas-options=--verbose,--warn-on-spills>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<PLATFORM_ID:Windows>>>:-Werror=all-warnings -Xcompiler=-Wall,-Wextra>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<PLATFORM_ID:Windows>>:-Xcompiler=/W3>)
set_target_properties(kirari_backend_cuda_kernels PROPERTIES POSITION_INDEPENDENT_CODE ON)

# The native FP16 SPAN (nets/span/native16.cu): consumer Ada and Blackwell, Ampere (mma m16n8k16, ldmatrix and
# cp.async) and Turing (two mma m16n8k8 and synchronous copies, native.cuh), with the PTX of 120 for a newer
# card. The run-time capabilities stay those of SpanFp8Net.
function(kirari_span_kernel_target target archs)
  target_include_directories(${target} PRIVATE "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(${target} PRIVATE kirari::gpu_span_fp8 kirari::dep::cudart)
  set_target_properties(${target} PROPERTIES CUDA_ARCHITECTURES "${archs}" POSITION_INDEPENDENT_CODE ON)
  target_compile_options(${target} PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -lineinfo -Xcudafe=--diag_suppress=177
      -Xcudafe=--diag_suppress=550 --ptxas-options=--verbose,--warn-on-spills>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<PLATFORM_ID:Windows>>>:-Werror=all-warnings -Xcompiler=-Wall,-Wextra>
    # CUDA 13's CCCL requires MSVC's conforming preprocessor.
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<PLATFORM_ID:Windows>>:-Xcompiler=/Zc:preprocessor>)
endfunction()

add_library(kirari_backend_span_net STATIC nets/span/net.cpp)
target_include_directories(kirari_backend_span_net PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(kirari_backend_span_net PRIVATE kirari::gpu_span_fp8 kirari::dep::cudart)
set_target_properties(kirari_backend_span_net PROPERTIES POSITION_INDEPENDENT_CODE ON)
kirari_set_warnings(kirari_backend_span_net)
add_library(kirari_backend_span_fp16_kernels STATIC
  nets/span/native16.cu nets/span/resident.cu nets/span/turing.cu)
kirari_span_kernel_target(kirari_backend_span_fp16_kernels "75-real;86-real;89-real;120")
target_link_libraries(kirari_backend_span_net PRIVATE kirari_backend_span_fp16_kernels)
# The FP16 reference (nets/span/ref.h): for test parity and kirari_span_fp8_run, not for the module.
add_library(kirari_backend_span_ref STATIC nets/span/ref.cu)
kirari_span_kernel_target(kirari_backend_span_ref "75-real;86-real;89-real;120")

add_library(kirari_backend_cuda MODULE
  entry.cpp backend.cpp sched/graphs.cpp sched/gpu_timing.cpp sched/activations.cpp sched/lanes.cpp sched/trial.cpp
  io/host_upload.cpp io/ring_slot.cpp io/ingest_chroma.cpp io/export.cpp io/kernel_ops.cpp io/stats.cpp io/weight_upload.cpp
  nets/drba/engine.cpp nets/drba/backend.cpp nets/gmflow/global_net.cpp nets/gmflow/pair_flow_net.cpp nets/gmflow/transformer_net.cpp nets/neuflow/pair_flow.cpp
  nets/gmfss/engine.cpp nets/gmfss/ifnet_native.cpp nets/gmfss/pair_engine.cpp nets/gmfss/backend_fused.cpp nets/gmfss/backend_pair.cpp nets/gmfss/backend_poses.cpp
  nets/rife/engine.cpp nets/rife/interpolation.cpp nets/rife/trunk.cpp nets/rife/backend.cpp nets/span/engine.cpp nets/span/backend.cpp nets/artcnn/backend.cpp nets/artcnn/engine.cpp nets/image_key.cpp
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

# Static libraries linked into a shared object must be compiled as PIC. onnx and the modules it pulls in are
# declared after gpu: the property is set at the end of the project.
function(kirari_backend_cuda_pic)
  foreach(lib kirari_onnx kirari_core kirari_core_log kirari_kernels kirari_gpu_span_fp8 kirari_cuda_fused_keys)
    if(TARGET ${lib})
      set_property(TARGET ${lib} PROPERTY POSITION_INDEPENDENT_CODE ON)
    endif()
  endforeach()
endfunction()
cmake_language(DEFER DIRECTORY "${PROJECT_SOURCE_DIR}" CALL kirari_backend_cuda_pic)

# Check tool for the native FP16 SPAN: passes images through the network and times it (docs/cuda-kernels.md).
add_executable(kirari_span_fp8_run nets/span/run.cpp)
target_include_directories(kirari_span_fp8_run PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(kirari_span_fp8_run PRIVATE kirari::gpu_span_fp8 kirari::gpu_span_fp8_onnx kirari_backend_span_net
  kirari_backend_span_ref kirari::dep::cudart)
kirari_set_warnings(kirari_span_fp8_run)
