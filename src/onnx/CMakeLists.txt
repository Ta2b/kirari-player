# onnx: ONNX splits and rewrites, weight reading for the native kernels, utilities (processes, SHA-256,
# paths). It is the former prepare, without the TensorRT build. The process launcher has one implementation
# per system; the rest is portable.
if(WIN32)
  set(kirari_onnx_process process_win.cpp)
else()
  set(kirari_onnx_process process_posix.cpp)
endif()

kirari_add_module(onnx
  SOURCES
    cache_io.cpp key_lock.cpp model_source.cpp
    artcnn_native.cpp drba_split.cpp gmflow_mlp.cpp gmflow_native.cpp gmflow_propagation.cpp gmfss_fused.cpp gmfss_ifnet.cpp gmfss_native.cpp conv_weights.cpp gmfss_pair_native.cpp gmfss_pair_split.cpp onnx_cache.cpp onnx_dims.cpp onnx_frames.cpp onnx_outputs.cpp onnx_scan.cpp onnx_split.cpp rife_native.cpp rife_split.cpp tfix_split.cpp process_text.cpp ${kirari_onnx_process}
    sha256.cpp utf8.cpp
    gmflow_attention_check.cpp gmflow_attention_mask.cpp gmflow_attention_native.cpp gmflow_onnx_view.cpp onnx_conv_node.cpp
  DEPS kirari::core kirari::kernels
  PRIVATE_DEPS kirari::core_log kirari::dep::toml kirari::lower)

# Also linked into the libraries loaded at run time (kirari_backend_vulkan: fused RIFE).
set_target_properties(kirari_onnx PROPERTIES POSITION_INDEPENDENT_CODE ON)
