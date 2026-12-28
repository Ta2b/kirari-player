# onnx: ONNX splits and rewrites, and weight reading for the native kernels. Portable.
kirari_add_module(onnx
  SOURCES
    cache_io.cpp key_lock.cpp model_source.cpp
    artcnn_native.cpp drba_split.cpp gmflow_mlp.cpp gmflow_native.cpp gmflow_propagation.cpp gmfss_fused.cpp gmfss_fusion_pieces.cpp gmfss_ifnet.cpp gmfss_native.cpp conv_weights.cpp gmfss_pair_native.cpp gmfss_pair_pieces.cpp gmfss_pair_split.cpp gmfss_pieces.cpp onnx_cache.cpp onnx_dims.cpp onnx_frames.cpp onnx_outputs.cpp onnx_scan.cpp onnx_split.cpp rife_native.cpp rife_split.cpp tfix_split.cpp
    gmflow_attention_check.cpp gmflow_attention_mask.cpp gmflow_attention_native.cpp gmflow_onnx_view.cpp neuflow_native.cpp neuflow_pieces.cpp onnx_conv_node.cpp
  DEPS kirari::core kirari::kernels
  PRIVATE_DEPS kirari::lower)

# Also linked into the libraries loaded at run time (kirari_backend_vulkan: fused RIFE).
set_target_properties(kirari_onnx PROPERTIES POSITION_INDEPENDENT_CODE ON)
