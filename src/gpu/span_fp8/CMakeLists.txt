# gpu_span_fp8 : le paquet de poids « .span8 » du SPAN FP16 natif (docs/moteurs.md), ses garde-fous de taille,
# et le SPAN f32 du processeur qui juge les noyaux au chargement (forward.h). C++ pur, sans CUDA : le paquet se
# lit et se vérifie partout, les noyaux qui le consomment vivent dans le backend CUDA (nets/span/native16.cu).
kirari_add_module(gpu_span_fp8 SOURCES forward.cpp package.cpp
  DEPS kirari::core_types PRIVATE_DEPS kirari::kernels)

# Les poids du SPAN lus dans son ONNX (onnx_weights.h), pour le lecteur : pas le backend CUDA, qui n'emporte
# pas lower.
kirari_add_module(gpu_span_fp8_onnx SOURCES onnx_weights.cpp DEPS kirari::gpu_span_fp8 kirari::lower kirari::kernels)
