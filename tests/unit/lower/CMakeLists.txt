kirari_add_unit_tests(lower
  SOURCES
    fuzz_test.cpp import_test.cpp int8_qdq_test.cpp memory_test.cpp onnx_blend_test.cpp onnx_reader_test.cpp
    ops_conv_test.cpp
    ops_sample_test.cpp ops_tensor_test.cpp ops_matrix_test.cpp passes_test.cpp grid_pass_test.cpp property_test.cpp protobuf_test.cpp
    transpose_pass_test.cpp input_layout_test.cpp join_pass_test.cpp order_pass_test.cpp
    robustness_test.cpp
  DEPS kirari::kernels kirari::onnx
  FUZZ)
