# Le backend se charge par dlopen, comme le lecteur le charge : le test ne le lie pas.
# KIRARI_SPAN_MODEL : le modèle SPAN d'AnimeJaNai installé sur le poste, lu en place (jamais
# copié dans le dépôt) ; absent, le test qui l'exécute se SKIP.
set(KIRARI_SPAN_MODEL "${KIRARI_ANIMEJANAI_ONNX_DIR}/2x_AnimeJaNai_HD_V3.1Sharp1_Performance_SPANF3_b5f48_unshuffle_fp16.onnx"
    CACHE FILEPATH "Modèle SPAN ×2 d'AnimeJaNai pour le test du module CUDA")
# KIRARI_RIFE_MODEL_DIR : le dossier des RIFE du lecteur (rife_v4.25.onnx, rife_v4.22_lite.onnx), lus en place par le test
# caché [.rife_fused].
set(KIRARI_RIFE_MODEL_DIR "${KIRARI_MODELS_DIR}" CACHE PATH "Dossier des RIFE ONNX du lecteur (test caché [.rife_fused])")
# Les pièces du module testées seules (backend_parts_test.cpp, B01-09) : compilées ici, le module n'étant pas lié.
set(kirari_trt_dir "${PROJECT_SOURCE_DIR}/src/gpu/nvidia")
add_executable(kirari_backend_cuda_tests artcnn_native_test.cpp backend_fixture.cpp backend_motion_test.cpp
  cross_bench_test.cpp cross_parity.cpp cross_parity_gmfss_test.cpp cross_parity_rife_test.cpp cross_parity_temporal_test.cpp backend_pan_test.cpp backend_parts_test.cpp backend_test.cpp cuda_status_test.cpp drba_fused_test.cpp export_test.cpp frame_stats_test.cpp gmfss_test.cpp
  ingest_chroma_test.cpp ordered_reductions_test.cpp rife_fused_encode_test.cpp rife_fused_test.cpp span_native_test.cpp tfix_fused_test.cpp tfix_compact_test.cpp warp_lib_test.cpp
  ${kirari_trt_dir}/sched/gpu_timing.cpp ${kirari_trt_dir}/io/host_upload.cpp ${kirari_trt_dir}/sched/activations.cpp ${kirari_trt_dir}/nets/image_key.cpp
  # La mesure du verdict des noyaux natifs (PSNR, pire tuile), reprise par la parité croisée sans lier le lecteur.
  ${PROJECT_SOURCE_DIR}/src/app/play/engines/kernel_verdict.cpp)
target_link_libraries(kirari_backend_cuda_tests PRIVATE
  kirari::gpu kirari::lower kirari::gpu_span_fp8 kirari::gpu_span_fp8_onnx kirari::kernels kirari::media kirari::onnx kirari::core kirari::core_log kirari_backend_cuda_kernels kirari::dep::cudart ${CMAKE_DL_LIBS} Catch2::Catch2WithMain)
target_compile_definitions(kirari_backend_cuda_tests PRIVATE
  KIRARI_BACKEND_CUDA="$<TARGET_FILE:kirari_backend_cuda>"
  KIRARI_TEST_CACHE_DIR="${CMAKE_CURRENT_BINARY_DIR}/engines"
  KIRARI_SPAN_MODEL="${KIRARI_SPAN_MODEL}"
  KIRARI_ARTCNN_MODEL_DIR="${PROJECT_SOURCE_DIR}/tools/upscale/models"
  KIRARI_RIFE_MODEL_DIR="${KIRARI_RIFE_MODEL_DIR}"
  KIRARI_TFIX_MODEL_DIR="${KIRARI_TFIX_MODEL_DIR}"
  KIRARI_PARITE_REPORT="${CMAKE_CURRENT_BINARY_DIR}/parite.tsv")
add_dependencies(kirari_backend_cuda_tests kirari_backend_cuda)
# La parité croisée (cross_parity.h) charge aussi le module Vulkan, sa référence ; absent, elle se saute.
if(TARGET kirari_backend_vulkan)
  target_compile_definitions(kirari_backend_cuda_tests PRIVATE KIRARI_BACKEND_VULKAN="$<TARGET_FILE:kirari_backend_vulkan>")
  add_dependencies(kirari_backend_cuda_tests kirari_backend_vulkan)
else()
  target_compile_definitions(kirari_backend_cuda_tests PRIVATE KIRARI_BACKEND_VULKAN="")
endif()
kirari_set_warnings(kirari_backend_cuda_tests)
catch_discover_tests(kirari_backend_cuda_tests TEST_PREFIX "backend_cuda: " DISCOVERY_MODE PRE_TEST)

# Les tests cachés qui jugent la qualité sur la vraie carte (B40-02) : l'encodage gardé de RIFE fusionné, les
# fenêtres de TemporalFix fusionné, la parité croisée CUDA contre la référence Vulkan (RIFE, DistilDRBA,
# TemporalFix, GMFSS ; aussi lancée par « parite: noeuds natifs », qui prend tout [parite]).
# `ctest -L nvidia` les lance tous avant un tag (voir tests/CMakeLists.txt). Sans modèle ni
# image (variables CMake ci-dessus), un groupe se saute avec sa raison.
kirari_add_hardware_tests(kirari_backend_cuda_tests nvidia 3600 rife_fused tfix_fused parite_croisee)
# La parité par nœud (node_parity.h) : chaque noyau natif contre sa référence, sous un seuil de NMSE, en un seul
# lancement ; le rapport parite.tsv suit les marges. `ctest -L parite` sur un poste CUDA.
if(KIRARI_HARDWARE_TESTS)
  add_test(NAME "parite: noeuds natifs" COMMAND kirari_backend_cuda_tests "[parite]")
  set_tests_properties("parite: noeuds natifs" PROPERTIES LABELS "nvidia;parite" TIMEOUT 3600 RUN_SERIAL TRUE)
  if(NOT KIRARI_HARDWARE_TESTS_STRICT)
    set_tests_properties("parite: noeuds natifs" PROPERTIES SKIP_RETURN_CODE 4)
  endif()
endif()
