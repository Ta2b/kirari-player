# Tests du backend Vulkan sur l'appareil Vulkan du système (la RTX sur le PC de référence,
# lavapipe en CI) : chaque opération du moteur de réseaux contre l'interpréteur de lower,
# graphes façon SPAN et RIFE, artefacts, enregistrements rejoués, KernelOps contre kernels/ref,
# familles de GPU, autotuner, chargement de la bibliothèque avec la bonne et une mauvaise ABI.
# Sans Vulkan, les tests qui en ont besoin sont sautés avec leur raison.

# Une bibliothèque de backend d'une autre ABI, construite ici et jamais rangée dans le dépôt.
add_library(kirari_vk_backend_fake MODULE fake_backend.cpp)
set_target_properties(kirari_vk_backend_fake PROPERTIES PREFIX "" CXX_VISIBILITY_PRESET hidden)
kirari_set_warnings(kirari_vk_backend_fake)

kirari_add_unit_tests(vk_backend
  SOURCES
    backend_rig.cpp
    backend_test.cpp
    checked_artifacts_test.cpp
    checked_artifacts_test.cpp
    deband_test.cpp
    entry_test.cpp
    family_test.cpp
    kernel_ops_test.cpp
    pan_warp_test.cpp
    kernel_planes_test.cpp
    net_alias_test.cpp
    net_artcnn_test.cpp
    net_conv_cn_wino_test.cpp
    net_conv_coopmat_test.cpp
    net_conv_m8_test.cpp
    net_conv_test.cpp
    net_conv_store_test.cpp
    net_conv_wino_tiles_test.cpp
    net_float_twins_test.cpp
    net_conv_tiled_test.cpp
    net_conv_depthwise_test.cpp
    tfix_fused_banc_test.cpp
    queue_bench_test.cpp
    net_f16p_flush_test.cpp
    net_int8_test.cpp
    net_lowering_trials_test.cpp
    net_gate_test.cpp
    net_gmfss_test.cpp
    net_hoist_test.cpp
    net_output_trim_test.cpp
    net_measure_test.cpp
    net_ops_test.cpp
    net_passes_test.cpp
    net_presets_test.cpp
    artifact_purge_test.cpp
    net_profile_test.cpp
    net_rig.cpp
    net_sums_test.cpp
    net_transpose_bench_test.cpp
    net_tune_memory_test.cpp
    net_tune_submit_test.cpp
    net_weights_columns_test.cpp
    drba_fused_chain_test.cpp
    drba_fused_test.cpp
    gmfss_ops_test.cpp
    rife_fused_banc_test.cpp
    drba_fused_banc_test.cpp
    net_isa_audit_test.cpp
    table_capture_test.cpp
    rife_fused_chain_test.cpp
    tfix_fused_chain_test.cpp
    rife_fused_test.cpp
    ring_warp_test.cpp
    slice_ops_test.cpp
    spirv_shared.cpp
    stage_clock_test.cpp
    test_models.cpp
    vendor_runtime_test.cpp
  # onnx : le SHA-256 du vrai modèle des références (onnx/sha256.h).
  DEPS kirari::lower kirari::kernels kirari::core kirari::onnx ${CMAKE_DL_LIBS}
  MAIN kirari_test_vulkan)

# Sorties de référence par modèle (vendor_runtime_test.cpp) : enregistrées sous le dossier du
# build, puis comparées au moteur Vulkan.
# quand son matériel est là. KIRARI_SPAN_MODEL : le vrai SPAN d'AnimeJaNai installé sur le poste,
# lu en place ; absent, seuls les modèles synthétiques servent.
set(KIRARI_SPAN_MODEL "${KIRARI_ANIMEJANAI_ONNX_DIR}/2x_AnimeJaNai_HD_V3.1Sharp1_Performance_SPANF3_b5f48_unshuffle_fp16.onnx"
    CACHE FILEPATH "Modèle SPAN ×2 d'AnimeJaNai pour les tests des runtimes")
# Le dossier des RIFE du lecteur (rife_v4.22_lite.onnx, rife_v4.25.onnx), lus en place par le test caché
# [.rife_fused] : la chaîne fusionnée contre le RIFE entier, tous deux sur le backend Vulkan.
set(KIRARI_RIFE_MODEL_DIR "${KIRARI_MODELS_DIR}" CACHE PATH "Dossier des RIFE ONNX du lecteur (test caché [.rife_fused])")
# La paire de GMFSS (gmfss_fortuna_union_pair.onnx, tools/gmfss/export_gmfss.py), lue en place par net_gmfss_test.cpp.
# tools/release/fetch-models.sh la range avec les RIFE ; sans elle à cet endroit, le voisin « gmfss » de ce dossier,
# dans l'ordre où cherche le lecteur (src/app/play/engines/gmfss_model.cpp).
set(_kirari_gmfss_default "${KIRARI_MODELS_DIR}")
get_filename_component(_kirari_gmfss_parent "${KIRARI_MODELS_DIR}" DIRECTORY)
if(NOT EXISTS "${KIRARI_MODELS_DIR}/gmfss_fortuna_union_pair.onnx" AND IS_DIRECTORY "${_kirari_gmfss_parent}/gmfss")
  set(_kirari_gmfss_default "${_kirari_gmfss_parent}/gmfss")
endif()
set(KIRARI_GMFSS_MODEL_DIR "${_kirari_gmfss_default}" CACHE PATH "Dossier des graphes ONNX de GMFSS")
# Les ArtCNN livrés sont rangés dans le dépôt (190 et 51 Ko) : lus en place par net_artcnn_test.cpp.
target_compile_definitions(kirari_vk_backend_tests PRIVATE
  KIRARI_ARTCNN_MODEL_DIR="${PROJECT_SOURCE_DIR}/tools/upscale/models"
  KIRARI_RIFE_MODEL_DIR="${KIRARI_RIFE_MODEL_DIR}"
  KIRARI_TFIX_MODEL_DIR="${KIRARI_TFIX_MODEL_DIR}"
  KIRARI_GMFSS_MODEL_DIR="${KIRARI_GMFSS_MODEL_DIR}"
  KIRARI_TEST_BACKEND="$<TARGET_FILE:kirari_backend_vulkan>"
  KIRARI_TEST_FAKE_BACKEND="$<TARGET_FILE:kirari_vk_backend_fake>"
  KIRARI_TEST_REFERENCE_DIR="${CMAKE_CURRENT_BINARY_DIR}/reference"
  KIRARI_SPAN_MODEL="${KIRARI_SPAN_MODEL}")
add_dependencies(kirari_vk_backend_tests kirari_backend_vulkan kirari_vk_backend_fake)

# Les tests cachés du repli Vulkan sur la vraie carte (B40-02) : RIFE, DistilDRBA et TemporalFix fusionnés contre le
# moteur entier, la paire GMFSS contre l'interpréteur, le profil de RIFE et les sommes des convolutions (`ctest -L gpu`,
# voir tests/CMakeLists.txt). Les bancs restent à la main (tools/ci/check-hidden-tests.py les nomme).
kirari_add_hardware_tests(kirari_vk_backend_tests gpu 3600 rife_fused drba_fused tfix_fused gmfss_pair rife_profil artcnn_profil span_profil sommes)
