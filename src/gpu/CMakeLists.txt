# gpu : exécution du Plan, ring de sortie, flux de calcul. Thread gpu.
# Les moteurs TensorRT (CUDA) et Vulkan sont des bibliothèques chargées à l'exécution.
# ir/ est la représentation interne du moteur Vulkan.
add_subdirectory(ir)
# Paquet de poids du SPAN entier en FP8 (C++ pur) ; ses noyaux CUTLASS sont dans cuda/backend.
add_subdirectory(span_fp8)
if(KIRARI_WITH_CUDA)
  add_subdirectory(cuda)
endif()

kirari_add_module(gpu DEPS kirari::core kirari::core_log kirari::kernels)

# L'empreinte des en-têtes de la frontière (cmake/BoundaryHash.cmake), recalculée quand l'un d'eux change.
include(BoundaryHash)
list(TRANSFORM KIRARI_BOUNDARY_HEADERS PREPEND "${PROJECT_SOURCE_DIR}/" OUTPUT_VARIABLE kirari_boundary_files)
kirari_boundary_hash(kirari_boundary ${kirari_boundary_files})
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${kirari_boundary_files})
target_compile_definitions(kirari_gpu INTERFACE KIRARI_BOUNDARY_HASH=0x${kirari_boundary}ULL)

# Socle de calcul Vulkan (vk_compute), sous vulkan/compute.
add_subdirectory(vulkan)
# Les clés d'Artifact des moteurs fusionnés du backend TensorRT, en C++ pur : testées sans CUDA (B03-09).
kirari_add_module(cuda_fused_keys SOURCES cuda/backend/fused_keys.cpp DEPS kirari::kernels)
# Le choix d'un mélange de morceaux natifs de GMFSS, sur native_mix (commun), en C++ pur : testé sans CUDA.
kirari_add_module(cuda_native_mix SOURCES cuda/backend/native_mix.cpp cuda/backend/gmfss_mix.cpp)
# Le choix du mélange du RIFE natif, sa référence et son verdict gardé, en C++ pur : testés sans CUDA.
kirari_add_module(cuda_rife_mix SOURCES cuda/backend/rife_mix_choice.cpp cuda/backend/rife_native_verdict.cpp
  DEPS kirari::core_types)
