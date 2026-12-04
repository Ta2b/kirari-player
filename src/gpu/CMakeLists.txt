# gpu : exécution du Plan, ring de sortie, flux de calcul. Thread gpu.
# Les backends CUDA et Vulkan sont des bibliothèques chargées à l'exécution.
# Paquet de poids du SPAN entier en FP8 (C++ pur) ; ses noyaux CUTLASS sont dans nvidia/.
add_subdirectory(span_fp8)
if(KIRARI_WITH_CUDA)
  add_subdirectory(nvidia)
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
# Les clés d'Artifact des moteurs fusionnés du backend CUDA, en C++ pur : testées sans CUDA (B03-09).
kirari_add_module(cuda_fused_keys SOURCES nvidia/verdict/keys.cpp DEPS kirari::kernels)
