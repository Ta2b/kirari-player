# gpu : exécution du Plan, ring de sortie, flux de calcul. Thread gpu.
# Les backends CUDA et Vulkan sont des bibliothèques chargées à l'exécution.
# Paquet de poids du SPAN entier (C++ pur) ; ses noyaux natifs sont dans nvidia/.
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
# Écrite dans un en-tête que seul gpu/backend.h lit, réécrit seulement s'il change : posée en définition sur
# kirari::gpu, elle changeait la ligne de commande des 543 unités qui le lient, à chaque retouche de la frontière.
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/generated/gpu/boundary_hash.h"
     CONTENT "// Écrit par src/gpu/CMakeLists.txt : l'empreinte de la frontière (cmake/BoundaryHash.cmake).\n#pragma once\n#define KIRARI_BOUNDARY_HASH 0x${kirari_boundary}ULL\n")
target_include_directories(kirari_gpu INTERFACE "${CMAKE_CURRENT_BINARY_DIR}/generated")

# Socle de calcul Vulkan (vk_compute), sous vulkan/compute.
add_subdirectory(vulkan)
# Les clés d'Artifact des moteurs fusionnés du backend CUDA, en C++ pur : testées sans CUDA (B03-09).
kirari_add_module(cuda_fused_keys SOURCES nvidia/verdict/keys.cpp DEPS kirari::kernels PRIVATE_DEPS kirari::core_types)
