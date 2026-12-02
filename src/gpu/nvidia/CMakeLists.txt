# kirari_backend_tensorrt.so : le backend TensorRT (gpu/backend.h), chargé à l'exécution.
# Il emporte prepare (constructeur trtexec) et sa propre copie de spdlog ; ses symboles
# restent cachés, sauf les trois points d'entrée.
add_library(kirari_backend_tensorrt_kernels STATIC io/deband_kernels.cu nets/drba/kernels.cu nets/drba/tail.cu nets/drba/coarse.cu nets/drba/encoder.cu io/export_kernels.cu
  nets/gmflow/attention_net.cu nets/gmflow/backbone_net.cu nets/gmflow/convex_kernels.cu nets/gmflow/convex_net.cu nets/gmflow/global_kernels.cu nets/gmflow/local_kernels.cu
  nets/gmflow/mlp_net.cu nets/gmflow/scale_kernels.cu nets/gmfss/conv_plan.cu nets/gmfss/conv_tune.cu nets/gmfss/kernels.cu nets/gmfss/splat.cu
  nets/gmfss/ifnet_native.cu nets/gmfss/native_net.cu nets/gmfss/pair_flow_glue.cu nets/gmfss/pair_native_net.cu nets/rife/fused_kernels.cu nets/rife/v1_kernels.cu
  kernels/conv/bench.cu nets/rife/finish.cu nets/rife/glue.cu nets/rife/net.cu kernels/conv/pick.cu
  kernels/conv/weights.cu io/slice_kernels.cu io/stats_kernels.cu
  nets/tfix/tfix_blend_kernels.cu nets/tfix/tfix_fused_kernels.cu nets/tfix/tfix_head.cu nets/tfix/tfix_native_net.cu nets/tfix/tfix_glue_conv.cu kernels/warp/warp.cu)
target_include_directories(kirari_backend_tensorrt_kernels PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(kirari_backend_tensorrt_kernels PRIVATE kirari::dep::cudart)
# -lineinfo pour ncu ; ptxas donne les registres de chaque noyau au journal de build, et un
# débordement de registres en mémoire locale est une erreur (io/pixel_kernels.cuh) sous Linux, où le
# PC de référence et la CI le vérifient ; le code de l'appareil est le même sous Windows, où les
# en-têtes de MSVC que lit nvcc ne doivent pas arrêter la release.
# Les avertissements du compilateur hôte : GCC et Clang sous Linux, MSVC sous Windows.
target_compile_options(kirari_backend_tensorrt_kernels PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --ptxas-options=--verbose,--warn-on-spills>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<PLATFORM_ID:Windows>>>:-Werror=all-warnings -Xcompiler=-Wall,-Wextra>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<PLATFORM_ID:Windows>>:-Xcompiler=/W3>)
set_target_properties(kirari_backend_tensorrt_kernels PROPERTIES POSITION_INDEPENDENT_CODE ON)

# CUTLASS FP8 reste activé par défaut sous Linux avec ses en-têtes intégrés. Windows le construit à la demande,
# avec le préprocesseur conforme de MSVC. L'option de paquet Windows reste à OFF (docs/moteurs.md).
set(KIRARI_CUTLASS_INCLUDE "${PROJECT_SOURCE_DIR}/third_party/cutlass/include")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND EXISTS "${KIRARI_CUTLASS_INCLUDE}/cutlass/cutlass.h")
  set(kirari_span_fp8_default ON)
else()
  set(kirari_span_fp8_default OFF)
endif()
option(KIRARI_WITH_SPAN_FP8 "Construire les noyaux CUTLASS du SPAN entier en FP8 (sm 8.9)" ${kirari_span_fp8_default})
# AUTO suit le choix FP8 à chaque configuration, y compris lorsque la CI le reconfigure dans le même build.
# ON et OFF permettent d'isoler le FP16 natif et le FP8. Le paquet Windows garde ses deux voies à OFF.
set(KIRARI_WITH_SPAN_FP16 AUTO CACHE STRING "Noyaux SPAN FP16 natifs : AUTO, ON ou OFF")
set_property(CACHE KIRARI_WITH_SPAN_FP16 PROPERTY STRINGS AUTO ON OFF)
if(KIRARI_WITH_SPAN_FP16 STREQUAL "AUTO")
  set(kirari_span_fp16 ${KIRARI_WITH_SPAN_FP8})
elseif(KIRARI_WITH_SPAN_FP16 STREQUAL "ON" OR KIRARI_WITH_SPAN_FP16 STREQUAL "OFF")
  set(kirari_span_fp16 ${KIRARI_WITH_SPAN_FP16})
else()
  message(FATAL_ERROR "KIRARI_WITH_SPAN_FP16 attend AUTO, ON ou OFF")
endif()

# Les cibles SPAN spécialisées gardent Ada et Blackwell grand public, avec le PTX de 120 pour le chargement
# sur une carte plus récente. Les capacités à l'exécution restent celles de SpanFp8Net.
function(kirari_span_kernel_target target)
  target_include_directories(${target} PRIVATE "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(${target} PRIVATE kirari::gpu_span_fp8 kirari::dep::cudart)
  set_target_properties(${target} PROPERTIES CUDA_ARCHITECTURES "89-real;120" POSITION_INDEPENDENT_CODE ON)
  target_compile_options(${target} PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -lineinfo -Xcudafe=--diag_suppress=177
      -Xcudafe=--diag_suppress=550 --ptxas-options=--verbose,--warn-on-spills>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<PLATFORM_ID:Windows>>>:-Werror=all-warnings -Xcompiler=-Wall,-Wextra>
    # CCCL de CUDA 13 exige le préprocesseur conforme de MSVC.
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<PLATFORM_ID:Windows>>:-Xcompiler=/Zc:preprocessor>)
endfunction()

add_library(kirari_backend_span_net STATIC)
target_include_directories(kirari_backend_span_net PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(kirari_backend_span_net PRIVATE kirari::gpu_span_fp8 kirari::dep::cudart)
set_target_properties(kirari_backend_span_net PROPERTIES POSITION_INDEPENDENT_CODE ON)
kirari_set_warnings(kirari_backend_span_net)
if(KIRARI_WITH_SPAN_FP8 OR kirari_span_fp16)
  target_sources(kirari_backend_span_net PRIVATE nets/span/net.cpp)
  target_compile_definitions(kirari_backend_span_net PRIVATE
    KIRARI_SPAN_FP8_KERNELS=$<BOOL:${KIRARI_WITH_SPAN_FP8}> KIRARI_SPAN_FP16_KERNELS=$<BOOL:${kirari_span_fp16}>)
else()
  target_sources(kirari_backend_span_net PRIVATE nets/span/net_none.cpp)
endif()
# La référence sert seulement à la dérivation FP8 ; sans CUTLASS, sa version vide la remplace.
if(NOT KIRARI_WITH_SPAN_FP8)
  target_sources(kirari_backend_span_net PRIVATE nets/span/ref_none.cpp)
endif()

if(KIRARI_WITH_SPAN_FP8)
  add_library(kirari_backend_span_fp8_kernels STATIC nets/span/fp8_64.cu nets/span/fp8_48.cu nets/span/ref.cu)
  target_include_directories(kirari_backend_span_fp8_kernels SYSTEM PRIVATE "${KIRARI_CUTLASS_INCLUDE}")
  kirari_span_kernel_target(kirari_backend_span_fp8_kernels)
  target_link_libraries(kirari_backend_span_net PRIVATE kirari_backend_span_fp8_kernels)
  # Sonde provisoire : chaque suspect de l'erreur interne de nvcc sous MSVC dans sa propre unité.
  add_library(kirari_span_ref_sonde STATIC nets/span/sonde/d2s.cu nets/span/sonde/relu16.cu
    nets/span/sonde/plain16.cu nets/span/sonde/misc.cu)
  target_include_directories(kirari_span_ref_sonde SYSTEM PRIVATE "${KIRARI_CUTLASS_INCLUDE}")
  kirari_span_kernel_target(kirari_span_ref_sonde)
endif()
if(kirari_span_fp16)
  add_library(kirari_backend_span_fp16_kernels STATIC nets/span/native16.cu)
  kirari_span_kernel_target(kirari_backend_span_fp16_kernels)
  target_link_libraries(kirari_backend_span_net PRIVATE kirari_backend_span_fp16_kernels)
endif()

add_library(kirari_backend_tensorrt MODULE
  nets/drba/guard.cpp nets/drba/engine.cpp nets/drba/native.cpp entry.cpp sched/graphs.cpp nets/gmflow/pair_flow_net.cpp nets/gmflow/transformer_net.cpp nets/gmfss/engine.cpp verdict/gmfss_fused_trial.cpp nets/gmfss/pair_engine.cpp verdict/gmfss_pair_trial.cpp verdict/gmfss_trial.cpp sched/gpu_timing.cpp io/host_upload.cpp io/ring_slot.cpp nets/rife/engine.cpp nets/rife/native.cpp
  verdict/rife_native_trial.cpp
  io/ingest_chroma.cpp trt/activations.cpp verdict/span_fp8_check.cpp nets/span/engine.cpp tensorrt_backend.cpp io/export.cpp io/kernel_ops.cpp
  nets/gmfss/backend.cpp nets/gmfss/backend_fused.cpp nets/gmfss/backend_pair.cpp sched/tensorrt_lanes.cpp nets/drba/backend.cpp nets/rife/backend.cpp nets/span/backend.cpp
  sched/span_timing.cpp io/stats.cpp nets/tfix/tensorrt_tfix_fused.cpp kernels/warp/tensorrt_warp.cpp nets/tfix/tfix_fused_engine.cpp nets/tfix/tfix_fused_native.cpp
  trt/engine.cpp)
target_include_directories(kirari_backend_tensorrt PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(kirari_backend_tensorrt PRIVATE
  kirari::gpu kirari::gpu_span_fp8 kirari::cuda_fused_keys kirari::cuda_native_mix kirari::cuda_rife_mix kirari::prepare kirari::core_log kirari::dep::spdlog kirari_backend_tensorrt_kernels kirari_backend_span_net
  kirari::dep::tensorrt CUDA::cuda_driver ${CMAKE_DL_LIBS})
# Le trtexec du paquet est celui de la configuration : son SHA-256 entre dans le module, qui refuse
# tout autre fichier posé à côté de lui (P1.21). Le repli sur le trtexec de la machine est réservé
# aux builds de développement.
set(kirari_trtexec_sha256 "")
set(kirari_trtexec_path "")
set(kirari_trtexec_packaged "")
option(KIRARI_TRTEXEC_RAW_VENDOR "Constructeur officiel Linux brut, acquis par le lecteur" OFF)
if(KIRARI_TRTEXEC_RAW_VENDOR)
  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT KIRARI_TRTEXEC OR NOT EXISTS "${KIRARI_TRTEXEC}")
    message(FATAL_ERROR "KIRARI_TRTEXEC_RAW_VENDOR exige le constructeur officiel Linux épinglé")
  endif()
  # Les mêmes octets sont acquis par l'installateur : ne jamais modifier ce binaire à la configuration.
  set(kirari_versions "${PROJECT_SOURCE_DIR}/tools/release/versions.env")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${kirari_versions}")
  file(STRINGS "${kirari_versions}" kirari_builder_pin REGEX "^TENSORRT_LINUX_BUILDER_SHA256=[0-9a-f]+$")
  string(REPLACE "TENSORRT_LINUX_BUILDER_SHA256=" "" kirari_builder_pin "${kirari_builder_pin}")
endif()
if(KIRARI_TRTEXEC AND EXISTS "${KIRARI_TRTEXEC}")
  set(kirari_trtexec_path "${KIRARI_TRTEXEC}")
  set(kirari_trtexec_packaged "${KIRARI_TRTEXEC}")
  # Un trtexec remplacé sur place (TensorRT mis à jour dans le même dossier) refait la configuration : sinon le
  # module garderait l'ancienne empreinte et refuserait le trtexec livré (C01-08).
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${KIRARI_TRTEXEC}")
  # Sous Linux, le paquet range trtexec sur $ORIGIN (ses bibliothèques de NVIDIA sont à côté de lui) : la copie
  # rangée est faite ici, une fois, et c'est son SHA-256 qui entre dans le module ; package-linux.sh livre cette
  # copie telle quelle (KIRARI_TRTEXEC_PACKAGED). Patcher après coup changeait l'empreinte (0.10.0).
  find_program(KIRARI_PATCHELF patchelf)
  if(KIRARI_TRTEXEC_RAW_VENDOR)
    # Le chargeur du constructeur reçoit le dossier du backend dans son seul processus enfant.
  elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND KIRARI_PATCHELF)
    set(kirari_trtexec_packaged "${CMAKE_BINARY_DIR}/trtexec-paquet/trtexec")
    file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/trtexec-paquet")
    file(COPY_FILE "${KIRARI_TRTEXEC}" "${kirari_trtexec_packaged}")
    execute_process(COMMAND "${KIRARI_PATCHELF}" --set-rpath "$ORIGIN" "${kirari_trtexec_packaged}"
                    RESULT_VARIABLE kirari_patchelf_result)
    if(NOT kirari_patchelf_result EQUAL 0)
      message(FATAL_ERROR "patchelf n'a pas rangé ${kirari_trtexec_packaged} sur $ORIGIN")
    endif()
  elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(WARNING "patchelf manquant : le trtexec livré ne trouvera pas ses bibliothèques à côté de lui")
  endif()
  set(KIRARI_TRTEXEC_PACKAGED "${kirari_trtexec_packaged}" CACHE INTERNAL "trtexec livré, celui dont le module garde l'empreinte")
  file(SHA256 "${kirari_trtexec_packaged}" kirari_trtexec_sha256)
  if(KIRARI_TRTEXEC_RAW_VENDOR AND NOT "${kirari_trtexec_sha256}" STREQUAL "${kirari_builder_pin}")
    message(FATAL_ERROR "Constructeur Linux brut : empreinte ${kirari_trtexec_sha256}, attendue ${kirari_builder_pin}")
  endif()
endif()
target_compile_definitions(kirari_backend_tensorrt PRIVATE KIRARI_TRTEXEC_SHA256="${kirari_trtexec_sha256}"
  KIRARI_TRTEXEC_PATH="${kirari_trtexec_path}" $<$<CONFIG:Release>:KIRARI_TRTEXEC_NO_FALLBACK>
  $<$<BOOL:${KIRARI_TRTEXEC_RAW_VENDOR}>:KIRARI_TRTEXEC_RAW_VENDOR>)

# Les tests et les outils ouvrent le module dans son propre dossier. Le constructeur à l'empreinte
# scellée doit déjà y être, même en Release (aucun repli vers le SDK). Le lecteur reprend les mêmes
# ressources à côté de son exécutable, sans changer les règles qui fabriquent les paquets.
set(kirari_tensorrt_assets)
if(kirari_trtexec_packaged)
  list(APPEND kirari_tensorrt_assets "${kirari_trtexec_packaged}")
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  get_filename_component(nvinfer_dir "${KIRARI_NVINFER_LIBRARY}" DIRECTORY)
  get_filename_component(parser_dir "${KIRARI_NVONNXPARSER_LIBRARY}" DIRECTORY)
  file(GLOB trt_libraries CONFIGURE_DEPENDS "${nvinfer_dir}/libnvinfer*.so*" "${parser_dir}/libnvonnxparser*.so*")
  list(APPEND kirari_tensorrt_assets ${trt_libraries})
endif()
# Sous Windows, le PATH du SDK apporte ses DLL : ne jamais les copier dans le dossier du lecteur.
set_property(GLOBAL PROPERTY KIRARI_TENSORRT_LOCAL_ASSETS "${kirari_tensorrt_assets}")
set(kirari_tensorrt_commands)
foreach(asset IN LISTS kirari_tensorrt_assets)
  get_filename_component(name "${asset}" NAME)
  set(force_copy OFF)
  if("${asset}" STREQUAL "${kirari_trtexec_packaged}" AND NOT "${asset}" STREQUAL "${KIRARI_TRTEXEC}")
    # Le trtexec rangé sur $ORIGIN doit être un vrai fichier à côté du module, pas un lien vers trtexec-paquet.
    set(force_copy ON)
  endif()
  list(APPEND kirari_tensorrt_commands COMMAND "${CMAKE_COMMAND}" "-Dsource=${asset}"
    "-Ddestination=$<TARGET_FILE_DIR:kirari_backend_tensorrt>/${name}"
    "-Dforce_copy=${force_copy}" -P "${PROJECT_SOURCE_DIR}/cmake/StageLocalAsset.cmake")
endforeach()
if(kirari_tensorrt_commands)
  add_custom_target(kirari_tensorrt_local_assets ${kirari_tensorrt_commands} VERBATIM)
  add_dependencies(kirari_backend_tensorrt kirari_tensorrt_local_assets)
endif()
# L'empreinte du code d'un ensemble de sources : commentaires de ligne, inclusions, #pragma once et blancs ôtés, une
# empreinte par fichier, triées. Un déplacement, un commentaire ou une mise en forme ne la changent pas ; une
# ligne de code, si. Une source modifiée refait la configuration.
function(kirari_code_digest out)
  set(digests "")
  foreach(file ${ARGN})
    file(READ "${file}" text)
    string(REGEX REPLACE "//[^\n]*" "" text "${text}")
    string(REGEX REPLACE "#include[^\n]*" "" text "${text}")
    string(REGEX REPLACE "#pragma once" "" text "${text}")
    string(REGEX REPLACE "[ \t\r\n]+" " " text "${text}")
    string(SHA256 digest "${text}")
    list(APPEND digests "${digest}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${file}")
  endforeach()
  list(SORT digests)
  string(SHA256 all "${digests}")
  set(${out} "${all}" PARENT_SCOPE)
endfunction()
# Le code du RIFE natif (noyaux, réseau, essai, warp) entre dans l'identité du verdict gardé de son essai
# (verdict/rife_native_verdict.h) : des noyaux changés refont l'essai, un rangement non.
file(GLOB kirari_rife_native_files CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/nets/rife/*"
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/conv/*" "${CMAKE_CURRENT_SOURCE_DIR}/verdict/rife_*" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/warp/warp.*")
kirari_code_digest(kirari_rife_native_digest ${kirari_rife_native_files})
string(SUBSTRING "${kirari_rife_native_digest}" 0 16 kirari_rife_native_digest)
set_property(SOURCE nets/rife/backend.cpp APPEND PROPERTY
  COMPILE_DEFINITIONS KIRARI_RIFE_NATIVE_SOURCES="${kirari_rife_native_digest}")
# Le choix de précision GMFSS est un indice local, spécifique aux sources de ses noyaux et essais.
file(GLOB kirari_gmfss_native_files CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/nets/gmfss/*"
  "${CMAKE_CURRENT_SOURCE_DIR}/nets/gmflow/*" "${CMAKE_CURRENT_SOURCE_DIR}/verdict/mix.*"
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/conv/*" "${CMAKE_CURRENT_SOURCE_DIR}/nets/rife/plan.h" "${CMAKE_CURRENT_SOURCE_DIR}/nets/rife/net.h" "${CMAKE_CURRENT_SOURCE_DIR}/nets/rife/net.cu" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/conv/pick.cu" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/conv/weights.cu" "${CMAKE_CURRENT_SOURCE_DIR}/nets/rife/glue.cu" "${CMAKE_CURRENT_SOURCE_DIR}/nets/rife/finish.cu" "${CMAKE_CURRENT_SOURCE_DIR}/nets/rife/native.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/verdict/gmfss_*" "${CMAKE_CURRENT_SOURCE_DIR}/verdict/rife_native*"
 
  "${PROJECT_SOURCE_DIR}/src/prepare/gmfss_*")
# Les options de compilation des noyaux remplacent l'empreinte de ce fichier : déplacer une source n'y change
# rien.
get_target_property(kirari_kernel_options kirari_backend_tensorrt_kernels COMPILE_OPTIONS)
set(kirari_gmfss_native_digest "${CMAKE_CXX_COMPILER_VERSION}|${CMAKE_CUDA_COMPILER_VERSION}|${CMAKE_CUDA_ARCHITECTURES}|${kirari_kernel_options}|${CMAKE_CXX_FLAGS}|${CMAKE_CUDA_FLAGS}")
foreach(config DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
  string(APPEND kirari_gmfss_native_digest "|${CMAKE_CXX_FLAGS_${config}}|${CMAKE_CUDA_FLAGS_${config}}")
endforeach()
kirari_code_digest(kirari_gmfss_code_digest ${kirari_gmfss_native_files})
string(APPEND kirari_gmfss_native_digest "${kirari_gmfss_code_digest}")
string(SHA256 kirari_gmfss_native_digest "${kirari_gmfss_native_digest}")
set_property(SOURCE verdict/gmfss_trial.cpp APPEND PROPERTY
  COMPILE_DEFINITIONS KIRARI_GMFSS_NATIVE_SOURCES="${kirari_gmfss_native_digest}"
    KIRARI_GMFSS_NATIVE_CONFIG="$<CONFIG>")
set_target_properties(kirari_backend_tensorrt PROPERTIES
  PREFIX "" CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_link_options(kirari_backend_tensorrt PRIVATE LINKER:--exclude-libs,ALL LINKER:--no-undefined)
endif()
kirari_set_warnings(kirari_backend_tensorrt)

# Les bibliothèques statiques liées dans un objet partagé doivent être compilées en PIC. prepare
# et les modules qu'il tire sont déclarés après gpu : la propriété se pose à la fin du projet.
function(kirari_backend_tensorrt_pic)
  foreach(lib kirari_prepare kirari_core kirari_core_log kirari_kernels kirari_gpu_span_fp8 kirari_cuda_fused_keys
          kirari_cuda_native_mix kirari_cuda_rife_mix)
    if(TARGET ${lib})
      set_property(TARGET ${lib} PROPERTY POSITION_INDEPENDENT_CODE ON)
    endif()
  endforeach()
endfunction()
cmake_language(DEFER DIRECTORY "${PROJECT_SOURCE_DIR}" CALL kirari_backend_tensorrt_pic)

# Outil de contrôle du SPAN FP8 : tools/span/derive_span_fp8.py y passe les images de validation et chronomètre.
if(KIRARI_WITH_SPAN_FP8)
  add_executable(kirari_span_fp8_run nets/span/run.cpp)
  target_include_directories(kirari_span_fp8_run PRIVATE "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(kirari_span_fp8_run PRIVATE kirari::gpu_span_fp8 kirari::gpu_span_fp8_onnx kirari_backend_span_net
    kirari::dep::cudart)
  kirari_set_warnings(kirari_span_fp8_run)
  # Le banc des formes de tuile (nets/span/tile_bench.cu) : des formes que le lecteur ne prend pas, dont certaines
  # débordent de registres ; ptxas le dit (--warn-on-spills) sans arrêter la construction.
  add_executable(kirari_span_tile_bench nets/span/tile_bench.cu)
  target_include_directories(kirari_span_tile_bench PRIVATE "${PROJECT_SOURCE_DIR}/src")
  target_include_directories(kirari_span_tile_bench SYSTEM PRIVATE "${KIRARI_CUTLASS_INCLUDE}")
  target_link_libraries(kirari_span_tile_bench PRIVATE kirari::dep::cudart)
  set_target_properties(kirari_span_tile_bench PROPERTIES CUDA_ARCHITECTURES "89-real;120")
  target_compile_options(kirari_span_tile_bench PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -lineinfo -Xcudafe=--diag_suppress=177
      -Xcudafe=--diag_suppress=550 --ptxas-options=--warn-on-spills>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<PLATFORM_ID:Windows>>:-Xcompiler=/Zc:preprocessor>)
endif()
