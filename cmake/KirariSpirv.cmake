# kirari_add_spirv(<cible> NAMESPACE <espace> SHADERS <fichier.comp>...
#               [VARIANT <suffixe> DEFINES <MACRO[=valeur]>... VARIANT_SHADERS <fichier.comp>...]
#               [NAMED <nom>|<fichier.comp>|<MACRO[=valeur]>[,<MACRO[=valeur]>]...]...)
#
# Compile chaque shader compute en SPIR-V hors ligne avec KIRARI_GLSLC, le valide par spirv-val
# s'il est trouvé, puis embarque ses mots dans la cible : un .cpp et un .h générés dans le
# dossier de construction, rien n'entre dans le dépôt. Le shader « dossier/nom.comp » s'appelle
# « nom » ; une variante se compile avec -D<MACRO> et s'appelle « nom_<suffixe> ». Une entrée NAMED donne
# son nom et ses définitions à un module : un même source compilé en plusieurs modules (les largeurs de
# net_conv_cn_wino_f16.comp).
#
# L'en-tête généré, <cible>_spirv.h, déclare dans <espace> :
#   std::span<const SpirvShader> shaders();          tous les shaders, dans l'ordre déclaré
#   std::span<const std::uint32_t> words(name);      les mots du shader nommé, vides s'il manque
#
# Les shaders incluent kirari_kernels_spec.glsl (constantes de kernels/spec.h, généré par
# src/kernels) et les .glsl de leur propre dossier.
#
# Ce fichier sert aussi de script : cmake -DKIRARI_SPIRV_IN=<.spv> -DKIRARI_SPIRV_OUT=<.inc>
# -P KirariSpirv.cmake écrit les mots d'un module SPIR-V en liste C++.

if(CMAKE_SCRIPT_MODE_FILE AND DEFINED KIRARI_SPIRV_IN)
  file(READ "${KIRARI_SPIRV_IN}" hex HEX)
  string(LENGTH "${hex}" digits)
  math(EXPR remainder "${digits} % 8")
  # Un module commence par le nombre magique 0x07230203, rangé en petit-boutiste par glslc.
  string(SUBSTRING "${hex}" 0 8 magic)
  if(digits EQUAL 0 OR NOT remainder EQUAL 0 OR NOT magic STREQUAL "03022307")
    message(FATAL_ERROR "${KIRARI_SPIRV_IN} : module SPIR-V invalide (${digits} chiffres, en-tête ${magic})")
  endif()
  string(REGEX REPLACE "(..)(..)(..)(..)" "0x\\4\\3\\2\\1u,\n" words "${hex}")
  file(WRITE "${KIRARI_SPIRV_OUT}" "${words}")
  return()
endif()

include_guard(GLOBAL)

# spirv-val : celui du système ou du SDK Vulkan ; sous Windows, l'outil de l'hôte du port spirv-tools de vcpkg
# (tiré par shaderc). Absent, les shaders ne sont pas validés : la configuration le dit, et
# KIRARI_REQUIRE_SPIRV_VAL (la CI) en fait une erreur.
find_program(KIRARI_SPIRV_VAL NAMES spirv-val
  HINTS "$ENV{VULKAN_SDK}/bin" "${VCPKG_INSTALLED_DIR}/${VCPKG_HOST_TRIPLET}/tools/spirv-tools")
option(KIRARI_REQUIRE_SPIRV_VAL "Refuser de configurer sans spirv-val" OFF)
if(NOT KIRARI_SPIRV_VAL)
  if(KIRARI_REQUIRE_SPIRV_VAL)
    message(FATAL_ERROR "spirv-val introuvable (KIRARI_REQUIRE_SPIRV_VAL) : paquet spirv-tools, ou SDK Vulkan")
  endif()
  message(STATUS "spirv-val introuvable : les shaders de calcul ne sont pas validés à la construction")
endif()
# spirv-opt, au même endroit que spirv-val. Les shaders de KIRARI_SPIRV_OPT_APART sont compilés par glslc sans
# -O puis optimisés par spirv-opt -O (les mêmes passes) : l'optimiseur intégré au glslc de shaderc 2023.8
# (Ubuntu 24.04, image de la CI) plante en repliant une instruction de net_conv_c64_wino_f16 (et de ses autres
# largeurs), alors que spirv-opt, seul, l'optimise. Sans spirv-opt, ils restent non optimisés (le pilote optimise
# de toute façon).
find_program(KIRARI_SPIRV_OPT NAMES spirv-opt
  HINTS "$ENV{VULKAN_SDK}/bin" "${VCPKG_INSTALLED_DIR}/${VCPKG_HOST_TRIPLET}/tools/spirv-tools")
set(KIRARI_SPIRV_OPT_APART net_conv_c16_wino_f16 net_conv_c32_wino_f16 net_conv_c48_wino_f16 net_conv_c64_wino_f16
    net_conv_c96_wino_f16 net_conv_c16_wino_f32 net_conv_c32_wino_f32 net_conv_c48_wino_f32 net_conv_c64_wino_f32
    net_conv_c96_wino_f32
    CACHE INTERNAL "Shaders optimisés par spirv-opt hors de glslc")
# Les shaders de KIRARI_SPIRV_UNCHECKED ne passent ni par l'optimiseur ni par spirv-val : ils emploient une
# capacité que les SPIRV-Tools de la construction ne connaissent pas encore (DotProductFloat16AccFloat32VALVE de
# SPV_VALVE_mixed_float_dot_product, refusée par spirv-val et spirv-opt 2025.1 : « Invalid capability operand »).
# Le pilote optimise ; les couches de validation et la parité contre le direct jugent le module.
set(KIRARI_SPIRV_UNCHECKED net_conv_tiled_dot2_f16 net_conv_dot2_f16 net_conv_wino_dot2_f16
    CACHE INTERNAL "Shaders hors de spirv-opt et spirv-val")
# En cache : include_guard(GLOBAL) n'exécute ce fichier qu'une fois, et un autre dossier qui
# appelle kirari_add_spirv ne verrait pas une variable ordinaire posée ici.
set(KIRARI_SPIRV_SCRIPT "${CMAKE_CURRENT_LIST_FILE}" CACHE INTERNAL "Script de conversion SPIR-V vers C++")
# La cible de glslc et spirv-val est la version minimale qu'exige le lecteur (kMinApiVersion,
# src/gpu/vulkan/compute/vulkan.h), lue là pour ne jamais s'en écarter : un module plus récent
# serait refusé par un appareil que le lecteur accepte, un plus ancien priverait les shaders du
# cœur de cette version. tools/ci/check-shaders.sh la lit de même.
file(STRINGS "${CMAKE_CURRENT_LIST_DIR}/../src/gpu/vulkan/compute/vulkan.h" kirari_min_api
     REGEX "kMinApiVersion = VK_API_VERSION_1_[0-9]+;")
if(NOT kirari_min_api MATCHES "VK_API_VERSION_1_([0-9]+)")
  message(FATAL_ERROR "kMinApiVersion introuvable dans src/gpu/vulkan/compute/vulkan.h")
endif()
set(KIRARI_SPIRV_TARGET_ENV "vulkan1.${CMAKE_MATCH_1}" CACHE INTERNAL "Environnement cible de glslc et spirv-val")

# Une commande par shader : glslc vers un .spv temporaire, spirv-val, puis la liste de mots.
# Le .inc n'est écrit qu'après une validation réussie : un module refusé ne reste jamais à jour.
function(_kirari_spirv_command source name defines out_dir out_inc)
  set(spv "${out_dir}/${name}.spv")
  set(inc "${out_dir}/${name}.spv.inc")
  set(dep "${out_dir}/${name}.d")
  set(define_flags "")
  foreach(definition IN LISTS defines)
    list(APPEND define_flags "-D${definition}")
  endforeach()
  set(validate "")
  if(KIRARI_SPIRV_VAL AND NOT name IN_LIST KIRARI_SPIRV_UNCHECKED)
    set(validate COMMAND "${KIRARI_SPIRV_VAL}" --target-env "${KIRARI_SPIRV_TARGET_ENV}" "${spv}")
  endif()
  get_filename_component(source_dir "${source}" DIRECTORY)
  set(glslc_opt -O)
  set(separate_opt "")
  if(name IN_LIST KIRARI_SPIRV_UNCHECKED)
    set(glslc_opt "")
  elseif(name IN_LIST KIRARI_SPIRV_OPT_APART)
    set(glslc_opt "")
    if(KIRARI_SPIRV_OPT)
      set(separate_opt COMMAND "${KIRARI_SPIRV_OPT}" --target-env=${KIRARI_SPIRV_TARGET_ENV} -O "${spv}" -o "${spv}")
    endif()
  endif()
  add_custom_command(
    OUTPUT "${inc}"
    BYPRODUCTS "${spv}"
    COMMAND "${KIRARI_GLSLC}" --target-env=${KIRARI_SPIRV_TARGET_ENV} -Werror ${glslc_opt}
            -I "${KIRARI_KERNELS_GLSL_DIR}" -I "${source_dir}" ${define_flags}
            -MD -MF "${dep}" -MT "${inc}" -o "${spv}" "${source}"
    ${separate_opt}
    ${validate}
    COMMAND "${CMAKE_COMMAND}" -DKIRARI_SPIRV_IN=${spv} -DKIRARI_SPIRV_OUT=${inc} -P "${KIRARI_SPIRV_SCRIPT}"
    DEPENDS "${source}" "${KIRARI_KERNELS_GLSL_DIR}/kirari_kernels_spec.glsl" kirari_kernels_glsl_header
            "${KIRARI_SPIRV_SCRIPT}"
    DEPFILE "${dep}"
    COMMENT "SPIR-V ${name}"
    VERBATIM)
  set(${out_inc} "${inc}" PARENT_SCOPE)
endfunction()

function(kirari_add_spirv target)
  cmake_parse_arguments(ARG "" "NAMESPACE;VARIANT" "SHADERS;DEFINES;VARIANT_SHADERS;NAMED" ${ARGN})
  if(NOT ARG_NAMESPACE OR NOT ARG_SHADERS)
    message(FATAL_ERROR "kirari_add_spirv(${target}) : NAMESPACE et SHADERS sont obligatoires")
  endif()
  if(ARG_VARIANT_SHADERS AND NOT ARG_VARIANT)
    message(FATAL_ERROR "kirari_add_spirv(${target}) : VARIANT_SHADERS sans VARIANT")
  endif()

  set(out_dir "${CMAKE_CURRENT_BINARY_DIR}/${target}_spirv")
  file(MAKE_DIRECTORY "${out_dir}")
  set(names "")
  set(includes "")

  # Chaque entrée : <source>|<nom>|<définitions séparées par des virgules>.
  set(entries "")
  foreach(source IN LISTS ARG_SHADERS)
    get_filename_component(stem "${source}" NAME_WE)
    list(APPEND entries "${source}|${stem}|")
  endforeach()
  string(REPLACE ";" "," variant_defines "${ARG_DEFINES}")
  foreach(source IN LISTS ARG_VARIANT_SHADERS)
    get_filename_component(stem "${source}" NAME_WE)
    list(APPEND entries "${source}|${stem}_${ARG_VARIANT}|${variant_defines}")
  endforeach()
  foreach(named IN LISTS ARG_NAMED)
    string(REPLACE "|" ";" fields "${named}")
    list(LENGTH fields field_count)
    if(NOT field_count EQUAL 3)
      message(FATAL_ERROR "kirari_add_spirv(${target}) : NAMED attend <nom>|<source>|<définitions>, pas ${named}")
    endif()
    list(GET fields 0 name)
    list(GET fields 1 source)
    list(GET fields 2 packed)
    list(APPEND entries "${source}|${name}|${packed}")
  endforeach()

  foreach(entry IN LISTS entries)
    string(REPLACE "|" ";" fields "${entry}")
    list(GET fields 0 source)
    list(GET fields 1 name)
    list(LENGTH fields field_count)
    set(defines "")
    if(field_count GREATER 2)
      list(GET fields 2 packed)
      string(REPLACE "," ";" defines "${packed}")
    endif()
    if(NOT IS_ABSOLUTE "${source}")
      set(source "${CMAKE_CURRENT_SOURCE_DIR}/${source}")
    endif()
    if(name IN_LIST names)
      message(FATAL_ERROR "kirari_add_spirv(${target}) : deux shaders s'appellent ${name}")
    endif()
    _kirari_spirv_command("${source}" "${name}" "${defines}" "${out_dir}" inc)
    list(APPEND names "${name}")
    list(APPEND includes "${inc}")
  endforeach()

  # En-tête et table générés : une liste constexpr par shader, incluse depuis son .inc.
  set(header "${out_dir}/${target}_spirv.h")
  set(table "${out_dir}/${target}_spirv.cpp")
  set(header_text "// Généré par kirari_add_spirv(${target}) : ne pas modifier.
#pragma once

#include <cstdint>
#include <span>
#include <string_view>

namespace ${ARG_NAMESPACE} {

struct SpirvShader {
  std::string_view name;
  std::span<const std::uint32_t> words;
};

// Tous les shaders de ${target}, dans l'ordre de leur déclaration.
std::span<const SpirvShader> shaders();

// Les mots du shader nommé, vides s'il n'existe pas.
std::span<const std::uint32_t> words(std::string_view name);

}  // namespace ${ARG_NAMESPACE}
")
  set(arrays "")
  set(rows "")
  foreach(name IN LISTS names)
    string(APPEND arrays "constexpr std::uint32_t k_${name}[] = {\n#include \"${name}.spv.inc\"\n};\n")
    string(APPEND rows "    SpirvShader{\"${name}\", k_${name}},\n")
  endforeach()
  set(table_text "// Généré par kirari_add_spirv(${target}) : ne pas modifier.
#include \"${target}_spirv.h\"

#include <array>

namespace ${ARG_NAMESPACE} {
namespace {

${arrays}
constexpr std::array kShaders{
${rows}};

}  // namespace

std::span<const SpirvShader> shaders() {
  return kShaders;
}

std::span<const std::uint32_t> words(std::string_view name) {
  for (const SpirvShader& shader : kShaders) {
    if (shader.name == name) return shader.words;
  }
  return {};
}

}  // namespace ${ARG_NAMESPACE}
")
  file(CONFIGURE OUTPUT "${header}" CONTENT "${header_text}" @ONLY)
  file(CONFIGURE OUTPUT "${table}" CONTENT "${table_text}" @ONLY)

  target_sources(${target} PRIVATE "${table}" ${includes})
  target_include_directories(${target} PUBLIC "${out_dir}")
  add_dependencies(${target} kirari_kernels_glsl_header)
endfunction()
