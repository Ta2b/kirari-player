find_package(Catch2 3 CONFIG REQUIRED)
include(Catch)

# Les tests cachés qui jugent sur la vraie carte ou sur un modèle installé (B40-02), un test CTest par groupe Catch
# `[.groupe]`, étiqueté pour `ctest -L <label>` : nvidia (TensorRT, noyaux CUDA, NVDEC), gpu (repli Vulkan sur une carte
# matérielle), models (SPAN installé sur le poste). Hors KIRARI_HARDWARE_TESTS ils ne sont pas enregistrés : la CI sous
# lavapipe, la garde de release et le plafond de tests sautés ne les voient pas. Les préréglages linux-prefix-cuda et windows-rtx l'allument.
option(KIRARI_HARDWARE_TESTS "Enregistrer les tests cachés qui demandent une vraie carte ou des modèles (ctest -L nvidia|gpu|models)" OFF)
# Sur le PC de référence (windows-rtx), un test matériel qui se saute (pilote absent, modèle introuvable) est un
# échec, pas un « Skipped » vert : sans cela, tout passe au vert avec les tests sautés (C40-04).
option(KIRARI_HARDWARE_TESTS_STRICT "Un test matériel sauté échoue (le PC de référence)" OFF)
function(kirari_add_hardware_tests target label timeout)
  if(NOT KIRARI_HARDWARE_TESTS)
    return()
  endif()
  foreach(group IN LISTS ARGN)
    set(name "${label}: ${target} ${group}")
    add_test(NAME "${name}" COMMAND ${target} "[.${group}]")
    set_tests_properties("${name}" PROPERTIES LABELS ${label} TIMEOUT ${timeout} RUN_SERIAL TRUE)
    if(NOT KIRARI_HARDWARE_TESTS_STRICT)
      set_tests_properties("${name}" PROPERTIES SKIP_RETURN_CODE 4)
    endif()
  endforeach()
endfunction()

# Where the engine tests look for the models the machine already has: the folder tools/release/fetch-models.sh
# fills (onnx/ for SPAN, rife/ for RIFE and DistilDRBA), the one the player also tries (kDevModelsDir, options.h).
# HOME does not exist on Windows: without this fallback the paths became "/kirari/...", and the engine tests were
# skipped silently (B28-10). Two settings to set together for another layout: KIRARI_MODELS_DIR (rife_v4.25.onnx,
# distil_drba_v2_lite.onnx...) and KIRARI_ANIMEJANAI_ONNX_DIR (the AnimeJaNai SPAN models); each test keeps its own
# precise setting (KIRARI_SPAN_MODEL...).
if(WIN32)
  # Forward slashes: the path goes into compile definitions (a C string, where "\U" is an error).
  file(TO_CMAKE_PATH "$ENV{USERPROFILE}" KIRARI_TEST_HOME)
else()
  set(KIRARI_TEST_HOME "$ENV{HOME}")
endif()
set(KIRARI_ANIMEJANAI_ONNX_DEFAULT "${KIRARI_TEST_HOME}/kirari/models/onnx")
set(KIRARI_MODELS_DIR "${KIRARI_TEST_HOME}/kirari/models/rife" CACHE PATH "Dossier des RIFE et DistilDRBA ONNX pour les tests de moteurs")
set(KIRARI_ANIMEJANAI_ONNX_DIR "${KIRARI_ANIMEJANAI_ONNX_DEFAULT}"
    CACHE PATH "Dossier des SPAN ONNX d'AnimeJaNai pour les tests de moteurs")
# Partagé par les tests de découpe et le test matériel du backend (enregistré avant prepare).
# Garder l'ancien défaut si les modèles sont rangés dans le même dossier, sinon préférer
# le rangement du lecteur : models/rife et models/temporalfix côte à côte.
set(_kirari_tfix_base "${KIRARI_MODELS_DIR}")
if(KIRARI_DRBA_MODEL_DIR)
  set(_kirari_tfix_base "${KIRARI_DRBA_MODEL_DIR}")
endif()
get_filename_component(_kirari_tfix_parent "${_kirari_tfix_base}" DIRECTORY)
set(_kirari_tfix_default "${_kirari_tfix_base}/temporalfix")
if(IS_DIRECTORY "${_kirari_tfix_parent}/temporalfix")
  set(_kirari_tfix_default "${_kirari_tfix_parent}/temporalfix")
endif()
set(KIRARI_TFIX_MODEL_DIR "${_kirari_tfix_default}" CACHE PATH "Dossier des TemporalFix ONNX du lecteur")

# Support commun aux tests qui créent un appareil Vulkan (couche de validation, main).
add_subdirectory(support)

# Chaque module construit ajoute ses tests ; un dossier par module.
file(GLOB module_dirs LIST_DIRECTORIES true "${CMAKE_CURRENT_SOURCE_DIR}/unit/*")
foreach(dir IN LISTS module_dirs)
  get_filename_component(module "${dir}" NAME)
  if(IS_DIRECTORY "${dir}" AND TARGET kirari_${module})
    add_subdirectory("${dir}")
  endif()
endforeach()

# Fuzz des entrées venues de l'extérieur (tests/fuzz), avec le lecteur ; POSIX seulement.
if(TARGET kirari_app AND NOT WIN32)
  add_subdirectory(fuzz)
endif()
