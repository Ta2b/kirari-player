cmake_minimum_required(VERSION 3.28)

file(MAKE_DIRECTORY "${work}/sdk" "${work}/paquet" "${work}/module" "${work}/app")
set(original "${work}/sdk/trtexec")
set(packaged "${work}/paquet/trtexec")
set(module "${work}/module/trtexec")
set(app "${work}/app/trtexec")
file(WRITE "${original}" "constructeur du SDK")
file(WRITE "${packaged}" "constructeur du paquet")

function(stage source destination copy)
  execute_process(COMMAND "${CMAKE_COMMAND}" "-Dsource=${source}" "-Ddestination=${destination}"
                  "-Dforce_copy=${copy}" -P "${stage_script}"
                  COMMAND_ERROR_IS_FATAL ANY)
endfunction()

function(same_bytes expected actual)
  file(SHA256 "${expected}" wanted)
  file(SHA256 "${actual}" got)
  if(NOT wanted STREQUAL got)
    message(FATAL_ERROR "L'empreinte de ${actual} diffère de ${expected}")
  endif()
endfunction()

stage("${original}" "${module}" OFF)
same_bytes("${original}" "${module}")
stage("${original}" "${module}" OFF)
if(NOT WIN32 AND NOT IS_SYMLINK "${module}")
  message(FATAL_ERROR "La ressource locale Linux devrait être un lien")
endif()

# Replace an old SDK link with a real copy of the sealed executable, without touching the SDK.
stage("${packaged}" "${module}" ON)
stage("${packaged}" "${app}" ON)
if(IS_SYMLINK "${module}" OR IS_SYMLINK "${app}")
  message(FATAL_ERROR "Le constructeur rangé sur ORIGIN doit être une vraie copie")
endif()
same_bytes("${packaged}" "${module}")
same_bytes("${packaged}" "${app}")
file(READ "${original}" original_bytes)
if(NOT original_bytes STREQUAL "constructeur du SDK")
  message(FATAL_ERROR "Le SDK original a été modifié")
endif()

# A new configuration that changes the builder leaves no outdated copy.
file(WRITE "${packaged}" "nouveau constructeur du paquet")
stage("${packaged}" "${module}" ON)
stage("${packaged}" "${app}" ON)
same_bytes("${packaged}" "${module}")
same_bytes("${packaged}" "${app}")
