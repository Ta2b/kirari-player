cmake_minimum_required(VERSION 3.28)

file(MAKE_DIRECTORY "${work}/sdk" "${work}/package" "${work}/module" "${work}/app")
set(original "${work}/sdk/trtexec")
set(packaged "${work}/package/trtexec")
set(module "${work}/module/trtexec")
set(app "${work}/app/trtexec")
file(WRITE "${original}" "SDK builder")
file(WRITE "${packaged}" "package builder")

function(stage source destination copy)
  execute_process(COMMAND "${CMAKE_COMMAND}" "-Dsource=${source}" "-Ddestination=${destination}"
                  "-Dforce_copy=${copy}" -P "${stage_script}"
                  COMMAND_ERROR_IS_FATAL ANY)
endfunction()

function(same_bytes expected actual)
  file(SHA256 "${expected}" wanted)
  file(SHA256 "${actual}" got)
  if(NOT wanted STREQUAL got)
    message(FATAL_ERROR "The fingerprint of ${actual} differs from ${expected}")
  endif()
endfunction()

stage("${original}" "${module}" OFF)
same_bytes("${original}" "${module}")
stage("${original}" "${module}" OFF)
if(NOT WIN32 AND NOT IS_SYMLINK "${module}")
  message(FATAL_ERROR "The local Linux resource should be a link")
endif()

# Replace an old SDK link with a real copy of the sealed executable, without touching the SDK.
stage("${packaged}" "${module}" ON)
stage("${packaged}" "${app}" ON)
if(IS_SYMLINK "${module}" OR IS_SYMLINK "${app}")
  message(FATAL_ERROR "The builder stored on ORIGIN must be a real copy")
endif()
same_bytes("${packaged}" "${module}")
same_bytes("${packaged}" "${app}")
file(READ "${original}" original_bytes)
if(NOT original_bytes STREQUAL "SDK builder")
  message(FATAL_ERROR "The original SDK was modified")
endif()

# A new configuration that changes the builder leaves no outdated copy.
file(WRITE "${packaged}" "new package builder")
stage("${packaged}" "${module}" ON)
stage("${packaged}" "${app}" ON)
same_bytes("${packaged}" "${module}")
same_bytes("${packaged}" "${app}")
