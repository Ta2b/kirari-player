# cmake -DOUTPUT=<file.cpp> -DINPUTS=<a.hook;b.hook> [-DHEADER=render/other.h] -P embed_shaders.cmake
#
# Writes a .cpp that defines, for each hook, a std::string_view over its exact bytes (shaders.h, or the HEADER
# that declares them). The bytes go through as hexadecimal: no escaping, no literal length limit (MSVC refuses
# strings longer than 16 KiB). Carriage returns are removed: a Windows checkout (core.autocrlf) turns the
# .hook files into CRLF, and grade.cpp looks for its marks followed by "\n" (otherwise the look hook no longer
# compiled).
if(NOT HEADER)
  set(HEADER "render/shaders.h")
endif()
set(body "// Généré par src/render/embed_shaders.cmake : ne pas modifier.\n")
string(APPEND body "#include \"${HEADER}\"\n\nnamespace kirari::render::shaders {\nnamespace {\n")
set(views "")
foreach(input IN LISTS INPUTS)
  get_filename_component(stem "${input}" NAME_WE)
  string(REPLACE "-" "_" ident "${stem}")
  file(READ "${input}" hex HEX)
  string(REGEX REPLACE "([0-9a-f][0-9a-f])" "'\\\\x\\1'," bytes "${hex}")
  string(REPLACE "'\\x0d'," "" bytes "${bytes}")
  string(LENGTH "${bytes}" bytes_length)
  math(EXPR size "${bytes_length} / 7")  # "'\x..',": seven characters per byte
  string(REGEX REPLACE "(('\\\\x[0-9a-f][0-9a-f]',){16})" "\\1\n  " bytes "${bytes}")
  string(APPEND body "constexpr char k_${ident}[${size}] = {\n  ${bytes}\n};\n")
  string(APPEND views "const std::string_view ${ident}{k_${ident}, sizeof(k_${ident})};\n")
endforeach()
string(APPEND body "}  // namespace\n\n${views}\n}  // namespace kirari::render::shaders\n")
file(WRITE "${OUTPUT}.tmp" "${body}")
file(COPY_FILE "${OUTPUT}.tmp" "${OUTPUT}" ONLY_IF_DIFFERENT)
file(REMOVE "${OUTPUT}.tmp")
