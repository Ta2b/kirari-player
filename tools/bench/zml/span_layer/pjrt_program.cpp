// Compiler un module MLIR ou HloModuleProto avec l'affectation GPU du banc Zig.
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <string_view>

#include "xla/pjrt/c/pjrt_c_api.h"

int main(int argc, char** argv) {
  if (argc != 5) return 2;
  const std::string_view format{argv[2]};
  if (format != "hlo" && format != "mlir") return 2;
  void* library = dlopen(argv[1], RTLD_NOW | RTLD_GLOBAL);
  if (!library) {
    std::cerr << dlerror() << '\n';
    return 1;
  }
  auto get = reinterpret_cast<const PJRT_Api* (*)()>(dlsym(library, "GetPjrtApi"));
  if (!get) return 1;
  const auto* api = get();
  auto check = [api](PJRT_Error* error) {
    if (!error) return;
    PJRT_Error_Message_Args message{.struct_size = PJRT_Error_Message_Args_STRUCT_SIZE, .error = error};
    api->PJRT_Error_Message(&message);
    std::cerr.write(message.message, message.message_size) << '\n';
    PJRT_Error_Destroy_Args destroy{.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE, .error = error};
    api->PJRT_Error_Destroy(&destroy);
    std::exit(1);
  };
  PJRT_Plugin_Initialize_Args init{.struct_size = PJRT_Plugin_Initialize_Args_STRUCT_SIZE};
  check(api->PJRT_Plugin_Initialize(&init));
  PJRT_NamedValue preallocate{.struct_size = PJRT_NamedValue_STRUCT_SIZE,
                              .name = "preallocate",
                              .name_size = 11,
                              .type = PJRT_NamedValue_kBool,
                              .bool_value = false,
                              .value_size = 1};
  PJRT_Client_Create_Args client{
      .struct_size = PJRT_Client_Create_Args_STRUCT_SIZE, .create_options = &preallocate, .num_options = 1};
  check(api->PJRT_Client_Create(&client));
  std::ifstream input(argv[3], std::ios::binary);
  std::string bytes(std::istreambuf_iterator<char>{input}, {});
  if (!input || bytes.empty()) return 2;
  PJRT_Program program{.struct_size = PJRT_Program_STRUCT_SIZE,
                       .code = bytes.data(),
                       .code_size = bytes.size(),
                       .format = format.data(),
                       .format_size = format.size()};
  constexpr char options[] = "\x1a\x0e\x20\x01\x28\x01\x4a\x08\x08\x01\x10\x01\x1a\x02\x08\x00";
  PJRT_Client_Compile_Args compile{.struct_size = PJRT_Client_Compile_Args_STRUCT_SIZE,
                                   .client = client.client,
                                   .program = &program,
                                   .compile_options = options,
                                   .compile_options_size = sizeof(options) - 1};
  check(api->PJRT_Client_Compile(&compile));
  PJRT_LoadedExecutable_GetExecutable_Args exe{
      .struct_size = PJRT_LoadedExecutable_GetExecutable_Args_STRUCT_SIZE,
      .loaded_executable = compile.executable};
  check(api->PJRT_LoadedExecutable_GetExecutable(&exe));
  PJRT_Executable_Serialize_Args serial{.struct_size = PJRT_Executable_Serialize_Args_STRUCT_SIZE,
                                        .executable = exe.executable};
  check(api->PJRT_Executable_Serialize(&serial));
  std::ofstream output(argv[4], std::ios::binary);
  output.write(serial.serialized_bytes, serial.serialized_bytes_size);
  serial.serialized_executable_deleter(serial.serialized_executable);
  PJRT_Executable_Destroy_Args release{.struct_size = PJRT_Executable_Destroy_Args_STRUCT_SIZE,
                                       .executable = exe.executable};
  check(api->PJRT_Executable_Destroy(&release));
  PJRT_LoadedExecutable_Destroy_Args unload{.struct_size = PJRT_LoadedExecutable_Destroy_Args_STRUCT_SIZE,
                                            .executable = compile.executable};
  check(api->PJRT_LoadedExecutable_Destroy(&unload));
  PJRT_Client_Destroy_Args close{.struct_size = PJRT_Client_Destroy_Args_STRUCT_SIZE,
                                 .client = client.client};
  check(api->PJRT_Client_Destroy(&close));
  return output.good() ? 0 : 1;
}
