// kirari_kernels_glsl <file>: writes the GLSL header of the kernels/spec.h constants. A build tool; it goes
// into no shipped binary.
#include <cstddef>
#include <cstdio>
#include <exception>
#include <format>
#include <fstream>
#include <ios>
#include <span>
#include <string>

#include "kernels/glsl.h"

int main(int argc, char** argv) try {
  const std::span args(argv, static_cast<std::size_t>(argc));
  if (args.size() != 2) {
    std::fputs("usage : kirari_kernels_glsl <fichier.glsl>\n", stderr);
    return 2;
  }
  const auto header = kirari::kernels::glsl_spec_header();
  if (!header) {
    const std::string message = std::format(
        "kirari_kernels_glsl : {} : {}\n", kirari::kernels::name(header.error().code), header.error().detail);
    std::fputs(message.c_str(), stderr);
    return 1;
  }
  std::ofstream out(args[1], std::ios::binary | std::ios::trunc);
  out << *header;
  out.close();
  if (!out) {
    std::fputs("kirari_kernels_glsl : écriture impossible\n", stderr);
    return 1;
  }
  return 0;
} catch (const std::exception& error) {
  std::fputs(std::format("kirari_kernels_glsl : {}\n", error.what()).c_str(), stderr);
  return 1;
}
