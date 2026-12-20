// The swapped player started once (interface in update_selftest.h).
#include "app/play/system/update_selftest.h"

#include <chrono>
#include <format>
#include <string>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "app/play/i18n/i18n.h"
#include "core/text.h"
#include "onnx/process.h"

namespace kirari::app::play {

bool answers_version(std::string_view line, std::string_view version) {
  return core::trim(line) == std::format("kirari {}", version);
}

std::expected<void, Refusal> run_self_test(const std::filesystem::path& executable,
                                           std::string_view version) {
#ifdef _WIN32
  // Inherited by the child: a missing DLL ends it with an error code instead of a box nobody answers.
  const UINT before = SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX);
#endif
  bool answered = false;
  std::string last_line;
  const onnx::ProcessSpec spec{
      .program = executable, .args = {"--version"}, .timeout = std::chrono::minutes(1)};
  const auto exit = onnx::run_process(spec,
                                      [&](std::string_view line) {
                                        answered = answered || answers_version(line, version);
                                        last_line = line;
                                      },
                                      {});
#ifdef _WIN32
  SetErrorMode(before);
#endif
  if (!exit) return std::unexpected(exit.error());
  if (exit->kind == onnx::ExitKind::Exited && exit->code == 0 && answered) return {};
  return refuse(
      RefusalCode::LibraryUnavailable,
      std::format("{}: {} {}", i18n::tr_format("Kirari {} does not start on this computer", version),
                  onnx::describe(*exit), last_line));
}

}  // namespace kirari::app::play
