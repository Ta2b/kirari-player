// SPDX-License-Identifier: MPL-2.0
#pragma once

#include <algorithm>
#include <array>
#include <expected>
#include <filesystem>
#include <iterator>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/model_index.h"
#include "gpu/vulkan/backend/net_artifact.h"
#include "gpu/vulkan/backend/net_build.h"

namespace kirari::gpu::vk::net::private_sycl {

struct Rule {
  std::string_view stock, shader;
  std::uint32_t node;
  std::array<std::uint32_t, 3> groups;
  std::span<const std::uint32_t> constants;
  std::span<const std::uint32_t> bindings;
  std::span<const std::uint32_t> push;
  bool keep_push;
  std::uint32_t stock_bindings;
  std::uint32_t stock_push;
};

struct Piece {
  std::string_view name, model_sha, artifact_sha;
  std::span<const Rule> rules;
};

}  // namespace kirari::gpu::vk::net::private_sycl

#include "rules.generated.h"

namespace kirari::gpu::vk::net::private_sycl {

inline std::expected<bool, Refusal> inject(std::string_view model, std::string_view model_sha,
                                           const std::filesystem::path& artifact, Program& program) {
  const auto piece = std::ranges::find(pieces, model, &Piece::name);
  if (piece == std::end(pieces)) return false;
  const auto mismatch = [](std::string note) {
    return std::unexpected(Refusal{RefusalCode::InputMismatch, "RIFE SYCL privé : " + std::move(note)});
  };
  if (piece->model_sha != model_sha) return mismatch("ONNX différent");
  const auto bytes = read_file(artifact);
  if (!bytes) return std::unexpected(bytes.error());
  core::Sha256 sha;
  sha.update(*bytes);
  if (core::to_hex(sha.finish()) != piece->artifact_sha) return mismatch("artefact différent");
  const auto original = deserialize(*bytes);
  if (!original) return std::unexpected(original.error());
  if (program.dispatches != original->dispatches)
    return mismatch("programme abaissé différent de l'artefact");
  if (program.dispatches.size() != piece->rules.size()) return mismatch("nombre de dispatchs différent");
  for (std::size_t i = 0; i < program.dispatches.size(); ++i) {
    const auto& d = program.dispatches[i];
    const auto& r = piece->rules[i];
    if (r.stock != d.shader || r.node != d.node || d.subgroup != 0 || d.bindings.size() != r.stock_bindings ||
        d.push.size() != r.stock_push || !std::ranges::equal(r.constants, d.constants) ||
        std::ranges::any_of(r.bindings, [&](std::uint32_t b) { return b >= d.bindings.size(); }))
      return mismatch("dispatch ou interface différents");
  }
  for (std::size_t i = 0; i < program.dispatches.size(); ++i) {
    auto& d = program.dispatches[i];
    const auto& r = piece->rules[i];
    const auto stock = std::move(d.bindings);
    d.bindings.clear();
    for (auto index : r.bindings) d.bindings.push_back(stock[index]);
    d.shader = r.shader;
    d.constants.clear();
    if (!r.keep_push) {
      d.push.assign(r.push.begin(), r.push.end());
      d.groups = r.groups;
    }
  }
  return true;
}

}  // namespace kirari::gpu::vk::net::private_sycl
