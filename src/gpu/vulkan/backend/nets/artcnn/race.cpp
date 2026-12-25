#include "gpu/vulkan/backend/nets/artcnn/race.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <format>
#include <limits>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <system_error>

#include "core/charconv.h"
#include "gpu/vulkan/backend/net/build.h"
#include "gpu/vulkan/compute/refuse.h"

namespace kirari::gpu::vk {
namespace {

// "<key> <kernel> <graph> <loss>".
std::string race_name(std::uint64_t key) {
  return std::format("{:016x} ", key);
}

std::optional<ArtcnnTimes> parse_times(std::string_view text) {
  std::array<double, 3> values{};
  const char* at = text.data();
  const char* const end = at + text.size();
  for (double& value : values) {
    const auto [stop, error] = core::from_chars(at, end, value);
    if (error != std::errc{} || !std::isfinite(value)) return std::nullopt;
    at = stop == end ? end : stop + 1;
  }
  if (values[0] <= 0.0 || values[1] <= 0.0) return std::nullopt;
  return ArtcnnTimes{.kernel_ms = values[0], .graph_ms = values[1], .loss_db = values[2]};
}

std::string races_of(const std::filesystem::path& file) {
  const auto bytes = net::read_file(file);
  return bytes ? std::string(reinterpret_cast<const char*>(bytes->data()), bytes->size()) : std::string();
}

}  // namespace

std::optional<ArtcnnTimes> read_artcnn_times(const std::filesystem::path& file, std::uint64_t key) {
  const std::string races = races_of(file), name = race_name(key);
  for (const auto line : std::views::split(races, '\n')) {
    const std::string_view race(line);
    if (race.starts_with(name)) return parse_times(race.substr(name.size()));
  }
  return std::nullopt;
}

std::expected<void, Refusal> write_artcnn_times(const std::filesystem::path& file, std::uint64_t key,
                                                const ArtcnnTimes& times) {
  const std::string name = race_name(key);
  std::string text =
      std::format("{}{:.4f} {:.4f} {}\n", name, times.kernel_ms, times.graph_ms, times.loss_db);
  std::size_t kept = 1;
  const std::string races = races_of(file);
  for (const auto line : std::views::split(races, '\n')) {
    const std::string_view race(line);
    if (race.empty() || race.starts_with(name)) continue;
    if (++kept > kArtcnnRacesKept) break;
    text.append(race).push_back('\n');
  }
  return net::write_file(file, std::as_bytes(std::span(text)));
}

std::expected<ArtcnnTimes, Refusal> race_artcnn(VkContext& context, Recording& kernel, Recording& graph,
                                                const std::stop_token& stop) {
  constexpr int kRounds = 4;
  constexpr double kNoDoubt = 2.0;  // times as slow
  constexpr double kNever = std::numeric_limits<double>::infinity();
  ArtcnnTimes best{.kernel_ms = kNever, .graph_ms = kNever};
  // The first round raises the clock of the card and brings the pages in.
  for (int round = 0; round <= kRounds; ++round) {
    for (int turn = 0; turn < 2; ++turn) {
      if (stop.stop_requested()) return refuse(RefusalCode::Cancelled, "build stopped");
      const bool kernel_runs = turn == round % 2;
      Recording& run = kernel_runs ? kernel : graph;
      const auto start = std::chrono::steady_clock::now();
      if (auto ok = context.submit(run); !ok) return std::unexpected(ok.error());
      if (auto ok =
              context.wait_on_host(run.last_run(), std::chrono::seconds(10), std::chrono::milliseconds(50));
          !ok)
        return std::unexpected(ok.error());
      const std::chrono::duration<double, std::milli> took = std::chrono::steady_clock::now() - start;
      if (round == 0) continue;
      double& ms = kernel_runs ? best.kernel_ms : best.graph_ms;
      ms = std::min(ms, took.count());
    }
    if (round == 0) continue;
    const auto [least, most] = std::minmax(best.kernel_ms, best.graph_ms);
    if (most > kNoDoubt * least) break;
  }
  return best;
}

}  // namespace kirari::gpu::vk
