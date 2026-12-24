// The cache of libplacebo's shaders and pipelines (ScreenOptions::shader_cache): at most 64 MB, read from a
// file when the screen opens, kept during the session and at closing. A damaged file or one from another
// libplacebo version is simply ignored (pl_cache_load refuses it) and will be rewritten.
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include <libplacebo/cache.h>
#include <libplacebo/vulkan.h>

#include "app/play/screen/placebo_impl.h"
#include "app/play/system/background_thread.h"
#include "core/file_sync.h"

namespace kirari::app::play {
namespace {

// The "<cache>.<n>.part" files of an interrupted closing (save_shader_cache): deleted after an hour, the time
// for another player to finish writing its own.
void purge_cache_parts(const std::filesystem::path& file) {
  std::error_code error;
  const std::u8string prefix = file.filename().u8string() + u8".";
  const auto now = std::filesystem::file_time_type::clock::now();
  for (std::filesystem::directory_iterator it(file.parent_path(), error), end; !error && it != end;
       it.increment(error)) {
    const std::u8string name = it->path().filename().u8string();
    if (!name.starts_with(prefix) || !name.ends_with(u8".part")) continue;
    std::error_code ignored;
    const auto written = std::filesystem::last_write_time(it->path(), ignored);
    if (!ignored && now - written > std::chrono::hours(1)) std::filesystem::remove(it->path(), ignored);
  }
}

// Writing a snapshot of the cache, through the project's atomic write (core::write_atomic: next to it, on
// disk, then renamed): an abrupt closing never leaves a half-written file. pl_cache is thread-safe
// (libplacebo/cache.h). False: the file does not hold this cache.
bool write_cache(pl_cache cache, const std::filesystem::path& file, spdlog::logger& channel) {
  // In a single pass: two pl_cache_save calls (the size, then the bytes) let the cache grow in between, and
  // the second returned the wanted size, not the written one, hence a truncated file then padded with zeros.
  std::vector<std::byte> bytes;
  const auto append = [](void* priv, std::size_t size, const void* ptr) {
    auto& out = *static_cast<std::vector<std::byte>*>(priv);
    const auto* from = static_cast<const std::byte*>(ptr);
    out.insert(out.end(), from, from + size);
  };
  if (pl_cache_save_ex(cache, append, &bytes) <= 0 || bytes.empty()) return false;
  auto written = core::write_atomic(file, bytes);
  if (!written) channel.warn("shader cache not written: {}", written.error().detail);
  return written.has_value();
}

// The cache is also kept during the session: kept only at a normal closing, an abrupt stop (crash,
// exit_stuck, Windows session end, kill) would lose everything compiled, and the next session would recompile
// the grade, the LUT stack and Anime4K during its first frames. Every kKeepEveryUs of presentation, if it has
// changed, on a separate thread: nothing on the frame's path but a reading of its signature.
constexpr std::int64_t kKeepEveryUs = 20'000'000;

}  // namespace

void PlaceboScreen::Impl::open_shader_cache(const std::filesystem::path& file) {
  Impl& impl = *this;
  if (file.empty()) return;
  pl_cache_params params = pl_cache_default_params;
  params.log = impl.log;
  params.max_total_size = 64u << 20u;
  impl.shader_cache = pl_cache_create(&params);
  if (impl.shader_cache == nullptr) return;
  impl.shader_cache_file = file;
  purge_cache_parts(file);
  std::error_code error;
  const std::uintmax_t on_disk = std::filesystem::file_size(file, error);
  // The file carries more than the objects: a 16-byte header, then 24 bytes and up to 3 of padding per object
  // (pl_cache_save_ex, cache.c); a cache held at its memory ceiling by eviction writes a file above it. Twice
  // the ceiling leaves room for that framing, even for small objects.
  const std::uintmax_t file_ceiling = std::uintmax_t{params.max_total_size} * 2U;
  if (!error && on_disk > file_ceiling) {
    // Never written by us at this size: damaged or from elsewhere, it is not read into memory.
    impl.channel->warn("shader cache: {} MB on disk, more than the ceiling, ignored", on_disk >> 20u);
  } else if (std::ifstream in(file, std::ios::binary); !error && in) {
    // In a single block, at the file's size: up to 128 MB on the path of the window's opening.
    std::vector<char> bytes(static_cast<std::size_t>(on_disk));
    in.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    bytes.resize(static_cast<std::size_t>(in.gcount()));
    const int loaded =
        pl_cache_load(impl.shader_cache, reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size());
    impl.channel->info("shader cache: {} objects read back ({} KB)", std::max(loaded, 0),
                       bytes.size() >> 10U);
  }
  impl.shader_cache_saved = pl_cache_signature(impl.shader_cache);
  pl_gpu_set_cache(impl.vk->gpu, impl.shader_cache);
}

void PlaceboScreen::Impl::keep_shader_cache(std::int64_t now_us) {
  if (shader_cache == nullptr || shader_cache_writing.load(std::memory_order_acquire)) return;
  if (shader_cache_checked_us == 0) shader_cache_checked_us = now_us;
  if (now_us - shader_cache_checked_us < kKeepEveryUs) return;
  shader_cache_checked_us = now_us;
  const std::uint64_t signature = pl_cache_signature(shader_cache);
  if (signature == shader_cache_saved) return;
  if (shader_cache_writer.joinable()) shader_cache_writer.join();  // finished: shader_cache_writing is false
  shader_cache_writing.store(true, std::memory_order_release);
  shader_cache_writer = background_thread("cache shaders", [this, signature](const std::stop_token&) {
    // Noted once written: after a failure, the next turn or the closing tries again.
    if (write_cache(shader_cache, shader_cache_file, *channel)) shader_cache_saved = signature;
    shader_cache_writing.store(false, std::memory_order_release);
  });
  if (!shader_cache_writer.joinable()) shader_cache_writing.store(false, std::memory_order_release);
}

// Kept at closing. A cache that playback has not changed since its last write is not rewritten (up to 64 MB
// at each closing).
void PlaceboScreen::Impl::save_shader_cache() {
  if (shader_cache_writer.joinable()) shader_cache_writer.join();
  if (shader_cache == nullptr) return;
  if (vk != nullptr) pl_gpu_set_cache(vk->gpu, nullptr);
  if (pl_cache_signature(shader_cache) != shader_cache_saved)
    write_cache(shader_cache, shader_cache_file, *channel);
  pl_cache_destroy(&shader_cache);
}

}  // namespace kirari::app::play
