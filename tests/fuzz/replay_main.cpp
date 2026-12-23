// Replay driver for the fuzz targets, without libFuzzer: each corpus file as is, then deterministic mutations
// (fixed seed) of those files, passed to the named target. Under the ASan/UBSan presets, it is a short fuzz
// on every ctest run; everywhere else, the check of each target's properties. An input that stops the process
// (sanitizer report, false property, signal) is named by its number, which --only replays alone (and which
// --save writes to a file instead of passing it to the target, to add it to the corpus). An input that takes
// more than kMaxSeconds or kMaxMemory stops it too: a small file must not hold the player or the machine.
//
//   kirari_fuzz_replay <target> <corpus> [mutations] [--only <number> [--save <file>]]
#include <algorithm>
#include <array>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <sys/resource.h>
#include <unistd.h>
#include <vector>

#include "fuzz_targets.h"

// An ASan or UBSan report ends with exit(1) without a signal: say_current did not name the faulty input.
// abort() instead, which say_current catches (SIGABRT). Without a sanitizer, these functions are not read.
// ASan reserves terabytes of addresses, so limit_memory does not apply under it: it watches the memory
// itself.
extern "C" const char* __asan_default_options() {  // NOLINT(bugprone-reserved-identifier)
  return "abort_on_error=1:hard_rss_limit_mb=4096";
}
extern "C" const char* __ubsan_default_options() {  // NOLINT(bugprone-reserved-identifier)
  return "abort_on_error=1:print_stacktrace=1";
}

namespace {

using Target = int (*)(const std::uint8_t*, std::size_t);
struct Named {
  std::string_view name;
  Target run;
};
constexpr std::array kTargets{
    Named{"settings", &kirari::fuzz::settings},
    Named{"play_settings", &kirari::fuzz::play_settings},
    Named{"edid", &kirari::fuzz::edid},
    Named{"resume", &kirari::fuzz::resume},
    Named{"osd_script", &kirari::fuzz::osd_script},
    Named{"mkv_chapters", &kirari::fuzz::mkv_chapters},
    Named{"ass_render", &kirari::fuzz::ass_render},
    Named{"shots", &kirari::fuzz::shots},
    Named{"vk_artifact", &kirari::fuzz::vk_artifact},
    Named{"container", &kirari::fuzz::container},
    Named{"keys", &kirari::fuzz::keys},
    Named{"span_package", &kirari::fuzz::span_package},
    Named{"onnx", &kirari::fuzz::onnx},
    Named{"srt", &kirari::fuzz::srt},
    Named{"cube", &kirari::fuzz::cube},
    Named{"episode_names", &kirari::fuzz::episode_names},
    Named{"manifest", &kirari::fuzz::manifest},
    Named{"options", &kirari::fuzz::options},
    Named{"update_state", &kirari::fuzz::update_state},
    Named{"prepare_onnx", &kirari::fuzz::prepare_onnx},
    Named{"online_answers", &kirari::fuzz::online_answers},
    Named{"web_answers", &kirari::fuzz::web_answers},
    Named{"local_channels", &kirari::fuzz::local_channels},
};

using Bytes = std::vector<std::uint8_t>;

constexpr std::uint32_t kSeed = 20261021;
constexpr std::size_t kDefaultMutations = 4000;
constexpr std::size_t kMaxBytes = 64U << 10U;
// The heaviest input of the corpus (ass_render) takes less than a second, 420 MB in memory and 740 MB of
// addresses. The address limit protects the machine; a library that survives a refused allocation is still
// named by the memory it filled before.
constexpr unsigned kMaxSeconds = 60;
constexpr std::size_t kMaxMemory = std::size_t{1} << 30U;
constexpr std::size_t kMaxAddresses = 4 * kMaxMemory;
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
constexpr bool kSanitized = true;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
constexpr bool kSanitized = true;
#else
constexpr bool kSanitized = false;
#endif
#else
constexpr bool kSanitized = false;
#endif
// Bytes that matter for the formats read: separators, quotes, escapes, digits.
constexpr char kInterestingBytes[] = "\0\xff\x7f\x80\n\r\t =\"'[]{}\\@.,:-+x0129eEnai#";
constexpr std::string_view kInteresting{kInterestingBytes, sizeof(kInterestingBytes) - 1};

// The number of the current input, for the signal handler (nothing else is safe there).
volatile std::sig_atomic_t g_current = -1;  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

void say_current(int signal) {
  std::array<char, 64> text{};
  std::size_t n = 0;
  for (const char c : std::string_view("fuzz: stopped on input ")) text[n++] = c;
  long value = g_current;
  std::array<char, 24> digits{};
  std::size_t d = 0;
  if (value < 0) {
    digits[d++] = '?';
  } else {
    do {
      digits[d++] = static_cast<char>('0' + (value % 10));
      value /= 10;
    } while (value > 0 && d < digits.size());
  }
  while (d > 0 && n < text.size() - 1) text[n++] = digits[--d];
  text[n++] = '\n';
  // gcc does not keep quiet about a cast to void (warn_unused_result): the value is read, then forgotten.
  [[maybe_unused]] const auto written = write(2, text.data(), n);
  std::signal(signal, SIG_DFL);
  std::raise(signal);
}

void limit_memory() {
  if constexpr (kSanitized) return;
  const rlimit limit{.rlim_cur = kMaxAddresses, .rlim_max = RLIM_INFINITY};
  if (setrlimit(RLIMIT_AS, &limit) != 0) std::perror("fuzz: setrlimit");
}

void check_memory() {
  if constexpr (kSanitized) return;
  rusage usage{};
  getrusage(RUSAGE_SELF, &usage);
  if (static_cast<std::size_t>(usage.ru_maxrss) * 1024 <= kMaxMemory) return;  // ru_maxrss: KiB on Linux
  std::fprintf(stderr, "fuzz: %ld MiB in memory, the limit is %zu\n", usage.ru_maxrss / 1024,
               kMaxMemory >> 20U);
  std::abort();
}

Bytes read_file(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

std::size_t below(std::mt19937& rng, std::size_t n) {
  return n == 0 ? 0 : std::uniform_int_distribution<std::size_t>(0, n - 1)(rng);
}

std::uint8_t any_byte(std::mt19937& rng) {
  if (below(rng, 2) == 0) return static_cast<std::uint8_t>(kInteresting[below(rng, kInteresting.size())]);
  return static_cast<std::uint8_t>(below(rng, 256));
}

// One to four edits of a corpus input: flipped bit, replaced byte, inserted bytes, erased or copied range,
// truncation, graft of another input, or arbitrary bytes.
Bytes mutate(const std::vector<Bytes>& seeds, std::mt19937& rng) {
  Bytes b = seeds[below(rng, seeds.size())];
  const std::size_t edits = 1 + below(rng, 4);
  for (std::size_t e = 0; e < edits; ++e) {
    switch (below(rng, 8)) {
      case 0:
        if (!b.empty()) b[below(rng, b.size())] ^= static_cast<std::uint8_t>(1U << below(rng, 8));
        break;
      case 1:
        if (!b.empty()) b[below(rng, b.size())] = any_byte(rng);
        break;
      case 2: {
        const std::size_t at = below(rng, b.size() + 1);
        const std::size_t count = 1 + below(rng, 8);
        Bytes add(count);
        for (std::uint8_t& c : add) c = any_byte(rng);
        b.insert(b.begin() + static_cast<std::ptrdiff_t>(at), add.begin(), add.end());
        break;
      }
      case 3:
        if (!b.empty()) {
          const std::size_t at = below(rng, b.size());
          const std::size_t count = 1 + below(rng, std::min<std::size_t>(b.size() - at, 32));
          b.erase(b.begin() + static_cast<std::ptrdiff_t>(at),
                  b.begin() + static_cast<std::ptrdiff_t>(at + count));
        }
        break;
      case 4:
        if (!b.empty()) {
          const std::size_t at = below(rng, b.size());
          const std::size_t count = 1 + below(rng, std::min<std::size_t>(b.size() - at, 64));
          const Bytes copy(b.begin() + static_cast<std::ptrdiff_t>(at),
                           b.begin() + static_cast<std::ptrdiff_t>(at + count));
          const std::size_t to = below(rng, b.size() + 1);
          b.insert(b.begin() + static_cast<std::ptrdiff_t>(to), copy.begin(), copy.end());
        }
        break;
      case 5:
        b.resize(below(rng, b.size() + 1));
        break;
      case 6: {
        const Bytes& other = seeds[below(rng, seeds.size())];
        const std::size_t from = below(rng, other.size() + 1);
        b.resize(below(rng, b.size() + 1));
        b.insert(b.end(), other.begin() + static_cast<std::ptrdiff_t>(from), other.end());
        break;
      }
      default: {
        b.resize(below(rng, 257));
        for (std::uint8_t& c : b) c = any_byte(rng);
        break;
      }
    }
    if (b.size() > kMaxBytes) b.resize(kMaxBytes);
  }
  return b;
}

// save: the file to write the input to instead of running it (--save), empty otherwise.
void run(Target target, const Bytes& input, long number, const std::filesystem::path& save) {
  if (!save.empty()) {
    std::ofstream(save, std::ios::binary)
        .write(reinterpret_cast<const char*>(input.data()), static_cast<std::streamsize>(input.size()));
    return;
  }
  g_current = static_cast<std::sig_atomic_t>(number);
  // A copy at the exact size: a mutated vector keeps the capacity of a longer input, in which ASan does not
  // see a read past the end.
  const auto exact = std::make_unique_for_overwrite<std::uint8_t[]>(input.size());
  std::ranges::copy(input, exact.get());
  alarm(kMaxSeconds);
  static_cast<void>(target(exact.get(), input.size()));
  alarm(0);
  check_memory();
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <target> <corpus> [mutations] [--only <number> [--save <file>]]\n",
                 argv[0]);
    return 2;
  }
  const auto named = std::ranges::find(kTargets, std::string_view(argv[1]), &Named::name);
  if (named == kTargets.end()) {
    std::fprintf(stderr, "fuzz: unknown target %s\n", argv[1]);
    return 2;
  }
  const Target target = named->run;
  const std::filesystem::path corpus = argv[2];
  std::size_t mutations = kDefaultMutations;
  long only = -1;
  std::filesystem::path save;
  for (int i = 3; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg == "--only" && i + 1 < argc) {
      only = std::strtol(argv[++i], nullptr, 10);
    } else if (arg == "--save" && i + 1 < argc) {
      save = argv[++i];
    } else {
      mutations = static_cast<std::size_t>(std::strtoull(argv[i], nullptr, 10));
    }
  }
  for (const int s : {SIGABRT, SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGALRM}) std::signal(s, say_current);
  limit_memory();

  std::vector<std::filesystem::path> files;
  std::error_code error;
  for (const auto& entry : std::filesystem::directory_iterator(corpus, error))
    if (entry.is_regular_file()) files.push_back(entry.path());
  if (error) {
    std::fprintf(stderr, "fuzz: corpus %s unreadable\n", corpus.string().c_str());
    return 2;
  }
  std::ranges::sort(files);
  std::vector<Bytes> seeds;
  seeds.reserve(files.size() + 1);
  for (const std::filesystem::path& file : files) seeds.push_back(read_file(file));
  seeds.emplace_back();  // the empty input

  // Numbers: the corpus first, in name order, then the mutations.
  long number = 0;
  for (const Bytes& seed : seeds) {
    if (only < 0 || only == number) run(target, seed, number, save);
    ++number;
  }
  std::mt19937 rng(kSeed);
  for (std::size_t i = 0; i < mutations; ++i, ++number) {
    const Bytes input = mutate(seeds, rng);
    if (only < 0 || only == number) run(target, input, number, save);
  }
  std::printf("fuzz: %s, %zu corpus entries, %zu mutations\n", argv[1], seeds.size(), mutations);
  return 0;
}
