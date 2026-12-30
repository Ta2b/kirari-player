#include "app/play/system/updater.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <format>
#include <fstream>
#include <future>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/bench/machine_calibration.h"
#include "app/play/settings/data_dirs.h"
#include "app/play/system/update_thread.h"
#include "app/play/ui/visible_error.h"

using namespace kirari::app::play;
namespace fs = std::filesystem;

namespace {

void write(const fs::path& file, const std::string& text) {
  fs::create_directories(file.parent_path());
  std::ofstream(file, std::ios::binary) << text;
}

// A stable channel manifest signed by the test key kTestKey (its signature: kTestSignature), signed text as
// is, ajp archive name included.
constexpr std::string_view kSignedManifest =
    "version = \"99.0.0\"\nchannel = \"stable\"\ndate = \"2026-11-07\"\nexpires = \"2099-12-31\"\n"
    "[linux-x64]\nurl = \"https://example.invalid/ajp-linux-x64.tar.gz\"\n"
    "sha256 = \"6ec20ccae9a53cf2b47c765c124b7de6bdaed3b7f8a438381501cbde525b9638\"\nsize = 138\n";
constexpr std::string_view kTestSignature =
    "722f81d4e2982752f0d8a6d65437ce8e86e1ab86e9b775285c9d650beae012a5e2c94162d4877cd76f9362f6fa7ffef8d0434"
    "25e45b5d334daee5fde78258106\n";
constexpr std::string_view kTestKey = "e1a95bd8c0582a15d671a96fef74c36952d67ee243b4e5570ab44bd22015b18c";
constexpr std::string_view kOtherKey = "c438afee757ea9095f5e9d56380da968bfca8af4ff272c4773b51808bca6ce2d";

// The release server: the signed manifest and its signature; each requested address is noted.
UpdateFetch signed_release(std::vector<std::string>& asked) {
  return [&asked](std::string_view url, const fs::path& file, int,
                  const std::stop_token&) -> std::expected<void, kirari::Refusal> {
    asked.emplace_back(url);
    write(file, std::string(url.ends_with(".sig") ? kTestSignature : kSignedManifest));
    return {};
  };
}

// Two test keys, A (the active one) and B (the backup key), and manifests they sign (openssl pkeyutl -sign
// -rawin): version 99.0.0, valid until 2099, each with its list of revoked keys.
constexpr std::string_view kKeyA = "d7a96b1b6b7414d7549caa4e9ea50fe3062948f28c43ddadc6b600630bd4c6db";
constexpr std::string_view kKeyB = "0151614c9d7df76a095a922f18042ff9014be3dca017f987e7fa1b2dbd4befe8";
struct SignedFile {
  std::string_view text;
  std::string_view signature;
};
constexpr std::string_view kARevokesBText =
    "version = \"99.0.0\"\n"
    "expires = \"2099-12-31\"\n"
    "revoked_keys = [\"0151614c9d7df76a095a922f18042ff9014be3dca017f987e7fa1b2dbd4befe8\"]\n";
constexpr std::string_view kARevokesBSig =
    "2ab81cecf78e00cb5e86f7093daf589f19ba21674b5f00ef0ea84ce0178da99324d2bfd025b222b60f3ed3809da56f42"
    "967d71726ecb01cb3794d7960f901805";
constexpr std::string_view kBRevokesAText =
    "version = \"99.0.0\"\n"
    "expires = \"2099-12-31\"\n"
    "revoked_keys = [\"d7a96b1b6b7414d7549caa4e9ea50fe3062948f28c43ddadc6b600630bd4c6db\"]\n";
constexpr std::string_view kBRevokesASig =
    "008c97b4ec15a78362661a2a0d9683fe475bb1517f4aa7b8e7b0ba6c6b5521e20551042f25909800e814b97aba193785"
    "4397f5e12f94833ffb2c0158fa14dc0b";
constexpr std::string_view kARevokesOtherText =
    "version = \"99.0.0\"\n"
    "expires = \"2099-12-31\"\n"
    "revoked_keys = [\"1111111111111111111111111111111111111111111111111111111111111111\"]\n";
constexpr std::string_view kARevokesOtherSig =
    "1d745a7b7b14a39c3b53eafdd235a06663c9a74b8b5a5f4c11640f6528195fc21b0df6426a358f710603fc7c5a9a9baa"
    "72fe6af694fad9987b0d5b7050cc5e0d";
constexpr std::string_view kBRevokesSelfText =
    "version = \"99.0.0\"\n"
    "expires = \"2099-12-31\"\n"
    "revoked_keys = [\"0151614c9d7df76a095a922f18042ff9014be3dca017f987e7fa1b2dbd4befe8\"]\n";
constexpr std::string_view kBRevokesSelfSig =
    "fb0f6834023f03097da2a15c8eee79b85127e7114b19c4564b2e494fe40827f2547e80964e86b479df457c520d8c1645"
    "e67f2e4e9b414e7977318badfbe93404";

// The server of a release whose manifest and signature are these (the signature may not match).
UpdateFetch release_of(std::string_view text, std::string_view signature, int& calls) {
  return [text, signature, &calls](std::string_view url, const fs::path& file, int,
                                   const std::stop_token&) -> std::expected<void, kirari::Refusal> {
    ++calls;
    write(file, std::string(url.ends_with(".sig") ? signature : text));
    return {};
  };
}

}  // namespace

TEST_CASE("updates: when to check", "[updater]") {
  UpdateState state;
  CHECK(update_due(state, UpdateMode::Ask, UpdateFrequency::Daily, 1000));           // never checked
  CHECK_FALSE(update_due(state, UpdateMode::Never, UpdateFrequency::Launch, 1000));  // Never
  state.last_check_unix = 1000;
  state.last_attempt_unix = 1000;
  CHECK_FALSE(update_due(state, UpdateMode::Ask, UpdateFrequency::Daily, 1000 + 3600));
  CHECK(update_due(state, UpdateMode::Ask, UpdateFrequency::Daily, 1000 + 86400));
  CHECK_FALSE(update_due(state, UpdateMode::Ask, UpdateFrequency::Weekly, 1000 + 3 * 86400));
  CHECK(update_due(state, UpdateMode::Ask, UpdateFrequency::Weekly, 1000 + 7 * 86400));
  CHECK(update_due(state, UpdateMode::Ask, UpdateFrequency::Launch, 1001));
  CHECK(update_due(state, UpdateMode::Ask, UpdateFrequency::Daily, 500));  // the clock went back
}

TEST_CASE("updates: an attempt without network is retried after an hour, not a week", "[updater]") {
  // The last answer is eight days old, the last attempt (without an answer) ten minutes old.
  const std::int64_t now = 100 * 86400;
  UpdateState state{.last_check_unix = now - 8 * 86400, .last_attempt_unix = now - 600};
  CHECK_FALSE(update_due(state, UpdateMode::Ask, UpdateFrequency::Weekly, now));
  CHECK(update_due(state, UpdateMode::Ask, UpdateFrequency::Weekly, now - 600 + kUpdateRetrySeconds));
}

TEST_CASE("updates: \"Check now\" without network in the middle of the week is retried after an hour",
          "[updater]") {
  // Otherwise the outage would stay known until the week is over, and hold "Install automatically" back.
  const std::int64_t now = 100 * 86400;
  const UpdateState state{.last_check_unix = now - 2 * 86400, .last_attempt_unix = now};
  REQUIRE(check_unanswered(state));
  CHECK_FALSE(update_due(state, UpdateMode::Auto, UpdateFrequency::Weekly, now + 60));
  CHECK(update_due(state, UpdateMode::Auto, UpdateFrequency::Weekly, now + kUpdateRetrySeconds));
  CHECK(update_due(state, UpdateMode::Auto, UpdateFrequency::Daily, now + kUpdateRetrySeconds));
  CHECK_FALSE(update_due(state, UpdateMode::Never, UpdateFrequency::Weekly, now + kUpdateRetrySeconds));
}

TEST_CASE("updates: at each launch, an attempt without network waits an hour too", "[updater]") {
  const std::int64_t now = 100 * 86400;
  UpdateState state{.last_check_unix = 0, .last_attempt_unix = now - 10};
  CHECK_FALSE(update_due(state, UpdateMode::Ask, UpdateFrequency::Launch, now));
  CHECK(update_due(state, UpdateMode::Ask, UpdateFrequency::Launch, now - 10 + kUpdateRetrySeconds));
  // An answered check does not hold the next launch back.
  state.last_check_unix = now - 10;
  CHECK(update_due(state, UpdateMode::Ask, UpdateFrequency::Launch, now));
}

TEST_CASE("updates: the state makes the round trip", "[updater]") {
  UpdateState state{.last_check_unix = 1700000000,
                    .last_attempt_unix = 1700000100,
                    .latest_version = "0.6.0",
                    .notes_url = "https://x/y",
                    .last_error = "non",
                    .revoked_keys = {"ab"},
                    .ready_version = "0.6.0",
                    .ready_path = "/home/u/kirari/.kirari-update/kirari-linux-x64",
                    .ready_sha256 = "cd",
                    .skipped_version = "0.6.0",
                    .remind_version = "0.6.0",
                    .remind_after_unix = 1700086400,
                    .install_asked = true};
  const auto read_back = parse_update_state(format_update_state(state));
  REQUIRE(read_back);
  CHECK(*read_back == state);
  CHECK(load_update_state(kirari::test::scratch_root() / "kirari-no-update.toml") == UpdateState{});
}

TEST_CASE("updates: a version skipped or already offered at launch is not announced again", "[updater]") {
  UpdateNews news;
  const UpdateState available{.latest_version = "99.0.0"};
  CHECK(news.worth_telling(available, UpdateMode::Ask));
  CHECK_FALSE(news.worth_telling(available, UpdateMode::Never));
  UpdateState skipped = available;
  skipped.skipped_version = "99.0.0";
  CHECK_FALSE(news.worth_telling(skipped, UpdateMode::Ask));
  skipped.latest_version = "99.1.0";  // a newer one is
  CHECK(news.worth_telling(skipped, UpdateMode::Ask));
  // A version that did not start here is not announced; a newer one is.
  UpdateState refused = available;
  refused.refused_version = "99.0.0";
  CHECK_FALSE(news.worth_telling(refused, UpdateMode::Ask));
  refused.latest_version = "99.1.0";
  CHECK(news.worth_telling(refused, UpdateMode::Ask));
  // "Remind me later": quiet for the day, during playback too.
  UpdateState later = available;
  later.remind_version = "99.0.0";
  later.remind_after_unix = std::numeric_limits<std::int64_t>::max();
  CHECK_FALSE(news.worth_telling(later, UpdateMode::Ask));
  later.remind_after_unix = 1;
  CHECK(news.worth_telling(later, UpdateMode::Ask));
  news.offered.store(true);
  CHECK_FALSE(news.worth_telling(available, UpdateMode::Ask));
}

TEST_CASE("updates: a downloaded version that was skipped or put off is not announced", "[updater]") {
  UpdateNews news;
  news.ready_here.store(true);
  const UpdateState ready{.latest_version = "99.0.0", .ready_version = "99.0.0"};
  const UpdateState fetched{.latest_version = "99.0.0", .fetched_version = "99.0.0"};
  for (const UpdateState& downloaded : {ready, fetched}) {
    CHECK(news.worth_telling(downloaded, UpdateMode::Ask));
    UpdateState skipped = downloaded;
    skipped.skipped_version = "99.0.0";
    CHECK_FALSE(news.worth_telling(skipped, UpdateMode::Ask));
    UpdateState later = downloaded;
    later.remind_version = "99.0.0";
    later.remind_after_unix = std::numeric_limits<std::int64_t>::max();
    CHECK_FALSE(news.worth_telling(later, UpdateMode::Ask));
    later.remind_after_unix = 1;
    CHECK(news.worth_telling(later, UpdateMode::Ask));
    UpdateState refused = downloaded;
    refused.refused_version = "99.0.0";
    CHECK_FALSE(news.worth_telling(refused, UpdateMode::Ask));
  }
}

TEST_CASE("updates: skipping a version forgets what was downloaded of it", "[updater]") {
  UpdateState state{.latest_version = "99.0.0",
                    .fetched_version = "99.0.0",
                    .fetched_path = "/data/99.0.0/k.tar.gz",
                    .fetched_section = "linux-x64",
                    .fetched_sha256 = "ab",
                    .ready_version = "99.0.0",
                    .ready_path = "/player/.kirari-update/99.0.0",
                    .ready_sha256 = "cd"};
  skip_version(state, "99.0.0");
  CHECK(state == UpdateState{.latest_version = "99.0.0", .skipped_version = "99.0.0"});
  // Another version's download stays.
  UpdateState other{.latest_version = "99.1.0", .ready_version = "99.0.0", .ready_path = "/x"};
  skip_version(other, "99.1.0");
  CHECK(other.ready_version == "99.0.0");
}

TEST_CASE("updates: a download finished from the page is announced once, as ready", "[updater]") {
  std::ignore = take_ready_announce();
  CHECK_FALSE(take_ready_announce());
  announce_ready_here();
  CHECK(take_ready_announce());
  CHECK_FALSE(take_ready_announce());
  // Downloaded only (prepared by the closing): ready all the same.
  const UpdateState fetched{.latest_version = "99.0.0", .fetched_version = "99.0.0"};
  UpdateNews news;
  news.ready_here.store(true);
  CHECK(news.worth_telling(fetched, UpdateMode::Ask));
  CHECK(update_notice(fetched, true).str().contains("99.0.0 is ready"));
}

TEST_CASE("updates: the installed version is no longer announced after installation (B26-01)", "[updater]") {
  UpdateState state{.latest_version = "0.9.2", .notes_url = "https://x/y"};
  forget_installed_announce(state, "0.9.2");  // installed: nothing more to announce
  CHECK(state.latest_version.empty());
  CHECK(state.notes_url.empty());
  state = {.latest_version = "0.9.2", .notes_url = "https://x/y"};
  forget_installed_announce(state, "0.10.0");  // older than the installed one
  CHECK(state.latest_version.empty());
  state = {.latest_version = "0.9.2", .notes_url = "https://x/y"};
  forget_installed_announce(state, "0.9.1");  // still new: kept
  CHECK(state.latest_version == "0.9.2");
  CHECK(state.notes_url == "https://x/y");
  state = {.latest_version = "not a version", .notes_url = "https://x/y"};
  forget_installed_announce(state, "0.9.1");  // unreadable: nothing announced
  CHECK(state.latest_version.empty());

  // Through the file: the player restarted after installation reads update.toml as the check left it.
  const fs::path file = kirari::test::scratch_root() / "kirari-update-installed" / "update.toml";
  write(file, std::format("latest_version = \"{}\"\nnotes_url = \"https://x/y\"\nrevoked_keys = [\"cd\"]\n",
                          installed_version()));
  const UpdateState read_back = load_update_state(file);
  CHECK(read_back.latest_version.empty());
  CHECK(read_back.revoked_keys == std::vector<std::string>{"cd"});
  fs::remove_all(file.parent_path());
}

TEST_CASE("updates: the update.toml of a version that applied itself reads back", "[updater]") {
  // Written by 0.10.3 (preparation, guard, rollback): its fields are ignored, the others kept.
  const auto state = parse_update_state(
      "last_check_unix = 1700000000\nlatest_version = \"0.11.0\"\nnotes_url = \"https://x/y\"\n"
      "staged_version = \"0.11.0\"\nstaged_file = \"/d/a.tar.gz\"\nprevious_version = \"0.10.2\"\n"
      "last_error = \"\"\nstaged_sha256 = \"ab\"\nstaged_size = 12\nunconfirmed_version = \"0.10.3\"\n"
      "unconfirmed_launches = 2\nskipped_version = \"0.10.1\"\nlaunch_open = true\nrevoked_keys = "
      "[\"cd\"]\n");
  REQUIRE(state);
  CHECK(state->last_check_unix == 1700000000);
  CHECK(state->latest_version == "0.11.0");
  CHECK(state->notes_url == "https://x/y");
  CHECK(state->revoked_keys == std::vector<std::string>{"cd"});
}

TEST_CASE("updates: the update.toml of a future version reads back without losing the revocations (A36-09)",
          "[updater]") {
  // An unknown field, type and table: the known keys stay, above all the revoked keys.
  const auto state = parse_update_state(
      "last_check_unix = 1800000000\nrevoked_keys = [\"ef\"]\nchannel_hint = \"stable\"\nretries = [1, 2]\n"
      "[future]\nmirror = \"https://m\"\n");
  REQUIRE(state);
  CHECK(state->last_check_unix == 1800000000);
  CHECK(state->revoked_keys == std::vector<std::string>{"ef"});
  const auto reread = parse_update_state(format_update_state(*state));
  REQUIRE(reread);
  CHECK(*reread == *state);
}

TEST_CASE("updates: the rewrite keeps a future version's keys, removes older ones (A36-05)", "[updater]") {
  const std::string previous =
      "last_check_unix = 1\nchannel_hint = \"stable\"\nretries = [1, 2]\nstaged_version = \"0.9.0\"\n"
      "previous_version = \"0.8.0\"\nunconfirmed_launches = 2\n[future]\nmirror = \"https://m\"\n";
  const std::string merged =
      merge_update_state(previous, UpdateState{.last_check_unix = 7, .latest_version = "1.0.0"});
  CHECK(merged.contains("channel_hint"));
  CHECK(merged.contains("https://m"));
  CHECK_FALSE(merged.contains("staged_version"));
  CHECK_FALSE(merged.contains("previous_version"));
  CHECK_FALSE(merged.contains("unconfirmed_"));
  const auto reread = parse_update_state(merged);
  REQUIRE(reread);
  CHECK(reread->last_check_unix == 7);
  CHECK(reread->latest_version == "1.0.0");
  // An old unreadable file does not block the write.
  CHECK(parse_update_state(merge_update_state("= broken", UpdateState{.last_check_unix = 3}))
            ->last_check_unix == 3);
}

TEST_CASE("updates: two threads changing update.toml lose nothing of each other's (A26-10)", "[updater]") {
  const std::filesystem::path file = kirari::test::scratch_root() / "kirari-update-concurrent.toml";
  std::filesystem::remove(file);
  std::vector<std::thread> writers;
  std::atomic<int> refused = 0;  // Catch2 does not check from another thread
  for (int i = 0; i < 8; ++i)
    writers.emplace_back([&file, &refused, i] {
      const auto kept = change_update_state(file, [i](UpdateState& state) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));  // a check that takes time
        state.revoked_keys.push_back(std::to_string(i));
      });
      if (!kept) ++refused;
    });
  for (std::thread& writer : writers) writer.join();
  CHECK(refused == 0);
  CHECK(load_update_state(file).revoked_keys.size() == 8);
  std::filesystem::remove(file);
}

TEST_CASE("updates: the manifest of the latest release, or of the test channel", "[updater]") {
  CHECK(manifest_url("a/b") == "https://github.com/a/b/releases/latest/download/manifest.toml");
  CHECK(manifest_url("a/b", UpdateChannel::Test) ==
        "https://github.com/a/b/releases/download/test-channel/manifest.toml");
  // Every way to check asks the chosen channel.
  const kirari::test::ScratchDir dir("update-channel");
  const fs::path file = dir / "update.toml";
  std::vector<std::string> asked;
  (void)check_updates_now(file, std::stop_token{}, signed_release(asked), {}, UpdateChannel::Test);
  REQUIRE_FALSE(asked.empty());
  CHECK(asked[0] == manifest_url(release_repo(), UpdateChannel::Test));
  asked.clear();
  check_updates_if_due(file, UpdateMode::Ask, UpdateFrequency::Launch, true, 5000, std::stop_token{},
                       signed_release(asked), {}, UpdateChannel::Test);
  REQUIRE_FALSE(asked.empty());
  CHECK(asked[0] == manifest_url(release_repo(), UpdateChannel::Test));
  CHECK(releases_page("a/b") == "https://github.com/a/b/releases/latest");
}

TEST_CASE("updates: a curl failure is read", "[updater]") {
  CHECK(curl_status_line("kirari-http 404") == 404);
  CHECK_FALSE(curl_status_line("curl: (22) The requested URL returned error: 404"));
  CHECK_FALSE(curl_status_line("kirari-http 404x"));
  CHECK(curl_failure(22, 404).code == kirari::RefusalCode::TrackUnavailable);
  const kirari::Refusal forbidden = curl_failure(22, 403);
  CHECK(forbidden.code != kirari::RefusalCode::TrackUnavailable);
  CHECK(forbidden.detail.find("403") != std::string::npos);
  for (const int code : {6, 7, 28, 35, 60, 3}) {
    const kirari::Refusal refusal = curl_failure(code, 0);
    CHECK(refusal.code != kirari::RefusalCode::TrackUnavailable);
    CHECK(refusal.detail.find("code 22") == std::string::npos);
    CHECK(!refusal.detail.empty());
  }
  CHECK(curl_failure(3, 0).detail.find("3") != std::string::npos);
}

TEST_CASE("updates: wrong signature, nothing else is downloaded", "[updater]") {
  std::vector<std::string> asked;
  const auto checked =
      check_for_update(std::stop_token{}, signed_release(asked), {std::string(kOtherKey)}, "0.10.3");
  REQUIRE_FALSE(checked);
  CHECK(checked.error().code == kirari::RefusalCode::HashMismatch);
  // The manifest and its signature, twice (a release that changes between the two requests gives a wrong
  // signature), never an archive.
  REQUIRE(asked.size() == 4);
  CHECK(asked[1].ends_with("manifest.toml.sig"));
  CHECK(asked[3].ends_with("manifest.toml.sig"));
}

TEST_CASE("updates: a more recent signed version is flagged, without downloading anything else",
          "[updater]") {
  std::vector<std::string> asked;
  // The test key comes second, like a backup key: the manifest it signs is trusted too.
  const std::vector<std::string> keys{std::string(kOtherKey), std::string(kTestKey)};
  const auto older = check_for_update(std::stop_token{}, signed_release(asked), keys, "0.10.3");
  REQUIRE(older);
  REQUIRE(older->newer);
  CHECK(older->newer->version == "99.0.0");
  CHECK(asked.size() == 2);
  // A prerelease of the same version is older than the final one.
  const auto preview = check_for_update(std::stop_token{}, signed_release(asked), keys, "99.0.0-rc.1");
  REQUIRE(preview);
  CHECK(preview->newer);
  const auto same = check_for_update(std::stop_token{}, signed_release(asked), keys, "99.0.0");
  REQUIRE(same);
  CHECK_FALSE(same->newer);
}

TEST_CASE("updates: the manifest and its signature come together, one by one if that fails", "[updater]") {
  const std::vector<std::string> keys{std::string(kTestKey)};
  std::vector<std::string> asked;
  int pairs = 0;
  const UpdateFetchPair both = [&pairs](std::string_view url, const fs::path& manifest,
                                        const fs::path& signature, int, const std::stop_token&) {
    ++pairs;
    CHECK(url.ends_with("manifest.toml"));
    write(manifest, std::string(kSignedManifest));
    write(signature, std::string(kTestSignature));
    return true;
  };
  const auto together = check_for_update(std::stop_token{}, signed_release(asked), keys, "0.10.3", both);
  REQUIRE(together);
  CHECK(together->newer);
  CHECK(pairs == 1);
  CHECK(asked.empty());  // nothing fetched one by one
  // An older curl, or any failure of the pair: the two requests one after the other.
  const UpdateFetchPair refused = [&pairs](std::string_view, const fs::path&, const fs::path&, int,
                                           const std::stop_token&) {
    ++pairs;
    return false;
  };
  const auto apart = check_for_update(std::stop_token{}, signed_release(asked), keys, "0.10.3", refused);
  REQUIRE(apart);
  CHECK(apart->newer);
  CHECK(pairs == 2);
  CHECK(asked.size() == 2);
  // Skipped on screen during the pair: nothing more is fetched.
  std::stop_source skip;
  skip.request_stop();
  asked.clear();
  CHECK_FALSE(check_for_update(skip.get_token(), signed_release(asked), keys, "0.10.3", refused));
  CHECK(asked.empty());
}

TEST_CASE("updates: a release without a manifest is never read as \"up to date\"", "[updater]") {
  // A 404 on the "latest" manifest is a stated refusal, not "the player is up to date".
  const UpdateFetch missing = [](std::string_view, const fs::path&, int,
                                 const std::stop_token&) -> std::expected<void, kirari::Refusal> {
    return std::unexpected(curl_failure(22, 404));
  };
  UpdateState state{.latest_version = "0.10.0"};
  const auto checked = run_update_check(state, std::stop_token{}, missing, 5000);
  REQUIRE_FALSE(checked);
  CHECK(checked.error().code == kirari::RefusalCode::TrackUnavailable);
  // The server answered: the check counts, and the error is kept.
  CHECK(state.last_check_unix == 5000);
  CHECK(state.last_attempt_unix == 5000);
  CHECK_FALSE(state.last_error.empty());
}

TEST_CASE("updates: an answer purges the revoked keys this binary does not compile (C26-05)", "[updater]") {
  const UpdateFetch missing = [](std::string_view, const fs::path&, int,
                                 const std::stop_token&) -> std::expected<void, kirari::Refusal> {
    return std::unexpected(curl_failure(22, 404));
  };
  const std::vector<std::string> compiled = update_public_keys({});
  REQUIRE_FALSE(compiled.empty());
  const std::string unknown(64, '1');
  UpdateState state{.revoked_keys = {unknown, compiled.back()}};
  REQUIRE_FALSE(run_update_check(state, std::stop_token{}, missing, 5000));
  CHECK(state.revoked_keys == std::vector<std::string>{compiled.back()});
}

TEST_CASE("updates: \"Check now\" purges the revoked keys in the file too (F39-06)", "[updater]") {
  const UpdateFetch missing = [](std::string_view, const fs::path&, int,
                                 const std::stop_token&) -> std::expected<void, kirari::Refusal> {
    return std::unexpected(curl_failure(22, 404));
  };
  const std::vector<std::string> compiled = update_public_keys({});
  REQUIRE_FALSE(compiled.empty());
  const fs::path root = kirari::test::scratch_root() / "kirari-update-purge";
  fs::remove_all(root);
  const fs::path file = root / "update.toml";
  REQUIRE(save_update_state(file, {.revoked_keys = {std::string(64, '1'), compiled.back()}}));
  REQUIRE_FALSE(check_updates_now(file, std::stop_token{}, missing));
  CHECK(load_update_state(file).revoked_keys == std::vector<std::string>{compiled.back()});
  fs::remove_all(root);
}

TEST_CASE("updates: \"Check now\" does not check without an update.toml it can read (F39-07)", "[updater]") {
  const fs::path root = kirari::test::scratch_root() / "kirari-update-now-unreadable";
  fs::remove_all(root);
  const fs::path file = root / "update.toml";
  fs::create_directories(file);  // present, unreadable
  int calls = 0;
  const UpdateFetch counted = [&calls](std::string_view, const fs::path&, int,
                                       const std::stop_token&) -> std::expected<void, kirari::Refusal> {
    ++calls;
    return std::unexpected(curl_failure(6, 0));
  };
  CHECK_FALSE(check_updates_now(file, std::stop_token{}, counted));
  CHECK(calls == 0);
  fs::remove_all(root);
}

TEST_CASE("updates: revoked keys are added without duplicates, sixteen at most", "[updater]") {
  std::vector<std::string> kept{"a"};
  std::vector<std::string> fresh{"a"};
  for (int i = 0; i < 20; ++i) fresh.push_back(std::format("k{}", i));
  keep_revoked_keys(kept, fresh);
  REQUIRE(kept.size() == 16);
  CHECK(kept[0] == "a");
  CHECK(kept[1] == "k0");
  CHECK(kept.back() == "k14");
}

TEST_CASE("updates: an unreadable update.toml makes the check skip (C36-03)", "[updater]") {
  const fs::path dir = kirari::test::scratch_root() / "kirari-update-due-unreadable";
  fs::remove_all(dir);
  const fs::path file = dir / "update.toml";
  fs::create_directories(file);  // present, unreadable
  int calls = 0;
  const UpdateFetch counted = [&calls](std::string_view, const fs::path&, int,
                                       const std::stop_token&) -> std::expected<void, kirari::Refusal> {
    ++calls;
    return std::unexpected(curl_failure(22, 404));
  };
  check_updates_if_due(file, UpdateMode::Ask, UpdateFrequency::Launch, true, 5000, std::stop_token{},
                       counted);
  CHECK(calls == 0);
  CHECK(fs::is_directory(file));
  // Readable (missing: the new state), the due check goes ahead; may_check false holds it back.
  fs::remove_all(file);
  check_updates_if_due(file, UpdateMode::Ask, UpdateFrequency::Launch, false, 5000, std::stop_token{},
                       counted);
  CHECK(calls == 0);
  check_updates_if_due(file, UpdateMode::Ask, UpdateFrequency::Launch, true, 5000, std::stop_token{},
                       counted);
  CHECK(calls > 0);
  fs::remove_all(dir);
}

TEST_CASE("updates: without network, only the attempt is noted", "[updater]") {
  const UpdateFetch offline = [](std::string_view, const fs::path&, int,
                                 const std::stop_token&) -> std::expected<void, kirari::Refusal> {
    return std::unexpected(curl_failure(6, 0));
  };
  UpdateState state{.last_check_unix = 1000};
  REQUIRE_FALSE(run_update_check(state, std::stop_token{}, offline, 9000));
  CHECK(state.last_check_unix == 1000);
  CHECK(state.last_attempt_unix == 9000);
}

TEST_CASE("update thread: a launch-frequency check is not spent without an answer (E39-01)", "[updater]") {
  const fs::path dir = kirari::test::scratch_root() / "kirari-update-round";
  fs::remove_all(dir);
  const fs::path file = dir / "update.toml";
  const UpdateFetch offline = [](std::string_view, const fs::path&, int,
                                 const std::stop_token&) -> std::expected<void, kirari::Refusal> {
    return std::unexpected(curl_failure(7, 0));
  };
  const auto round = [&](UpdateMode mode, bool may_check, std::int64_t now, const UpdateFetch& fetch) {
    const UpdateState before = load_update_state(file);
    check_updates_if_due(file, mode, UpdateFrequency::Launch, may_check, now, std::stop_token{}, fetch);
    return end_of_check_round(mode, UpdateFrequency::Launch, may_check, before, load_update_state(file), now);
  };

  // Never at launch, then Ask chosen in the menu: the next round checks.
  const CheckRoundEnd never = round(UpdateMode::Never, true, 1000, offline);
  CHECK_FALSE(never.spent);
  CHECK(never.look_again_soon);
  // A round during a video checks nothing and leaves the check for the end of the video.
  const CheckRoundEnd playing = round(UpdateMode::Ask, false, 1030, offline);
  CHECK_FALSE(playing.spent);
  CHECK(playing.look_again_soon);
  // No network yet: attempted, not spent, and the next 30-minute round does not look again at once.
  const CheckRoundEnd no_network = round(UpdateMode::Ask, true, 1060, offline);
  CHECK_FALSE(no_network.spent);
  CHECK_FALSE(no_network.look_again_soon);
  const UpdateState attempted = load_update_state(file);
  CHECK(attempted.last_attempt_unix == 1060);
  CHECK(attempted.last_check_unix == 0);
  // An hour later the network is there: the retry goes out, and its answer spends the session's check.
  CHECK(update_due(attempted, UpdateMode::Ask, UpdateFrequency::Launch, 1060 + kUpdateRetrySeconds));
  UpdateState answer = attempted;
  answer.last_check_unix = answer.last_attempt_unix = 1060 + kUpdateRetrySeconds;
  CHECK(end_of_check_round(UpdateMode::Ask, UpdateFrequency::Launch, true, attempted, answer,
                           1060 + kUpdateRetrySeconds)
            .spent);
  // An answer the launch screen got in the same second counts for the round.
  const UpdateState checked{.last_check_unix = 5000};
  CHECK(end_of_check_round(UpdateMode::Ask, UpdateFrequency::Launch, true, checked, checked, 5000).spent);
  // Daily and weekly checks are never spent: their period decides.
  const UpdateState later{.last_check_unix = 6000};
  CHECK_FALSE(end_of_check_round(UpdateMode::Ask, UpdateFrequency::Daily, true, checked, later, 6000).spent);
  fs::remove_all(dir);
}

TEST_CASE("updates: a revoked key is no longer trusted", "[updater]") {
  const std::vector<std::string> keys = update_public_keys({});
  REQUIRE_FALSE(keys.empty());
  const std::vector<std::string> left = update_public_keys({keys.front()});
  CHECK(std::ranges::find(left, keys.front()) == left.end());
  // Kept in update.toml from one launch to the next.
  const auto state = parse_update_state(format_update_state(UpdateState{.revoked_keys = {keys.front()}}));
  REQUIRE(state);
  CHECK(state->revoked_keys == std::vector<std::string>{keys.front()});
}

TEST_CASE("updates: archives prepared before the plain notification are removed", "[updater]") {
  const fs::path root = kirari::test::scratch_root() / "kirari-update-leftovers";
  fs::remove_all(root);
  write(root / "updates" / "0.10.3" / "kirari-linux-x64.tar.gz", "archive");
  write(root / "updates" / "previous" / "kirari", "old");
  CHECK(purge_update_leftovers(root) == 1);
  CHECK_FALSE(fs::exists(root / "updates"));
  // A folder that contains something other than ours stays.
  write(root / "updates" / "notes.txt", "mine");
  CHECK(purge_update_leftovers(root) == 0);
  CHECK(fs::exists(root / "updates" / "notes.txt"));
  fs::remove_all(root);
}

TEST_CASE("data: the TensorRT packages from before the shipped CUDA module are removed", "[updater]") {
  const fs::path root = kirari::test::scratch_root() / "kirari-tensorrt-packages";
  fs::remove_all(root);
  write(root / "backends" / "tensorrt" / "11.5" / "kirari_backend_tensorrt.so", "module");
  CHECK(purge_tensorrt_packages(root) == 1);
  CHECK_FALSE(fs::exists(root / "backends"));
  // Other backend content stays, with its folder.
  write(root / "backends" / "tensorrt" / "x", "x");
  write(root / "backends" / "notes.txt", "mine");
  CHECK(purge_tensorrt_packages(root) == 1);
  CHECK(fs::exists(root / "backends" / "notes.txt"));
  CHECK(purge_tensorrt_packages(root) == 0);
  fs::remove_all(root);
}

TEST_CASE("bench: the leftovers of a killed calibration and of older clips are removed (B36-09)",
          "[updater]") {
  const fs::path root = kirari::test::scratch_root() / "kirari-bench-leftovers";
  fs::remove_all(root);
  write(root / "calibration-essais-1a" / "trial.log", "old");
  write(root / "calibration-essais-2b" / "trial.log", "recent");
  write(root / "bench-clip-v3.mkv", "previous clip");
  write(root / std::string(kBenchClipName), "today's clip");
  write(root / "calibration.toml", "mine");
  write(root / "bench-clip-notes.txt", "mine too");
  // A calibration killed two days ago; the other one may still be running.
  fs::last_write_time(root / "calibration-essais-1a",
                      fs::file_time_type::clock::now() - std::chrono::hours(48));

  CHECK(purge_bench_leftovers(root) == 2);
  CHECK_FALSE(fs::exists(root / "calibration-essais-1a"));
  CHECK(fs::exists(root / "calibration-essais-2b"));
  CHECK_FALSE(fs::exists(root / "bench-clip-v3.mkv"));
  CHECK(fs::exists(root / std::string(kBenchClipName)));
  CHECK(fs::exists(root / "calibration.toml"));
  CHECK(fs::exists(root / "bench-clip-notes.txt"));
  CHECK(purge_bench_leftovers(root) == 0);
}

TEST_CASE(
    "updates: the active key does not revoke the backup key, the latter can revoke the active one (B26-02)",
    "[updater]") {
  const std::vector<std::string> keys{std::string(kKeyA), std::string(kKeyB)};
  int calls = 0;
  // A holds the manifest but cannot remove B: the revocation is ignored, the update is read.
  auto checked =
      check_for_update(std::stop_token{}, release_of(kARevokesBText, kARevokesBSig, calls), keys, "0.1.0");
  REQUIRE(checked);
  CHECK(checked->revoked_keys.empty());
  CHECK(checked->newer);
  // B, the backup key, revokes A.
  checked =
      check_for_update(std::stop_token{}, release_of(kBRevokesAText, kBRevokesASig, calls), keys, "0.1.0");
  REQUIRE(checked);
  CHECK(checked->revoked_keys == std::vector<std::string>{std::string(kKeyA)});
  // A key the player does not know is not kept: it signs nothing here, and keeping it would cut the updates
  // of a future version that compiled it in.
  checked = check_for_update(std::stop_token{}, release_of(kARevokesOtherText, kARevokesOtherSig, calls),
                             keys, "0.1.0");
  REQUIRE(checked);
  CHECK(checked->revoked_keys.empty());
  // A key that revokes itself is not trusted.
  const auto itself = check_for_update(std::stop_token{},
                                       release_of(kBRevokesSelfText, kBRevokesSelfSig, calls), keys, "0.1.0");
  REQUIRE_FALSE(itself);
  CHECK(itself.error().code == kirari::RefusalCode::HashMismatch);
  // Once A is revoked, its manifests no longer verify (the player only leaves it B).
  const std::vector<std::string> only_b{std::string(kKeyB)};
  const auto old_key = check_for_update(
      std::stop_token{}, release_of(kARevokesOtherText, kARevokesOtherSig, calls), only_b, "0.1.0");
  CHECK_FALSE(old_key);
}

TEST_CASE("updates: a signature from another release is redone once, then refused (B26-03)", "[updater]") {
  const std::vector<std::string> keys{std::string(kKeyA), std::string(kKeyB)};
  // First pair: the old release's manifest with the new one's signature; the second is the right one.
  int calls = 0;
  const UpdateFetch changing = [&](std::string_view url, const fs::path& file, int,
                                   const std::stop_token&) -> std::expected<void, kirari::Refusal> {
    const bool second_round = calls >= 2;
    ++calls;
    write(file, std::string(url.ends_with(".sig") ? (second_round ? kBRevokesASig : kARevokesOtherSig)
                                                  : kBRevokesAText));
    return {};
  };
  const auto checked = check_for_update(std::stop_token{}, changing, keys, "0.1.0");
  REQUIRE(checked);
  CHECK(calls == 4);
  // A signature missing from the server (404) reads as wrong, after the second attempt.
  calls = 0;
  const UpdateFetch unsigned_release = [&](std::string_view url, const fs::path& file, int,
                                           const std::stop_token&) -> std::expected<void, kirari::Refusal> {
    ++calls;
    if (url.ends_with(".sig")) return std::unexpected(curl_failure(22, 404));
    write(file, std::string(kBRevokesAText));
    return {};
  };
  const auto missing = check_for_update(std::stop_token{}, unsigned_release, keys, "0.1.0");
  REQUIRE_FALSE(missing);
  CHECK(missing.error().code == kirari::RefusalCode::HashMismatch);
  CHECK(calls == 4);
}

TEST_CASE("updates: cancelled or without signature, the check does not count as done (B26-03)", "[updater]") {
  // The manifest arrives, the signature is cut off (player closing): only the attempt is noted.
  const UpdateFetch cancelled = [](std::string_view url, const fs::path& file, int,
                                   const std::stop_token&) -> std::expected<void, kirari::Refusal> {
    if (url.ends_with(".sig")) return kirari::refuse(kirari::RefusalCode::Cancelled, "cancelled");
    write(file, std::string(kSignedManifest));
    return {};
  };
  UpdateState state{.last_check_unix = 1000};
  REQUIRE_FALSE(run_update_check(state, std::stop_token{}, cancelled, 9000));
  CHECK(state.last_check_unix == 1000);
  CHECK(state.last_attempt_unix == 9000);
  // A manifest received but whose signature is not from a trusted key: not a completed check either.
  state = UpdateState{.last_check_unix = 1000};
  std::vector<std::string> asked;
  REQUIRE_FALSE(run_update_check(state, std::stop_token{}, signed_release(asked), 9000));
  CHECK(state.last_check_unix == 1000);
}

TEST_CASE("updates: a revoked key is written in upper or lower case (B26-04)", "[updater]") {
  const std::vector<std::string> keys = update_public_keys({});
  REQUIRE_FALSE(keys.empty());
  std::string upper = keys.front();
  for (char& c : upper) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  const std::vector<std::string> left = update_public_keys({upper});
  CHECK(std::ranges::find(left, keys.front()) == left.end());
  // The returned keys are in lower case, like those a manifest reads.
  for (const std::string& key : keys)
    CHECK(key == [&] {
      std::string lower = key;
      for (char& c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
      return lower;
    }());
}

TEST_CASE("updates: an unreadable update.toml keeps its revoked keys and its copy (B26-10)", "[updater]") {
  const fs::path root = kirari::test::scratch_root() / "kirari-update-corrupt";
  fs::remove_all(root);
  const std::string revoked(64, 'a');
  const fs::path file = root / "update.toml";
  // A file truncated in the middle of its key list (invalid TOML).
  write(file, "last_check_unix = 12\nrevoked_keys = [\"" + revoked + "\", \"" + std::string(64, 'B') +
                  "\", \"ab\n");
  UpdateState state = load_update_state(file);
  CHECK(state.last_check_unix == 0);
  CHECK(state.revoked_keys == std::vector<std::string>{revoked, std::string(64, 'b')});
  // The rewrite keeps the copy of the unreadable file and the keys.
  state.last_check_unix = 5;
  REQUIRE(save_update_state(file, state));
  CHECK(fs::exists(root / "update.toml.bak"));
  const UpdateState reread = load_update_state(file);
  CHECK(reread.last_check_unix == 5);
  CHECK(reread.revoked_keys == state.revoked_keys);
  fs::remove_all(root);
}

TEST_CASE("updates: the state lock is not held during the download (B26-09, B30-02)", "[updater]") {
  // A build without a public key downloads nothing: the case does not happen.
  if (update_public_keys({}).empty()) SKIP("build without an update public key");
  const fs::path root = kirari::test::scratch_root() / "kirari-update-lock";
  fs::remove_all(root);
  const fs::path file = root / "update.toml";
  std::atomic<bool> downloading{false};
  std::atomic<bool> release{false};
  const UpdateFetch slow = [&](std::string_view, const fs::path&, int,
                               const std::stop_token&) -> std::expected<void, kirari::Refusal> {
    downloading = true;
    while (!release) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    return std::unexpected(curl_failure(6, 0));  // no network
  };
  std::thread checking([&] { (void)check_updates_now(file, std::stop_token{}, slow); });
  for (int i = 0; i < 2000 && !downloading; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
  if (!downloading) {  // without a download, the thread must not stay waiting for the end of the test
    release = true;
    checking.join();
    FAIL("the check did not download the manifest");
  }
  // While curl waits, another task (the button, closing) reads and writes the state without waiting.
  auto other = std::async(std::launch::async, [&] {
    return change_update_state(file,
                               [](UpdateState& state) { state.notes_url = "https://example.invalid/n"; });
  });
  const bool free_lock = other.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
  release = true;
  checking.join();
  REQUIRE(free_lock);
  REQUIRE(other.get());
  // The check only rewrites its own fields: the note set in the meantime stays, the attempt is noted.
  const UpdateState kept = load_update_state(file);
  CHECK(kept.notes_url == "https://example.invalid/n");
  CHECK(kept.last_attempt_unix > 0);
  CHECK_FALSE(kept.last_error.empty());
  fs::remove_all(root);
}

// The "Download page" button only leads under the releases repository.
TEST_CASE("updates: the download page stays in the releases repository (C26-04)", "[updater]") {
  const std::string inside = "https://github.com/o/r/releases/tag/v1.0.0";
  CHECK(download_page_url(inside, "o/r") == inside);
  const std::string page = releases_page("o/r");
  CHECK(download_page_url("https://example.org/install-me", "o/r") == page);
  CHECK(download_page_url("https://github.com/other/repo/releases", "o/r") == page);
  CHECK(download_page_url("https://github.com/o/r/../../x/y", "o/r") == page);
  CHECK(download_page_url("https://github.com/o/r/", "o/r") == page);
  CHECK(download_page_url("http://github.com/o/r/releases", "o/r") == page);
  CHECK(download_page_url("", "o/r") == page);
  // A browser reads %2e%2e as "..".
  CHECK(download_page_url("https://github.com/o/r/%2e%2e/%2e%2e/x/y", "o/r") == page);
  CHECK(download_page_url("https://github.com/o/r/releases/tag/v1 \"x", "o/r") == page);
}

TEST_CASE("Updater: only printable ASCII goes on curl's command line", "[app][updater]") {
  CHECK(curl_command_url("https://github.com/o/r/releases/latest/download/manifest.toml"));
  CHECK_FALSE(curl_command_url(""));
  CHECK_FALSE(curl_command_url("https://a.animethemes.moe/x\xef\xbc\x82.ogg"));  // U+FF02
  CHECK_FALSE(curl_command_url("https://a.animethemes.moe/x\" -o y"));
  CHECK_FALSE(curl_command_url("https://a.animethemes.moe/x y"));
  CHECK_FALSE(curl_command_url("https://a.animethemes.moe/x\\y"));
  CHECK(curl_command_text(R"({"query":"a b"})"));
  CHECK_FALSE(curl_command_text("\xc2\xa5"));  // U+00A5, a backslash in cp932
  CHECK_FALSE(curl_command_text("a\nb"));
}

TEST_CASE("updates: a frozen download gives up instead of holding the launch for an hour", "[updater]") {
  for (const bool background : {false, true}) {
    CAPTURE(background);
    const std::vector<std::string> args = curl_package_args(background);
    const auto value = [&](std::string_view option) {
      const auto at = std::ranges::find(args, option);
      return at == args.end() || at + 1 == args.end() ? std::string() : *(at + 1);
    };
    CHECK(value("--connect-timeout") == "15");
    CHECK(value("--speed-limit") == "1024");
    CHECK(value("--speed-time") == "30");
    CHECK(value("--continue-at") == "-");  // the next attempt goes on where it stopped
    CHECK(value("--limit-rate") == (background ? "2M" : ""));
    // curl's own retry would first remove what the failed attempt wrote.
    CHECK_FALSE(std::ranges::contains(args, "--retry"));
  }
  CHECK(curl_transient(28, 0));  // no connection, or a frozen one
  CHECK(curl_transient(22, 503));
  CHECK_FALSE(curl_transient(22, 404));
  CHECK(curl_transient(6, 0));  // the name of the server not resolved: a short network cut
  CHECK(curl_transient(5, 0));  // the proxy's
  CHECK_FALSE(curl_transient(3, 0));
}

TEST_CASE("updates: a network failure is told as such, not as an unreadable file", "[updater]") {
  const std::string offline = update_error(curl_failure(6, 0));
  CHECK(offline.contains("Internet"));
  CHECK(offline != visible_error(kirari::Refusal{kirari::RefusalCode::DecodeFailed, ""}));
  CHECK(update_error(curl_failure(28, 0)).contains("too long"));
  CHECK(update_error(kirari::Refusal{kirari::RefusalCode::FeatureUnavailable,
                                     "this copy of the player cannot update itself"})
            .contains("cannot update itself"));
  // A refusal without its own text keeps the family's sentence.
  CHECK(update_error(kirari::Refusal{kirari::RefusalCode::InsufficientSpace, "write: ENOSPC"}) ==
        visible_error(kirari::Refusal{kirari::RefusalCode::InsufficientSpace, ""}));
}

TEST_CASE("updates: back on Stable, a pre-release found under Test is forgotten", "[updater]") {
  const UpdateState found{.latest_version = "0.14.0-rc.2",
                          .notes_url = "https://github.com/a/b/releases/tag/v0.14.0-rc.2",
                          .fetched_version = "0.14.0-rc.2",
                          .fetched_path = "/d/k.tar.gz",
                          .ready_version = "0.14.0-rc.1",
                          .ready_path = "/k/.kirari-update/0.14.0-rc.1"};
  UpdateState state = found;
  forget_other_channel(state, UpdateChannel::Test);
  CHECK(state == found);
  forget_other_channel(state, UpdateChannel::Stable);
  CHECK(state == UpdateState{});
  // A final version is offered by both channels.
  const UpdateState final_one{
      .latest_version = "0.14.0", .fetched_version = "0.14.0", .ready_version = "0.14.0"};
  state = final_one;
  forget_other_channel(state, UpdateChannel::Stable);
  CHECK(state == final_one);
}

TEST_CASE("updates: a release withdrawn from the manifest is not installed at closing", "[updater]") {
  UpdateState state{.latest_version = "0.14.0",
                    .fetched_version = "0.14.0",
                    .fetched_path = "/d/0.14.0/k.tar.gz",
                    .fetched_section = "linux-x64",
                    .fetched_sha256 = "cd",
                    .ready_version = "0.14.0",
                    .ready_path = "/k/.kirari-update/0.14.0",
                    .ready_sha256 = "ab"};
  // The manifest still announces it: kept.
  UpdateState kept = state;
  forget_withdrawn(kept, "0.14.0");
  CHECK(kept.ready_version == "0.14.0");
  CHECK(kept.fetched_version == "0.14.0");
  // "latest" went back to 0.13.1: the download and the prepared tree are forgotten.
  forget_withdrawn(state, "0.13.1");
  CHECK(state.ready_version.empty());
  CHECK(state.ready_path.empty());
  CHECK(state.fetched_version.empty());
  CHECK(state.fetched_section.empty());
}
