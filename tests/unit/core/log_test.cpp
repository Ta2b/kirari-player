#include "core/log.h"

#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <spdlog/sinks/callback_sink.h>
#include <spdlog/sinks/null_sink.h>
#include <spdlog/spdlog.h>

#include "../../support/scratch_dir.h"
#include "core/log_file.h"
#include "core/log_redact.h"

namespace {

// A sink that keeps "channel: message" for each received line.
class Capture {
 public:
  spdlog::sink_ptr sink() {
    return std::make_shared<spdlog::sinks::callback_sink_mt>([this](const spdlog::details::log_msg& msg) {
      const std::scoped_lock lock(mutex_);
      lines_.push_back(std::string(msg.logger_name.begin(), msg.logger_name.end()) + ": " +
                       std::string(msg.payload.begin(), msg.payload.end()));
    });
  }
  std::vector<std::string> lines() const {
    const std::scoped_lock lock(mutex_);
    return lines_;
  }

 private:
  mutable std::mutex mutex_;
  std::vector<std::string> lines_;
};

}  // namespace

TEST_CASE("Log: a sink installed afterwards receives the messages of an already created channel", "[log]") {
  Capture first;
  Capture later;
  kirari::install_log_sinks({first.sink()}, spdlog::level::info);
  const std::shared_ptr<spdlog::logger> media = kirari::log_channel("media");
  media->info("before");

  kirari::install_log_sinks({later.sink()}, spdlog::level::info);
  media->info("after");
  kirari::log_channel("audio")->warn("new channel");

  CHECK(first.lines() == std::vector<std::string>{"media: before"});
  CHECK(later.lines() == std::vector<std::string>{"media: after", "audio: new channel"});
}

TEST_CASE("Log: the installed level filters the channels created afterwards", "[log]") {
  Capture capture;
  kirari::install_log_sinks({capture.sink()}, spdlog::level::warn);
  const std::shared_ptr<spdlog::logger> subs = kirari::log_channel("subs");
  subs->info("ignored");
  subs->error("kept");
  CHECK(capture.lines() == std::vector<std::string>{"subs: kept"});
  CHECK(subs->level() == spdlog::level::warn);
}

TEST_CASE("Log: a channel does not enter spdlog's registry", "[log]") {
  kirari::install_log_sinks({std::make_shared<spdlog::sinks::null_sink_mt>()}, spdlog::level::info);
  const std::shared_ptr<spdlog::logger> channel = kirari::log_channel("prepare");
  CHECK(channel->name() == "prepare");
  CHECK(spdlog::get("prepare") == nullptr);
  CHECK(channel == kirari::log_channel("prepare"));  // one channel per module, kept
}

TEST_CASE("Log: a single channel per module, remade when the sinks change", "[core][log]") {
  Capture capture;
  kirari::install_log_sinks({capture.sink()}, spdlog::level::info);
  const auto first = kirari::log_channel("unique");
  CHECK(kirari::log_channel("unique") == first);  // the same logger, not a new one at each call
  CHECK(kirari::log_channel("other") != first);
  // A reinstalled level: the channel is rebuilt and follows the level.
  kirari::install_log_sinks({capture.sink()}, spdlog::level::warn);
  const auto again = kirari::log_channel("unique");
  CHECK(again != first);
  CHECK(again->level() == spdlog::level::warn);
  CHECK(kirari::log_channel("unique") == again);
  kirari::install_log_sinks({std::make_shared<spdlog::sinks::null_sink_mt>()}, spdlog::level::info);
}

TEST_CASE("Cleaned log: the home folder becomes ~ under both separators", "[log]") {
  kirari::set_log_home("C:\\Users\\tatoub\\");
  CHECK(kirari::redact_log_text("opened C:\\Users\\tatoub\\Videos\\a.mkv and C:/Users/tatoub/x") ==
        "opened ~\\Videos\\a.mkv and ~/x");
  kirari::set_log_home("/");
  CHECK(kirari::redact_log_text("/usr/lib") == "/usr/lib");
  kirari::set_log_home("");
}

TEST_CASE("Cleaned log: component boundary, mounted disks, case under Windows (A20-03)", "[log]") {
  kirari::set_log_home("/home/al");
  CHECK(kirari::redact_log_text("cache: /home/alice/.cache/kirari") == "cache: /home/alice/.cache/kirari");
  CHECK(kirari::redact_log_text("cache: /home/al/.cache, and /home/al") == "cache: ~/.cache, and ~");
  CHECK(kirari::redact_log_text("video: /run/media/al/Données SSD/a.mkv") ==
        "video: /run/media/<user>/Données SSD/a.mkv");
  CHECK(kirari::redact_log_text("/media/al/x and /media/alice/y") == "/media/<user>/x and /media/alice/y");
  kirari::set_log_home("C:\\Users\\Jean");
#ifdef _WIN32
  CHECK(kirari::redact_log_text("c:\\users\\jean\\a.mkv") == "~\\a.mkv");
#else
  CHECK(kirari::redact_log_text("c:\\users\\jean\\a.mkv") == "c:\\users\\jean\\a.mkv");
#endif
  kirari::set_log_home("");
}

TEST_CASE("Cleaned log: a final dot and doubled backslashes (B20-02)", "[log]") {
  kirari::set_log_home("/home/jean");
  CHECK(kirari::redact_log_text("folder /home/jean.") == "folder ~.");
  CHECK(kirari::redact_log_text("folder /home/jean.x") == "folder /home/jean.x");  // another directory
  CHECK(kirari::redact_log_text("/home/jean/.cache") == "~/.cache");
  kirari::set_log_home("C:\\Users\\jean");
  CHECK(kirari::redact_log_text("C:\\\\Users\\\\jean\\\\x") == "~\\\\x");
  CHECK(kirari::redact_log_text("C:\\Users\\jean\\x") == "~\\x");
  kirari::set_log_home("");
}

TEST_CASE("Cleaned log: NT prefix and paths without a drive (C39-11)", "[log]") {
  CHECK(kirari::reduce_log_paths("path=\\??\\C:\\Users\\Jean\\a") == "path=…/a");
  CHECK(kirari::reduce_log_paths("path \\Users\\Jean\\Videos\\a.mkv") == "path …/a.mkv");
  CHECK(kirari::reduce_log_paths("path Users\\Jean\\Videos\\a.mkv") == "path …/a.mkv");
}

TEST_CASE("Cleaned log: the sandboxes' system folders stay readable", "[log]") {
  CHECK(kirari::reduce_log_paths("icd /app/lib/x86_64-linux-gnu/GL/vulkan/icd.d/nvidia_icd.json") ==
        "icd /app/lib/x86_64-linux-gnu/GL/vulkan/icd.d/nvidia_icd.json");
  CHECK(kirari::reduce_log_paths("icd /run/host/usr/share/vulkan/icd.d/radeon_icd.x86_64.json") ==
        "icd /run/host/usr/share/vulkan/icd.d/radeon_icd.x86_64.json");
  CHECK(kirari::reduce_log_paths("lib /nix/store/abc-mesa/lib/libvulkan_radeon.so") ==
        "lib /nix/store/abc-mesa/lib/libvulkan_radeon.so");
  CHECK(kirari::reduce_log_paths("lib /snap/kirari/x1/usr/lib/libva.so.2") ==
        "lib /snap/kirari/x1/usr/lib/libva.so.2");
}

TEST_CASE("Cleaned log: a token never leaves in a log line", "[log]") {
  kirari::set_log_home("");
  CHECK(kirari::redact_log_text("GET https://anilist.co/api?access_token=SECRET&x=1 failed") ==
        "GET https://anilist.co/api?access_token=<hidden>&x=1 failed");
  CHECK(kirari::redact_log_text("Authorization: Bearer abc.def-ghi") == "Authorization: Bearer <hidden>");
  CHECK(kirari::redact_log_text("{\"refresh_token=r1\"} cb?code=xyz&state=1") ==
        "{\"refresh_token=<hidden>\"} cb?code=<hidden>&state=1");
  CHECK(kirari::redact_log_text("decoder exit code=1") == "decoder exit code=1");
}

TEST_CASE("Cleaned log: the system folders stay readable (C39-11)", "[log]") {
  CHECK(kirari::reduce_log_paths("gpu /dev/dri/renderD128") == "gpu /dev/dri/renderD128");
  CHECK(kirari::reduce_log_paths("lib /usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1, ok") ==
        "lib /usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1, ok");
  CHECK(kirari::reduce_log_paths("icd /usr/share/vulkan/icd.d/nvidia_icd.json") ==
        "icd /usr/share/vulkan/icd.d/nvidia_icd.json");
  CHECK(kirari::reduce_log_paths("dll C:\\Windows\\System32\\nvcuda.dll") ==
        "dll C:\\Windows\\System32\\nvcuda.dll");
}

TEST_CASE("Cleaned log: a path glued to a tag, or under /opt, is reduced too (D34-02)", "[log]") {
  CHECK(kirari::reduce_log_paths("[ffmpeg]/mnt/Anime/a.mkv") == "[ffmpeg]…/a.mkv");
  CHECK(kirari::reduce_log_paths("lib /opt/Anime Archive/foo/bar.so") == "lib …/bar.so");
}

TEST_CASE("Cleaned log: the paths are reduced to their file name (B39-05)", "[log]") {
  CHECK(kirari::reduce_log_paths("span engine D:\\AnimeJaNai\\engines\\a.engine") ==
        "span engine …/a.engine");
  CHECK(kirari::reduce_log_paths("log: ~/.local/share/kirari/kirari.log · kirari 1.0") ==
        "log: …/kirari.log · kirari 1.0");
  CHECK(kirari::reduce_log_paths("video /run/media/x/Données SSD/a.mkv, 24 fps") == "video …/a.mkv, 24 fps");
  // English messages put the colon right after the path ("{}: {}").
  CHECK(kirari::reduce_log_paths("/run/media/x/Data SSD/a.mkv: 24000/1001 fps") == "…/a.mkv: 24000/1001 fps");
  CHECK(kirari::reduce_log_paths("1/2 and /s") == "1/2 and /s");  // not directories
  // A fraction or a parenthesis after the name no longer eats it.
  CHECK(kirari::reduce_log_paths("opens /home/jean/Videos/ep01.mkv (24000/1001 fps, 1920x1080)") ==
        "opens …/ep01.mkv (24000/1001 fps, 1920x1080)");
  CHECK(kirari::reduce_log_paths("model /srv/kirari/models/span.onnx loaded in 0.8 s (cache 3/4)") ==
        "model …/span.onnx loaded in 0.8 s (cache 3/4)");
  CHECK(kirari::reduce_log_paths("failure '/home/jean/Videos/ep.mkv' (read 1/2)") ==
        "failure '…/ep.mkv' (read 1/2)");
  CHECK(kirari::reduce_log_paths("video /home/jean/Anime (2020)/ep.mkv") == "video …/ep.mkv");
}

TEST_CASE("Cleaned log: a folder with a comma, colon or parenthesis is reduced whole (F34-01)", "[log]") {
  CHECK(kirari::reduce_log_paths("video /mnt/nas/Anime/Re: Zero/Season 1/ep01.mkv") == "video …/ep01.mkv");
  CHECK(kirari::reduce_log_paths("video D:\\Perso (ancien) de Marie\\Anime\\ep01.mkv") == "video …/ep01.mkv");
  CHECK(kirari::reduce_log_paths("video /mnt/Kaguya-sama, Love Is War/ep01.mkv, 24 fps") ==
        "video …/ep01.mkv, 24 fps");
  CHECK(kirari::reduce_log_paths("video /mnt/Oshi no Ko (2023) [1080p]/ep01.mkv") == "video …/ep01.mkv");
  CHECK(kirari::reduce_log_paths("failure '/mnt/Journey's End/ep01.mkv' (read 1/2)") ==
        "failure '…/ep01.mkv' (read 1/2)");
  CHECK(kirari::reduce_log_paths("video /mnt/Jean Dupont; perso/Show/ep.mkv") == "video …/ep.mkv");
  CHECK(kirari::reduce_log_paths("open (/mnt/Show (old)/ep.mkv) failed") == "open (…/ep.mkv) failed");
  // What follows a path without a directory still ends it.
  CHECK(kirari::reduce_log_paths("/mnt/a/ep.mkv: decoder (h264/aac) gone") ==
        "…/ep.mkv: decoder (h264/aac) gone");
  CHECK(kirari::reduce_log_paths("/mnt/a/ep.mkv: copied to /mnt/b/ep.mkv") == "…/ep.mkv: copied to …/ep.mkv");
}

TEST_CASE("Cleaned log: a digit on each side of a separator does not leave the folder in clear", "[log]") {
  CHECK(kirari::reduce_log_paths("video /mnt/Anime/Season 1/01.mkv") == "video …/01.mkv");
  CHECK(kirari::reduce_log_paths("video /mnt/Anime/Season 1/01 - ep.mkv, 24 fps") ==
        "video …/01 - ep.mkv, 24 fps");
  CHECK(kirari::reduce_log_paths("video D:\\Jean Dupont 2024\\2025-01\\03.mkv") == "video …/03.mkv");
  CHECK(kirari::reduce_log_paths("video /mnt/Re: Zero 2/01.mkv") == "video …/01.mkv");
  CHECK(kirari::reduce_log_paths("/mnt/Show.S01/01.mkv: file-missing") == "…/01.mkv: file-missing");
  // After the file name, a fraction stays one.
  CHECK(kirari::reduce_log_paths("/mnt/Season 1/01.mkv 24000/1001 fps, 3/4") ==
        "…/01.mkv 24000/1001 fps, 3/4");
  // A rate is not the start of a path, nor its folder.
  CHECK(kirari::reduce_log_paths("rate 10 /s, ratio 16/9") == "rate 10 /s, ratio 16/9");
  CHECK(kirari::reduce_log_paths("/mnt/a/01.mkv, 10 /s, ratio 16/9") == "…/01.mkv, 10 /s, ratio 16/9");
  CHECK(kirari::reduce_log_paths("part 2 /srv/Season 1/01.mkv") == "part 2 …/01.mkv");
}

TEST_CASE("Cleaned log: a quote or an open parenthesis in a folder name", "[log]") {
  CHECK(kirari::reduce_log_paths("video /mnt/My \"Best\" Anime/ep.mkv") == "video …/ep.mkv");
  CHECK(kirari::reduce_log_paths("video /mnt/My \"Best\"/ep.mkv, 24 fps") == "video …/ep.mkv, 24 fps");
  CHECK(kirari::reduce_log_paths("video /mnt/Show (2016/ep.mkv") == "video …/ep.mkv");
  CHECK(kirari::reduce_log_paths("copy \"/mnt/a/x.mkv\" to \"/mnt/b/y.mkv\" (1/2)") ==
        "copy \"…/x.mkv\" to \"…/y.mkv\" (1/2)");
  CHECK(kirari::reduce_log_paths("run \"ffmpeg -i /mnt/a/x.mkv\" 1/2") == "run \"ffmpeg -i …/x.mkv\" 1/2");
  CHECK(kirari::reduce_log_paths("/mnt/a/x.mkv (24000/1001 fps") == "…/x.mkv (24000/1001 fps");
}

TEST_CASE("Cleaned log: a network path written with slashes (F34-05)", "[log]") {
  CHECK(kirari::reduce_log_paths("opens //nas-jean/share/Anime/ep01.mkv") == "opens …/ep01.mkv");
  CHECK(kirari::reduce_log_paths("opens smb://jean:secret@nas/Anime/ep01.mkv") == "opens smb:…/ep01.mkv");
  // A web address is not a network path.
  CHECK(kirari::reduce_log_paths("update https://github.com/x") == "update https://github.com/x");
  CHECK(kirari::reduce_log_paths("a // b") == "a // b");
}

TEST_CASE("Cleaned log: the sink cleans the home directory, then the paths", "[log]") {
  // The sink: the home directory, then the paths.
  std::vector<std::string> seen;
  kirari::set_log_home("/home/jean");
  const auto sink = kirari::redacting_sink(
      std::make_shared<spdlog::sinks::callback_sink_mt>([&](const spdlog::details::log_msg& msg) {
        seen.emplace_back(msg.payload.begin(), msg.payload.end());
      }));
  sink->log(spdlog::details::log_msg("app", spdlog::level::info, "cache /home/jean/.cache/kirari/x.bin"));
  kirari::set_log_home("");
  REQUIRE(seen.size() == 1);
  CHECK(seen.front() == "cache …/x.bin");
  // A file name that carries a line break or an ESC sequence does not write a fake line.
  sink->log(
      spdlog::details::log_msg("app", spdlog::level::info, "opens Ep 01\n[app] [info] fake\x1b[31m.mkv"));
  REQUIRE(seen.size() == 2);
  CHECK(seen.back() == "opens Ep 01\n    [app] [info] fake\\x1B[31m.mkv");
}

TEST_CASE("Log: the file opens by its path and rotates in parts (B33-06)", "[log]") {
  namespace fs = std::filesystem;
  const fs::path dir = kirari::test::scratch_root() / "kirari-log-file-test" / "données ユーザー";
  fs::remove_all(dir.parent_path());
  fs::create_directories(dir);
  const fs::path file = dir / "kirari.log";
  CHECK(kirari::log_part(file, 0) == file);
  CHECK(kirari::log_part(file, 2) == dir / "kirari.2.log");
  auto sink = kirari::log_file_sink(file, 64, 2);
  REQUIRE(sink != nullptr);
  sink->set_pattern("%v");
  const auto write = [&](const char* text) {
    sink->log(spdlog::details::log_msg("app", spdlog::level::info, text));
  };
  write("first line of forty characters, exactly");
  write("second line of forty characters exactly");  // exceeds 64: the first part moves to .1
  write("third line of forty characters, exactly");
  write("fourth line of forty characters exactly");
  sink->flush();
  const auto read = [](const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  };
  CHECK(read(file).contains("fourth"));
  CHECK(read(dir / "kirari.1.log").contains("third"));
  CHECK(read(dir / "kirari.2.log").contains("second"));
  CHECK_FALSE(fs::exists(dir / "kirari.3.log"));  // the first one, beyond the two parts, is gone
  CHECK(kirari::log_file_sink(dir / "absent" / "kirari.log", 64, 2) == nullptr);
  sink.reset();  // kirari.log closed again: Windows refuses to remove an open file
  fs::remove_all(dir.parent_path());
}

TEST_CASE("Log: the earlier sessions rotate with their parts (C18-10)", "[log]") {
  namespace fs = std::filesystem;
  const fs::path dir = kirari::test::scratch_root() / "kirari-log-rotate-test";
  fs::remove_all(dir);
  fs::create_directories(dir);
  const auto put = [&](const char* name, const char* text) { std::ofstream(dir / name) << text; };
  const auto read = [&](const char* name) {
    std::ifstream in(dir / name, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  };
  put("kirari.log", "session 3");
  put("kirari.1.log", "session 3, part 1");
  put("kirari.log.1", "session 2");
  put("kirari.1.log.1",
      "session 1, part 1");  // older than kirari.log.1: session 2 only had one part
  put("kirari.log.2", "session 1");
  put("kirari.log.3", "session 0");
  kirari::rotate_session_logs(dir / "kirari.log", 3, 2);
  CHECK_FALSE(fs::exists(dir / "kirari.log"));
  CHECK(read("kirari.log.1") == "session 3");
  CHECK(read("kirari.1.log.1") == "session 3, part 1");
  CHECK(read("kirari.log.2") == "session 2");
  CHECK(read("kirari.1.log.2") == "session 1, part 1");
  CHECK(read("kirari.log.3") == "session 1");  // session 0, beyond the three kept, is gone
  CHECK_FALSE(fs::exists(dir / "kirari.log.4"));
  fs::remove_all(dir);
}

TEST_CASE("Log: the parts of a long session leave with it", "[log]") {
  namespace fs = std::filesystem;
  const fs::path dir = kirari::test::scratch_root() / "kirari-log-parts-test";
  fs::remove_all(dir);
  fs::create_directories(dir);
  const auto put = [&](const char* name, int session) { std::ofstream(dir / name) << session; };
  const auto session_of = [&](const fs::path& file) {
    std::ifstream in(file);
    int session = 0;
    in >> session;
    return session;
  };
  put("kirari.1.log", 1);  // the first session alone was long
  for (int session = 1; session <= 6; ++session) {
    put("kirari.log", session);
    kirari::rotate_session_logs(dir / "kirari.log", 3, 2);
    INFO("after session " << session);
    for (int place = 1; place <= 3; ++place) {
      const fs::path part = dir / std::format("kirari.1.log.{}", place);
      CHECK(fs::exists(part) == (session - place + 1 == 1));
      if (fs::exists(part)) CHECK(session_of(part) == session_of(dir / std::format("kirari.log.{}", place)));
    }
  }
  fs::remove_all(dir);
}

TEST_CASE("Log: an exception out of the body is logged and returns 1", "[log]") {
  Capture capture;
  kirari::install_log_sinks({capture.sink()}, spdlog::level::info);
  const int code = kirari::run_logged([]() -> int {
    kirari::log_channel("app")->info("before");
    throw std::runtime_error("forced");
  });
  CHECK(code == 1);
  const std::vector<std::string> lines = capture.lines();
  REQUIRE(lines.size() == 2);
  CHECK(lines[0] == "app: before");
  CHECK(lines[1] == "app: stopping on an uncaught exception: forced");
  CHECK(kirari::run_logged([] { return 7; }) == 7);
}
