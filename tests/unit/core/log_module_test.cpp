// install_module_log_sinks, in a binary of its own: the dispatcher it sets applies to the whole binary, and
// the log tests (log_test.cpp) assume there is none.
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <spdlog/sinks/callback_sink.h>
#include <spdlog/spdlog.h>

#include "core/log.h"

namespace {

// A sink that keeps "channel: message" for each received line.
class Capture {
 public:
  spdlog::sink_ptr sink() {
    return std::make_shared<spdlog::sinks::callback_sink_mt>([this](const spdlog::details::log_msg& msg) {
      const std::scoped_lock lock(mutex_);
      lines_.push_back(std::string(msg.logger_name.begin(), msg.logger_name.end()) + " : " +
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

// The player and a backend that share spdlog (vcpkg's spdlog.dll on Windows) have a single default logger:
// here, a single binary, which amounts to the same for it. The player's callback writes into that logger; set
// in its dispatcher, it would call itself under its lock.
TEST_CASE("Journal : les canaux d'un backend vont au rappel du lecteur sans toucher à son journal", "[log]") {
  Capture player;
  kirari::install_log_sinks({player.sink()}, spdlog::level::info);
  const std::vector<spdlog::sink_ptr> player_sinks = spdlog::default_logger()->sinks();

  // app's BackendInit::log callback: log_channel("backend"), created before the backend.
  const std::shared_ptr<spdlog::logger> backend = kirari::log_channel("backend");
  std::vector<std::string> errors;
  backend->set_error_handler([&errors](const std::string& message) { errors.push_back(message); });
  auto relay =
      std::make_shared<spdlog::sinks::callback_sink_mt>([backend](const spdlog::details::log_msg& msg) {
        backend->info("{}", std::string_view(msg.payload.data(), msg.payload.size()));
      });
  kirari::install_module_log_sinks({relay}, spdlog::level::debug);
  CHECK(spdlog::default_logger()->sinks() == player_sinks);

  const std::shared_ptr<spdlog::logger> runtime = kirari::log_channel("onnxruntime");
  CHECK(runtime->level() == spdlog::level::debug);
  runtime->warn("nœuds laissés au CPU");
  backend->info("compilé");
  CHECK(errors.empty());
  CHECK(player.lines() == std::vector<std::string>{"backend : nœuds laissés au CPU", "backend : compilé"});

  // A second backend: the binary's dispatcher changes sinks, its channels follow.
  Capture later;
  kirari::install_module_log_sinks({later.sink()}, spdlog::level::debug);
  runtime->debug("rappel suivant");
  kirari::log_channel("vk_compute")->info("nouveau canal");
  CHECK(later.lines() ==
        std::vector<std::string>{"onnxruntime : rappel suivant", "vk_compute : nouveau canal"});
  CHECK(player.lines().size() == 2);
}
