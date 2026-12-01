// SPDX-License-Identifier: MPL-2.0
#include <array>
#include <bit>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>

#include "span_replay.acpp.cpp"

namespace {
namespace fs = std::filesystem;
static_assert(sizeof(unsigned) == sizeof(float) && sizeof(float) == 4 &&
              std::numeric_limits<float>::is_iec559 && std::endian::native == std::endian::little);

struct View {
  void* data = nullptr;
  std::size_t bytes = 0;
};

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

class Replay {
 public:
  Replay() : queue_{sycl::cpu_selector_v, sycl::property::queue::in_order{}} {
    require(queue_.get_device().is_cpu(), "le rejeu exige un périphérique CPU");
  }

  ~Replay() {
    queue_.wait();
    for (const auto& [name, view] : views_) sycl::free(view.data, queue_);
  }

  void run(const fs::path& fixture, const fs::path& output) {
    std::ifstream manifest(fixture / "replay.txt");
    std::string kind;
    unsigned width = 0, height = 0;
    require(bool(manifest >> kind >> width >> height) && kind == "span-bands-f32" && width && height,
            "en-tête SPAN invalide");
    unsigned completed = 0;
    while (manifest >> kind) {
      if (kind == "view") {
        std::string name, file;
        std::size_t bytes = 0;
        require(!completed && bool(manifest >> name >> bytes >> file) && bytes && bytes % 4 == 0 &&
                    !views_.contains(name),
                "vue SPAN invalide");
        auto [it, inserted] = views_.emplace(name, View{sycl::malloc_shared(bytes, queue_), bytes});
        require(inserted && it->second.data != nullptr, "allocation SPAN invalide");
        if (file != "-") {
          const auto path = fixture / file;
          std::ifstream input(path, std::ios::binary);
          require(fs::file_size(path) == bytes && bool(input.read(static_cast<char*>(it->second.data),
                                                                  static_cast<std::streamsize>(bytes))),
                  "source SPAN tronquée");
        }
      } else if (kind == "dispatch") {
        unsigned gx = 0, gy = 0;
        require(bool(manifest >> gx >> gy) && gx && gy, "grille SPAN invalide");
        std::array<void*, 8> bindings{};
        for (void*& binding : bindings) {
          std::string name;
          require(bool(manifest >> name) && views_.contains(name), "liaison SPAN inconnue");
          binding = views_.at(name).data;
        }
        launch_span_replay(static_cast<const float*>(bindings[0]), static_cast<const float*>(bindings[1]),
                           static_cast<const float*>(bindings[2]), static_cast<float*>(bindings[3]),
                           static_cast<const float*>(bindings[4]), static_cast<const float*>(bindings[5]),
                           static_cast<const float*>(bindings[6]), static_cast<const unsigned*>(bindings[7]),
                           width, height, gx, gy, &queue_);
        ++completed;
      } else {
        throw std::runtime_error("enregistrement SPAN inconnu");
      }
    }
    require(manifest.eof() && completed && views_.contains("Y"), "recette SPAN incomplète");
    queue_.wait_and_throw();
    const auto& result = views_.at("Y");
    require(!fs::exists(output), "sortie déjà présente");
    std::ofstream file(output, std::ios::binary);
    file.write(static_cast<const char*>(result.data), static_cast<std::streamsize>(result.bytes));
    file.close();
    require(bool(file), "écriture SPAN incomplète");
    std::cout << queue_.get_device().get_info<sycl::info::device::name>() << ", " << completed
              << " dispatchs, " << result.bytes << " octets\n";
  }

 private:
  sycl::queue queue_;
  std::map<std::string, View> views_;
};
}  // namespace

int main(int argc, char** argv) try {
  require(argc == 3, "span_replay_sycl_cpu DOSSIER SORTIE");
  Replay{}.run(argv[1], argv[2]);
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
