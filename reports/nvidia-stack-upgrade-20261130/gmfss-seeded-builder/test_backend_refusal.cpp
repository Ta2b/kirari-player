#include <cstdint>
#include <dlfcn.h>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>

#include "gpu/backend.h"

namespace {
using namespace kirari;
using namespace kirari::gpu;

struct CloseLibrary {
  void operator()(void* handle) const { dlclose(handle); }
};

template <class Symbol>
Symbol load(void* lib, const char* name) {
  if (void* symbol = dlsym(lib, name); symbol != nullptr) return reinterpret_cast<Symbol>(symbol);
  throw std::runtime_error(name);
}

int check(char** argv) {
  namespace fs = std::filesystem;
  std::cout << std::unitbuf;
  const fs::path module = fs::absolute(argv[1]), cache = fs::absolute(argv[2]), model = fs::absolute(argv[3]);
  const std::string_view mode(argv[4]);
  const bool inspector = mode == "wrong-inspector";
  const bool cache_only = mode == "cache-only" || inspector;
  const bool cancel = mode == "cancel-during-build";
  if (!(cache_only || mode == "missing-seed" || mode == "bad-seed" || cancel)) return 64;
  if (!fs::is_regular_file(module) || !fs::is_directory(cache) || !fs::is_regular_file(model)) return 64;
  bool builder_started = false;
  Refusal error;
  const BackendInit init{.cache_dir = cache,
                         .log =
                             [&](BackendLogLevel, std::string_view msg) {
                               builder_started |=
                                   msg.find("construction de aji-v3-") != std::string_view::npos;
                               std::cout << msg << '\n';
                             },
                         .trials = cache_only ? kTrialTrtCacheOnly : std::uint32_t{0},
                         .refusal = &error};
  const std::unique_ptr<void, CloseLibrary> lib(dlopen(module.c_str(), RTLD_NOW | RTLD_LOCAL));
  if (!lib) throw std::runtime_error(dlerror());
  const auto abi = load<BackendAbiFn>(lib.get(), "kirari_backend_abi");
  const auto layout = load<BackendLayoutFn>(lib.get(), "kirari_backend_layout");
  if (!check_backend_abi(abi(), layout())) throw std::runtime_error("ABI du module différente");
  const auto create = load<BackendCreateFn>(lib.get(), "kirari_backend_create");
  const auto destroy = load<BackendDestroyFn>(lib.get(), "kirari_backend_destroy");
  const std::unique_ptr<Backend, BackendDestroyFn> backend(create(kBackendAbi, &init), destroy);
  if (!backend) throw std::runtime_error(error.detail);
  const Shape hw{{1, 3, 576, 960}};
  std::stop_source stop;
  bool parsed_by_builder = false;
  Progress progress{.report = [&](float, const std::string& stage) {
                      if (cancel && stage == "Choosing tactics" && stop.request_stop()) {
                        parsed_by_builder = true;
                        std::cout << "annulation demandée à la fin de lecture ONNX\n";
                      }
                    },
                    .stop = stop.get_token()};
  const auto plan =
      backend->build(ModelSpec{.id = model.stem().string(),
                               .onnx_path = model,
                               .sha256 = "76b14e6b8fc49cc12b914f82bc8accfbc5ff0abc684b902ec056e762c1320f9e",
                               .precision = TensorType::F16,
                               .tuned = false},
                     ShapeSet{.min = hw, .opt = hw, .max = hw}, progress);
  if (plan || builder_started != cancel || parsed_by_builder != cancel)
    throw std::runtime_error("publication du plan ou démarrage inattendu du constructeur");
  const auto want = cancel ? RefusalCode::Cancelled
                           : (mode == "bad-seed" || inspector ? RefusalCode::ModelMismatch : RefusalCode::FieldMissing);
  const std::string_view message = cancel             ? "construction annulée"
                                   : inspector          ? "tactiques du plan certifié différentes"
                                   : mode == "bad-seed" ? "semence de tactiques non authentique"
                                   : cache_only         ? "construction locale désactivée"
                                                        : "semence de tactiques qualifiée absente";
  if (plan.error().code != want || plan.error().detail.find(message) == std::string::npos)
    throw std::runtime_error("refus inattendu : " + plan.error().detail);
  unsigned build_logs = 0, engine_files = 0, receipt_files = 0;
  for (const auto& p : fs::directory_iterator(cache)) {
    const auto name = p.path().filename().string();
    build_logs += name.ends_with(".build.log");
    engine_files += p.path().extension() == ".engine";
    receipt_files += name.ends_with(".engine.sha256");
    if (name.ends_with(".layers.json") || name.starts_with(".aji-build-"))
      throw std::runtime_error("le chemin négatif a publié un plan, un rapport ou un dossier partiel");
  }
  if (build_logs != static_cast<unsigned>(cancel) || engine_files != static_cast<unsigned>(inspector) ||
      receipt_files != static_cast<unsigned>(inspector))
    throw std::runtime_error("nombre inattendu de plans, reçus ou journaux constructeur");
  std::cout << (cancel ? "annulation sans publication : " : "refus attendu sans construction : ") << mode << '\n';
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 5) return 64;
  try {
    return check(argv);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
