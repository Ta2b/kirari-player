// Les bibliothèques de backend ; le contrat est dans backend_library.h. Les plans préconstruits ne passent
// au module TensorRT qu'après la vérification de leur manifeste signé (prebuilt_bundle.h).
#include "app/play/engines/backend_library.h"

#include <cstdint>
#include <format>
#include <mutex>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

#include "app/play/engines/engine_switch.h"
#include "app/play/engines/prebuilt_bundle.h"
#include "app/play/system/updater.h"
#include "core/log.h"
#include "core/utf8_path.h"
#include "gpu/prebuilt_plan.h"

namespace kirari::app::play {
namespace {

// --- Bibliothèques gardées ouvertes ---

// Le point d'entrée name, ou nullptr. F est un pointeur de fonction (gpu/backend.h).
template <class F>
F symbol(const DynamicLibrary& library, const char* name) {
  auto found = library.symbol<std::remove_pointer_t<F>>(name);
  return found ? *found : nullptr;
}

struct Kept {
  std::mutex mutex;
  std::vector<std::shared_ptr<BackendLibrary>> libraries;
};

Kept& kept() {
  static Kept instance;
  return instance;
}

// Les bibliothèques gardées se referment ici, hors du verrou, sauf celle que choose rend.
void release_kept() {
  std::vector<std::shared_ptr<BackendLibrary>> released;
  {
    Kept& k = kept();
    const std::scoped_lock lock(k.mutex);
    released.swap(k.libraries);
  }
}

}  // namespace

void BackendLibrary::keep_open(std::shared_ptr<BackendLibrary> library) {
  if (library == nullptr) return;
  Kept& k = kept();
  const std::scoped_lock lock(k.mutex);
  k.libraries.push_back(std::move(library));
}

// --- Ouverture et remplacement sur le disque ---

std::expected<std::shared_ptr<BackendLibrary>, Refusal> BackendLibrary::open(
    std::span<const std::filesystem::path> candidates) {
  std::string tried;
  // Un module sans point d'entrée ou d'une autre ABI n'arrête pas la recherche : le candidat suivant
  // s'essaie (A21-05). Sans aucun module valable, AbiMismatch l'emporte, pour que la réinstallation d'un
  // module périmé reste proposée.
  RefusalCode code = RefusalCode::LibraryUnavailable;
  for (const auto& path : candidates) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error)) {
      tried += std::format("\n  {} : absent", core::to_utf8(path));
      continue;
    }
    {
      Kept& k = kept();
      const std::scoped_lock lock(k.mutex);
      for (const auto& held : k.libraries)
        if (held->path_ == path && !held->replaced_on_disk()) return held;  // même chemin que open l'a reçu
    }
    std::shared_ptr<BackendLibrary> library(new BackendLibrary());
    // La date et la taille du fichier avant le chargement : un module remplacé pendant open est vu comme
    // remplacé, jamais comme celui qui est en mémoire (B21-04).
    const std::filesystem::file_time_type stamp = std::filesystem::last_write_time(path, error);
    const std::uintmax_t size = std::filesystem::file_size(path, error);
    // dlopen sous Linux et macOS, LoadLibraryExW sous Windows (dépendances cherchées à côté).
    auto opened = DynamicLibrary::open(std::filesystem::absolute(path, error));
    if (!opened) {
      tried += std::format("\n  {}", opened.error().detail);
      continue;
    }
    library->handle_.emplace(std::move(*opened));
    library->path_ = path;
    library->stamp_ = stamp;
    library->size_ = size;
    const DynamicLibrary& handle = *library->handle_;
    const auto abi = symbol<gpu::BackendAbiFn>(handle, "kirari_backend_abi");
    const auto layout = symbol<gpu::BackendLayoutFn>(handle, "kirari_backend_layout");
    library->create_ = symbol<gpu::BackendCreateFn>(handle, "kirari_backend_create");
    library->destroy_ = symbol<gpu::BackendDestroyFn>(handle, "kirari_backend_destroy");
    if (abi == nullptr || layout == nullptr || library->create_ == nullptr || library->destroy_ == nullptr) {
      tried += std::format("\n  {} : point d'entrée absent", core::to_utf8(path));
      continue;
    }
    if (auto ok = gpu::check_backend_abi(abi(), layout()); !ok) {
      tried += std::format("\n  {} : {}", core::to_utf8(path), ok.error().detail);
      code = RefusalCode::AbiMismatch;
      continue;
    }
    return library;
  }
  if (candidates.size() == 1 && tried.size() > 3) {
    // Un seul candidat : son refus tel quel, sans l'en-tête de la liste.
    return refuse(code, tried.substr(3));
  }
  return refuse(code, std::format("aucune bibliothèque de backend :{}", tried));
}

BackendLibrary::~BackendLibrary() = default;

bool BackendLibrary::replaced_on_disk() const {
  // La date seule ne suffit pas (C21-03) : tar remet celle de l'archive, et deux modules de même date
  // passeraient pour le même. La taille s'y ajoute ; deux modules de même date et de même taille restent
  // possibles, mais il y faut deux constructions datées pareil et de la même longueur à l'octet.
  std::error_code error;
  const auto now = std::filesystem::last_write_time(path_, error);
  if (error) return false;
  const std::uintmax_t size = std::filesystem::file_size(path_, error);
  return now != stamp_ || (!error && size != size_);
}

void BackendLibrary::Destroy::operator()(gpu::Backend* backend) const {
  if (backend != nullptr) destroy(backend);
}

// --- Choix du backend et instances ---

std::expected<std::shared_ptr<BackendLibrary>, Refusal> BackendLibrary::choose(
    std::span<const std::filesystem::path> candidates, const gpu::BackendInit& init,
    const std::filesystem::path& update_state) {
  std::string tried;
  // C21-02 : comme open, un module d'une autre ABI l'emporte sur l'absence quand rien n'a abouti, pour que
  // l'écran propose de réinstaller le module périmé au lieu de dire qu'il manque.
  RefusalCode code = RefusalCode::LibraryUnavailable;
  std::optional<RefusalCode> first_code;
  for (const auto& path : candidates) {
    auto library = open(std::span(&path, 1));
    if (!library) {
      tried += std::format("\n  {}", library.error().detail);
      if (library.error().code == RefusalCode::AbiMismatch) code = RefusalCode::AbiMismatch;
      if (!first_code) first_code = library.error().code;
      continue;
    }
    {
      const std::scoped_lock lock((*library)->prebuilt_mutex_);
      (*library)->prebuilt_update_state_ = update_state;
    }
    if (auto probe = create(*library, init); !probe) {
      // Un contexte primaire perdu ne redevient pas valide en choisissant un autre moteur dans ce
      // processus. Les refus locaux de disponibilité continuent en revanche vers Vulkan.
      if (probe.error().code == RefusalCode::DeviceLost || probe.error().code == RefusalCode::Cancelled) {
        release_kept();
        return std::unexpected(std::move(probe.error()));
      }
      tried += std::format("\n  {} : {} ({})", core::to_utf8(path), probe.error().detail,
                           name(probe.error().code));
      if (!first_code) first_code = probe.error().code;
      continue;
    }
    (*library)->passed_over_ = std::move(tried);
    if (!(*library)->passed_over_.empty()) (*library)->passed_over_code_ = first_code;
    release_kept();
    return library;
  }
  release_kept();
  return refuse(code, std::format("aucun backend pour cet appareil :{}", tried));
}

std::expected<BackendLibrary::Instance, Refusal> BackendLibrary::create(
    const std::shared_ptr<BackendLibrary>& library, const gpu::BackendInit& init) {
  if (!library || !library->handle_)
    return refuse(RefusalCode::LibraryUnavailable, "bibliothèque de backend absente");
  Refusal refusal{RefusalCode::LibraryUnavailable, "kirari_backend_create sans refus"};
  gpu::BackendInit with_refusal = init;
  with_refusal.refusal = &refusal;
  gpu::Backend* backend = nullptr;
  const bool tensorrt = engine_of_library(library->path()) == core::EngineId::TensorRt;
  const auto create_prebuilt = tensorrt ? symbol<gpu::BackendCreatePrebuiltV1Fn>(
                                              *library->handle_, "kirari_backend_create_prebuilt_v1")
                                        : nullptr;
  // Un module sans ce contrat pourrait ignorer le bit et construire, ce qui est interdit ici.
  if (tensorrt && (init.trials & gpu::kTrialTrtCacheOnly) != 0 && create_prebuilt == nullptr)
    return refuse(RefusalCode::AbiMismatch, "module TensorRT à mettre à jour pour le cache seul");
  if (create_prebuilt != nullptr) {
    std::filesystem::path update_state;
    {
      const std::scoped_lock lock(library->prebuilt_mutex_);
      update_state = library->prebuilt_update_state_;
    }
    std::vector<gpu::PrebuiltPlan> allowed;
    if (!update_state.empty()) {
      // Un état illisible ne peut réautoriser une clé révoquée ; l'absence de plans n'empêche pas le backend
      // de fonctionner avec son cache local ou, si demandé, le constructeur.
      if (auto state = read_update_state(update_state)) {
        auto plans =
            read_verified_prebuilt_bundle(library->path().parent_path() / "prebuilt", installed_version(),
                                          update_public_keys(state->revoked_keys));
        if (plans)
          allowed = std::move(*plans);
        else
          log_channel("app")->warn("plans préconstruits : {}", plans.error().detail);
      } else {
        log_channel("app")->warn("plans préconstruits : état des révocations illisible : {}",
                                 state.error().detail);
      }
    }
    backend = create_prebuilt(gpu::kBackendAbi, &with_refusal, allowed.data(), allowed.size());
  } else {
    backend = library->create_(gpu::kBackendAbi, &with_refusal);
  }
  if (backend == nullptr) return std::unexpected(std::move(refusal));
  return Instance(backend, Destroy{.destroy = library->destroy_, .library = library});
}

}  // namespace kirari::app::play
