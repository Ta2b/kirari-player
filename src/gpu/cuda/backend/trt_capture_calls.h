// Identités et admissions des appels TensorRT d'une capture composée. Pur : le propriétaire du
// graphe fournit les preuves de fin GPU, sans CUDA ni TensorRT dans ce contrat testable.
#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "core/types.h"
#include "gpu/tensor.h"

namespace kirari::gpu::cuda {

// Un compteur par ICudaEngine, partagé par ses graphes ordinaires et composés. Les contextes directs
// ne consomment pas de jeton. L'hôte sérialise les appels au moteur ; un retrait garde son jeton.
class TrtCaptureResidency {
  struct State {
    std::size_t count = 0;
  };

 public:
  static constexpr std::size_t kCapacity = 8;

  class Token {
   public:
    Token(const Token&) = delete;
    Token& operator=(const Token&) = delete;
    Token(Token&&) noexcept = default;
    Token& operator=(Token&& other) noexcept {
      if (this != &other) {
        release();
        state_ = std::move(other.state_);
      }
      return *this;
    }
    ~Token() { release(); }

   private:
    friend class TrtCaptureResidency;
    explicit Token(std::shared_ptr<State> state) : state_(std::move(state)) { ++state_->count; }
    void release() noexcept {
      if (state_) {
        --state_->count;
        state_.reset();
      }
    }
    std::shared_ptr<State> state_;
  };

  TrtCaptureResidency() = default;
  TrtCaptureResidency(const TrtCaptureResidency&) = delete;
  TrtCaptureResidency& operator=(const TrtCaptureResidency&) = delete;
  [[nodiscard]] std::optional<Token> try_acquire() {
    if (state_->count >= kCapacity) return std::nullopt;
    return Token(state_);
  }
  std::size_t resident() const { return state_->count; }

 private:
  std::shared_ptr<State> state_ = std::make_shared<State>();
};

// L'identité logique seule ne suffit pas : adresse effective de chaque E/S, forme et type, moteur
// vivant, flux et zone d'activation exactement posés sur le contexte. L'occurrence est l'indice
// dans la liste, jamais une déduplication de cette signature.
struct CaptureSignature {
  static constexpr std::size_t kMaxInputs = 16;
  static constexpr std::size_t kMaxOutputs = 16;
  struct Binding {
    std::uintptr_t address = 0;
    Shape shape;
    TensorType type = TensorType::F16;
    friend bool operator==(const Binding&, const Binding&) = default;
  };
  const void* engine = nullptr;
  const void* stream = nullptr;
  const void* arena = nullptr;
  const void* memory = nullptr;
  std::uint64_t generation = 0;
  std::size_t inputs = 0, outputs = 0;
  std::array<Binding, kMaxInputs + kMaxOutputs> bindings{};
  friend bool operator==(const CaptureSignature&, const CaptureSignature&) = default;

  // Aucun tas pour comparer les appels durant une capture. Le moteur vérifie en plus son contrat
  // FP16 (formes résolues, nombre d'E/S) hors capture lors de prepare_call.
  static std::expected<CaptureSignature, Refusal> make(const void* engine, const void* stream,
                                                       const void* arena, const void* memory,
                                                       std::uint64_t generation,
                                                       std::span<const Tensor> inputs,
                                                       std::span<const Tensor> outputs) {
    if (!engine || !stream || !arena || inputs.empty() || inputs.size() > kMaxInputs || outputs.empty() ||
        outputs.size() > kMaxOutputs)
      return refuse(RefusalCode::GraphInvalid, "signature d'occurrence TensorRT incomplète");
    CaptureSignature result{.engine = engine,
                            .stream = stream,
                            .arena = arena,
                            .memory = memory,
                            .generation = generation,
                            .inputs = inputs.size(),
                            .outputs = outputs.size()};
    std::size_t at = 0;
    const auto add = [&](const Tensor& tensor) {
      if (tensor.handle == 0 || tensor.offset > std::numeric_limits<std::uintptr_t>::max() - tensor.handle)
        return false;
      result.bindings[at++] = {.address = tensor.handle + static_cast<std::uintptr_t>(tensor.offset),
                               .shape = tensor.shape,
                               .type = tensor.type};
      return true;
    };
    for (const auto& t : inputs)
      if (!add(t)) return refuse(RefusalCode::ShapeInvalid, "adresse d'entrée de capture invalide");
    for (const auto& t : outputs)
      if (!add(t)) return refuse(RefusalCode::ShapeInvalid, "adresse de sortie de capture invalide");
    return result;
  }
};

enum class CaptureDeny : std::uint8_t {
  ColdDirect,   // le premier calcul utile de ce moteur doit amorcer son contexte de secours
  Saturated,    // huit résidents : permet de rechercher une ancienne chaîne détenant ce moteur
  Unavailable,  // marge mémoire ou création de contexte refusée sans erreur collante
  Fatal,        // forme/contrat invalide ou appareil perdu : aucun repli de cette passe
};

struct CaptureDenial {
  CaptureDeny kind;
  Refusal refusal;
};

enum class CaptureMode : std::uint8_t { Direct, Warm, Capture };

// Appels ordonnés d'un seul graphe. Call possède contexte, auxiliaires et jeton, non le graphe ni
// la marque de fin. La couture Call permet de prouver les transitions sans carte. Le gestionnaire
// du slot détruit l'exec AVANT release_after_completion(), après une preuve de fin sur son flux.
template <class Call>
class CapturedCalls {
  enum class State : std::uint8_t { Empty, Warming, Warmed, Armed, Capturing, Captured, Incomplete };
  using Result = std::expected<void, Refusal>;

 public:
  class Dispatch {
   public:
    Dispatch(const Dispatch&) = delete;
    Dispatch& operator=(const Dispatch&) = delete;

    // Prepare : expected<Call, CaptureDenial>. Direct : calcul via le moteur de secours. Une admission
    // optionnelle refusée en cours de Warm lance cette occurrence et tout son suffixe en direct ; les
    // appels déjà chauffés restent détenus jusqu'au retrait, sans réexécution du préfixe.
    template <class Prepare, class Direct>
    Result invoke(const CaptureSignature& signature, Prepare&& prepare, Direct&& direct) {
      if (failure_) return std::unexpected(*failure_);
      if (finished_) return refuse(RefusalCode::GraphInvalid, "passe TensorRT déjà terminée");
      if (mode_ == CaptureMode::Capture) {
        if (next_ >= list_.calls_.size() || list_.calls_[next_].signature() != signature)
          return fail({RefusalCode::GraphInvalid, "ordre ou signature TensorRT différent du warm"});
        return observe(list_.calls_[next_++].capture());
      }
      if (mode_ == CaptureMode::Warm && !denial_) {
        auto candidate = std::forward<Prepare>(prepare)();
        if (candidate) {
          if (candidate->signature() != signature)
            return fail({RefusalCode::GraphInvalid, "contexte TensorRT préparé pour une autre occurrence"});
          list_.calls_.push_back(std::move(*candidate));  // possession avant toute soumission
          return observe(list_.calls_.back().warm());
        }
        if (candidate.error().kind == CaptureDeny::Fatal ||
            candidate.error().refusal.code == RefusalCode::DeviceLost)
          return fail(std::move(candidate.error().refusal));
        denial_ = std::move(candidate.error());
        denied_owner_ = signature.engine;
      }
      return observe(std::forward<Direct>(direct)());
    }

    // À appeler aussi si le corps natif de la chaîne a refusé : ne pas rendre une liste incomplète
    // capturable. La capture est toujours clôturée par son propriétaire, même sur un refus.
    Result fail(Refusal refusal) {
      if (!failure_) failure_ = std::move(refusal);
      return std::unexpected(*failure_);
    }

    Result finish() {
      if (finished_) return refuse(RefusalCode::GraphInvalid, "passe TensorRT déjà terminée");
      finished_ = true;
      if (!failure_ && mode_ == CaptureMode::Capture && next_ != list_.calls_.size())
        failure_ = Refusal{RefusalCode::GraphInvalid, "occurrence TensorRT manquante dans la capture"};
      if (valid_ && mode_ != CaptureMode::Direct) {
        list_.state_ = failure_ || denial_          ? State::Incomplete
                       : mode_ == CaptureMode::Warm ? State::Warmed
                                                    : State::Captured;
      }
      if (failure_) return std::unexpected(*failure_);
      return {};
    }

    const std::optional<CaptureDenial>& denied() const { return denial_; }
    const void* denied_owner() const { return denied_owner_; }
    CaptureMode mode() const { return mode_; }
    bool uses_signature() const {
      return mode_ == CaptureMode::Capture || (mode_ == CaptureMode::Warm && !denial_);
    }

   private:
    friend class CapturedCalls;
    Dispatch(CapturedCalls& list, CaptureMode mode) : list_(list), mode_(mode) {
      if (mode == CaptureMode::Direct) return;
      valid_ = mode == CaptureMode::Warm ? list.state_ == State::Empty : list.state_ == State::Armed;
      if (!valid_) {
        failure_ = Refusal{RefusalCode::GraphInvalid, "liste d'occurrences TensorRT non prête"};
        return;
      }
      list.state_ = mode == CaptureMode::Warm ? State::Warming : State::Capturing;
    }
    Result observe(Result result) {
      if (!result) return fail(std::move(result.error()));
      return {};
    }

    CapturedCalls& list_;
    CaptureMode mode_;
    std::size_t next_ = 0;
    bool valid_ = true, finished_ = false;
    std::optional<Refusal> failure_;
    std::optional<CaptureDenial> denial_;
    const void* denied_owner_ = nullptr;
  };

  CapturedCalls() = default;
  CapturedCalls(const CapturedCalls&) = delete;
  CapturedCalls& operator=(const CapturedCalls&) = delete;
  Dispatch dispatch(CaptureMode mode) { return Dispatch(*this, mode); }

  // L'événement de fin de Warm a été prouvé prêt par le propriétaire du slot. Reposer ici les
  // auxiliaires des occurrences, jamais après BeginCapture. NotReady ne fait pas appeler cette fonction.
  Result arm_after_warm() {
    if (state_ != State::Warmed) return refuse(RefusalCode::GraphInvalid, "warm TensorRT incomplet");
    state_ = State::Incomplete;
    for (auto& call : calls_) call.prove_idle();
    for (auto& call : calls_) {
      if (auto ok = call.arm_capture(); !ok) return ok;
    }
    state_ = State::Armed;
    return {};
  }

  // La fin du dernier usage de la chaîne (ou warm partiel) a été prouvée, et aucun exec ne garde ses
  // contextes. Une clé invalidée mais en vol ne passe pas ici avant d'être réellement retirée.
  void release_after_completion() {
    for (auto& call : calls_) call.prove_idle();
    calls_.clear();
    state_ = State::Empty;
  }
  std::size_t size() const { return calls_.size(); }
  bool holds(const void* owner) const {
    for (const auto& call : calls_)
      if (call.signature().engine == owner) return true;
    return false;
  }

 private:
  std::vector<Call> calls_;
  State state_ = State::Empty;
};

}  // namespace kirari::gpu::cuda
