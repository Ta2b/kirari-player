#include "gpu/cuda/backend/trt_captured_call.h"

#include <NvInferRuntime.h>
#include <vector>

#include "gpu/cuda/backend/cuda_status.h"
#include "gpu/cuda/backend/cuda_warn.h"
#include "gpu/cuda/backend/shared_activations.h"

namespace kirari::gpu::cuda {
namespace {

bool same_shape(const nvinfer1::Dims& dims, const Shape& shape) {
  if (dims.nbDims != 4) return false;
  for (std::size_t i = 0; i < shape.dims.size(); ++i)
    if (dims.d[i] != shape.dims[i]) return false;
  return true;
}

std::unexpected<CaptureDenial> deny(CaptureDeny kind, Refusal refusal) {
  return std::unexpected(CaptureDenial{kind, std::move(refusal)});
}

// Les refus optionnels de résidence ne sont pas des erreurs de capture. Aucune erreur CUDA collante
// ne doit cependant devenir un repli local. Seulement hors capture : ne pas effacer son diagnostic
// avant que le propriétaire ne l'ait clôturée.
std::unexpected<CaptureDenial> admission_failure(Refusal refusal) {
  if (refusal.code != RefusalCode::DeviceLost) {
    if (const auto lost = clear_error(); lost != cudaSuccess)
      return deny(CaptureDeny::Fatal, lost_refusal(lost, "préparation du contexte TensorRT"));
  }
  const auto kind = refusal.code == RefusalCode::DeviceLost ? CaptureDeny::Fatal : CaptureDeny::Unavailable;
  return deny(kind, std::move(refusal));
}

}  // namespace

struct TrtCapturedCall::State {
  enum class Stage : std::uint8_t { Prepared, WarmSubmitted, Armed, Captured, Faulted };

  // Déclaré en premier : le jeton ne repart qu'après le contexte, les auxiliaires et l'arène.
  TrtCaptureResidency::Token resident;
  const int device;
  const cudaStream_t stream;
  const CaptureSignature key;
  const std::shared_ptr<SharedActivations> arena;
  std::unique_ptr<nvinfer1::IExecutionContext> context;
  std::vector<cudaStream_t> aux;
  Stage stage = Stage::Prepared;
  bool pending = false;

  State(TrtCaptureResidency::Token token, int device_id, cudaStream_t owner_stream,
        CaptureSignature signature, std::shared_ptr<SharedActivations> activation)
      : resident(std::move(token)),
        device(device_id),
        stream(owner_stream),
        key(std::move(signature)),
        arena(std::move(activation)) {}

  ~State() {
    if (!context) return;  // aucune file créée avant le contexte
    cuda_warn(cudaSetDevice(device), "cudaSetDevice (occurrence TensorRT)");
    // Dernier filet exceptionnel. Sur le chemin normal le slot a détruit son exec APRÈS sa marque de
    // retrait et appelé prove_idle : pas de synchronisation par occurrence. Un drain explicite non
    // prouvé interdit au détenteur de réutiliser le backend ; ce destructeur ne masque pas ce refus.
    if (pending) {
      cudaError_t error = cudaStreamSynchronize(stream);
      if (error != cudaSuccess && !sticky(error) && clear_error() == cudaSuccess)
        error = cudaDeviceSynchronize();
      cuda_warn(error, "fin exceptionnelle d'occurrence TensorRT");
    }
    context.reset();
    for (cudaStream_t auxiliary : aux) cuda_warn(cudaStreamDestroy(auxiliary), "cudaStreamDestroy");
  }

  bool same_arena() const {
    return arena.get() == key.arena && arena->data() == key.memory && arena->generation() == key.generation;
  }

  void arm_aux() {
    // Ce setter ne concerne que le prochain enqueueV3 (TensorRT 11). Jamais sur un rejeu.
    if (!aux.empty()) context->setAuxStreams(aux.data(), static_cast<int>(aux.size()));
  }
};

TrtCapturedCall::TrtCapturedCall(std::unique_ptr<State> state) noexcept : state_(std::move(state)) {}
TrtCapturedCall::TrtCapturedCall(TrtCapturedCall&&) noexcept = default;
TrtCapturedCall::~TrtCapturedCall() = default;

std::expected<void, Refusal> TrtCapturedCall::headroom() {
  constexpr std::size_t kHeadroom = std::size_t{256} << 20;
  std::size_t free = 0, total = 0;
  if (auto ok = cuda_check(cudaMemGetInfo(&free, &total), "cudaMemGetInfo (capsule)"); !ok) return ok;
  if (free < kHeadroom)
    return refuse(RefusalCode::GpuMemoryExhausted, "marge vidéo insuffisante pour une capsule");
  return {};
}

std::expected<TrtCapturedCall, CaptureDenial> TrtCapturedCall::prepare(
    TrtCaptureResidency& residency, nvinfer1::ICudaEngine& engine, int device, cudaStream_t stream,
    const std::shared_ptr<SharedActivations>& arena, const CaptureSignature& signature,
    std::span<const std::string> input_names, std::span<const std::string> output_names) {
  if (!arena || !stream || signature.engine == nullptr || signature.stream != stream ||
      signature.arena != arena.get() || signature.memory != arena->data() ||
      signature.generation != arena->generation() || signature.inputs != input_names.size() ||
      signature.outputs != output_names.size() || input_names.empty() || output_names.empty() ||
      input_names.size() > CaptureSignature::kMaxInputs ||
      output_names.size() > CaptureSignature::kMaxOutputs)
    return deny(CaptureDeny::Fatal, {RefusalCode::GraphInvalid, "identité de préparation TensorRT invalide"});

  const auto required = engine.getDeviceMemorySizeV2();
  if (required < 0 || arena->bytes() < required || (required > 0 && arena->data() == nullptr))
    return deny(CaptureDeny::Fatal, {RefusalCode::GpuMemoryExhausted, "zone de capture non réservée"});

  int current = -1;
  if (auto ok = cuda_check(cudaGetDevice(&current), "appareil capsule TensorRT"); !ok)
    return admission_failure(std::move(ok.error()));
  if (device < 0 || current != device)
    return deny(CaptureDeny::Fatal,
                {RefusalCode::DeviceUnavailable, "appareil de capture TensorRT différent"});

  auto token = residency.try_acquire();
  if (!token)
    return deny(CaptureDeny::Saturated,
                {RefusalCode::GpuMemoryExhausted, "huit contextes capturés résidents"});
  if (auto ok = headroom(); !ok) return admission_failure(std::move(ok.error()));

  auto result = std::make_unique<State>(std::move(*token), device, stream, signature, arena);
  result->context.reset(
      engine.createExecutionContext(nvinfer1::ExecutionContextAllocationStrategy::kUSER_MANAGED));
  if (!result->context)
    return admission_failure({RefusalCode::VendorCallFailed, "création du contexte de capture refusée"});

  auto& context = *result->context;
  // Le profil 0 est affecté à la création. Reposer ses formes OPT déjà résolues par TrtEngine::load;
  // aucun changement de profil/forme ne survient après cette préparation.
  std::size_t at = 0;
  for (const auto& name : input_names) {
    const auto& binding = signature.bindings[at++];
    if (!same_shape(context.getTensorShape(name.c_str()), binding.shape)) {
      nvinfer1::Dims dims{};
      dims.nbDims = 4;
      for (std::size_t d = 0; d < binding.shape.dims.size(); ++d) dims.d[d] = binding.shape.dims[d];
      if (context.getOptimizationProfile() != 0 || !context.setInputShape(name.c_str(), dims) ||
          !same_shape(context.getTensorShape(name.c_str()), binding.shape))
        return admission_failure({RefusalCode::ShapeInvalid, "profil OPT du contexte de capture refusé"});
    }
  }
  for (const auto& name : output_names) {
    const auto& binding = signature.bindings[at++];
    if (!same_shape(context.getTensorShape(name.c_str()), binding.shape))
      return admission_failure(
          {RefusalCode::ShapeInvalid, "sortie du contexte de capture différente du moteur"});
  }

  // Même paramétrage que A : le contexte a la zone externe entière, son besoin majorant est établi
  // par le plan. Le propriétaire de la chaîne place son scratch au-dessus de cette borne.
  context.setDeviceMemoryV2(arena->data(), arena->bytes());
  at = 0;
  const auto bind = [&](const std::string& name) {
    const auto& binding = signature.bindings[at++];
    // NOLINTNEXTLINE(performance-no-int-to-ptr) : le tenseur porte son adresse CUDA en entier
    return context.setTensorAddress(name.c_str(), reinterpret_cast<void*>(binding.address));
  };
  for (const auto& name : input_names)
    if (!bind(name))
      return admission_failure({RefusalCode::ShapeInvalid, "adresse d'entrée de capture refusée"});
  for (const auto& name : output_names)
    if (!bind(name))
      return admission_failure({RefusalCode::ShapeInvalid, "adresse de sortie de capture refusée"});

  if (const int count = engine.getNbAuxStreams(); count > 0) {
    int priority = 0;
    if (auto ok = cuda_check(cudaStreamGetPriority(stream, &priority), "priorité capsule"); !ok)
      return admission_failure(std::move(ok.error()));
    result->aux.reserve(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
      cudaStream_t auxiliary = nullptr;
      if (auto ok = cuda_check(cudaStreamCreateWithPriority(&auxiliary, cudaStreamNonBlocking, priority),
                               "file auxiliaire capsule");
          !ok)
        return admission_failure(std::move(ok.error()));
      result->aux.push_back(auxiliary);
    }
  }
  if (auto ok = headroom(); !ok) return admission_failure(std::move(ok.error()));
  return TrtCapturedCall(std::move(result));
}

const CaptureSignature& TrtCapturedCall::signature() const {
  return state_->key;
}

std::expected<void, Refusal> TrtCapturedCall::warm() {
  if (state_->stage != State::Stage::Prepared || !state_->same_arena())
    return refuse(RefusalCode::GraphInvalid, "occurrence TensorRT non préparée pour sa chauffe");
  state_->arm_aux();
  state_->pending = true;  // même un enqueue refusé peut avoir soumis du travail
  state_->stage = State::Stage::Faulted;
  if (!state_->context->enqueueV3(state_->stream)) {
    if (const auto lost = clear_error(); lost != cudaSuccess)
      return std::unexpected(lost_refusal(lost, "chauffe d'occurrence TensorRT"));
    return refuse(RefusalCode::VendorCallFailed, "chauffe du contexte TensorRT refusée");
  }
  state_->stage = State::Stage::WarmSubmitted;
  return {};
}

void TrtCapturedCall::prove_idle() noexcept {
  state_->pending = false;
}

std::expected<void, Refusal> TrtCapturedCall::arm_capture() {
  if (state_->stage != State::Stage::WarmSubmitted || state_->pending || !state_->same_arena())
    return refuse(RefusalCode::GraphInvalid, "occurrence TensorRT non prête pour la capture");
  state_->arm_aux();
  state_->stage = State::Stage::Armed;
  return {};
}

std::expected<void, Refusal> TrtCapturedCall::capture() {
  if (state_->stage != State::Stage::Armed || !state_->same_arena())
    return refuse(RefusalCode::GraphInvalid, "occurrence TensorRT de capture divergente");
  // La capture n'exécute rien mais un futur exec pourrait utiliser le contexte. Seul le détenteur
  // du graphe peut prouver sa fin après le dernier lancement et la destruction de l'exec.
  state_->pending = true;
  state_->stage = State::Stage::Faulted;
  if (!state_->context->enqueueV3(state_->stream))
    return refuse(RefusalCode::VendorCallFailed, "enqueueV3 d'occurrence TensorRT refusé pendant la capture");
  state_->stage = State::Stage::Captured;
  return {};
}

}  // namespace kirari::gpu::cuda
