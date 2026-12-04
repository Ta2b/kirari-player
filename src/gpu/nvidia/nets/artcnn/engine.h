// ArtCNN natif (nets/artcnn/net.h) vu comme gpu::Engine : le backend TensorRT le charge à la place d'un
// moteur TensorRT quand le lecteur lui passe la copie « .artcnn » de l'ONNX (prepare/artcnn_native.h). Pas
// de trtexec : « construire » lit le graphe et la taille, « charger » envoie les poids et juge la sortie de
// la carte contre le calcul du processeur ; tout refus fait reprendre la chaîne sur TensorRT FP16. Les
// activations vivent dans la zone de la voie (SharedActivations), comme celles d'un moteur TensorRT.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "gpu/backend.h"
#include "gpu/nvidia/nets/artcnn/net.h"

namespace kirari::gpu::cuda {

class SharedActivations;

// La clé d'un Artifact de ce moteur : « artcnn-native:<CRC-32 du fichier>:<hauteur>x<largeur> ».
std::string artcnn_artifact_key(std::uint32_t crc, int height, int width);
// Hauteur, largeur et CRC d'une telle clé ; rien pour la clé d'un autre moteur.
std::optional<Shape> artcnn_artifact_shape(std::string_view key);
std::optional<std::uint32_t> artcnn_artifact_crc(std::string_view key);
// L'extension de la copie : prepare::kArtcnnNativeExtension.
bool is_artcnn_native(const std::filesystem::path& path);
// Le fichier entier. Refus FileUnreadable.
std::expected<std::vector<std::byte>, Refusal> read_artcnn(const std::filesystem::path& path);

// Sous ce PSNR (crête 1) contre le calcul f32 du processeur, refus au chargement. Activations et poids en
// FP16, sommes en f32 : bien au-dessus attendus ; des noyaux faux sur une architecture tombent bien plus bas.
// Le même seuil que le SPAN FP16 natif (verdict/span_fp8_check.h).
inline constexpr double kArtcnnCheckDb = 50.0;

class ArtcnnEngine final : public Engine {
 public:
  // Lit le fichier, vérifie qu'il est celui de la clé (crc), envoie les poids, prend sa zone dans shared et
  // juge une image d'essai. Refus : fichier ou graphe illisible, fichier réécrit depuis la construction
  // (GraphInvalid), mémoire, erreur CUDA, sortie qui s'écarte du processeur (VendorCallFailed).
  static std::expected<std::unique_ptr<ArtcnnEngine>, Refusal> load(
      const std::filesystem::path& path, std::uint32_t crc, int height, int width,
      const std::shared_ptr<SharedActivations>& shared);

  std::span<const std::string> input_names() const override { return inputs_; }
  std::span<const std::string> output_names() const override { return outputs_; }
  Shape input_shape() const { return input_; }
  int channels() const { return channels_; }
  // Le PSNR de l'essai au chargement.
  double check_db() const { return check_db_; }

  // Lance le réseau sur stream ; arena : la zone de la voie de stream.
  std::expected<void, Refusal> enqueue(cudaStream_t stream, const std::shared_ptr<SharedActivations>& arena,
                                       std::span<const Tensor> inputs, std::span<const Tensor> outputs);

 private:
  ArtcnnEngine() = default;
  std::unique_ptr<ArtcnnNet> net_;
  std::vector<std::string> inputs_, outputs_;
  Shape input_, output_;
  int channels_ = 0;
  double check_db_ = 0.0;
};

}  // namespace kirari::gpu::cuda
