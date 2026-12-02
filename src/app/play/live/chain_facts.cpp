// Ce que l'ouverture de la chaîne dit d'elle (le rapport « Signaler un problème », l'annonce au journal) et
// les options du décodeur selon le backend ; le contrat est dans chain_setup.h.
#include <format>
#include <string>
#include <utility>
#include <vector>

#include "app/play/live/chain_setup.h"
#include "app/play/player/problem_report.h"
#include "app/play/screen/host_facts.h"
#include "core/log.h"
#include "prepare/utf8.h"

namespace kirari::app::play {

// --- Faits du rapport ---

std::vector<std::pair<std::string, std::string>> playback_facts(const PlaybackFacts& facts) {
  std::string rate =
      facts.frame_rate > 0.0 ? std::format("{:.3f} i/s", facts.frame_rate) : "cadence inconnue";
  std::vector<std::pair<std::string, std::string>> out;
  out.emplace_back("Vidéo", std::format("{} · {} · {}x{} · {} · source {}", facts.file, facts.codec,
                                        facts.width, facts.height, rate, facts.transfer));
  out.emplace_back("Écran", facts.screen);
  out.emplace_back("Sortie", facts.hdr_output ? "HDR10" : "SDR (image gradée)");
  out.emplace_back("Chaîne jouée", facts.chain);
  return out;
}

void note_playback_facts(const media::TrackInfo& video, const ColorInfo& source, const std::string& screen,
                         bool hdr_output, const std::string& chain, const std::filesystem::path& file) {
  const PlaybackFacts facts{
      .file = core::to_utf8(file.filename()),
      .codec = video.codec,
      .width = video.width,
      .height = video.height,
      .frame_rate = video.frame_rate.den > 0 ? static_cast<double>(video.frame_rate.num) /
                                                   static_cast<double>(video.frame_rate.den)
                                             : 0.0,
      .transfer = source.transfer == Transfer::Pq ? "PQ" : (source.transfer == Transfer::Hlg ? "HLG" : "SDR"),
      .screen = screen,
      .hdr_output = hdr_output,
      .chain = chain};
  for (const auto& [name, value] : playback_facts(facts)) note_report_fact(name, value);
}

void announce_playback(const Player& p, const ColorInfo& source, bool hdr_output, const std::string& chain) {
  log_channel("app")->info("{} : {}", prepare::utf8_path(p.options.file.filename()), chain);
  note_playback_facts(p.video, source, describe_hdr(p.screen.window()), hdr_output, chain, p.options.file);
}

// --- Décodeur ---

std::vector<media::HwApi> decoder_attempts(std::string_view backend, bool shared_vulkan,
                                           [[maybe_unused]] bool nvidia_gpu) {
  if (backend == "tensorrt") return {media::HwApi::Cuda, media::HwApi::Software};
  std::vector<media::HwApi> attempts;
#if defined(__APPLE__)
  // Le bloc média de la puce : MoltenVK n'offre pas Vulkan Video.
  attempts.push_back(media::HwApi::VideoToolbox);
#endif
  if (shared_vulkan) attempts.push_back(media::HwApi::Vulkan);
#if defined(_WIN32)
  // Le bloc vidéo du GPU par D3D11VA quand Vulkan Video ne prend pas le codec : copié en mémoire
  // hôte, bien plus léger que le décodage logiciel.
  attempts.push_back(media::HwApi::D3d11va);
#endif
#if defined(__linux__)
  if (!nvidia_gpu) attempts.push_back(media::HwApi::Vaapi);
#endif
  attempts.push_back(media::HwApi::Software);
  return attempts;
}

media::DecoderOptions decoder_options(std::string_view backend, const GpuDevice& render,
                                      const media::HwDeviceSource* shared, HeldExtras extras) {
  const bool tensorrt = backend == "tensorrt";
  return {.attempts = decoder_attempts(backend, shared != nullptr, render.vendor() == GpuVendor::Nvidia),
          .render_device = render.uuid,
          .render_luid = render.luid,
          .devices = shared,
          .download = !tensorrt,
          // Les deux ingestions lisent Yuv444p16 et P016 en mémoire hôte ; celle de TensorRT lit aussi le
          // 4:2:2 (Yuv422p16) : la chroma d'une source logicielle n'est jamais réduite (B01-03).
          .full_host_formats = true,
          .host_422 = tensorrt,
          .direct_surfaces = tensorrt ? held_decoded_frames(extras) : 0};
}

}  // namespace kirari::app::play
