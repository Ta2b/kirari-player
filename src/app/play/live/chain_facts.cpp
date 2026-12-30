// What the chain's opening says about itself (the "Report a problem" report, the announcement in the log) and
// the decoder's options depending on the backend; the contract is in chain_setup.h.
#include <format>
#include <string>
#include <utility>
#include <vector>

#include "app/play/live/chain_setup.h"
#include "app/play/player/problem_report.h"
#include "app/play/screen/host_facts.h"
#include "core/log.h"
#include "core/utf8_path.h"

namespace kirari::app::play {

// --- Report facts ---

// Graded only when the grade plays: a report of dull colours must not blame a grade that is off.
static const char* output_fact(bool hdr_output, bool graded) {
  if (hdr_output) return "HDR10";
  return graded ? "SDR (graded picture)" : "SDR (no anime grade)";
}

void note_card_facts(const GpuFacts& gpu, const GpuDevice& device) {
  note_report_fact("GPU", gpu_line(gpu));
  if (!device.driver_version.empty()) note_report_fact("Driver", device.driver_version);
}

std::vector<std::pair<std::string, std::string>> playback_facts(const PlaybackFacts& facts) {
  std::string rate = facts.frame_rate > 0.0 ? std::format("{:.3f} fps", facts.frame_rate) : "unknown cadence";
  std::vector<std::pair<std::string, std::string>> out;
  out.emplace_back("Video", std::format("{} · {} · {}x{} · {} · source {}", facts.file, facts.codec,
                                        facts.width, facts.height, rate, facts.transfer));
  out.emplace_back("Screen", facts.screen);
  out.emplace_back("Output", output_fact(facts.hdr_output, facts.graded));
  out.emplace_back("Chain played", facts.chain);
  return out;
}

void note_playback_facts(const media::TrackInfo& video, const ColorInfo& source, const std::string& screen,
                         const PlaySettings& running, const std::string& chain,
                         const std::filesystem::path& file) {
  const bool source_hdr = source.transfer == Transfer::Pq || source.transfer == Transfer::Hlg;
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
      .hdr_output = running.hdr_native,
      .graded = running.grade && !source_hdr,
      .chain = chain};
  for (const auto& [name, value] : playback_facts(facts)) note_report_fact(name, value);
}

void note_running_facts(const PlaySettings& running, const std::string& chain, bool source_hdr) {
  note_preset_facts(running);
  note_report_fact("Output", output_fact(running.hdr_native, running.grade && !source_hdr));
  if (!chain.empty()) note_report_fact("Chain played", chain);
}

void announce_playback(const Player& p, const ColorInfo& source, const PlaySettings& running,
                       const std::string& chain) {
  log_channel("app")->info("{}: {}", core::to_utf8(p.options.file.filename()), chain);
  note_playback_facts(p.video, source, describe_hdr(p.screen.window()), running, chain, p.options.file);
}

// --- Decoder ---

std::vector<media::HwApi> decoder_attempts(std::string_view backend, bool shared_vulkan,
                                           [[maybe_unused]] bool nvidia_gpu) {
  if (backend == "cuda") return {media::HwApi::Cuda, media::HwApi::Software};
  std::vector<media::HwApi> attempts;
#if defined(__APPLE__)
  // The chip's media block: KosmicKrisp does not offer Vulkan Video.
  attempts.push_back(media::HwApi::VideoToolbox);
#endif
  if (shared_vulkan) attempts.push_back(media::HwApi::Vulkan);
#if defined(_WIN32)
  // The GPU's video block through D3D11VA when Vulkan Video does not take the codec: copied to host memory,
  // much lighter than software decoding.
  attempts.push_back(media::HwApi::D3d11va);
#endif
#if defined(__linux__)
  // On an NVIDIA card (the chain sent to Vulkan by the verdict, or no CUDA module), NVDEC copied to host
  // memory plays the part D3D11VA plays under Windows: MPEG-2, VC-1 or MPEG-4 ASP stay off the processor.
  // Without the proprietary driver (NVK), libcuda is missing and the attempt is set aside.
  attempts.push_back(nvidia_gpu ? media::HwApi::Cuda : media::HwApi::Vaapi);
#endif
  attempts.push_back(media::HwApi::Software);
  return attempts;
}

media::DecoderOptions decoder_options(std::string_view backend, const GpuDevice& render,
                                      const media::HwDeviceSource* shared, HeldExtras extras) {
  const bool on_cuda = backend == "cuda";
  return {.attempts = decoder_attempts(backend, shared != nullptr, render.vendor() == GpuVendor::Nvidia),
          .render_device = render.uuid,
          .render_luid = render.luid,
          .devices = shared,
          .download = !on_cuda,
          // Both ingestions read Yuv444p16 and P016 in host memory; CUDA's also reads 4:2:2 (Yuv422p16).
          // Under Vulkan, a 4:2:2 source is reduced to 4:2:0 (media's chain_target): its ingestion has no
          // Yuv422p16.
          .full_host_formats = true,
          .host_422 = on_cuda,
          .direct_surfaces = on_cuda ? held_decoded_frames(extras) : 0};
}

}  // namespace kirari::app::play
