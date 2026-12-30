// The engines of one opening of the chain, for these settings: the backend, SPAN, and the motion estimator
// (RIFE or its motion variant, DistilDRBA), built or read from the cache then loaded, the preparation on
// screen. Playback (player.cpp) and the export (export_run.h) open them the same way, and the gpu stage is
// described from them (upscale()).
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "app/play/engines/backend_library.h"
#include "app/play/engines/gmfss_model.h"
#include "app/play/engines/span_variants.h"
#include "app/play/live/stage_fallback.h"
#include "app/play/player/options.h"
#include "app/play/player/player_engines.h"
#include "app/play/session/osd_line.h"
#include "app/play/settings/settings.h"
#include "chain/plan/anime4k_choice.h"
#include "chain/plan/chain_shape.h"
#include "chain/plan/model_choice.h"
#include "chain/run/live_settings.h"
#include "chain/run/ring_stage.h"
#include "chain/run/upscale_stage.h"
#include "core/clock.h"
#include "core/frame.h"
#include "core/gpu_device.h"
#include "core/ring.h"
#include "core/types.h"
#include "gpu/kernel_ops.h"
#include "kernels/spec/rife.h"
#include "media/hw_api.h"
#include "media/source.h"
#include "onnx/rife_split.h"

namespace kirari::app::play {

// --- Playback facts, for the report ---

// What the "Report a problem" report says about the card: its line and its driver. Before any video too: a
// player opened again after a crash stays on the home screen to send it.
void note_card_facts(const GpuFacts& gpu, const GpuDevice& device);

// What the "Report a problem" report says about the current playback: the video (name, codec, size, frame
// rate, source transfer), the screen, the HDR10 or SDR output, the played chain. The facts are replaced at
// each new video, and placed at the top of the report: the end of the log loses them after a long session.
struct PlaybackFacts {
  std::string file;   // the file name only
  std::string codec;  // "hevc", "h264"
  int width = 0;
  int height = 0;
  double frame_rate = 0;  // 0: unknown
  std::string transfer;   // "SDR", "PQ", "HLG"
  std::string screen;     // describe_hdr: peak, system HDR, refresh rate
  bool hdr_output = false;
  bool graded = false;  // the anime grade plays: on, and the source is SDR
  std::string chain;    // the chain's label: SPAN, RIFE, factor
};
std::vector<std::pair<std::string, std::string>> playback_facts(const PlaybackFacts& facts);
// The facts of the playback that opens, kept for the report.
void note_playback_facts(const media::TrackInfo& video, const ColorInfo& source, const std::string& screen,
                         const PlaySettings& running, const std::string& chain,
                         const std::filesystem::path& file);
// The chain that plays: in the log with the file name, and in the report's facts.
void announce_playback(const Player& p, const ColorInfo& source, const PlaySettings& running,
                       const std::string& chain);
// The facts a setting applied live changes (apply_live): "Preset", "Changed settings", "Output" and, when
// given, "Chain played", so that a report sent after the change does not describe the opening's.
void note_running_facts(const PlaySettings& running, const std::string& chain, bool source_hdr = false);

// --- Decoder ---

// The decoders to try for a backend: NVDEC in CUDA memory for the CUDA backend, then software decoding for
// what NVDEC refuses (10-bit H.264, VP9 profiles 1 and 3…), uploaded by the backend (host_upload.h);
// elsewhere, Vulkan Video on the screen's device when FFmpeg shares it (shared_vulkan: the frames stay on the
// GPU, the Vulkan backend reads them in place), then, under Linux, VA-API (AMD's or Intel's video block) and,
// under Windows, D3D11VA, copied to host memory, then software decoding. On a Mac, VideoToolbox (the chip's
// media block) first, copied to host memory. On an NVIDIA card under Linux, VA-API only exists through a
// third-party driver on top of NVDEC: NVDEC itself is tried instead, copied to host memory (nvidia_gpu).
std::vector<media::HwApi> decoder_attempts(std::string_view backend, bool shared_vulkan,
                                           bool nvidia_gpu = false);

// Decoded frames held at most at the same time: by the source thread, by the gpu stage (RingStage::kMaxFrames
// in flight) and by the backend after ingest. As many NVDEC surfaces returned without a copy
// (DecoderOptions::direct_surfaces). Smooth holds more in flight (smooth_extra_frames), temporal
// stabilization too (temporal_extra_frames).
inline constexpr int kHeldDecodedFrames =
    media::kSourceHeldFrames + static_cast<int>(RingStage::kMaxFrames) + gpu::kMaxIngestHeldFrames;
// What the gpu stage holds in addition: Smooth's frames, the temporal stabilization's window.
struct HeldExtras {
  bool smooth_drawings = false;
  bool temporal_fix = false;
};
constexpr int held_decoded_frames(HeldExtras extras) {
  return kHeldDecodedFrames + static_cast<int>(smooth_extra_frames(extras.smooth_drawings)) +
         static_cast<int>(temporal_extra_frames(extras.temporal_fix));
}
static_assert(held_decoded_frames({.smooth_drawings = true, .temporal_fix = true}) + 1 <=
                  media::kMaxExtraHwFrames,
              "NVDEC: 32 extra surfaces at most, the one frame the decoder still holds included (B15-03)");

// The decoder's options for this backend and this screen: the attempts of decoder_attempts; under CUDA, which
// reads the NVDEC frames in place, direct surfaces; elsewhere, copying the hardware frames to host memory
// (DecoderOptions::download). extras: what the gpu stage holds in addition (held_decoded_frames).
media::DecoderOptions decoder_options(std::string_view backend, const GpuDevice& render,
                                      const media::HwDeviceSource* shared, HeldExtras extras = {});

// --- Engines of one opening ---

// A network loaded in our native CUDA kernels besides SPAN, and what its Vulkan reference builds for the
// verdict (chain_verdict.h): the source model, which the reference derives into the same pieces as the
// loader, at the same size. The loaders note one per network they load under CUDA.
enum class NativeRole : std::uint8_t { TemporalFix, RifeImage, RifeMotion, Drba, Gmfss };
struct NativeNetwork {
  NativeRole role = NativeRole::RifeMotion;
  std::filesystem::path model;     // RIFE's ONNX, DistilDRBA's, TemporalFix's; GMFSS: its pair graph
  std::filesystem::path fusion;    // GMFSS: its fusion graph
  WorkSize size;                   // the frames the network reads
  kernels::RifeGeometry geometry;  // RIFE, DistilDRBA, GMFSS: its padded planes
  bool motion = false;             // RIFE, DistilDRBA: flow and mask (warp after), otherwise the image
  onnx::RifeFusedOutput output = onnx::RifeFusedOutput::Motion;  // RIFE: the fused split's output
  bool half = false;                                             // TemporalFix: the network at half size
};

// Declaration order = reverse destruction order: the engines go before their backend.
struct ChainEngines {
  ChainEngines() = default;
  ChainEngines(ChainEngines&&) noexcept = default;
  // A defaulted assignment would replace backend first, destroying the old backend before its engines and
  // without drain(): there is no assignment.
  ChainEngines& operator=(ChainEngines&&) = delete;
  ChainEngines(const ChainEngines&) = delete;
  ChainEngines& operator=(const ChainEngines&) = delete;
  // The work still enqueued (a last pass of the stopped gpu thread) finishes before the engines, their graphs
  // and their weights go, on every path: playback, export, early exit.
  ~ChainEngines() {
    if (backend) backend->drain();
  }

  BackendLibrary::Instance backend;
  std::string backend_name;  // "cuda", "vulkan"
  // A refused kernel verdict moved the chain from CUDA to Vulkan (chain_verdict.h). With a preset in playback
  // the chain is empty (no backend, no engine): run_chain derives it again for Vulkan's tier, the CUDA tier
  // being too heavy there, before loading anything.
  bool moved_to_vulkan = false;
  std::optional<ModelChoice> model;  // SPAN; nothing: without upscaling, or Anime4K
  // Anime4K in place of SPAN (anime4k_choice.h): the chain returns the work frame as is (factor 1), the
  // screen and the export apply the shaders to it. span_list: the menu's list, which model does not carry
  // then.
  std::optional<render::Anime4kChoice> anime4k;
  std::optional<ModelChoice> span_list;
  std::optional<SpanVariant> span_variant;     // its native variant, built in its place (span_variants.h)
  std::vector<NativeNetwork> native_networks;  // the other networks in native CUDA (NativeNetwork)
  int factor = 1;                              // kSpanFactor with SPAN
  int order_factor = 0;  // the factor that decides the order of the warp and SPAN (0: unknown, in Auto)
  // This opening's shape (ring, warp order) and its measurements: what a setting changed live must find
  // again, otherwise the chain reopens (chain_shape.h).
  OpenedChain opened;
  WorkSize work;            // the engines' input for the playback's video
  std::string source_size;  // "1920x1080", with the decoder's crop
  bool reduced = false;     // work is smaller: span_label names the filter, which changes live
  // RIFE looked up even without interpolation: the menu can turn it on.
  std::optional<ModelChoice> rife_choice;
  std::optional<std::filesystem::path> rife_model;
  std::vector<std::filesystem::path> model_places;  // DistilDRBA's and GMFSS's graph folders
  bool drba_found = false;
  kernels::RifeGeometry geometry;  // RIFE's, of work
  int rife_planes = kernels::kRifeInputChannels;
  bool skip_held = false;               // --skip-held (UpscaleSetup::skip_held)
  bool span_tiles_check = false;        // --span-tiles-check (UpscaleSetup::span_reuse)
  bool one_lane = false;                // without --gmfss-lanes (UpscaleSetup::one_lane)
  bool smooth_drawings = false;         // --smooth-drawings (UpscaleSetup::smooth_drawings)
  std::unique_ptr<gpu::Engine> engine;  // SPAN
  // Temporal stabilization before SPAN (chain_temporal.cpp), at the work size: the window and the encoder of
  // its frames (onnx/onnx_cache.h); null: off or refused.
  std::unique_ptr<gpu::Engine> temporal_fix;
  std::unique_ptr<gpu::Engine> temporal_encoder;
  int temporal_features = 0;  // channels of a features input (onnx::feature_channels)
  std::unique_ptr<gpu::Engine> drba;
  std::unique_ptr<gpu::Engine> rife;  // RIFE image
  std::unique_ptr<gpu::Engine> rife_motion;
  // GMFSS (chain_gmfss.cpp): its two graphs, and the version they are.
  std::unique_ptr<gpu::Engine> gmfss_pair;
  std::unique_ptr<gpu::Engine> gmfss_fusion;
  GmfssUse gmfss_use = GmfssUse::Off;
  GmfssVersion gmfss_version = GmfssVersion::FortunaUnion;
  bool rife_fused = false;        // rife or rife_motion follows the fused split
  bool rife_cuda_direct = false;  // the weights were loaded directly into our CUDA kernels
  bool drba_fused = false;        // drba is fused DistilDRBA (four engines and glue kernels)
  // The fused one tried then refused, the whole network in its place: see OpenedChain.
  std::optional<RefusalCode> rife_fused_refused;
  std::optional<RefusalCode> drba_fused_refused;
  bool drba_motion = false;  // drba returns flow and mask (motion variant, warp after SPAN)
  // The settings the chain really plays: those requested, without the refused stages (stage_fallback.h);
  // stage_notes says what changed.
  PlaySettings played;
  std::vector<StageNote> stage_notes;
  bool fallback_fresh = false;  // an internal fallback refused at this opening, not remembered from before

  // --shot-plan (shot_plan.h): the shot-by-shot Auto; drba_by_shot, DistilDRBA loaded with motion RIFE, one
  // or the other depending on the shot (chain_shot_plan.cpp). DistilDRBA is then not the chain's engine.
  bool shot_plan = false;
  bool drba_by_shot = false;
  bool use_drba() const { return drba != nullptr && !drba_by_shot; }
  bool interpolates() const { return rife || rife_motion || use_drba() || gmfss_use == GmfssUse::Only; }
  HeldExtras held_extras() const {
    return {.smooth_drawings = smooth_drawings && (rife_motion != nullptr || gmfss_use == GmfssUse::Only),
            .temporal_fix = temporal_fix != nullptr};
  }
  // "RIFE ×2 · rife_v4.25 · ", or nothing without interpolation.
  std::string motion_label(const PlaySettings& settings) const;
  std::string motion_text(const PlaySettings& settings) const;  // without the separator
  // "SPAN ×2 · model · vulkan · 1920x1080 → 3840x2160", "Anime4K ×2 · M · mode A · …", or "without upscaling
  // · …".
  std::string span_label(const PlaySettings& settings) const;
  std::string upscaler_text() const;                           // its first half: "SPAN ×2 · model · vulkan"
  std::string sizes_text(const PlaySettings& settings) const;  // its second: "1920x1080 → 3840x2160"
  ChainLines osd_lines(const PlaySettings& settings) const;    // the same, for the statistics

  // The gpu stage for source frames of width × height written into slots. clock nullptr: no pair skipped for
  // lateness (export).
  UpscaleSetup upscale(const PlaySettings& settings, std::shared_ptr<LiveSettings> live,
                       const MasterClock* clock, int width, int height,
                       std::vector<RingSlotDesc> slots) const;
};

// --- Preparing the chain and its stages ---

// The command line's trial options that the chain carries as is (--skip-held, --span-tiles-check…).
void take_trials(ChainEngines& c, const PlayOptions& o);

// The engine's module (CUDA, Vulkan): it goes into the signatures of the remembered refusals.
std::string library_name(const Player& p);

// SPAN or Anime4K, when upscaling runs (span_runs; c.work already set): Anime4K chosen, the menu's list and
// its shaders read on the screen, for playback as for the export; refused, the chain stays without upscaling
// (the work frame, enlarged by the window's filter). True: SPAN is to be loaded (chain_upscaler.cpp).
bool take_upscaler(Player& p, ChainEngines& c, const PlaySettings& settings);

// The video is already HDR (PQ or HLG), according to its track.
bool hdr_source(const media::TrackInfo& video);

// The backend of p.library (another engine if it does not create), then the engines settings request for
// p.video. Nothing: the window closed during a preparation. A refused or cancelled stage (SPAN, TemporalFix,
// interpolation) is remembered in memory and the chain is prepared without it (ChainEngines::played,
// stage_notes). memory nullptr (export, benchmark): a refused stage stays a refusal. A verdict that moves the
// chain to Vulkan, in playback with a preset (after_vulkan_move): an empty chain with moved_to_vulkan, for
// run_chain to derive again. A device lost while the CUDA chain loads is kept (keep_preparation_loss).
// Refusals: backend refused, or stage refused without memory.
std::expected<std::optional<ChainEngines>, Refusal> prepare_chain(Player& p, const PlaySettings& settings,
                                                                  StageMemory* memory);

// GMFSS (chain_gmfss.cpp): gmfss_wanted says whether it is requested; load_gmfss loads its two engines at
// c.work, before RIFE. Nothing if the user closes the window; a refusal (engine without GMFSS, missing
// graphs, build) leaves RIFE, the reason in the log, remembered for the session in inner.
GmfssUse gmfss_wanted(const PlaySettings& settings);
// GMFSS's two graphs fixed to the padded planes g of size, derived in dir (static_gmfss), and the network the
// verdict judges for them: the source models, since a derivative's date changes at each opening
// (purge_sized_derivatives) and would replay the verdict every time.
struct FixedGmfss {
  GmfssModels graphs;
  NativeNetwork judged;
};
std::expected<FixedGmfss, Refusal> fixed_gmfss(const GmfssModels& models, WorkSize size,
                                               const kernels::RifeGeometry& g,
                                               const std::filesystem::path& dir);
std::expected<bool, StageFailure> load_gmfss(Player& p, const gpu::BackendInit& init, ChainEngines& c,
                                             const PlaySettings& settings, InnerFallbacks& inner,
                                             const std::string& library);
// The whole interpolation: GMFSS alone first (RIFE only loads if it is refused), otherwise RIFE. False: the
// window closed.
std::expected<bool, StageFailure> load_motion(Player& p, const gpu::BackendInit& init, ChainEngines& c,
                                              const PlaySettings& settings, InnerFallbacks& inner,
                                              const std::string& library);

// The shot-by-shot Auto (chain_shot_plan.cpp, --shot-plan). drba_for_shots: is DistilDRBA to be loaded in
// addition to RIFE (RIFE chosen, DistilDRBA found, warp after SPAN so that both are in the motion variant)?
// settle_shot_plan, after loading: the two engines go together, or DistilDRBA is returned and RIFE plays
// alone (the reason in the log).
bool drba_for_shots(const ChainEngines& c, const PlaySettings& settings);
void settle_shot_plan(ChainEngines& c);

// Temporal stabilization (chain_temporal.cpp): the model of settings.temporal_fix at c.work in
// c.temporal_fix, under CUDA or Vulkan. Nothing if the user closes the window; a refusal (other engine,
// missing model, build) leaves playback without it, the reason in the log, remembered for the session in
// inner.
std::vector<std::filesystem::path> temporal_fix_dirs(const PlayerPaths& paths);
std::expected<bool, StageFailure> load_temporal_fix(Player& p, const gpu::BackendInit& init, ChainEngines& c,
                                                    const PlaySettings& settings, InnerFallbacks& inner,
                                                    const std::string& library);

// RIFE (chain_rife.cpp): the geometry, then the fused one, the motion variant or image RIFE, at
// the precision level of settings. False: the window closed during a build; a stage refusal returns it.
std::expected<bool, StageFailure> load_rife(Player& p, const gpu::BackendInit& init, ChainEngines& c,
                                            const PlaySettings& settings, InnerFallbacks& inner,
                                            const std::string& library);

}  // namespace kirari::app::play
