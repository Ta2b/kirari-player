// Choice of an export's encoder (encoder_choice.h): the options of each FFmpeg encoder family for a codec and
// a quality, and their order of attempts by render GPU.
#include "export/encoder_choice.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <format>
#include <utility>

namespace kirari::exporter {
namespace {

// --- Families and quantization ---

enum class Family : std::uint8_t { Nvenc, Amf, Qsv, VideoToolbox, Vaapi, MediaFoundation, Vulkan };

constexpr std::size_t index(Quality quality) {
  return static_cast<std::size_t>(quality);
}

// The quantization of each quality, per codec: HEVC and H.264 on the 0 to 51 scale, AV1 on its encoder's
// scale (0 to 63 for NVENC, 0 to 255 for AMF, VA-API and Vulkan).
constexpr std::array<int, kQualityCount> kHevcQp{17, 20, 24};
constexpr std::array<int, kQualityCount> kH264Qp{17, 20, 23};
constexpr std::array<int, kQualityCount> kAv1NvencCq{24, 28, 33};
constexpr std::array<int, kQualityCount> kAv1QIndex{72, 92, 112};

int qp_of(Codec codec, Quality quality) {
  switch (codec) {
    case Codec::H264:
      return kH264Qp[index(quality)];
    case Codec::Av1:
      return kAv1QIndex[index(quality)];
    default:
      return kHevcQp[index(quality)];
  }
}

std::string_view prefix(Codec codec) {
  switch (codec) {
    case Codec::Av1:
      return "av1";
    case Codec::H264:
      return "h264";
    default:
      return "hevc";
  }
}

// --- Options of each family ---

std::vector<EncoderOption> nvenc_rate(Codec codec, Quality quality) {
  constexpr std::array<std::string_view, kQualityCount> kPresets{"p6", "p5", "p4"};
  const int cq = codec == Codec::Av1 ? kAv1NvencCq[index(quality)] : qp_of(codec, quality);
  return {{"preset", std::string(kPresets[index(quality)])},
          {"tune", "hq"},
          {"rc", "vbr"},
          {"cq", std::to_string(cq)},
          {"b", "0"}};
}

EncoderCandidate nvenc(Codec codec, Quality quality) {
  EncoderCandidate c{
      .name = std::format("{}_nvenc", prefix(codec)), .label = "NVENC", .upload = Upload::Cuda};
  c.fallback = nvenc_rate(codec, quality);
  c.options = c.fallback;
  c.options.insert(c.options.end(), {{"spatial-aq", "1"},
                                     {"temporal-aq", "1"},
                                     {"aq-strength", "8"},
                                     {"rc-lookahead", "32"},
                                     {"bf", "3"},
                                     {"b_ref_mode", "middle"}});
  if (quality == Quality::VeryHigh) c.options.push_back({"multipass", "qres"});
  // Ada and later: lookahead at 3 levels, and in HEVC and AV1 the temporal filter (at least 4 B-frames);
  // Blackwell, at very high quality: the UHQ tuning, which sets them itself.
  std::vector<EncoderOption> ada{{"lookahead_level", "3"}};
  if (codec != Codec::H264) ada.insert(ada.end(), {{"bf", "4"}, {"tf_level", "4"}});
  if (codec != Codec::H264 && quality == Quality::VeryHigh) {
    std::vector<EncoderOption> uhq = ada;
    uhq.push_back({"tune", "uhq"});
    c.recent.push_back(std::move(uhq));
  }
  c.recent.push_back(std::move(ada));
  return c;
}

EncoderCandidate amf(Codec codec, Quality quality) {
  const int qp = qp_of(codec, quality);
  EncoderCandidate c{.name = std::format("{}_amf", prefix(codec)), .label = "AMF"};
  c.fallback = {{"rc", "cqp"}, {"qp_i", std::to_string(qp)}, {"qp_p", std::to_string(qp + 2)}};
  c.options = c.fallback;
  c.options.insert(c.options.begin(), {{"usage", "transcoding"}, {"quality", "quality"}});
  return c;
}

EncoderCandidate qsv(Codec codec, Quality quality) {
  constexpr std::array<std::string_view, kQualityCount> kPresets{"veryslow", "slower", "slow"};
  EncoderCandidate c{.name = std::format("{}_qsv", prefix(codec)), .label = "Quick Sync"};
  c.fallback = {{"global_quality", std::to_string(qp_of(codec, quality))}};  // ICQ
  c.options = c.fallback;
  c.options.push_back({"preset", std::string(kPresets[index(quality)])});
  return c;
}

EncoderCandidate videotoolbox(Codec codec, Quality quality) {
  constexpr std::array<int, kQualityCount> kQuality{80, 70, 60};  // out of 100
  constexpr std::array<std::string_view, kQualityCount> kBitrate{"60M", "40M", "25M"};
  constexpr int kQp2Lambda = 118;  // FF_QP2LAMBDA: global_quality / 118 / 100 = quality from 0 to 1
  EncoderCandidate c{.name = std::format("{}_videotoolbox", prefix(codec)), .label = "VideoToolbox"};
  c.options = {{"flags", "+qscale"},
               {"global_quality", std::to_string(kQuality[index(quality)] * kQp2Lambda)},
               {"realtime", "0"}};
  // An Intel Mac without constant quality in HEVC: a high bitrate instead.
  c.fallback = {{"b", std::string(kBitrate[index(quality)])}};
  return c;
}

EncoderCandidate vaapi(Codec codec, Quality quality) {
  EncoderCandidate c{
      .name = std::format("{}_vaapi", prefix(codec)), .label = "VA-API", .upload = Upload::Vaapi};
  // av1_vaapi has no qp option (FFmpeg vaapi_encode_av1.c): its constant quantizer is global_quality, read
  // as a q-index when AV_CODEC_FLAG_QSCALE is off (vaapi_encode.c, rc_quality).
  const char* const qp_key = codec == Codec::Av1 ? "global_quality" : "qp";
  c.fallback = {{"rc_mode", "CQP"}, {qp_key, std::to_string(qp_of(codec, quality))}};
  c.options = c.fallback;
  return c;
}

EncoderCandidate media_foundation(Codec codec, Quality quality) {
  constexpr std::array<int, kQualityCount> kQuality{90, 80, 70};  // AVEncCommonQuality, out of 100
  constexpr std::array<std::string_view, kQualityCount> kBitrate{"60M", "40M", "25M"};
  EncoderCandidate c{.name = std::format("{}_mf", prefix(codec)), .label = "Media Foundation"};
  // mfenc.c sends its quality option to AVEncCommonQuality; global_quality would go to AVEncVideoEncodeQP, a
  // quantizer where 90 is out of scale.
  c.options = {{"hw_encoding", "1"},
               {"rate_control", "quality"},
               {"quality", std::to_string(kQuality[index(quality)])}};
  c.fallback = {
      {"hw_encoding", "1"}, {"rate_control", "pc_vbr"}, {"b", std::string(kBitrate[index(quality)])}};
  return c;
}

EncoderCandidate vulkan(Codec codec, Quality quality) {
  EncoderCandidate c{
      .name = std::format("{}_vulkan", prefix(codec)), .label = "Vulkan Video", .upload = Upload::Vulkan};
  c.fallback = {{"rc_mode", "cqp"}, {"qp", std::to_string(qp_of(codec, quality))}};
  c.options = c.fallback;
  c.options.insert(c.options.end(), {{"tune", "hq"}, {"usage", "transcode"}});
  return c;
}

// --- Order of attempts ---

// The families in order of attempts for a GPU: its own first, then those of any GPU.
std::vector<Family> order_for(GpuVendor vendor, bool render_device) {
  using enum Family;
  switch (vendor) {
    case GpuVendor::Nvidia:
      return {Nvenc, Vaapi, MediaFoundation, Vulkan, Qsv, Amf, VideoToolbox};
    // AMD: Vulkan Video first; on the render device it can read its images without going through the host
    // (export_writer.cpp), which AMF, VA-API and Media Foundation cannot. Only the trial
    // --export-vulkan-frames does it (trial_options.h): by default, it costs the same 4K readback per image
    // as the others. A driver without Vulkan encoding refuses it at opening: AMF takes over.
    case GpuVendor::Amd:
      return {Vulkan, Amf, Vaapi, MediaFoundation, Nvenc, Qsv, VideoToolbox};
    // Intel: Vulkan Video first when it encodes on the render device, for the same path as on AMD; otherwise
    // Quick Sync, whose constant quality (ICQ) is Intel's reference. A driver without Vulkan encoding (or
    // without 10 bits) refuses it at opening: Quick Sync takes over.
    case GpuVendor::Intel:
      if (render_device) return {Vulkan, Qsv, Vaapi, MediaFoundation, Nvenc, Amf, VideoToolbox};
      return {Qsv, Vaapi, MediaFoundation, Vulkan, Nvenc, Amf, VideoToolbox};
    case GpuVendor::Apple:
      return {VideoToolbox, Vulkan};
    case GpuVendor::Other:
      break;
  }
  return {VideoToolbox, Nvenc, Amf, Qsv, Vaapi, MediaFoundation, Vulkan};
}

}  // namespace

// --- Candidates and names ---

GpuVendor vendor_of(std::uint32_t pci_vendor) {
  switch (pci_vendor) {
    case 0x10DE:
      return GpuVendor::Nvidia;
    case 0x1002:
    case 0x1022:
      return GpuVendor::Amd;
    case 0x8086:
      return GpuVendor::Intel;
    case 0x106B:
      return GpuVendor::Apple;
    default:
      return GpuVendor::Other;
  }
}

std::vector<EncoderCandidate> encoder_candidates(Codec codec, Quality quality, GpuVendor vendor,
                                                 bool render_device) {
  if (codec == Codec::Lossless) {
    // FFV1 version 3: split into slices encoded in parallel, each with its checksum.
    EncoderCandidate ffv1{.name = "ffv1", .label = "FFV1"};
    ffv1.options = {{"level", "3"},   {"slices", "24"}, {"slicecrc", "1"},
                    {"context", "1"}, {"g", "1"},       {"threads", "auto"}};
    ffv1.fallback = {{"level", "3"}, {"threads", "auto"}};
    return {std::move(ffv1)};
  }
  std::vector<EncoderCandidate> out;
  for (const Family family : order_for(vendor, render_device)) {
    switch (family) {
      case Family::Nvenc:
        out.push_back(nvenc(codec, quality));
        break;
      case Family::Amf:
        out.push_back(amf(codec, quality));
        break;
      case Family::Qsv:
        if (codec != Codec::Av1) out.push_back(qsv(codec, quality));  // uncertain AV1 ICQ scale
        break;
      case Family::VideoToolbox:
        if (codec != Codec::Av1) out.push_back(videotoolbox(codec, quality));  // no Apple AV1 encoder
        break;
      case Family::Vaapi:
        out.push_back(vaapi(codec, quality));
        break;
      case Family::MediaFoundation:
        out.push_back(media_foundation(codec, quality));
        break;
      case Family::Vulkan:
        out.push_back(vulkan(codec, quality));
        break;
    }
  }
  // Without a hardware encoder, AV1 has a last software resort, SVT-AV1 (royalty-free). Nothing like it in
  // HEVC or H.264: x265 and x264 are GPL, and an OpenH264 we compile does not have Cisco's patent license.
  if (codec == Codec::Av1) {
    constexpr std::array<int, kQualityCount> kSvtCrf{22, 27, 32};
    constexpr std::array<std::string_view, kQualityCount> kSvtPreset{"6", "8", "10"};
    EncoderCandidate svt{.name = "libsvtav1", .label = "SVT-AV1"};
    svt.fallback = {{"crf", std::to_string(kSvtCrf[index(quality)])},
                    {"preset", std::string(kSvtPreset[index(quality)])}};
    svt.options = svt.fallback;
    svt.options.push_back({"svtav1-params", "tune=0:enable-overlays=1"});
    out.push_back(std::move(svt));
  }
  if (codec == Codec::H264) {
    for (EncoderCandidate& c : out) c.ten_bit = false;
  }
  return out;
}

std::string_view label(Codec codec) {
  switch (codec) {
    case Codec::Hevc:
      return "HEVC 10-bit";
    case Codec::Av1:
      return "AV1 10-bit";
    case Codec::H264:
      return "H.264 8-bit";
    case Codec::Lossless:
      return "FFV1 4:2:0 10-bit, lossless codec";
  }
  return "?";
}

std::string_view label(Quality quality) {
  switch (quality) {
    case Quality::VeryHigh:
      return "Very high";
    case Quality::High:
      return "High";
    case Quality::Standard:
      return "Standard";
  }
  return "?";
}

bool sets_quality(std::string_view key) {
  static constexpr std::array<std::string_view, 10> kQualityKeys{
      "cq", "crf", "qp", "qp_i", "qp_p", "global_quality", "quality", "rc", "rate_control", "rc_mode"};
  return std::ranges::find(kQualityKeys, key) != kQualityKeys.end();
}

}  // namespace kirari::exporter
