#include "native.h"

#include <algorithm>
#include <array>
#include <span>
#include <stdexcept>
#include <vector>

#include <spdlog/sinks/stdout_sinks.h>
extern "C" {
#include <libavutil/hwcontext_vulkan.h>
}

#include "core/log.h"
#include "gpu/vulkan/compute/kernel_runner.h"
#include "gpu/vulkan/compute/recording.h"
#include "media/demuxer.h"
#include "media/frame_data.h"
#include "media/hw_device.h"
#include "media/video_decoder.h"

namespace kirari::bake::ingress {
namespace {
namespace vk = gpu::vk;
using namespace media;
constexpr DeviceUuid kDevice{0x73, 0x4b, 0x8f, 0x77, 0x02, 0x47, 0xbd, 0x1e,
                             0x82, 0xeb, 0x5a, 0x94, 0xbb, 0x03, 0x1e, 0x31};

template <class T>
T checked(std::expected<T, Refusal> value) {
  if (!value) throw std::runtime_error(value.error().detail);
  return std::move(*value);
}

void checked(vk::Done value) {
  if (!value) throw std::runtime_error(value.error().detail);
}

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

struct Source final : HwDeviceSource {
  explicit Source(AVBufferRef* device) : ref(device) {}
  AVBufferRef* device(HwApi api) const override {
    return api == HwApi::Vulkan ? av_buffer_ref(ref) : nullptr;
  }
  AVBufferRef* ref;
};

struct Access {
  const FrameData& frame;
  const VulkanImageAccess state = checked(frame.begin_vulkan_access());
  bool submitted = false;
  ~Access() { frame.end_vulkan_access({VK_IMAGE_LAYOUT_GENERAL, state.state.queue_family}, submitted); }
};

vk::ColorSpec rgb_color(const ColorInfo& color) {
  vk::ColorSpec spec;
  switch (color.matrix) {
    case ColorMatrix::Bt601:
      spec.matrix = kernels::Matrix::Bt601;
      break;
    case ColorMatrix::Bt709:
      spec.matrix = kernels::Matrix::Bt709;
      break;
    case ColorMatrix::Bt2020Ncl:
      spec.matrix = kernels::Matrix::Bt2020Ncl;
      break;
    case ColorMatrix::Rgb:
      throw std::runtime_error("matrice RGB sur une surface YUV");
  }
  spec.range = color.range == ColorRange::Full ? kernels::Range::Full : kernels::Range::Limited;
  spec.siting = color.siting == ChromaSiting::Center    ? kernels::Siting::Center
                : color.siting == ChromaSiting::TopLeft ? kernels::Siting::TopLeft
                                                        : kernels::Siting::Left;
  return spec;
}

Point exported(const vk::TimelineSemaphore& semaphore, std::uint64_t value) {
  return {reinterpret_cast<std::uintptr_t>(semaphore.handle()), value};
}
}  // namespace

struct Native::State {
  Profile profile = kNv12;
  BufferPtr hardware;
  AVHWDeviceContext* av = nullptr;
  GpuDevice render;  // Les callbacks de VkContext l'empruntent.
  std::unique_ptr<vk::VkContext> context;
  std::unique_ptr<vk::MemoryAllocator> memory;
  std::unique_ptr<vk::PipelineCache> pipelines;
  std::vector<DecodedFrame> frames;
  std::array<std::shared_ptr<const FrameData>, kFrames> retained;
  std::array<std::optional<vk::TimelineSemaphore>, kFrames> copied;
  std::array<std::optional<vk::TimelineSemaphore>, kFrames> inferred;
  std::array<std::uint64_t, kFrames> copy_value{};
  std::array<std::unique_ptr<vk::Recording>, kFrames> recordings;

  void bind();
  void decode(const std::filesystem::path& clip, const HwDeviceSource& source, std::size_t frame_count);
  void validate(const DecodedFrame& frame) const;
  Ingress submit_frame(int slot, const DecodedFrame& frame, BufferRange target, bool rgb);
#if !FF_API_VULKAN_SYNC_QUEUES
#error La version FFmpeg doit fournir les verrous des files Vulkan pour cet essai
#endif
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
  static void lock(void* user, std::uint32_t family, std::uint32_t index) {
    auto* av = static_cast<AVHWDeviceContext*>(user);
    static_cast<AVVulkanDeviceContext*>(av->hwctx)->lock_queue(av, family, index);
  }
  static void unlock(void* user, std::uint32_t family, std::uint32_t index) {
    auto* av = static_cast<AVHWDeviceContext*>(user);
    static_cast<AVVulkanDeviceContext*>(av->hwctx)->unlock_queue(av, family, index);
  }
  static bool can_lock(const AVVulkanDeviceContext& av) { return av.lock_queue && av.unlock_queue; }
#pragma GCC diagnostic pop
};

Native::Native(const std::filesystem::path& clip) : state_(std::make_unique<State>()) {
  install_module_log_sinks({std::make_shared<spdlog::sinks::stderr_sink_mt>()}, spdlog::level::info);
  DecoderOptions options{.attempts = {HwApi::Vulkan}, .render_device = kDevice};
  auto& s = *state_;
  s.hardware = checked(open_hw_device(AV_CODEC_ID_H264, HwApi::Vulkan, options)).device;
  s.av = reinterpret_cast<AVHWDeviceContext*>(s.hardware->data);
  auto& ff = *static_cast<AVVulkanDeviceContext*>(s.av->hwctx);
  require(ff.act_dev && ff.get_proc_addr && State::can_lock(ff),
          "périphérique ou verrou FFmpeg indisponible");

  auto& render = s.render.vulkan.emplace();
  render.instance = ff.inst;
  render.physical_device = ff.phys_dev;
  render.device = ff.act_dev;
  render.get_instance_proc_addr = reinterpret_cast<VoidFunction>(ff.get_proc_addr);
  render.api_version = VK_API_VERSION_1_3;  // Minimum de l'AVVulkanDeviceContext utilisé.
  render.queue_context = s.av;
  render.lock_queue = State::lock;
  render.unlock_queue = State::unlock;
  bool have_compute = false;
  for (int i = 0; i < ff.nb_qf; ++i) {
    const auto& q = ff.qf[i];
    require(q.idx >= 0 && q.num > 0, "famille FFmpeg non exploitable");
    const auto family = static_cast<std::uint32_t>(q.idx);
    render.families.push_back({family, static_cast<std::uint32_t>(q.num), q.flags, q.video_caps});
    if (!have_compute && (q.flags & VK_QUEUE_COMPUTE_BIT)) {
      render.compute = {family, 0};
      have_compute = true;
    }
  }
  require(have_compute, "pas de file de calcul utilisable sur le périphérique FFmpeg");

  render.enabled_features = &ff.device_features;
  for (int i = 0; i < ff.nb_enabled_dev_extensions; ++i)
    render.device_extensions.emplace_back(ff.enabled_dev_extensions[i]);
  const Source source(s.hardware.get());
  s.bind();
  s.decode(clip, source, kFrames);
}

Native::Native(const std::filesystem::path& clip, const GpuDevice& renderer, const HwDeviceSource& source,
               Profile profile, std::size_t frame_count)
    : Native(renderer, source) {
  state_->profile = profile;
  state_->decode(clip, source, frame_count);
}

Native::Native(const GpuDevice& renderer, const HwDeviceSource& source) : state_(std::make_unique<State>()) {
  auto& s = *state_;
  s.hardware.reset(source.device(HwApi::Vulkan));
  require(s.hardware && renderer.vulkan && renderer.uuid == kDevice,
          "rendu Vulkan RTX 4070 Ti partagé avec FFmpeg attendu");
  s.av = reinterpret_cast<AVHWDeviceContext*>(s.hardware->data);
  s.render = renderer;
  s.bind();
}

void Native::State::bind() {
  require(av && av->type == AV_HWDEVICE_TYPE_VULKAN, "AVHWDeviceContext Vulkan requis");
  auto& ff = *static_cast<AVVulkanDeviceContext*>(av->hwctx);
  const auto& vk_render = *render.vulkan;
  require(vk_render.device == ff.act_dev && vk_render.instance == ff.inst &&
              vk_render.physical_device == ff.phys_dev && vk_render.get_instance_proc_addr &&
              vk_render.enabled_features,
          "FFmpeg et le rendu ne partagent pas le même VkDevice et ses fonctionnalités");
  require(can_lock(ff) && ((vk_render.lock_queue == nullptr) == (vk_render.unlock_queue == nullptr)),
          "verrous de file Vulkan incomplets");
  const bool decode_uses_compute_queue = std::ranges::any_of(
      std::span(ff.qf, static_cast<std::size_t>(ff.nb_qf)), [&](const AVVulkanDeviceQueueFamily& family) {
        return family.idx == static_cast<int>(vk_render.compute.family) &&
               static_cast<int>(vk_render.compute.index) < family.num;
      });
  require(!decode_uses_compute_queue || vk_render.lock_queue,
          "la file utilisée par FFmpeg et le rendu exige un verrou commun");
  vk::AdoptedDevice adopted;
  adopted.get_instance_proc_addr =
      reinterpret_cast<PFN_vkGetInstanceProcAddr>(vk_render.get_instance_proc_addr);
  adopted.instance = ff.inst;
  adopted.physical_device = ff.phys_dev;
  adopted.device = ff.act_dev;
  adopted.api_version = vk_render.api_version;
  adopted.queue_family = vk_render.compute.family;
  adopted.queue_index = vk_render.compute.index;
  adopted.features = static_cast<const VkPhysicalDeviceFeatures2*>(vk_render.enabled_features);
  adopted.extensions = vk_render.device_extensions;
  if (vk_render.lock_queue) {
    adopted.lock_queue = [this] {
      const auto& v = *render.vulkan;
      v.lock_queue(v.queue_context, v.compute.family, v.compute.index);
    };
    adopted.unlock_queue = [this] {
      const auto& v = *render.vulkan;
      v.unlock_queue(v.queue_context, v.compute.family, v.compute.index);
    };
  }
  context = checked(vk::VkContext::adopt(std::move(adopted)));
  require(context->caps().uuid == kDevice && context->caps().enabled.timeline_semaphore,
          "UUID ou timeline du périphérique partagé incorrect");
  render.uuid = context->caps().uuid;
  render.pci_vendor = context->caps().vendor_id;
  render.pci_device = context->caps().device_id;
  render.name = context->caps().device_name;
  memory = checked(vk::MemoryAllocator::create(*context));
  for (int i = 0; i < kFrames; ++i) {
    copied[i] = checked(vk::TimelineSemaphore::create(*context));
    inferred[i] = checked(vk::TimelineSemaphore::create(*context));
  }
}

void Native::State::validate(const DecodedFrame& frame) const {
  require(frame.data && !frame.corrupt && frame.data->memory() == FrameMemory::Vulkan &&
              frame.data->plane_count() == 1 &&
              (frame.format == PixelFormat::Nv12 || frame.format == PixelFormat::P010),
          "image décodée NV12/P010 Vulkan multiplan attendue");
  const auto* av_frame = av_frame_of(*frame.data);
  require(av_frame && av_frame->format == AV_PIX_FMT_VULKAN && av_frame->hw_frames_ctx,
          "l'AVFrame n'est pas une surface vidéo Vulkan");
  const auto* frame_context = reinterpret_cast<AVHWFramesContext*>(av_frame->hw_frames_ctx->data);
  require(frame_context && frame_context->device_ctx == av,
          "le décodeur ne travaille pas sur le VkDevice partagé");
}

void Native::State::decode(const std::filesystem::path& clip, const HwDeviceSource& source,
                           std::size_t frame_count) {
  require(frame_count >= kFrames, "deux images source au minimum sont attendues");
  const auto codec = profile.p010 ? AV_CODEC_ID_HEVC : AV_CODEC_ID_H264;
  checked(vulkan_decode_queue(*hardware, codec));
  const DecoderOptions options{.attempts = {HwApi::Vulkan}, .render_device = kDevice, .devices = &source};
  auto demux = checked(Demuxer::open(clip));
  require(demux.tracks().size() == 1, "une unique piste de fixture est attendue");
  auto decoder = checked(VideoDecoder::open(demux.tracks().front(), options));
  while (frames.size() < frame_count && !decoder.drained()) {
    auto frame = checked(decoder.receive());
    if (frame) {
      require(decoder.api() == HwApi::Vulkan && frame->width == profile.width &&
                  frame->height == profile.height &&
                  frame->format == (profile.p010 ? PixelFormat::P010 : PixelFormat::Nv12),
              "image vidéo Vulkan de format ou de taille inattendue");
      validate(*frame);
      if (profile.p010) {
        const auto& color = frame->color;
        require(color.matrix == ColorMatrix::Bt2020Ncl && color.range == ColorRange::Limited &&
                    color.primaries == Primaries::Bt2020 && color.transfer == Transfer::Pq,
                "les métadonnées HEVC Main10 BT.2020/PQ attendues ne sont pas présentes");
      }
      frames.push_back(std::move(*frame));
    } else if (!decoder.drained()) {
      auto packet = checked(demux.read());
      if (packet)
        checked(decoder.send(*packet));
      else
        checked(decoder.send_end());
    }
  }
  require(frames.size() == frame_count, "nombre d'images décodées inattendu");
  if (frame_count == kFrames)
    require(frames[0].pts_us == 0 && frames[1].pts_us == 200'000,
            "PTS des deux images de contrôle inattendus");
}

Native::~Native() = default;
const GpuDevice& Native::device() const {
  return state_->render;
}

Ingress Native::copy(int index, std::uintptr_t buffer, std::size_t offset, std::size_t capacity) {
  require(index >= 0 && static_cast<std::size_t>(index) < state_->frames.size(),
          "aucune image décodée à cet indice");
  return state_->submit_frame(index, state_->frames[index], {buffer, offset, capacity}, false);
}

RgbIngress Native::ingest_rgb(int slot, BufferRange target) {
  require(slot >= 0, "indice d'image décodée invalide");
  return ingest_rgb(slot, static_cast<std::size_t>(slot), target);
}

RgbIngress Native::ingest_rgb(int slot, std::size_t frame, BufferRange target) {
  require(frame < state_->frames.size(), "aucune image décodée à cet indice");
  return ingest_rgb(slot, state_->frames[frame], target);
}

RgbIngress Native::ingest_rgb(int slot, const DecodedFrame& frame, BufferRange target) {
  const auto ingress = state_->submit_frame(slot, frame, target, true);
  return {ingress.copied,        ingress.inferred,       ingress.pts_us,
          ingress.decoded_value, ingress.returned_value, frame.color};
}

Ingress Native::State::submit_frame(int index, const DecodedFrame& frame, BufferRange target, bool rgb) {
  require(index >= 0 && index < kFrames && !recordings[index] && target.buffer && target.offset % 4 == 0,
          "vue GPU ou indice de soumission invalide");
  validate(frame);
  require(frame.width > 0 && frame.width <= 16384 && frame.height > 0 && frame.height <= 16384 &&
              frame.width % 2 == 0 && frame.height % 2 == 0,
          "dimensions YUV 4:2:0 invalides");
  const Profile profile{frame.width, frame.height, frame.format == PixelFormat::P010};
  const auto format =
      profile.p010 ? VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16 : VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
  const auto kernel_format = profile.p010 ? kernels::Format::P010 : kernels::Format::Nv12;
  const auto width = static_cast<std::uint32_t>(profile.width),
             height = static_cast<std::uint32_t>(profile.height);
  const auto sample_bytes = static_cast<std::uint32_t>(profile.code_bytes());
  const vk::PlaneLayout raw_uv{static_cast<std::uint32_t>(profile.chroma_offset()), width * sample_bytes};
  const auto layout =
      rgb ? checked(vk::tight_layout(kernel_format, width, height))
          : vk::YuvLayout{
                {0, width * sample_bytes}, raw_uv, raw_uv, static_cast<std::uint32_t>(profile.bytes())};
  const auto rgb_bytes = vk::tensor_bytes(width, height, 3, vk::Precision::F16);
  require(target.bytes >= (rgb ? rgb_bytes : layout.bytes), "capacité de vue GPU insuffisante");
  vk::BufferView destination{reinterpret_cast<VkBuffer>(target.buffer), target.offset,
                             rgb ? rgb_bytes : layout.bytes};
  auto recorder = checked(vk::Recorder::begin(*context, *memory));
  const auto yuv = rgb ? checked(recorder.scratch(layout.bytes)) : destination;
  const auto image = reinterpret_cast<VkImage>(frame.data->native_plane(0));
  Access lock{*frame.data};
  const auto& a = lock.state;
  const auto family = context->queue_family();
  require(image && a.semaphore && a.wait_value > 0 && a.signal_value > a.wait_value &&
              a.state.layout != VK_IMAGE_LAYOUT_UNDEFINED &&
              (a.state.queue_family == family || a.state.queue_family == VK_QUEUE_FAMILY_IGNORED) &&
              (a.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) && a.format == format,
          "surface décodée incompatible avec la copie des plans sur la file de calcul");
  checked(recorder.commands(
      [&](VkCommandBuffer cmd) {
        const VkImageMemoryBarrier barrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
            .oldLayout = static_cast<VkImageLayout>(a.state.layout),
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image,
            .subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .levelCount = 1, .layerCount = 1}};
        const std::array<VkBufferImageCopy, 2> regions{{
            {.bufferOffset = yuv.offset + layout.luma.offset,
             .bufferRowLength = layout.luma.pitch / sample_bytes,
             .imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_PLANE_0_BIT, .layerCount = 1},
             .imageExtent = {width, height, 1}},
            {.bufferOffset = yuv.offset + layout.cb.offset,
             .bufferRowLength = layout.cb.pitch / (2 * sample_bytes),
             .imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_PLANE_1_BIT, .layerCount = 1},
             .imageExtent = {width / 2, height / 2, 1}},
        }};
        const auto& fn = context->fn();
        fn.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                                nullptr, 0, nullptr, 1, &barrier);
        fn.vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_GENERAL, yuv.buffer, regions.size(),
                                  regions.data());
      },
      std::span(&yuv, 1), true));
  if (rgb) {
    if (!pipelines) pipelines = checked(vk::PipelineCache::create(*context));
    const vk::YuvView source{
        .buffer = yuv, .format = kernel_format, .width = width, .height = height, .layout = layout};
    const vk::TensorView result{.buffer = destination,
                                .width = width,
                                .height = height,
                                .planes = 3,
                                .precision = vk::Precision::F16};
    const auto color = rgb_color(frame.color);
    vk::KernelRunner kernels(*context, *pipelines);
    checked(kernels.ingest(recorder, source, color, result));
  }
  retained[index] = frame.data;
  recordings[index] = checked(recorder.finish());
  const auto sem = reinterpret_cast<VkSemaphore>(a.semaphore);
  const vk::TimelinePoint wait{sem, a.wait_value};
  const auto value = copy_value[index] + 1;
  const std::array signals{vk::TimelinePoint{sem, a.signal_value},
                           copied[index]->at(value)};
  checked(context->submit(*recordings[index], std::span(&wait, 1), signals));
  lock.submitted = true;
  copy_value[index] = value;
  return {exported(*copied[index], value), exported(*inferred[index], value), frame.pts_us, a.wait_value,
          a.signal_value};
}

bool Native::drain() {
  return state_->context->settle();
}

void Native::recycle(int slot) {
  require(slot >= 0 && slot < kFrames && state_->recordings[slot], "slot d'entrée à recycler absent");
  checked(state_->context->wait_on_host(state_->copied[slot]->at(state_->copy_value[slot])));
  state_->recordings[slot].reset();
  state_->retained[slot].reset();
}

}  // namespace kirari::bake::ingress
