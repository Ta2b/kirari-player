// Écriture d'un export (export_writer.h) : le thread qui encode les images confiées, comble la cadence
// fixe et passe les paquets au mux.
#include "export/export_writer.h"

#include <algorithm>
#include <format>
#include <limits>
#include <utility>

extern "C" {
#include <libavutil/common.h>
#include <libavutil/mathematics.h>
}

#include "core/log.h"
#include "core/thread.h"
#include "core/utf8_path.h"
#include "export/av_handles.h"
#include "export/muxer.h"
#include "export/video_encoder.h"

namespace kirari::exporter {

// --- Cadence fixe ---

std::int64_t repeats_between(std::int64_t previous_us, std::int64_t next_us, int fps_num, int fps_den) {
  if (fps_num <= 0 || fps_den <= 0 || next_us <= previous_us || previous_us == kNoPts) return 0;
  const std::int64_t gap = av_sat_sub64(next_us, previous_us);
  if (gap == std::numeric_limits<std::int64_t>::max()) return 0;
  const std::int64_t periods = av_rescale(gap, fps_num, 1'000'000LL * fps_den);
  return periods > 1 && periods <= kMaxRepeatRun + 1 ? periods - 1 : 0;
}

// --- État du thread et images ---

struct ExportWriter::State {
  Muxer muxer;
  std::unique_ptr<FrameEncoder> encoder;
  AvColor color;
  int width = 0;
  int height = 0;
  int fps_num = 0;
  int fps_den = 1;
  bool constant_rate = true;
  std::int64_t last_pts = 0;
  bool any = false;  // une image déjà encodée : last_pts vaut
  // Images reçues à un instant déjà passé, décalées juste après le précédent : un doublon d'instant
  // en amont (cadence), dit au journal plutôt que caché.
  std::int64_t shifted = 0;
  FramePtr last;  // cadence fixe : la dernière image encodée, à répéter
};

namespace {

// La mémoire d'une Picture vue par FFmpeg : release appelé quand la dernière référence part.
void release_picture(void* opaque, std::uint8_t* /*data*/) {
  auto* release = static_cast<std::function<void()>*>(opaque);
  if (*release) (*release)();
  delete release;  // NOLINT(cppcoreguidelines-owning-memory) : rendu par av_buffer_create
}

// L'image FFmpeg lit la mémoire de la Picture, hôte ou CUDA ; release part avec sa dernière
// référence. Un refus rend la Picture (release) : l'image reste vide.
std::expected<void, Refusal> bind_picture(AVFrame& frame, Picture& picture, const ExportWriter::State& s) {
  frame.format = pixel_format(s.encoder->layout());
  if (picture.device) {
    // Des adresses CUDA : l'image porte le format et le contexte d'images de l'encodeur, qui
    // enregistre la mémoire auprès de NVENC la première fois et la lit en place.
    if (s.encoder->upload() != Upload::Cuda || s.encoder->frames_context() == nullptr) {
      if (picture.release) picture.release();
      return std::unexpected(
          Refusal{RefusalCode::EncodeFailed, "image en mémoire CUDA pour un encodeur hôte"});
    }
    frame.format = s.encoder->context().pix_fmt;
    frame.hw_frames_ctx = av_buffer_ref(s.encoder->frames_context());
    if (frame.hw_frames_ctx == nullptr) {
      if (picture.release) picture.release();
      return std::unexpected(Refusal{RefusalCode::EncodeFailed, "image : mémoire"});
    }
  }
  frame.width = s.width;
  frame.height = s.height;
  auto* release = new std::function<void()>(std::move(picture.release));  // NOLINT : à FFmpeg
  frame.buf[0] =
      av_buffer_create(picture.planes[0], picture.bytes, release_picture, release, AV_BUFFER_FLAG_READONLY);
  if (frame.buf[0] == nullptr) {
    release_picture(release, nullptr);
    return std::unexpected(Refusal{RefusalCode::EncodeFailed, "image : mémoire"});
  }
  for (std::size_t p = 0; p < picture.planes.size(); ++p) {
    frame.data[p] = picture.planes[p];
    frame.linesize[p] = picture.pitches[p];
  }
  return {};
}

// Les pistes copiées et la vidéo restent sur la même ligne du temps du conteneur.
std::expected<std::int64_t, Refusal> picture_pts(ExportWriter::State& s, std::int64_t source_pts,
                                                 spdlog::logger& log) {
  const std::int64_t pts = av_sat_add64(source_pts, s.muxer.start_us());
  if (source_pts == kNoPts || pts == kNoPts)
    return refuse(RefusalCode::EncodeFailed, "image : horodatage de présentation invalide");
  if (!s.any || pts > s.last_pts) return pts;
  if (s.last_pts == std::numeric_limits<std::int64_t>::max())
    return refuse(RefusalCode::EncodeFailed, "image : plus de pas après le dernier horodatage");
  if (s.shifted++ == 0)
    log.warn("image à {} µs, pas après la précédente ({} µs) : décalée à {} µs", pts, s.last_pts,
             s.last_pts + 1);
  return s.last_pts + 1;
}

}  // namespace

// --- Ouverture ---

std::expected<std::unique_ptr<ExportWriter>, Refusal> ExportWriter::open(const WriterConfig& config) {
  auto muxer = Muxer::open(config.source, config.output, config.source_video, config.copies);
  if (!muxer) return std::unexpected(std::move(muxer.error()));
  const ColorInfo color = config.color.value_or(muxer->source_color());
  auto encoder = VideoEncoder::open(EncoderSetup{
      .width = config.width,
      .height = config.height,
      .fps_num = config.fps_num,
      .fps_den = config.fps_den,
      .sample_aspect = muxer->source_aspect(),
      .color = color,
      .codec = config.codec,
      .quality = config.quality,
      .vendor = config.vendor,
      .cuda_ordinal = config.cuda_ordinal,
      .vulkan_device = config.vulkan_device,
      .held_frames =
          static_cast<int>(config.caller_frames + config.queue_depth + (config.constant_rate ? 1U : 0U))});
  if (!encoder) return std::unexpected(std::move(encoder.error()));
  return start(config, std::move(*muxer), color, std::make_unique<VideoEncoder>(std::move(*encoder)));
}

std::expected<std::unique_ptr<ExportWriter>, Refusal> ExportWriter::open(
    const WriterConfig& config, std::unique_ptr<FrameEncoder> encoder) {
  auto muxer = Muxer::open(config.source, config.output, config.source_video, config.copies);
  if (!muxer) return std::unexpected(std::move(muxer.error()));
  const ColorInfo color = config.color.value_or(muxer->source_color());
  return start(config, std::move(*muxer), color, std::move(encoder));
}

std::expected<std::unique_ptr<ExportWriter>, Refusal> ExportWriter::start(
    const WriterConfig& config, Muxer&& muxer, const ColorInfo& color,
    std::unique_ptr<FrameEncoder> encoder) {
  if (auto begun = muxer.begin(encoder->context()); !begun) return std::unexpected(std::move(begun.error()));
  std::unique_ptr<ExportWriter> writer(new ExportWriter());
  writer->layout_ = encoder->layout();
  writer->upload_ = encoder->upload();
  writer->color_ = color;
  writer->encoder_ = std::format("{} · {}", label(config.codec), encoder->label());
  writer->output_ = config.output;
  writer->queue_depth_ = std::max<std::size_t>(config.queue_depth, 1);
  writer->state_ = std::make_unique<State>(State{.muxer = std::move(muxer),
                                                 .encoder = std::move(encoder),
                                                 .color = av_color(color),
                                                 .width = config.width,
                                                 .height = config.height,
                                                 .fps_num = config.fps_num,
                                                 .fps_den = config.fps_den,
                                                 .constant_rate = config.constant_rate});
  ExportWriter* self = writer.get();
  auto thread =
      start_thread("export", ThreadReport([self](const Refusal& refusal) {
                     const std::scoped_lock lock(self->mutex_);
                     if (!self->failure_) self->failure_ = refusal;
                     self->done_ = true;
                     self->wake_.notify_all();
                   }),
                   [self](const std::stop_token& stop, const ThreadReport& /*report*/) { self->run(stop); });
  if (!thread) return std::unexpected(std::move(thread.error()));
  writer->thread_ = std::move(*thread);
  return writer;
}

// --- Côté appelant ---

void OwnedFrameFree::operator()(AVFrame* frame) const noexcept {
  av_frame_free(&frame);
}

ExportWriter::~ExportWriter() {
  if (thread_.joinable()) {
    thread_.request_stop();
    wake_.notify_all();
    thread_.join();
  }
  for (const Picture& picture : queue_) {
    if (picture.release) picture.release();
  }
  queue_.clear();
  state_.reset();  // l'encodeur rend ses dernières images ; un mux non fini supprime le fichier
}

bool ExportWriter::try_push(Picture&& picture) {
  {
    const std::scoped_lock lock(mutex_);
    if (done_ || finishing_ || failure_ || queue_.size() >= queue_depth_) return false;
    queue_.push_back(std::move(picture));
  }
  wake_.notify_all();
  return true;
}

std::expected<void, Refusal> ExportWriter::finish() {
  {
    std::unique_lock lock(mutex_);
    finishing_ = true;
    wake_.notify_all();
    wake_.wait(lock, [this] { return done_; });
  }
  if (thread_.joinable()) thread_.join();
  const std::scoped_lock lock(mutex_);
  if (failure_) return std::unexpected(*failure_);
  return {};
}

std::string ExportWriter::warning() const {
  const std::scoped_lock lock(mutex_);
  return warning_;
}

std::optional<Refusal> ExportWriter::failure() const {
  const std::scoped_lock lock(mutex_);
  return failure_;
}

AVBufferRef* ExportWriter::vulkan_frames() const {
  const FrameEncoder& encoder = *state_->encoder;
  if (encoder.upload() != Upload::Vulkan || !encoder.shared_device()) return nullptr;
  return encoder.frames_context();
}

AVBufferRef* ExportWriter::cuda_frames() const {
  const FrameEncoder& encoder = *state_->encoder;
  return encoder.upload() == Upload::Cuda ? encoder.frames_context() : nullptr;
}

WriterProgress ExportWriter::progress() const {
  return WriterProgress{.frames = frames_.load(), .repeated = repeated_.load(), .bytes = bytes_.load()};
}

// --- Thread d'écriture ---

void ExportWriter::run(const std::stop_token& stop) {
  State& s = *state_;
  const auto log = log_channel("export");
  const auto sink = [&](AVPacket& packet) -> std::expected<void, Refusal> {
    auto written = s.muxer.write_video(packet, stop);
    bytes_.store(s.muxer.bytes());
    return written;
  };
  const auto fail = [&](Refusal refusal) {
    log->error("export arrêté : {} {}", name(refusal.code), refusal.detail);
    const std::scoped_lock lock(mutex_);
    if (!failure_) failure_ = std::move(refusal);
    done_ = true;
    wake_.notify_all();
  };
  // Cadence fixe : la dernière image encodée, répétée en parts égales jusqu'à next_pts.
  const auto repeat_last = [&](std::int64_t next_pts) -> std::expected<void, Refusal> {
    if (!s.last) return {};
    const std::int64_t repeats = repeats_between(s.last_pts, next_pts, s.fps_num, s.fps_den);
    if (repeats == 0) return {};
    const std::int64_t from = s.last_pts;
    const std::int64_t gap = next_pts - from;
    for (std::int64_t k = 1; k <= repeats && !stop.stop_requested(); ++k) {
      FramePtr copy(av_frame_clone(s.last.get()));  // une référence de plus sur la même mémoire
      if (!copy) return std::unexpected(Refusal{RefusalCode::EncodeFailed, "image : mémoire"});
      copy->pts = from + av_rescale_rnd(gap, k, repeats + 1, AV_ROUND_DOWN);
      copy->duration = gap / (repeats + 1);
      s.last_pts = copy->pts;
      if (auto encoded = s.encoder->encode(copy.get(), sink); !encoded) return encoded;
      frames_.fetch_add(1);
      repeated_.fetch_add(1);
    }
    return {};
  };
  FramePtr frame(av_frame_alloc());
  if (!frame) return fail(Refusal{RefusalCode::EncodeFailed, "image : mémoire"});
  while (true) {
    Picture picture;
    {
      std::unique_lock lock(mutex_);
      wake_.wait(lock, stop, [this] { return !queue_.empty() || finishing_; });
      if (stop.stop_requested()) return;  // abandon : le destructeur rend les images et supprime le fichier
      if (queue_.empty()) break;          // finish() : tout est encodé
      picture = std::move(queue_.front());
      queue_.pop_front();
    }
    av_frame_unref(frame.get());
    if (picture.frame != nullptr) {
      // Une image de l'encodeur, rendue sur le GPU : prise telle quelle, avec sa synchronisation.
      av_frame_move_ref(frame.get(), picture.frame.get());
      picture.frame.reset();
    } else if (auto bound = bind_picture(*frame, picture, s); !bound) {
      return fail(std::move(bound.error()));
    }
    frame->color_primaries = s.color.primaries;
    frame->color_trc = s.color.transfer;
    frame->colorspace = s.color.matrix;
    frame->color_range = s.color.range;
    frame->chroma_location = s.color.siting;
    auto pts = picture_pts(s, picture.pts_us, *log);
    if (!pts) return fail(std::move(pts.error()));
    if (auto repeated = repeat_last(*pts); !repeated) return fail(std::move(repeated.error()));
    if (stop.stop_requested()) return;
    s.last_pts = *pts;
    s.any = true;
    frame->pts = *pts;
    // La durée d'une image, pour que la dernière en ait une (sans elle, un maintien final est perdu) :
    // la période nominale de la sortie.
    if (s.fps_num > 0) frame->duration = av_rescale(1'000'000, s.fps_den, s.fps_num);
    if (s.constant_rate) {
      s.last.reset(av_frame_clone(frame.get()));
      if (!s.last) return fail(Refusal{RefusalCode::EncodeFailed, "image : mémoire"});
    }
    auto encoded = s.encoder->encode(frame.get(), sink);
    av_frame_unref(frame.get());
    if (!encoded) return fail(std::move(encoded.error()));
    frames_.fetch_add(1);
  }
  s.last.reset();  // rendue avant le vidage : l'appelant retrouve toutes ses images après finish()
  if (auto flushed = s.encoder->encode(nullptr, sink); !flushed) return fail(std::move(flushed.error()));
  if (auto closed = s.muxer.finish(stop); !closed) return fail(std::move(closed.error()));
  bytes_.store(s.muxer.bytes());
  {
    const std::scoped_lock lock(mutex_);
    warning_ = s.muxer.copy_error();
  }
  log->info("export écrit : {} images dont {} répétées, {} Mo, {}", frames_.load(), repeated_.load(),
            bytes_.load() / 1'000'000, core::to_utf8(output_));
  if (s.shifted > 0) log->warn("{} images reçues à un instant déjà passé, décalées", s.shifted);
  const std::scoped_lock lock(mutex_);
  done_ = true;
  wake_.notify_all();
}

}  // namespace kirari::exporter
