// Vocabulary shared by all modules. No dependency outside the standard library.
#pragma once

#include <cstdint>
#include <expected>
#include <string>
#include <string_view>
#include <utility>

namespace kirari {

// Identifies an image source: the decoded video, or the output of an interpolation level that becomes the
// source of the next level.
struct SourceId {
  std::uint32_t value = 0;
  friend bool operator==(SourceId, SourceId) = default;
};

// Every error that crosses a module boundary is a named refusal, returned through std::expected<T, Refusal>
// and shown as is. The refusal codes, one line each: the enumeration and its name (name) come from it.
#define KIRARI_REFUSAL_CODES(X)                                                                              \
  X(ProfileUnreadable) /* file missing or invalid TOML */                                                    \
  X(FieldMissing)      /* missing mandatory key */                                                           \
  X(FieldType)         /* key of the wrong type */                                                           \
  X(FieldOutOfRange)   /* value outside its constexpr range */                                               \
  X(ModelUnavailable)  /* model missing from the capabilities */                                             \
  X(HdrUnavailable)    /* no HDR route on this system or this display */                                     \
  X(SequenceOrder) /* out of sequence: source before the start, after the end or resume, epoch going back */ \
  X(FileUnreadable)      /* non-profile file missing, unreadable or invalid TOML */                          \
  X(FileUnwritable)      /* write or rename impossible */                                                    \
  X(InsufficientSpace)   /* not enough free space to install an engine (says how much is needed and how much \
                            is left) */                                                                      \
  X(FormatVersion)       /* unknown version of settings.toml, of an index or of an INI */                    \
  X(KeyUnknown)          /* unknown key or action name */                                                    \
  X(KeyConflict)         /* two actions on the same shortcut */                                              \
  X(OptionUnknown)       /* unknown command-line option */                                                   \
  X(HashMismatch)        /* size or SHA-256 different from the index */                                      \
  X(MediaUnreadable)     /* file missing or unreadable container */                                          \
  X(TrackUnavailable)    /* track missing, or of another type than asked */                                  \
  X(HwDecodeUnavailable) /* a hardware decoding API does not fit (codec, device, driver) */                  \
  X(DecoderUnavailable)  /* no decoding attempt succeeded */                                                 \
  X(DecodeFailed)        /* read or decode error mid-stream */                                               \
  X(FormatUnsupported)   /* pixel format or color outside the vocabulary of core/frame.h, or refused by a    \
                            kernel */                                                                        \
  X(SeekFailed)          /* target outside the file or seek refused by the container */                      \
  X(AudioCodecUnavailable)  /* no FFmpeg decoder for this audio stream */                                    \
  X(AudioDecodeFailed)      /* audio packet or conversion refused by FFmpeg */                               \
  X(AudioDeviceUnavailable) /* SDL3 device or stream cannot be opened */                                     \
  X(SubtitleUnreadable)     /* subtitle file missing, unreadable or too large */                             \
  X(SubtitleFormat)         /* malformed ASS or SRT script, unknown extension */                             \
  X(SubtitleAtlasFull)      /* the images of one instant exceed the bounded atlas */                         \
  X(SubtitleBacklog)        /* too many render requests waiting for an atlas */                              \
  X(LibassFailed)           /* libass did not create its library, its renderer or a track */                 \
  X(ThreadUnavailable)      /* the system refuses to start one more thread */                                \
  X(CacheIo)                /* read, write or rename impossible in the engine cache */                       \
  X(CacheBusy)              /* key lock held by another builder */                                           \
  X(Cancelled)              /* build cancelled by its request or by the thread stopping */                   \
  X(BuilderFailed)          /* builder not found, exited with an error, or empty engine */                   \
  X(BuilderCrashed)         /* builder killed by a signal or a crash */                                      \
  X(BuilderTimeout)         /* build longer than its timeout */                                              \
  X(ModelUnreadable)        /* ONNX missing, truncated or malformed */                                       \
  X(ModelMismatch)          /* hash, precision or shape different from ModelSpec */                          \
  X(ReceiptInvalid)         /* qualification receipt unreadable, incomplete or with a wrong hash */          \
  /* External libraries: dynamic loading, calls, input contract */                                           \
  X(SdkRejected)        /* SDK refused: file missing or empty, architecture, version, ABI, driver too old */ \
  X(LibraryUnavailable) /* library or symbol not found at load time */                                       \
  X(VendorCallFailed)   /* a call to a vendor SDK returned an error */                                       \
  X(InputMismatch)      /* image or buffer outside the input contract (size, format, pitch) */               \
  X(IoFailed)           /* file read, copy or write impossible */                                            \
  /* lower: ONNX reading and graph IR */                                                                     \
  X(OnnxMalformed)    /* bytes that do not form a readable ModelProto */                                     \
  X(OnnxExternalData) /* weights outside the ONNX file, refused */                                           \
  X(OnnxUnsupported)  /* ONNX type, opset or construct outside the subset read */                            \
  X(OperatorUnknown)  /* operator outside the IR's set; the detail carries its name */                       \
  X(GraphInvalid)     /* missing tensor, cycle, inconsistent attribute or input */                           \
  X(ShapeInvalid)     /* incompatible shapes, dimension impossible to infer, or size refused by a kernel */  \
  X(SourceResized) /* the source changes size during playback: the detail carries "WxH"; the chain reopens   \
                    */                                                                                       \
  /* core: threads and backends loaded at run time */                                                        \
  X(ThreadFailed)   /* an exception interrupted the body of a thread, which stopped */                       \
  X(DeviceLost)     /* CUDA context or Vulkan device lost: restart the player */                             \
  X(AbiMismatch)    /* library from another version of the interface (kBackendAbi) */                        \
  X(DeviceMismatch) /* the backend cannot use the rendering device (API, vendor, UUID) */                    \
  /* media: side tracks of the source */                                                                     \
  X(PacketBacklog) /* side packets not taken: source reserve full before the first frame */                  \
  /* gpu/vulkan/compute: Vulkan compute base */                                                              \
  X(VulkanCallFailed)   /* a Vulkan call returned an error; the detail cites the call and its VkResult */    \
  X(DeviceUnavailable)  /* no device, no compute queue, or UUID not found */                                 \
  X(FeatureUnavailable) /* version, extension, function, format or limit missing from the device */          \
  X(GpuMemoryExhausted) /* device memory, sub-allocator or descriptor pool at their limit */                 \
  /* export: encoding and muxing */                                                                          \
  X(EncoderUnavailable) /* no encoder of the requested codec opens (missing from FFmpeg, GPU, driver) */     \
  X(EncodeFailed)       /* the encoder or the muxer refused a frame or a packet */

enum class RefusalCode : std::uint8_t {
#define KIRARI_REFUSAL_ENUM(code) code,
  KIRARI_REFUSAL_CODES(KIRARI_REFUSAL_ENUM)
#undef KIRARI_REFUSAL_ENUM
};

struct Refusal {
  RefusalCode code;
  std::string detail;  // where and why, for example "audio.delay_ms: 9000 outside -2000 to 2000"
  // True when the refusing stage continues: playback does not have to stop. False by default, a refusal stops
  // the stage that reports it.
  bool recoverable = false;
  // The faulty key of a settings file, "audio.delay_ms"; empty otherwise. Recovery reads it, never the text
  // of detail.
  std::string key;
};

// The refusal of a function that returns std::expected: a single one for all modules.
inline std::unexpected<Refusal> refuse(RefusalCode code, std::string detail) {
  return std::unexpected(Refusal{.code = code, .detail = std::move(detail)});
}

constexpr std::string_view name(RefusalCode code) {
  switch (code) {
#define KIRARI_REFUSAL_NAME(code) \
  case RefusalCode::code:         \
    return #code;
    KIRARI_REFUSAL_CODES(KIRARI_REFUSAL_NAME)
#undef KIRARI_REFUSAL_NAME
  }
  return "Unknown";
}

}  // namespace kirari
