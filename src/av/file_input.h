// The file a demuxer reads, with its input-output failures retried underneath the demuxer (av/read_retry.h).
// Above av_read_frame a retry comes too late: at the first failure, matroska drops everything up to the next
// cluster, or holds the file finished if the failure lasts, and mov has already stepped past the sample it
// was reading. Header only, module av.
#pragma once

#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <string>
#include <utility>

extern "C" {
#include <libavformat/avio.h>
#include <libavutil/dict.h>
#include <libavutil/mem.h>
}

#include "av/read_retry.h"

namespace kirari::av {

// Opens a file, and nothing else: no other protocol. The interrupt callback cuts its reads.
inline int open_file(AVIOContext** io, const std::string& url, int flags, const AVIOInterruptCB& interrupt) {
  AVDictionary* options = nullptr;
  av_dict_set(&options, "protocol_whitelist", "file", 0);
  // Bounds the wait on a file that keeps answering "not now" (EAGAIN); a read() blocked in the kernel is cut
  // by neither this timeout nor the interrupt callback.
  av_dict_set(&options, "rw_timeout", "30000000", 0);
  const int opened = avio_open2(io, url.c_str(), AVIO_FLAG_READ | flags, &interrupt, &options);
  av_dict_free(&options);
  return opened;
}

// The AVFormatContext takes context() as its pb before avformat_open_input, and is closed before this object.
class FileInput {
 public:
  // The refusal is an AVERROR code.
  static std::expected<std::unique_ptr<FileInput>, int> open(const std::string& url,
                                                             const AVIOInterruptCB& interrupt) {
    std::unique_ptr<FileInput> input(new FileInput(interrupt));
    // Direct: the only buffer is context()'s, and a large packet is still read in one system call.
    if (const int err = open_file(&input->file_, url, AVIO_FLAG_DIRECT, interrupt); err < 0)
      return std::unexpected(err);
    auto* buffer = static_cast<unsigned char*>(av_malloc(kBufferBytes));
    if (buffer == nullptr) return std::unexpected(AVERROR(ENOMEM));
    input->context_ = avio_alloc_context(buffer, kBufferBytes, 0, input.get(), &read, nullptr, &seek);
    if (input->context_ == nullptr) {
      av_free(buffer);
      return std::unexpected(AVERROR(ENOMEM));
    }
    input->context_->seekable = input->file_->seekable;
    return input;
  }

  FileInput(const FileInput&) = delete;
  FileInput& operator=(const FileInput&) = delete;
  FileInput(FileInput&&) = delete;
  FileInput& operator=(FileInput&&) = delete;
  ~FileInput() {
    if (context_ != nullptr) av_freep(static_cast<void*>(&context_->buffer));
    avio_context_free(&context_);
    avio_closep(&file_);
  }

  AVIOContext* context() const { return context_; }

  // From now on, a read that fails is retried within the budget; before (opening the file), it fails at once.
  // on_failure: called at the first failure of each series, before the wait.
  void retry_reads(std::function<void(int err)> on_failure) {
    on_failure_ = std::move(on_failure);
    retries_ = true;
    resume();
  }
  void set_budget(int budget_ms) { budget_ms_ = budget_ms; }

  // The error that outlasted its retries, 0 otherwise. Every read fails with it until resume(): demuxers read
  // again after an error, and each of these reads would wait the whole budget again.
  int lost() const { return lost_; }
  int attempts() const { return attempts_; }  // reads tried before giving up
  // Before a seek: the file is tried again, and an error already met no longer passes for the next one.
  void resume() {
    lost_ = 0;
    context_->error = 0;
    context_->eof_reached = 0;
  }

  // For the tests: the next `count` reads of the file fail with `error`.
  void fail_reads(int count, int error) {
    failing_reads_ = count;
    failure_ = error;
  }

 private:
  static constexpr int kBufferBytes = 32 * 1024;  // FFmpeg's own for a file

  explicit FileInput(const AVIOInterruptCB& interrupt) : interrupt_(interrupt) {}

  int read_once(std::uint8_t* out, int size) {
    if (failing_reads_ > 0) {
      --failing_reads_;
      return failure_;
    }
    // 0: the end of the file moved back while FFmpeg checked it, the bytes are there.
    int got = 0;
    while (got == 0) got = avio_read(file_, out, size);
    return got;
  }

  int read_retried(std::uint8_t* out, int size) {
    if (lost_ < 0) return lost_;
    ReadRetry retry(budget_ms_);
    while (true) {
      const int got = read_once(out, size);
      if (got > 0 || got == AVERROR_EOF || got == AVERROR_EXIT || !retries_) return got;
      if (!io_error_may_heal(got, true) || !retry.may_retry(got)) {
        attempts_ = retry.attempts(got) + 1;
        return lost_ = got;
      }
      if (retry.attempts(got) == 0 && on_failure_) on_failure_(got);
      if (!retry.wait(got, [this] { return interrupt_.callback(interrupt_.opaque) != 0; }))
        return AVERROR_EXIT;
      // The error would come out again at the end of the file, and a failed read can move the position.
      file_->error = 0;
      avio_seek(file_, avio_tell(file_), SEEK_SET);
    }
  }

  static int read(void* opaque, std::uint8_t* out, int size) {
    return static_cast<FileInput*>(opaque)->read_retried(out, size);
  }

  static std::int64_t seek(void* opaque, std::int64_t offset, int whence) {
    AVIOContext* file = static_cast<FileInput*>(opaque)->file_;
    return (whence & AVSEEK_SIZE) != 0 ? avio_size(file) : avio_seek(file, offset, whence);
  }

  AVIOInterruptCB interrupt_;
  AVIOContext* file_ = nullptr;
  AVIOContext* context_ = nullptr;
  std::function<void(int err)> on_failure_;
  bool retries_ = false;
  int budget_ms_ = kIoRetryBudgetMs;
  int lost_ = 0;
  int attempts_ = 0;
  int failing_reads_ = 0;  // for the tests
  int failure_ = 0;
};

}  // namespace kirari::av
