// Source thread loop. Internal to the module: SourceThread starts it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <optional>
#include <stop_token>

#include "media/packet_reserve.h"
#include "media/source.h"
#include "media/splice_finder.h"

namespace kirari::media {

class SourceLoop {
 public:
  SourceLoop(SourceMedia media, SourceLinks links, SourceInbox& inbox);

  // Runs until the stop or cmd::Quit. Only waits on the mailbox.
  void run(const std::stop_token& stop);

 private:
  enum class Progress : std::uint8_t {
    Moved,    // a step done: continue without waiting
    Blocked,  // a sink is full: wait for a Credit
    Idle,     // end of stream, failure or Flush: wait for a Seek
  };

  void handle(SourceInbox::Message message);
  void on_flush(const Flush& flush);
  void on_seek(const cmd::Seek& seek);
  void on_read_on();
  void forget_position();
  void recover_position();  // a seek refused after moving the file: back to the last image
  Progress advance();
  Progress decode();
  Progress route(Packet packet);
  // What the demuxer's read() returns: a packet, nothing at the end of the file, or a refusal.
  using Reading = std::expected<std::optional<Packet>, Refusal>;
  // One packet more of the file. Nothing: it was set aside, the timestamps may start over there (seen_).
  std::optional<Reading> read_file();
  std::optional<Reading> next_packet();  // what was read ahead first, then the file
  void note_read(const Reading& packet);
  void set_aside(Reading packet);  // to seen_, until the others say
  void settle(SpliceFinder::State state);
  bool read_ahead();
  void note_key(const Packet& packet);
  void keep(DecodedFrame frame);
  void fail(const Refusal& refusal);
  void tell_held_back(bool on);

  SourceMedia media_;
  SourceLinks links_;
  SourceInbox& inbox_;
  PacketReserve reserve_;  // refused side packets, see media/source.h

  // Read while an image was held back, not yet decoded: video packets, then the end of the file or a refusal.
  std::deque<Reading> ahead_;
  std::size_t ahead_bytes_ = 0;
  // Where the timestamps may start over: the packets read since a track went back, until the others say
  // (seen_, with which side they are on), then in the order to give them, the end of the stream among them if
  // the file does start over (settled_). beyond_: what follows that end, until the ReadOn.
  struct Seen {
    Reading packet;
    bool beyond = false;
  };
  SpliceFinder splice_;
  std::deque<Seen> seen_;
  std::size_t seen_bytes_ = 0;
  std::deque<Reading> settled_;
  std::deque<Reading> beyond_;
  std::optional<DecodedFrame> held_frame_;   // decoded, not yet accepted
  std::optional<std::int64_t> drop_before_;  // exact seek in progress: target in µs
  // The epoch's side packets carry the instant where playback really resumes, the start of the file, an exact
  // seek's target or the position found again after a failure: audio drops what precedes it, and waits for
  // its first sound when it comes later.
  std::optional<std::int64_t> trim_before_;
  std::optional<std::int64_t> last_pts_us_;   // pts of the last held image: where to go back if a seek fails
  std::optional<DecodedFrame> last_dropped_;  // exact seek: delivered if the end comes before the target
  int untimed_drops_ = 0;                     // untimed images dropped in a row by the exact seek
  ReadExtent read_;                           // since the last seek
  // The keyframes the decoder still holds, the oldest first: DecodedFrame::file_pos when they come out.
  struct KeyPacket {
    std::int64_t pts_us = 0;
    std::int64_t file_pos = 0;
  };
  std::vector<KeyPacket> keys_;
  std::uint32_t epoch_ = 0;
  std::uint32_t next_id_ = 1;  // 0 stays "no source"
  bool primed_ = false;        // gpu accepted an image of the epoch at this position
  bool idle_ = false;          // end of stream or failure
  bool held_back_ = false;     // last SourceListener::held_back
  bool input_ended_ = false;   // end of the file, or unreadable remainder, passed to the decoder
  bool awaiting_seek_;         // Flush received, or SourceLinks::from_seek: nothing leaves before the Seek
  bool quit_ = false;
};

}  // namespace kirari::media
