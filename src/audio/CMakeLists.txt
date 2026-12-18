# audio: audio decoding, SDL3 output, resampling, clock. Audio thread. FFmpeg, SDL3 and spdlog stay private:
# the public headers expose none of them.
kirari_add_module(audio
  SOURCES audio_thread.cpp common_passage.cpp speech.cpp subtitle_offset.cpp devices.cpp fingerprint.cpp converter.cpp decoder.cpp drift.cpp output.cpp pcm.cpp player.cpp
          sdl_sink.cpp shaper.cpp timeline.cpp
  DEPS kirari::core_types
  PRIVATE_DEPS kirari::av kirari::dep::ffmpeg kirari::dep::sdl3 kirari::core_log kirari::core_os)
