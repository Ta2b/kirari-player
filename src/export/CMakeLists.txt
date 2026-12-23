# export: hardware encoding, MKV, MP4 or MOV mux with the source's tracks copied, or
# rewritten without loss when the container does not take them. Export thread. FFmpeg stays
# out of the interface header (export_writer.h, encoder_choice.h).
kirari_add_module(export
  SOURCES av_handles.cpp container.cpp encoder_choice.cpp export_writer.cpp muxer.cpp partial_file.cpp
          track_copy.cpp track_rewrite.cpp video_encoder.cpp
  DEPS kirari::core_types kirari::kernels
  PRIVATE_DEPS kirari::av kirari::dep::ffmpeg kirari::dep::vulkan kirari::core_log)
