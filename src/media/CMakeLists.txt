# media: demuxing, hardware decoding, timestamps. Source thread. FFmpeg stays out of the interface headers
# (source, demuxer, video_decoder, packet, track, selection, hw_api): only the internal headers and the .cpp
# files include it.
kirari_add_module(media
  SOURCES
    av_util.cpp field_alignment.cpp ffmpeg_log.cpp bench_clip.cpp color.cpp flash_cells.cpp flash_dimmer.cpp flash_guard.cpp live_scenes.cpp shot_cache.cpp shot_cutter.cpp shot_rhythm.cpp shot_measure.cpp shot_probe.cpp shot_timeline.cpp keyframe_preview.cpp black_bars.cpp png_writer.cpp cuda_driver.cpp demuxer.cpp film_grain_av.cpp frame_data.cpp hw_device.cpp
    language.cpp packet.cpp packet_reserve.cpp read_extent.cpp selection.cpp source.cpp source_loop.cpp
    tag_text.cpp track.cpp track_language.cpp video_decoder.cpp deinterlace.cpp film_passages.cpp picture_crop.cpp pulldown.cpp signalled_color.cpp mkv_chapters.cpp telecine.cpp
  DEPS kirari::core_types kirari::kernels
  PRIVATE_DEPS kirari::av kirari::dep::ffmpeg kirari::core kirari::core_log kirari::core_os kirari::dep::vulkan ${CMAKE_DL_LIBS})

if(WIN32)
  target_link_libraries(kirari_media PRIVATE dxgi)
endif()

if(TARGET kirari::dep::va)
  target_sources(kirari_media PRIVATE vaapi_device.cpp)
  target_link_libraries(kirari_media PRIVATE kirari::dep::va)
  target_compile_definitions(kirari_media PRIVATE KIRARI_HAVE_VA=1)
endif()
