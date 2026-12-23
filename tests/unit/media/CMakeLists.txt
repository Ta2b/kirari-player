# The test clips are generated at run time in the build folder: no binary file enters the repository.
kirari_add_unit_tests(media
  SOURCES
    av_util_test.cpp bench_clip_test.cpp clip_writer.cpp clips.cpp color_test.cpp decoder_test.cpp deinterlace_test.cpp demuxer_test.cpp ffmpeg_log_test.cpp field_alignment_test.cpp flash_dimmer_test.cpp flash_guard_test.cpp flash_light_test.cpp frame_data_test.cpp
    live_scenes_test.cpp
    gpu_decode_test.cpp hw_test.cpp language_test.cpp packet_queue.cpp packet_reserve_test.cpp packet_test.cpp seek_test.cpp
    film_grain_av_test.cpp selection_test.cpp shot_test.cpp shot_rhythm_test.cpp shot_edges_test.cpp shot_measure_test.cpp source_test.cpp keyframe_preview_test.cpp telecine_test.cpp pulldown_test.cpp tag_frame_rate_test.cpp track_language_test.cpp mkv_chapters_test.cpp read_retry_test.cpp splice_finder_test.cpp encoded_clips.cpp
  DEPS kirari::core_log kirari::dep::ffmpeg kirari::dep::vulkan)
target_compile_definitions(kirari_media_tests PRIVATE KIRARI_MEDIA_CLIP_DIR="${CMAKE_CURRENT_BINARY_DIR}/clips"
                                           KIRARI_DATA_DIR="${CMAKE_SOURCE_DIR}/data")

# Reduced NVDEC against software decoding: hidden test, on an NVIDIA machine (`ctest -L nvidia`).
kirari_add_hardware_tests(kirari_media_tests nvidia 1800 shot_nvdec)
