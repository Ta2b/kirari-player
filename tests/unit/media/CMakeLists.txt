# Les clips de test sont générés à l'exécution dans le dossier de build :
# aucun fichier binaire n'entre dans le dépôt.
kirari_add_unit_tests(media
  SOURCES
    av_util_test.cpp bench_clip_test.cpp clip_writer.cpp clips.cpp color_test.cpp decoder_test.cpp deinterlace_test.cpp demuxer_test.cpp face_cascade_test.cpp faces_test.cpp field_alignment_test.cpp flash_guard_test.cpp frame_data_test.cpp
    gpu_decode_test.cpp hw_test.cpp language_test.cpp packet_reserve_test.cpp packet_test.cpp seek_test.cpp
    ffmpeg_log_test.cpp film_grain_av_test.cpp selection_test.cpp shot_test.cpp shot_rhythm_test.cpp shot_edges_test.cpp shot_measure_test.cpp source_test.cpp stills_test.cpp keyframe_preview_test.cpp telecine_test.cpp tag_frame_rate_test.cpp track_language_test.cpp mkv_chapters_test.cpp
  DEPS kirari::dep::ffmpeg kirari::dep::vulkan)
target_compile_definitions(kirari_media_tests PRIVATE KIRARI_MEDIA_CLIP_DIR="${CMAKE_CURRENT_BINARY_DIR}/clips"
                                           KIRARI_DATA_DIR="${CMAKE_SOURCE_DIR}/data")

# NVDEC réduit contre le décodage logiciel (B40-02) : test caché, sur une machine NVIDIA (`ctest -L nvidia`).
kirari_add_hardware_tests(kirari_media_tests nvidia 1800 shot_nvdec)
