# Encoder choice, pure logic, and writing with a fake encoder (the queue, the thread and the mux on a
# generated clip): hardware encoding itself needs a GPU and is not tested here.
kirari_add_unit_tests(export
  SOURCES container_test.cpp encoder_choice_test.cpp export_writer_test.cpp muxer_test.cpp partial_file_test.cpp
          video_encoder_hdr_test.cpp
          ../media/clip_writer.cpp
  DEPS kirari::dep::ffmpeg)
target_include_directories(kirari_export_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../media")
target_compile_definitions(kirari_export_tests PRIVATE KIRARI_MEDIA_CLIP_DIR="${CMAKE_CURRENT_BINARY_DIR}/clips")
