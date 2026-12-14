# Le choix de l'encodeur, logique pure, et l'écriture avec un encodeur factice (la file, le thread
# et le mux sur un clip généré) : l'encodage matériel lui-même demande un GPU et n'est pas testé ici.
kirari_add_unit_tests(export
  SOURCES container_test.cpp encoder_choice_test.cpp export_writer_test.cpp muxer_test.cpp partial_file_test.cpp
          video_encoder_hdr_test.cpp
          ../media/clip_writer.cpp
  DEPS kirari::dep::ffmpeg)
target_include_directories(kirari_export_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../media")
target_compile_definitions(kirari_export_tests PRIVATE KIRARI_MEDIA_CLIP_DIR="${CMAKE_CURRENT_BINARY_DIR}/clips")
