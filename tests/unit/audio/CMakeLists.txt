# Les données (sinus encodés, trames synthétiques) se fabriquent dans les tests ;
# la sortie SDL tourne sur le pilote « dummy », choisi dans le test.
kirari_add_unit_tests(audio
  SOURCES clock_test.cpp converter_test.cpp decoder_test.cpp devices_test.cpp drift_test.cpp common_passage_test.cpp subtitle_offset_test.cpp output_test.cpp pcm_test.cpp
          player_test.cpp shaper_test.cpp sine.cpp sync_test.cpp thread_test.cpp
  DEPS kirari::dep::ffmpeg kirari::dep::sdl3)
