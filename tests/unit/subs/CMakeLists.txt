kirari_add_unit_tests(subs
  SOURCES
    atlas_test.cpp compat_test.cpp parity_test.cpp renderer_test.cpp sign_glide_test.cpp srt_test.cpp style_test.cpp support.cpp
    text_encoding_test.cpp thread_test.cpp track_test.cpp webvtt_test.cpp worker_test.cpp
    lost_event_test.cpp
  # parity_test composes libass's ASS_Image list directly; renderer_test reads the log back.
  DEPS kirari::dep::ass kirari::core_log)
