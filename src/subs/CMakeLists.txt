# subs: libass rendering into bounded atlases. Subs thread. libass and spdlog stay private: the public headers
# only declare them.
kirari_add_module(subs
  SOURCES
    ass_library.cpp atlas_packer.cpp atlas_pool.cpp sign_glide.cpp srt.cpp srt_markup.cpp
    subs_thread.cpp subs_worker.cpp subtitle_renderer.cpp subtitle_style.cpp subtitle_track.cpp text_encoding.cpp vsfilter_color.cpp
  DEPS kirari::core_types
  PRIVATE_DEPS kirari::dep::ass kirari::core_log kirari::core_os)
# Legacy encodings of external subtitles: iconv outside Windows (in the libc under Linux).
if(NOT WIN32)
  find_package(Iconv REQUIRED)
  target_link_libraries(kirari_subs PRIVATE Iconv::Iconv)
endif()
