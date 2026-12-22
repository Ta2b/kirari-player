# av: the shared FFmpeg tools, headers only: the text of an AVERROR code (av_error.h), object ownership and
# the named refusal (av_handles.h), a file read with its failures retried (file_input.h). Outside core, which
# does not link FFmpeg; media, audio, export and app, which already link it, take it from here.
kirari_add_module(av DEPS kirari::dep::ffmpeg kirari::core_types)
