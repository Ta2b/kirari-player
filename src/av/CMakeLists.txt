# av : les outils FFmpeg communs, en-têtes seuls : le texte d'un code AVERROR (av_error.h), la propriété des
# objets et le refus nommé (av_handles.h). Hors de core, qui ne lie pas FFmpeg (A20-12) ; media, audio,
# export et app, qui le lient déjà, le prennent d'ici.
kirari_add_module(av DEPS kirari::dep::ffmpeg kirari::core_types)
