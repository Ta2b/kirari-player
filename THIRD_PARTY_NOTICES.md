# Avis des composants tiers

Le lecteur (Kirari Player) est publié sous la **Mozilla Public License 2.0** (fichier `LICENSE`). Les composants ci-dessous gardent leur propre licence. Cette liste décrit ce que les paquets livrent ou chargent ; chaque licence amont fait foi.

## Modèles de réseaux livrés dans `models/`
Source de chaque fichier : `tools/release/fetch-models.sh` (SHA-256 vérifiés).

| Modèle | Auteur | Licence | Remarque |
|---|---|---|---|
| AnimeJaNai HD V3.1 (SPAN), dossier `onnx/` | the-database | **CC BY-NC-SA 4.0** | Attribution, usage non commercial, partage à l'identique des dérivés (dont les poids quantifiés par `tools/span/quantize_span.py`). https://github.com/the-database/mpv-upscale-2x_animejanai |
| RIFE 4.25 et 4.22 lite, dossier `rife/` | hzwer (Practical-RIFE) | MIT, © 2021 hzwer | Conversions ONNX fp16 de vs-mlrt, reprises de la release `models-rife-fp16-1` de `the-database/animejanai-inference`. Les 4.26 et 4.25 lite (conversion `tools/rife/convert_rife_fp16.py`) restent des graphes de recherche non livrés. |
| DistilDRBA v2 lite, dossier `rife/` | neko (routineLife1) | MIT, © 2025 neko | Converti en ONNX fp16 par `tools/drba/export_distil_drba.py`. Le dépôt DRBA d'origine est aussi sous MIT. |
| TemporalFix s1, s2 et s3, dossier `temporalfix/` | pifroggi (vs_temporalfix) | Apache 2.0 | Les ONNX fp16 publiés, tels quels (commit `bc3d5d8`) ; le lecteur en dérive, à la lecture, une variante à la taille de travail et à sept entrées (`src/app/play/engines/temporal_fix_model.h`). Texte de la licence dans `temporalfix/LICENSE.txt`. |

À noter : l'outil de conversion vs-mlrt (AmusementClub) est sous GPL-3.0 pour son code ; il n'est pas livré, et seuls les fichiers de poids convertis le sont. Le dépôt `animejanai-inference`, d'où vient l'archive RIFE, ne publie aucun fichier de licence : la licence de RIFE reste celle de ses auteurs (MIT).

## Bibliothèques liées
| Composant | Licence | Version ou source |
|---|---|---|
| FFmpeg | LGPL-2.1 ou plus récent | n9.0.2, construit sans `--enable-gpl` ni `--enable-nonfree` (`tools/deps/linux-from-source.sh`, `macos-from-source.sh`). https://ffmpeg.org |
| libplacebo | LGPL-2.1 ou plus récent | 7.387.0 (`ports/libplacebo`). https://code.videolan.org/videolan/libplacebo |
| libass, avec le rendu sur plusieurs fils de the-database/libass | ISC | 0.17.5 et `ports/libass/rendu-sur-plusieurs-fils.patch` |
| dav1d | BSD-2-Clause | via vcpkg |
| SDL3 | zlib | via vcpkg |
| Dear ImGui, spdlog, toml++ | MIT | via vcpkg |
| NVIDIA CUTLASS | **BSD-3-Clause**, © 2017-2026 NVIDIA CORPORATION & AFFILIATES | 4.8.1, en-têtes seulement, copiés dans `third_party/cutlass/` avec leur `LICENSE.txt` (les 259 fichiers que les noyaux du SPAN FP8 incluent, `docs/span-fp8-cutlass.md`) ; compilés dans le backend TensorRT. https://github.com/NVIDIA/cutlass |
| wayland-protocols, `presentation-time.xml` | MIT, © 2013-2014 Collabora, Ltd. | 1.38, copié dans `third_party/wayland-protocols/` (licence dans le fichier) ; code client produit par wayland-scanner à la compilation (`--present=wayland`). https://gitlab.freedesktop.org/wayland/wayland-protocols |
| wayland-protocols, `xdg-activation-v1.xml` | MIT, © 2020 Aleix Pol Gonzalez, © 2020 Carlos Garnacho | 1.45, copié dans `third_party/wayland-protocols/` (licence dans le fichier) ; code client produit par wayland-scanner à la compilation (fenêtre passée devant pour un fichier reçu d'un autre lancement). https://gitlab.freedesktop.org/wayland/wayland-protocols |
| wayland-client | MIT | bibliothèque du système, liée sous Linux quand elle est là |
| libplacebo, synthèse du grain AV1 (`src/shaders/film_grain_av1.c`) | **MIT**, © 2018-2019 Niklas Haas (ce fichier seul, en plus de la LGPL du reste) | logique et suite gaussienne de la spécification AV1 portées en CUDA dans `src/gpu/nvidia/io/grain*.{h,cpp,cu}` (le grain AV1 rendu à l'écriture du ring, `docs/grain-av1.md`). https://code.videolan.org/videolan/libplacebo |
| FreeType (FTL), HarfBuzz, FriBidi (LGPL-2.1), Fontconfig, lcms2 | licences de leurs projets | via libplacebo et libass |
| libunibreak | zlib | 7.0, via libass |

## Code repris

| Composant | Licence | Où |
|---|---|---|
| TweetNaCl (D. J. Bernstein, W. Janssen, T. Lange, P. Schwabe, S. Smetsers, B. van Gastel) | **domaine public** | Arithmétique de la vérification Ed25519 des mises à jour, réécrite en C++ (`src/app/play/system/ed25519.cpp`) ; le SHA-512 vient de libavutil (FFmpeg). https://tweetnacl.cr.yp.to |
| Mesures de luminance d'une dalle QD-OLED 27" 4K (RTINGS, PG27UCDM) | faits mesurés, cités | Courbe du limiteur du modèle d'écran (`src/render/display_model.cpp`). https://www.rtings.com |

FFmpeg, libplacebo et FriBidi sont des bibliothèques partagées (`lib/`) : vous pouvez les remplacer par une version modifiée de la même interface. Leurs sources sont disponibles aux adresses et versions ci-dessus.

## LUT d'HDR (data/luts)

4 LUT 3D `.cube` (« HDR LUT ver.9.1 », générées par DaVinci Resolve) ajoutées au dépôt à la demande de son propriétaire, qui répond de leur redistribution ; auteur et licence d'origine non indiqués dans l'archive reçue (ni readme ni licence), voir `data/luts/ATTRIBUTION.md`. À compléter dès qu'ils sont connus, ou à retirer si l'auteur s'y oppose.

## Plans de test du grade (data/calibration)

`calibration.mkv` : dix-huit plans fixes de 6 s (H.264 1920×1080, 108 s, extraits de Blu-ray et de WEB-DL), tirés d'Akudama Drive (saison 1, épisode 1), des Enfants du Temps (film), de Violet Evergarden (saison 1, épisode 1), de Frieren (saison 1, épisode 1), de Your Name (film), de Re:Zero kara Hajimeru Isekai Seikatsu (saison 4, épisode 18, © Tappei Nagatsuki, KADOKAWA / Re:Zero 4 Partners), de Tensei Shitara Slime Datta Ken (saison 4, épisode 24, © Fuse, Micro Magazine / Tensura Project) et de Black Clover (saison 2, épisode 5). Ajoutés à la demande du propriétaire du dépôt, qui répond de leur redistribution, pour les seuls tests et comparaisons du grade (test de bout en bout, banc de qualité, `tools/ring/banding.py`, `tools/grade/compare_shots.sh`). Le lecteur n'embarque pas cette vidéo et ne s'en sert plus pour calibrer : la calibration du grade adaptatif est retirée. Les images restent la propriété de leurs ayants droit ; liste et instants dans `data/calibration/SOURCES.md`.

## ArtCNN C4F32 (modèle livré depuis la 0.10.2) et C4F16
ArtCNN, © 2024 João Chrisóstomo, licence MIT (texte dans `tools/upscale/models/ArtCNN-LICENSE.txt`, à joindre à toute redistribution des modèles `2x_ArtCNN_C4F32_rgb_fp16.onnx` et `2x_ArtCNN_C4F16_rgb_fp16.onnx`).

## Inter (police embarquée)
Inter 4.1, © 2016 The Inter Project Authors, SIL Open Font License 1.1. `Inter-Regular.ttf` (`third_party/inter/`),
embarqué tel quel dans le lecteur : la police de l'interface et de l'OSD, la même sous Linux, Windows et macOS.
https://github.com/rsms/inter

```
Copyright (c) 2016 The Inter Project Authors (https://github.com/rsms/inter)

This Font Software is licensed under the SIL Open Font License, Version 1.1.
This license is copied below, and is also available with a FAQ at:
http://scripts.sil.org/OFL

-----------------------------------------------------------
SIL OPEN FONT LICENSE Version 1.1 - 26 February 2007
-----------------------------------------------------------

PREAMBLE
The goals of the Open Font License (OFL) are to stimulate worldwide
development of collaborative font projects, to support the font creation
efforts of academic and linguistic communities, and to provide a free and
open framework in which fonts may be shared and improved in partnership
with others.

The OFL allows the licensed fonts to be used, studied, modified and
redistributed freely as long as they are not sold by themselves. The
fonts, including any derivative works, can be bundled, embedded,
redistributed and/or sold with any software provided that any reserved
names are not used by derivative works. The fonts and derivatives,
however, cannot be released under any other type of license. The
requirement for fonts to remain under this license does not apply
to any document created using the fonts or their derivatives.

DEFINITIONS
"Font Software" refers to the set of files released by the Copyright
Holder(s) under this license and clearly marked as such. This may
include source files, build scripts and documentation.

"Reserved Font Name" refers to any names specified as such after the
copyright statement(s).

"Original Version" refers to the collection of Font Software components as
distributed by the Copyright Holder(s).

"Modified Version" refers to any derivative made by adding to, deleting,
or substituting -- in part or in whole -- any of the components of the
Original Version, by changing formats or by porting the Font Software to a
new environment.

"Author" refers to any designer, engineer, programmer, technical
writer or other person who contributed to the Font Software.

PERMISSION AND CONDITIONS
Permission is hereby granted, free of charge, to any person obtaining
a copy of the Font Software, to use, study, copy, merge, embed, modify,
redistribute, and sell modified and unmodified copies of the Font
Software, subject to the following conditions:

1) Neither the Font Software nor any of its individual components,
in Original or Modified Versions, may be sold by itself.

2) Original or Modified Versions of the Font Software may be bundled,
redistributed and/or sold with any software, provided that each copy
contains the above copyright notice and this license. These can be
included either as stand-alone text files, human-readable headers or
in the appropriate machine-readable metadata fields within text or
binary files as long as those fields can be easily viewed by the user.

3) No Modified Version of the Font Software may use the Reserved Font
Name(s) unless explicit written permission is granted by the corresponding
Copyright Holder. This restriction only applies to the primary font name as
presented to the users.

4) The name(s) of the Copyright Holder(s) or the Author(s) of the Font
Software shall not be used to promote, endorse or advertise any
Modified Version, except to acknowledge the contribution(s) of the
Copyright Holder(s) and the Author(s) or with their explicit written
permission.

5) The Font Software, modified or unmodified, in part or in whole,
must be distributed entirely under this license, and must not be
distributed under any other license. The requirement for fonts to
remain under this license does not apply to any document created
using the Font Software.

TERMINATION
This license becomes null and void if any of the above conditions are
not met.

DISCLAIMER
THE FONT SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO ANY WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT
OF COPYRIGHT, PATENT, TRADEMARK, OR OTHER RIGHT. IN NO EVENT SHALL THE
COPYRIGHT HOLDER BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
INCLUDING ANY GENERAL, SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL
DAMAGES, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF THE USE OR INABILITY TO USE THE FONT SOFTWARE OR FROM
OTHER DEALINGS IN THE FONT SOFTWARE.
```

## Gandhi Sans (police des sous-titres embarquée)
Gandhi Sans, © Librerías Gandhi S.A. de C.V., licence propre (texte ci-dessous) : distribution libre, ni modification
ni vente. Les quatre styles (`third_party/gandhi-sans/`), embarqués tels quels : la police par défaut des sous-titres
texte et des ASS dont la police manque. https://www.fontsquirrel.com/fonts/gandhi-sans

```
[The English version of this License is reproduced below.]
[El texto en espanol se presenta sin acentos ni diacriticos de modo intencional.]

Reglas de uso

Usted puede:
-Instalar las fuentes tipograficas en tantos dispositivos como desee.
-Distribuir las fuentes tipograficas a quienes desee.
-Utilizar las fuentes tipograficas en documentos comerciales y no comerciales.
-Guardar las fuentes tipograficas en un formato que se adapte mejor a sus propositos.

Pero no puede:
-Modificar las fuentes tipograficas en un programa de edicion tipografica.
-Vender o rentar las fuentes tipograficas.

Notas:
-Las fuentes tipograficas y cualquier otro material escrito o electronico que las acompañen se proporcionan en su estado actual sin garantia de ninguna especie, expresa o implicita. Los autores no garantizan que las funciones contenidas en las fuentes tipograficas seran las mismas que las requeridas por el usuario.
-Los autores no seran responsables por danos directos, indirectos, consecuentes o incidentales (incluyendo los danos por perdida de ganancias, interrupcion del negocio, perdida de informacion y similares) que surjan del uso o incapacidad de uso de las fuentes tipograficas.

---

Conditions of use

You may:
-Install the fonts on as many devices as you wish.
-Distribute the fonts to anyone you wish.
-Use the fonts in any commercial or non-commercial document.
-Save the fonts in a format that would best fit your purposes.

You may not:
-Modify the fonts in a font editor software.
-Sell or rent out the fonts.

Notes:
-The fonts and any other accompanying written or electronic materials are provided "as is" without warranty of any kind, expressed or implied. The authors do not warrant that the functions contained in the fonts will meet the user's requirements.
-The authors shall not be liable for any direct, indirect, consequential, or incidental damages (including damages from loss of business profits, business interruption, loss of business information, and the like) arising out of the use of or inability to use the fonts.
```

## Noto Sans CJK JP (paquet Linux, `fonts/`)
Noto Sans CJK, © 2014-2021 Adobe (http://www.adobe.com/), avec le nom réservé « Source », SIL Open Font License 1.1.
`NotoSansCJKjp-Regular.otf` de l'étiquette Sans2.004 (`tools/release/fetch-fonts.sh`, SHA-256 vérifié), joint tel
quel au paquet Linux : repli des sous-titres et de l'interface sur un système sans police japonaise.
https://github.com/notofonts/noto-cjk

```
This Font Software is licensed under the SIL Open Font License,
Version 1.1.

This license is copied below, and is also available with a FAQ at:
http://scripts.sil.org/OFL

-----------------------------------------------------------
SIL OPEN FONT LICENSE Version 1.1 - 26 February 2007
-----------------------------------------------------------

PREAMBLE
The goals of the Open Font License (OFL) are to stimulate worldwide
development of collaborative font projects, to support the font
creation efforts of academic and linguistic communities, and to
provide a free and open framework in which fonts may be shared and
improved in partnership with others.

The OFL allows the licensed fonts to be used, studied, modified and
redistributed freely as long as they are not sold by themselves. The
fonts, including any derivative works, can be bundled, embedded,
redistributed and/or sold with any software provided that any reserved
names are not used by derivative works. The fonts and derivatives,
however, cannot be released under any other type of license. The
requirement for fonts to remain under this license does not apply to
any document created using the fonts or their derivatives.

DEFINITIONS
"Font Software" refers to the set of files released by the Copyright
Holder(s) under this license and clearly marked as such. This may
include source files, build scripts and documentation.

"Reserved Font Name" refers to any names specified as such after the
copyright statement(s).

"Original Version" refers to the collection of Font Software
components as distributed by the Copyright Holder(s).

"Modified Version" refers to any derivative made by adding to,
deleting, or substituting -- in part or in whole -- any of the
components of the Original Version, by changing formats or by porting
the Font Software to a new environment.

"Author" refers to any designer, engineer, programmer, technical
writer or other person who contributed to the Font Software.

PERMISSION & CONDITIONS
Permission is hereby granted, free of charge, to any person obtaining
a copy of the Font Software, to use, study, copy, merge, embed,
modify, redistribute, and sell modified and unmodified copies of the
Font Software, subject to the following conditions:

1) Neither the Font Software nor any of its individual components, in
Original or Modified Versions, may be sold by itself.

2) Original or Modified Versions of the Font Software may be bundled,
redistributed and/or sold with any software, provided that each copy
contains the above copyright notice and this license. These can be
included either as stand-alone text files, human-readable headers or
in the appropriate machine-readable metadata fields within text or
binary files as long as those fields can be easily viewed by the user.

3) No Modified Version of the Font Software may use the Reserved Font
Name(s) unless explicit written permission is granted by the
corresponding Copyright Holder. This restriction only applies to the
primary font name as presented to the users.

4) The name(s) of the Copyright Holder(s) or the Author(s) of the Font
Software shall not be used to promote, endorse or advertise any
Modified Version, except to acknowledge the contribution(s) of the
Copyright Holder(s) and the Author(s) or with their explicit written
permission.

5) The Font Software, modified or unmodified, in part or in whole,
must be distributed entirely under this license, and must not be
distributed under any other license. The requirement for fonts to
remain under this license does not apply to any document created using
the Font Software.

TERMINATION
This license becomes null and void if any of the above conditions are
not met.

DISCLAIMER
THE FONT SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO ANY WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT
OF COPYRIGHT, PATENT, TRADEMARK, OR OTHER RIGHT. IN NO EVENT SHALL THE
COPYRIGHT HOLDER BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
INCLUDING ANY GENERAL, SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL
DAMAGES, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF THE USE OR INABILITY TO USE THE FONT SOFTWARE OR FROM
OTHER DEALINGS IN THE FONT SOFTWARE.
```

## Anime4K (shaders embarqués)
Anime4K, © 2019-2021 bloc97, licence MIT. Neuf shaders GLSL de mpv (commit `7684e95`, `third_party/anime4k/`),
embarqués tels quels dans le lecteur pour l'agrandissement Anime4K (Vidéo > Modèle). https://github.com/bloc97/Anime4K

```
MIT License

Copyright (c) 2019 bloc97

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## lbpcascade_animeface (cascade de visages embarquée)
lbpcascade_animeface, © 2011 nagadomi, licence MIT (texte dans l'en-tête du fichier). Le fichier
`lbpcascade_animeface.xml` (commit `4433ab1`, `third_party/lbpcascade_animeface/`) est embarqué tel quel ; le
lecteur l'évalue avec son propre code (`src/media/face_cascade.cpp`), sans OpenCV, pour trouver la peau des
visages (option `face_skin`, éteinte par défaut). https://github.com/nagadomi/lbpcascade_animeface

```
The MIT License (MIT)

Copyright (C) 2011 by nagadomi@nurs.or.jp

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```

## Moteurs facultatifs téléchargés depuis l'écran de bienvenue
MoltenVK (Apache-2.0) sur Mac. TensorRT, CUDA et cuDNN sont sous les licences propriétaires de NVIDIA, que l'utilisateur accepte à l'écran avant le téléchargement.

## État de ce relevé
Licences des modèles et configuration de FFmpeg : vérifiées dans les dépôts amont et dans les scripts de construction. Les autres lignes sont celles annoncées par leurs projets, à relire au prochain relevé complet avec les fichiers de licence installés par vcpkg (`share/<port>/copyright`).
