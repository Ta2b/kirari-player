# Grain AV1

Une source AV1 encodée avec synthèse de grain stocke une image débruitée et les paramètres du grain. Le lecteur
retire toujours ce grain au décodage : SPAN, la reprise des dessins tenus, TemporalFix et l'interpolation
travaillent sur l'image propre (le grain appliqué faisait tomber les paires reprises par SPAN de 99 % à 82 %).
L'écran remet ensuite le grain voulu par l'encodeur, à sa taille d'origine.

- Réglage **Grain** (Vidéo, 0 à 100 %, `[picture] grain`, en direct) : 0 % aucun grain, 100 % (le défaut)
  tout le grain de l'encodeur.
- Comment (`src/render/film_grain.cpp`, un hook libplacebo sur `RGB_INPUT`) : l'image est réduite à la taille de
  la source et repassée en YCbCr à sa profondeur, libplacebo y synthétise le grain, l'écart grainé − propre est
  agrandi (Catmull-Rom), dosé par le curseur et ajouté. Les images intermédiaires reçoivent un grain neuf.
- Mesuré (RTX 4070 Ti, Re:Zero réencodé en AV1 avec grain) : grain remis à 93 % de celui de FFmpeg, neutre en
  couleur, moyenne déplacée de moins de 0,2 niveau.
- Reste : l'export (il garde aujourd'hui le grain du décodeur) et le coût GPU, à chronométrer.
