# LUT 3D (.cube) du grade HDR anime

Le grade HDR anime (`docs/hdr-anime.md`) passe l'image par une pile de LUT 3D d'HDR (`anime_look_layers`,
`src/app/play/screen/look_catalog.cpp`), appliquée par `anime-hdr-look.hook` après le grade et avant le vrai noir
OLED. La pile enchaîne les LUT, chacune lue telle quelle et mélangée à son intensité (19 emplacements fixes :
11 LUT servent par défaut, 19 aux curseurs à 100, les autres sont à intensité 0 et sautés ; quatre textures, une
par fichier). Le lecteur la lit toujours dans une table de 129 points construite sur le GPU
(`render/look_table.h`, `look_table` posé par `live/chain_hdr.cpp`) : entre deux points, la table interpole la
pile entière au lieu de la parcourir, à quelques codes PQ au pire (12,7 sur 1 023 à 65 points, 7,5 à 129 ;
mesure cachée `mesure : écart de la table composée à la pile exacte` de `tests/unit/render`, audit A41-01), pour
quatre fois moins de GPU. La pile exacte, LUT par LUT dans le shader, ne revient que si le GPU refuse la table.
Un curseur du look ne change que des intensités, et la table se refait sur le GPU sans rien relire.
`--bake-looks` écrit une table de 65 points, pour un autre lecteur.

Une correction entoure la pile depuis novembre 2026 (`docs/hdr-anime.md`, « Niveaux à l'écran ») : sous RVB 48,
un pied adouci remplace le bas de la LUT de base, qui rendait noir tout ce qui était sous RVB 16. La dernière
passe ramène le blanc que la pile porte vers 6 300 nits sous la courbe de KWin, vers 70 % du pic de l'écran :
les curseurs de contraste et d'éclats le déplacent.

## La pile
Quatre fichiers de `data/luts/`, livrés dans un dossier `luts/` à côté du lecteur (Contents/Resources dans
Kirari.app) :

| Ordre | LUT | Intensité au réglage 0 |
|---|---|---|
| 1 | `HDR grading base ver.9.0 33 point.cube` | 1 |
| 2 | `HDR-contrast-Enhancement-L.cube` | 3/7 du contraste (×7 en tout) |
| 3 | `Highlight-Enhancement-L.cube` | ×1,5 |
| 4 | `skin fix.cube` | 1 |
| 5 | `HDR-contrast-Enhancement-L.cube` | les 4/7 restants du contraste |

Deux curseurs (Vidéo > Général, encadré Couleurs : `lut_contrast`, `lut_highlights` de `[colors]` dans `play.toml`, de −100 à 100)
règlent l'intensité du contraste et des éclats : −100 retire la LUT, 100 double son intensité. Une intensité
de plus de 1 devient des LUT entières, puis une partielle (`anime_look_mixes`).

Un fichier du même nom dans le dossier `luts` des données de l'utilisateur (Linux : `~/.local/share/kirari/luts`)
prend le pas sur celui du lecteur.

## Lecture des fichiers
- LUT 3D, `LUT_3D_SIZE` de 17 à 65, `DOMAIN_MIN`/`DOMAIN_MAX` et `LUT_3D_INPUT_RANGE` lus ; une LUT 1D ou un
  fichier illisible est refusé avec une ligne de journal « look : … » (`src/render/cube_lut.cpp`).
- Ce sont des LUT d'HDR, étalonnées en codes PQ BT.2020 : les codes PQ de l'image entrent directement dans la
  LUT. Sur une sortie SDR, la pile est coupée.
- Certaines LUT d'HDR rendent du noir pur hors de leur gamut d'entrée (un tiers du cube pour la LUT de base).
  Au chargement d'une LUT livrée, ces entrées sont recopiées du voisin valide le plus proche (le journal dit combien), pour que
  l'interpolation n'assombrisse pas les pixels du bord.

## Retiré
- Le choix et l'empilement de looks au menu, les looks « maison », et leurs clés de `play.toml`.
- Les 51 autres LUT du pack « HDR LUT ver.9.1 » et la pile cuite en une LUT (`HDR pile unique 65 point.cube`),
  que rien ne chargeait (0.10.0).
- Le grade adaptatif et ses clés.

## Origine et licence
Voir `data/luts/ATTRIBUTION.md` : auteur et licence non indiqués dans l'archive d'origine, redistribution sous la
responsabilité du propriétaire du dépôt.
