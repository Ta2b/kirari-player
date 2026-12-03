# LUT 3D d'HDR (« HDR LUT ver.9.1 », dossier « HDR grading ver.9.0 »)

Quatre fichiers `.cube` (LUT 3D, 33 points, générés par DaVinci Resolve : en-tête `TITLE "Generate by Resolve"`),
tels quels, octet pour octet, ceux que charge le grade HDR anime : `HDR grading base ver.9.0 33 point.cube`,
`HDR-contrast-Enhancement-L.cube`, `Highlight-Enhancement-L.cube` et `skin fix.cube`. Les 51 autres fichiers du
pack, que le lecteur ne chargeait pas, sont retirés depuis la 0.10.0.

## Provenance
- Ajoutés au dépôt le 2026-10-31, sur instruction directe de son propriétaire (Ta2b), depuis l'archive
  « HDR LUT ver.9.1.zip » qu'il a fournie.
- **Source retrouvée** : la chaîne YouTube d'étalonnage HDR d'anime liée aux comptes X ColourHdr et AnimeHdr ;
  la description de la vidéo https://www.youtube.com/watch?v=sV4jdh3voXo (mise à jour du 21 septembre 2025)
  donne le lien de téléchargement « download HDR LUTs ver.9.1 » (DaVinci Resolve Studio 20, ST 2084, BT.2020).
- **Licence : aucune.** La description ne donne ni licence ni autorisation de redistribuer. Le propriétaire du
  dépôt répond de leur redistribution en attendant une autorisation écrite de l'auteur (contact donné dans la
  description de la vidéo) ; si l'auteur s'y oppose, retirer ce dossier et faire télécharger les fichiers depuis
  son lien.

## Usage dans le lecteur
Ce sont des LUT d'HDR (étalonnées pour des codes PQ BT.2020) : le lecteur les applique en sortie HDR et coupe la pile
en sortie SDR (docs/luts.md). Les fichiers se déposent aussi à la main dans le dossier `luts` des données du lecteur.
