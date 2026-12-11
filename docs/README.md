# Documents

Commencer par [`GUIDE.md`](../GUIDE.md) à la racine (le guide de reprise). Le reste, court, décrit le code
actuel. Les anciens documents (audits, rapports datés, bilans, plans de versions) ont été retirés le 2 décembre
2026 ; ils restent dans l'historique git et sous l'étiquette `archive/docs-avant-tri`.

| Document | Sujet |
|---|---|
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | Modules, threads, journal, règles de code |
| [`moteurs.md`](moteurs.md) | Vulkan, backend CUDA (noyaux natifs), verdict des noyaux, livraison du module |
| [`interpolation.md`](interpolation.md) | Les moteurs du mouvement, les cadences, le mode Auto |
| [`temporalfix.md`](temporalfix.md) | La stabilisation temporelle avant SPAN |
| [`hdr-anime.md`](hdr-anime.md) | Le grade HDR anime, le détecteur d'éclats, la sortie HDR ou SDR, le grade à l'export |
| [`luts.md`](luts.md) | Les LUT 3D du grade |
| [`anime4k.md`](anime4k.md) | Anime4K, l'agrandissement en shaders des petites cartes |
| [`grain-av1.md`](grain-av1.md) | Le grain AV1 retiré au décodage, remis à l'écran |
| [`flashs.md`](flashs.md) | Le limiteur de flashs : règles BT.1702 et WCAG, atténuation par case à l'affichage |
| [`menu-et-infobulles.md`](menu-et-infobulles.md) | Le menu à la manière de Dolphin, l'écriture des infobulles |
| [`bancs.md`](bancs.md) | Mesurer : témoin, banc des PR, nsys, banc de qualité |
| [`decisions.md`](decisions.md) | Décisions en vigueur, pistes mesurées et écartées, fonctions retirées |
| [`adr/`](adr/README.md) | Les ADR en vigueur : 0012 (lecteur simple), 0016 (nom), 0017 (refonte), 0018 (sortie de TensorRT) |
| [`signature-des-releases.md`](signature-des-releases.md) | Signer les releases et le manifeste des mises à jour |
| [`support.md`](support.md) | Journal et vidages pour un rapport de bogue |
| [`a-faire-1-0.md`](a-faire-1-0.md) | Ce qui reste avant la 1.0 |
