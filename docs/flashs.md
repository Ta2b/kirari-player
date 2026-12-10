# Limiteur de flashs

« Limiter les flashs rapides » (`flash_guard`, coché par défaut) atténue à l'affichage les zones de l'image qui
clignotent assez pour déclencher une crise d'épilepsie photosensible. Il vaut pour toute source (SDR, PQ, HLG)
et toute sortie (HDR ou SDR), grade allumé ou non.

## Ce qui est dangereux

Les règles suivent UIT-R BT.1702-3 et WCAG 2.2 (critère 2.3.1), comme le testeur IRIS d'Electronic Arts :

- **Un flash** : deux transitions opposées de luminance. Une transition compte si la case change d'au moins
  20 cd/m² et que la plus sombre des deux est sous 160 cd/m² ; au-dessus, si le contraste de Michelson
  dépasse 1/17 (`flash_step`, `media/flash_guard.h`).
- **Flash rouge** : la saturation de rouge R/(R+V+B) ≥ 0,8 d'un côté, et un écart de (R−V−B)×320 d'au moins
  20 (la formule d'IRIS).
- **Surface** : au moins 25 % d'un champ de 10° vu à distance normale, soit un tiers de l'écran sur un tiers
  (`flash_area`) ; plus 25 % de l'écran entier.
- **Fréquence** : plus de trois flashs dans une seconde ; ou, sur cinq secondes, quatre transitions par
  seconde tenues quatre secondes (séquence longue, BT.1702 et IRIS).

## Où ça se mesure

- **Pré-analyse** (`media/shot_probe.h`) : chaque image lue d'avance donne une grille de 16 × 9 cases
  (`media/flash_cells.h`) en lumière linéaire, nits et rouge. La lumière est celle que l'écran montre : la
  source fois le gain du grade HDR anime (`flash_gain_of`), 1 sans lui ou pour une source PQ ou HLG.
  `FlashGuard` juge, `FlashDimmer` (`media/flash_dimmer.h`) décide un gain par case. Les gains vont au cache
  des plans (`shot_cache.h`, `AJPSHOT8`).
- **Ingestion** (`media/live_scenes.h`) : là où la pré-analyse n'est pas encore passée, la même chose sur les
  4 × 4 zones des statistiques de la chaîne, sans le rouge, avec le retard de ce qui est déjà montré.

## Comment ça atténue

- Seules les cases qui clignotent baissent, jusqu'à ce que leur écart passe sous les seuils avec une marge
  (10 nits, 10 de rouge), jamais sous 2 % ; une case calme garde toute sa lumière, l'image reste explosive
  ailleurs.
- Le gain ne fait que baisser la lumière, le même sur R, V et B : teinte et traits gardés.
- Rampes : la pré-analyse connaît la séquence d'avance (elle rend chaque image 5,3 s après l'avoir lue, le
  temps de conclure une séquence longue) ; l'atténuation commence 150 ms avant la première transition
  dangereuse, tient la séquence, puis remonte en 500 ms.
- À l'écran (`render/flash_dim.h`) : un hook libplacebo sur RGB, avant Anime4K, la netteté et le grade, en
  lumière linéaire, gain bilinéaire entre les cases. Le grade étire les hautes lumières : baisser la source
  baisse au moins autant l'éclat montré.
- Une image interpolée prend le plus bas des gains des deux sources qui l'entourent.

L'ancien limiteur (pic du grade plafonné à 250 nits pendant une seconde, sortie HDR seule) est retiré : il
assombrissait toute l'image, réagissait après coup et laissait passer SDR, sources HDR et flashs rouges.

## Limites

- L'export ne l'applique pas.
- Les seuils sont ceux de la télévision (BT.1702) : un très grand écran proche, ou un écran HDR très lumineux,
  sort du cadre de la norme. Le limiteur reste une protection, pas une garantie médicale.

## Vérification

`tests/unit/media/flash_guard_test.cpp`, `flash_dimmer_test.cpp`, `tests/unit/render/flash_dim_gpu_test.cpp`.
IRIS (EA, compilé à part, réglages par défaut) sert d'oracle hors ligne. Sept clips de synthèse SDR 640 × 360,
24 i/s, 10 décembre 2026 :

| Clip | IRIS | kirari |
|---|---|---|
| Plein écran noir/blanc, 5 Hz, 3 s | échec (flash) | atténué dès la première image |
| Plein écran, 2 Hz, 3 s | réussite avec avertissement | rien |
| Séquence longue, 2,5 Hz, 7 s | échec (séquence longue) | atténué dès le deuxième flash |
| Carré de 25 % de l'écran, 5 Hz | échec (flash) | atténué |
| Rouge saturé contre gris de même luminance, 5 Hz | échec (rouge) | atténué |
| Flash sombre 10 % ↔ 20 %, 5 Hz | réussite | rien |
| Carré de 10 % de l'écran, 5 Hz | réussite | atténué : la règle du champ de 10° (WCAG), plus stricte qu'IRIS |
