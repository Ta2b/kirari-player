# Limiteur de flashs

« Limiter les flashs rapides » (`flash_guard`, coché par défaut) atténue à l'affichage les zones de l'image qui
clignotent assez pour déclencher une crise d'épilepsie photosensible. Il vaut pour toute source (SDR, PQ, HLG)
et toute sortie (HDR ou SDR), grade allumé ou non. La case est dans Vidéo > Image > Flashs, hors de la zone HDR
grisée en sortie SDR.

## Ce qui est dangereux

Les règles sont celles du testeur IRIS d'Electronic Arts (UIT-R BT.1702, tests de Harding), avec des seuils
30 % plus bas : IRIS juge pour une télévision au blanc de 200 cd/m², un écran HDR montre le blanc SDR plus haut
(265 cd/m² sur le QD-OLED de Tatoub) et ses hautes lumières bien au-delà. Les éclairs de nuit de Re:Zero S4E18
(3:37) restaient à 0,09 d'écart, sous le 0,1 d'IRIS, et Tatoub les voyait aveuglants.

- **Un flash** : deux transitions opposées de la luminance moyenne de l'image. Une transition compte si la
  moyenne varie dans un sens d'au moins 14 cd/m² (IRIS : 20) (écarts cumulés sur une seconde au plus) et que la plus
  sombre des deux images est sous 160 cd/m² ; un écart ne compte que si un quart de l'écran a changé
  (`media/flash_guard.h`, la transition d'IRIS).
- **Flash rouge** : la même chose sur la moyenne du rouge saturé (R/(R+V+B) ≥ 0,8, (R−V−B)×320), seuil 14 (IRIS :
  20).
- **Fréquence** : plus de trois flashs dans une seconde ; ou, sur cinq secondes, quatre transitions par
  seconde tenues quatre secondes (séquence longue, BT.1702 et IRIS).

## Où ça se mesure

- **Pré-analyse** (`media/shot_probe.h`) : chaque image lue d'avance donne une grille de 16 × 9 cases
  (`media/flash_cells.h`) en lumière linéaire, nits et rouge. La lumière est celle de la source (blanc SDR à
  203 cd/m²), comme IRIS : le grade amplifie un flash, il n'en crée pas. En SDR, la courbe est celle de sRGB,
  comme IRIS : un gamma 2,4 rapporté à la lumière moyenne perdait un quart de l'écart des gris sombres et
  laissait passer les flashs d'une scène de nuit (Re:Zero S4E18 à 3:38, rc.30).
  `FlashGuard` juge, `FlashDimmer` (`media/flash_dimmer.h`) décide le gain de l'image. Les gains vont au cache
  des plans (`shot_cache.h`, analyse 10).
- **Ingestion** (`media/live_scenes.h`) : là où la pré-analyse n'est pas encore passée, la même chose sur les
  4 × 4 zones des statistiques de la chaîne, sans le rouge, avec le retard de ce qui est déjà montré.

## Comment ça atténue

- Toute l'image baisse d'un même gain pour toute la séquence, comme les diffuseurs japonais baissent la lumière
  de tout un passage : l'écart entre l'image la plus sombre et la plus claire de la séquence ramené à 10 nits,
  jamais sous 20 %. Le gain ne fait que baisser jusqu'à la fin de la séquence ; un flash trop fort pour 20 %
  est plafonné en plus, image par image, au bas de la séquence plus 10 nits (10 de rouge), jamais sous 2 %.
  Un gain par case (la première version) faisait des taches qui bougeaient ; Tatoub a choisi l'image entière.
- Le gain ne fait que baisser la lumière, le même sur R, V et B : teinte et traits gardés.
- Bords : la pré-analyse connaît la séquence d'avance (elle rend chaque image 5,3 s après l'avoir lue, le temps
  de conclure une séquence longue). L'atténuation part de la coupe qui précède la première transition
  dangereuse de moins d'une seconde, sinon d'une rampe de 150 ms ; elle tient jusqu'à la coupe qui suit la fin
  de la séquence de moins de 4 s, sinon remonte en 1 s. Deux séquences à moins de 3 s n'en font qu'une. La
  rc.30 rendait la lumière entre deux rafales (Re:Zero S4E18 à 17:54), la rc.34 entre deux images claires
  (un plafond par image) et avant la fin de la scène.
- Le cache des plans porte la version de l'analyse (`kShotAnalysis`) : elle monte à chaque changement du
  limiteur, sinon une vidéo déjà vue garde ses anciens gains (rc.33).
- À l'écran (`render/flash_dim.h`) : un hook libplacebo sur RGB, avant Anime4K, la netteté et le grade, en
  lumière linéaire (une grille d'une case ; le hook en sait lire plusieurs). Le grade étire les hautes lumières : baisser la source
  baisse au moins autant l'éclat montré.
- Une image interpolée prend le plus bas des gains des deux sources qui l'entourent.

La première version (10 décembre 2026, v0.13.0-rc.29) jugeait la lumière du grade, un quart d'un champ de
10° (WCAG) et un contraste de Michelson au-dessus de 160 cd/m², case par case : le mouvement ordinaire de
l'anime passait pour des flashs (Sintel : 490 s marquées sur 888) et des cases étaient atténuées en
permanence. Remplacée le jour même par la transition d'IRIS et un gain unique.

L'ancien limiteur (pic du grade plafonné à 250 nits pendant une seconde, sortie HDR seule) est retiré : il
assombrissait toute l'image, réagissait après coup et laissait passer SDR, sources HDR et flashs rouges.

## Limites

- L'export ne l'applique pas.
- Les seuils sont ceux de la télévision (BT.1702) : un très grand écran proche, ou un écran HDR très lumineux,
  sort du cadre de la norme. Le limiteur reste une protection, pas une garantie médicale.

## Vérification

`tests/unit/media/flash_guard_test.cpp`, `flash_dimmer_test.cpp`, `tests/unit/render/flash_dim_gpu_test.cpp`.
IRIS (EA, compilé à part, réglages par défaut) sert d'oracle hors ligne. Sept clips de synthèse SDR 640 × 360,
24 i/s, et deux films d'animation libres, 10 décembre 2026 :

| Clip | IRIS | kirari |
|---|---|---|
| Plein écran noir/blanc, 5 Hz, 3 s | échec (flash) | atténué dès la première image |
| Plein écran, 2 Hz, 3 s | réussite avec avertissement | rien |
| Séquence longue, 2,5 Hz, 7 s | échec (séquence longue) | atténué dès le deuxième flash |
| Carré de 25 % de l'écran, 5 Hz | échec (flash) | atténué |
| Rouge saturé contre gris de même luminance, 5 Hz | échec (rouge) | atténué |
| Flash sombre 10 % ↔ 20 %, 5 Hz | réussite | rien |
| Carré de 10 % de l'écran, 5 Hz | réussite | rien |
| Sintel (Blender, 888 s) | réussite avec avertissement | 2 s atténuées (250,9–252,8 s) |
| Big Buck Bunny (Blender, 597 s) | réussite avec avertissement | rien |
| Re:Zero S4E18, 3:30–4:05 (nuit) | échec (flash) 3:38–3:40, avertissement dès 3:38 | 3:37,2–3:41,8 à 20 %, d'une coupe à l'autre |
| Re:Zero S4E18, 17:50–18:30 | échec (flash) 17:54–18:01 | 17:53,8–18:05, 5 à 20 %, sans remontée |
