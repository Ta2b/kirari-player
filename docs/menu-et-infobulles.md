# Le menu et ses infobulles

Le menu des paramètres suit celui de Dolphin (l'émulateur GameCube et Wii) : chargé d'options techniques mais
lisible, avec des infobulles qui expliquent, puis disent l'impact. Ce document dit ce qu'on en reprend, d'après
leur source (`Source/Core/DolphinQt/Config/Graphics/*Widget.cpp`, `Config/ToolTipControls`,
`Config/ConfigControls`), et la règle d'écriture des nôtres. Le code : `src/app/play/ui/menu` (`panel_tip.*`,
`kPages` dans `settings_panel.cpp`).

## Ce que fait Dolphin

**Rangement.** Les graphismes tiennent en quatre onglets : Général, Améliorations, Hacks, Avancé. Chaque onglet
est fait d'encadrés titrés de quatre à huit réglages (« Embedded Frame Buffer (EFB) », « Texture Cache »,
« Shader Compilation »). L'ordre va du réglage que tout le monde touche (moteur, résolution) au réglage de
dépannage (Avancé > Debugging, Experimental en dernier). Les hacks forment un onglet à part, avec un vocabulaire
d'interrupteurs (« Skip », « Ignore », « Defer ») : on sait qu'on échange de la fidélité contre de la vitesse.

**Un réglage est lié à sa clé.** Chaque case est un `ConfigBool(label, Config::Info<bool>, layer)` : le libellé, la
clé de l'INI et sa valeur par défaut (`Info{{System::GFX, "Hacks", "EFBAccessEnable"}, false}`) en un seul
objet. La lecture, l'écriture et le rafraîchissement viennent de la classe commune `ConfigControl`, et un réglage
qui diffère de la base s'affiche en gras. Ajouter une case, c'est une ligne de widget, une clé et une
description. C'est le modèle du registre déclaratif prévu pour notre menu.

**L'infobulle.** Elle s'ouvre après 300 ms (`TOOLTIP_DELAY`) dans une bulle (`BalloonTip`), avec le nom du
réglage en gras comme titre (`SetTitle`) et la description (`SetDescription`). Les descriptions sont regroupées
dans une fonction `AddDescriptions()` par onglet, séparées du placement des widgets.

## L'anatomie d'une infobulle Dolphin

Trois paragraphes, toujours dans cet ordre :

1. **Ce que ça fait**, en une phrase, au présent, verbe d'action en tête :
   « Ignores any requests from the CPU to read from or write to the EFB. »
2. **Le prix et le gain**, concrets : ce qui s'améliore, ce que ça coûte (GPU, vitesse, attente), ce qui peut
   casser et à quelle fréquence. Les quantificateurs sont honnêtes et gradués : « greatly », « slightly »,
   « a small number of games », « rarely », « has no impact on performance ». Quand une option en écarte une
   autre, c'est dit (« If this setting is enabled, GPU Texture Decoding will be disabled »).
3. **« If unsure, … »** en couleur d'accent : la valeur à garder quand on ne sait pas. Presque toutes les cases l'ont.

Pour une liste, chaque choix a sa ligne en gras avec son coût entre crochets (« **Bicubic** – [16 samples] »), puis
son usage (« Good when rescaling between close resolutions »). Pour un réglage grisé, la raison s'ajoute à la
description au moment de l'affichage (« The %1 backend doesn't support… », « disabled by Arbitrary Mipmap
Detection »). Le jargon est développé une fois (« embedded frame buffer (EFB) ») ; un hack se dit hack.

## La règle de nos infobulles

Notre `panel::tip` a déjà la mise en page de Dolphin : titre en gras, description, lignes « Vitesse » et
« Impact sur la qualité », recommandation en bleu, mode d'application en ambre (`split_tip`). Ce qui change, c'est
l'écriture, à suivre pour la réécriture de fin de plan :

- **Phrase 1, ce que ça fait**, pour un spectateur d'anime et pas pour un ingénieur : « Ajoute des images entre
  celles de l'anime », pas « interpole par flux optique ». Un sigle se développe la première fois.
- **Phrase 2, ce qu'on voit**, dans l'expérience : plus fluide, plus net, moins de scintillement, une attente au
  premier lancement, un artefact possible et dans quel cas (panoramiques, textes incrustés).
- **Les chiffres**, là où Dolphin reste qualitatif : `Speed:` et `Quality impact:` portent une mesure quand on en
  a une (« environ −30 % d'images par seconde sur une RTX 4070 Ti en 1080p », « +400 Mio de mémoire vidéo »),
  avec la carte. Sans mesure, un mot gradué (« négligeable », « léger », « fort »), jamais un chiffre inventé.
  La mémoire vidéo est un champ à part quand elle compte (GMFSS, 4K).
- **Les liens entre réglages** : ce que la case désactive, ce qui la grise, sur quelle carte elle apparaît.
- **`Recommended:`** sur chaque réglage, comme le « If unsure » de Dolphin, avec la condition quand il y en a une
  (« activé avec une RTX 40 »).
- **Le mode d'application** vient de l'entrée (`panel::Apply`), pas du texte : ne jamais écrire « au redémarrage »
  dans la description.
- Une liste : une ligne en gras par choix, son coût, son usage, comme les rééchantillonneurs de Dolphin.
- Court : trois à six lignes à 28 caractères de large. Ce qui ne tient pas va dans la documentation.

## Pour le registre déclaratif

Chaque réglage devient une entrée : clé de `play.toml`, libellé, infobulle, page et encadré, condition
d'affichage (par exemple « RTX sous TensorRT », écrite une fois), raison de grisage, mode d'application, et nature
(réglage ou essai, les essais allant dans Avancé). Comme `ConfigControl`, une fonction commune dessine la case,
son infobulle et son badge à partir de l'entrée, et un réglage qui diffère du défaut peut s'afficher en gras. Un
test vérifie que chaque entrée a sa traduction, sa recommandation et son mode d'application.
