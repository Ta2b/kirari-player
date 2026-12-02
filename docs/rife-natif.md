# RIFE natif (le défaut sur NVIDIA, `--no-rife-native` pour l'éteindre)

Novembre 2026. L'encodeur et les convolutions des blocs de RIFE fusionné ([`rife-fusionne.md`](rife-fusionne.md))
par nos propres noyaux CUDA, à la place des six moteurs TensorRT, ou de ceux d'entre eux qu'ils battent : l'essai au
chargement choisit morceau par morceau. La colle entre blocs, les warps et la fin
(`nets/rife/fused_kernels.cu`, `kernels/warp/warp.*`) ne changent pas : le natif lit et écrit les mêmes tampons, dans les mêmes
formats (X et Y en HWC8), sans reformatage. La première couche native des deux derniers blocs peut
calculer sa colle à la volée, à demi-taille ou en pleine résolution. L'encodage d'une image reste
calculé une fois pour deux paires, le tri des paires, l'Auto et `held_pair` ne voient aucune différence.

Cible : RIFE 4.25 ×2 sur la RTX 4070 Ti à 23 % d'occupation ou moins (environ 5,3 ms par image créée), contre 30 %
aujourd'hui (6,9 ms) et 23 % pour le RIFE natif de mpv AnimeJaNai ; 50 dB ou plus contre TensorRT FP16.

## Pourquoi pas TensorRT ici

TensorRT est le meilleur outil pour les gros calculs réguliers (un transformeur comme GMFlow, de grosses
multiplications de matrices) et reste notre référence de justesse. Les convolutions de RIFE sont l'inverse :
petites (16 à 192 canaux, de 30 × 18 à 960 × 576 pixels), limitées par la mémoire et par la latence des
lancements. TensorRT y perd sur trois points que le profil Nsight de novembre montre (4,03 ms d'IFNet par paire
contre 3,28 ms pour les noyaux faits main d'AnimeJaNai) : il choisit des noyaux de génération Turing (`sm75 stage1`)
sur une carte Ada, il garde des sommes en f32 (moitié du débit des tensor cores d'une GeForce), et il ne fond pas
le résiduel des ResConv dans la convolution. Le natif supprime aussi la construction des six moteurs au premier
lancement (47 s), dès qu'on n'a plus besoin d'eux comme référence.

Le mélange reste juste pour GMFSS : GMFlow sous TensorRT, le reste natif
(`/mnt/project-files/chantier-natif/gmfss-natif.md`).

## Ce que font les noyaux

`kernels/conv/conv.cuh` (une famille de convolutions, espace de noms `conv_native`), `kernels/conv/pick.cu` (les formes
instanciées et les formes à essayer), `kernels/conv/weights.cu` (poids repliés, rangés en fragments B),
`nets/rife/plan.h` (une couche), `kernels/conv/bench.cu` (le banc du réglage), `nets/rife/glue.cu` (la
première couche du dernier bloc, entrée calculée à la volée par la colle de `nets/rife/fused.cuh`),
`nets/rife/finish.cu` (la dernière couche du dernier bloc, fin comprise, par les fonctions de `nets/rife/fused.cuh`),
`nets/rife/net.cu`
(le réseau), `rife_native_trial.cpp` (l'essai morceau par morceau), `nets/rife/native.cpp` (le choix du mélange),
`nets/rife/native.cpp` (la chaîne pour l'essai), `prepare/rife_native.h` (les poids lus dans les morceaux ONNX).

- **mma.sync FP16**, sommes en f16, mixtes ou f32 selon l'essai ; m16n8k16 dès sm_80, deux m16n8k8 sur sm_75
  (Turing), mêmes fragments. Mixtes : chaque prise (Kc produits au plus) s'accumule en f16, au débit plein des
  tensor cores des GeForce, puis s'ajoute en f32 ; l'arrondi f16 ne porte plus sur les 9 · cin produits de la
  couche. Simulé sur une couche 3 × 3 (activations après LeakyRelu, poids N(0, 1/K)) : f16 de 56 à 67 dB contre
  la somme exacte selon cin, mixtes de 69 à 74 dB, f32 au-delà de 130 dB ;
- **tuile en mémoire partagée** de 8 × 32 ou 4 × 32 pixels (deux lignes par warp ou une ; une seule en pas 2),
  halo compris, copiée par `cp.async` au pas Kc + 8 (les lignes d'un `ldmatrix` sur des banques distinctes en pas
  1) ; les canaux d'entrée par tranches de Kc = 16, 32 ou 64 pour rester sous 48 Ko, ceux de sortie par tuiles de
  16, 32 ou 64 (blockIdx.z ; 64 en sommes f16 seulement). La forme de chaque couche est réglée au chargement
  (plus bas) ;
- **ResConv fondu** : le bêta est replié dans les poids et le biais au chargement, l'addition résiduelle et le
  LeakyRelu se font à l'écriture de la sortie ; deux tampons alternent, l'entrée reste lisible ;
- **transposée 4 × 4 de pas 2** en quatre convolutions 2 × 2, une par phase de sortie, écrites directement dans Y
  au pas 56 ; celle de l'encodeur (4 canaux) en une convolution 3 × 3 à 16 sorties (phase · 4 + canal) qui écrit
  les quatre canaux contigus par pixel. Les colles lisent les quatre composantes de chaque prise ensemble.
  Les encodeurs TensorRT restent planaires. Sur les deux RIFE livrés, la comparaison des deux rangements
  retrouve les mêmes codes RGB jusque dans la chaîne mixte à 640 × 384. À 1080p, la passe CUDA de 4.25
  gagne 0,04 à 0,05 ms dans deux alternances sous composition HDR. La cadence composée varie entre passages ;
- **première couche de l'encodeur** lue dans les trois plans de l'image d'entrée, sans copie. Sur Ada, sa
  variante compacte à sommes FP32 utilise K8 par prise. Les trois produits RGB gardent leur emplacement
  et les neuf prises gardent leur ordre. À 1920 × 1088 sur RTX 4070 Ti, le banc isolé donne environ
  35,6–35,8 → 27,3–27,4 µs contre la variante compacte K16, avec les mêmes codes FP16 pour les poids
  RIFE 4.25 et RIFE 4.22 lite. L'identité est aussi vérifiée sur des images de l'extrait et sur des
  tuiles partielles. Une fusion des deux premières couches sur une tuile avec halo conserve leurs
  codes. À 1920 × 1088, ce candidat donne 88,8 µs contre 68,6 µs pour les deux lancements de
  référence du Lite. Il reste au banc.
- **entrée du dernier bloc à la volée** (`nets/rife/glue.cu`). En pleine résolution (d = 1), X du dernier bloc
  pèse 64 octets par pixel, soit 134 Mo en 1920 × 1088 : la colle l'écrivait, sa première couche le relisait
  (0,363 ms à elle seule sur la 4070 Ti, à 75 % de la bande passante). Cette couche, une 3 × 3 de pas 2 de 32
  canaux (28 utiles) vers 16 (ou 32 selon le modèle), peut calculer X sur sa tuile d'entrée (65 × 9 pixels pour
  32 × 4 sorties) :
  - elle relève les Y des blocs précédents comme la colle, puis appelle les mêmes fonctions qu'elle
    (`nets/rife/fused.cuh`), donc les mêmes arrondis ;
  - elle somme ensuite comme la forme 16/16 d'une ligne par warp : même tuile, même ordre ;
  - X tient en deux tranches de 16 canaux, calculées l'une après l'autre ; la seconde refait le flot, peu
    coûteux. Cela donne 28 Ko de tuile et au plus 15 Ko de relèvement (des échelles d'au moins 2 avant le
    dernier bloc, sinon la colle reste à part), pour deux blocs par multiprocesseur ; un seul sur Turing (64 Ko)
    sauf pour 4.25 lite ;
  - seul le flot accumulé (8 octets par pixel) part dans X, pour la fin ; chaque pixel l'est une seule fois,
    par la tuile qui le possède (vérifié hors carte de 2 × 2 à 300 × 257).

  Le trafic attendu tombe de 268 Mo (écrire X, puis le relire) à environ 75 Mo (les images et les encodages warpés,
  le flot, la sortie de la couche). La colle du dernier bloc ne passe plus quand un réseau natif fait ce bloc à la
  volée. L'essai mesure aussi chaque réseau avec la colle à part puis sa première couche réglée, et garde la plus
  rapide des deux (le journal donne les deux temps) : sur une carte où la colle à la volée perd, le dernier bloc
  reste natif. Le relèvement réserve, par source d'échelle s, au plus `glue_capacity(s, d)` pixels de Y. Cette borne
  est vérifiée sur 11 millions de tuiles (tailles de 32 à 2176 lignes, échelles 1 à 32) et atteinte sans être
  dépassée. La colle de TensorRT appelle les mêmes fonctions : sa SASS ne change que par l'arithmétique d'adresses,
  avec les mêmes opérations flottantes. Il existe 12 noyaux (sommes × 3 ou 4 blocs d'avant × tuile 16 ou 32), à 160
  registres au plus (sm_120), sans débordement pour d = 1.

  Un essai met en mémoire partagée les encodages HWC4 dans deux fenêtres centrées sur le flot RIFE
  de la tuile D1, avec une marge de deux pixels et un repli en mémoire globale hors fenêtre. Les
  sorties et le flot compact sont identiques octet pour octet. Sur RTX 4070 Ti, les trois champs
  960 × 544 issus d'une émulation RIFE sur des paires de luma donnent environ 78 → 111 µs, hors
  premiers rejeux plus lents. Le cache réclame 7 696 octets partagés de plus par bloc CUDA. Le
  candidat reste hors du lecteur. La prélecture L1 guidée par le NVOF 4 × 4, testée sur les mêmes
  champs, conserve aussi tous les codes FP16. Les minima mesurés augmentent de 1,6 à 6,0 µs
  selon la paire. Le précalcul des axes bilinéaires, rangés dans le rembourrage de la tuile,
  conserve également les codes. Ses temps varient entre les rejeux à pleine taille et augmentent
  sur les panoramiques. Ces deux candidats restent au banc.
- **colle à demi-taille pour l'avant-dernier bloc**. L'essai du réseau compare aussi les deux chemins
  quand d = 2. Il garde un choix indépendant et l'inscrit dans le verdict en cache avec celui du
  dernier bloc. Sur RTX 4070 Ti avec RIFE 4.25 à 1920 × 1088, l'essai FP16 de ce bloc a donné
  0,617 ms à la volée et 0,678 ms à part. Le seuil de la chaîne reste à 45 dB et le mélange retenu
  a mesuré 48,5 dB. Les passages 4K HDR n'ont pas établi de gain de cadence reproductible.

  Sur Ada, la voie FP16 avec encodages HWC4 traite désormais 16 × 4 sorties par bloc CUDA (128 fils),
  avec une tuile d'entrée de 33 × 9 pixels. Elle calcule d'abord les flots des quatre prises pleine résolution,
  les garde en mémoire partagée, puis applique le warp. Elle conserve les arrondis et l'ordre des sommes
  du noyau de référence. À 1920 × 1088, la colle produit logiquement X de 960 × 544 × 28, prolongé de
  quatre canaux nuls pour la convolution 3 × 3 de pas 2. La sortie de la couche est HWC32 de taille
  480 × 272. Les deux noyaux fusionnés évitent déjà d'écrire et de relire X en mémoire globale.

  Banc CUDA synthétique isolant cette couche sur RTX 4070 Ti, en alternance avant/après/après/avant.
  Les médianes passent de 513–536 à 276–283 µs pour RIFE 4.25 (sources d'échelles 8, 8, 4)
  et de 433–468 à 261–262 µs pour RIFE 4.22 lite (8, 4). Les sorties sont identiques octet pour octet
  à 1920 × 1088 ainsi que sur des tuiles partielles à 208 × 144, y compris avec des échelles dynamiques
  et le chemin de repli en plans. Le banc mesure le noyau sans présentation ni composition de fenêtre.

  Sur deux vrais tenseurs à 1920 × 1088, deux prises bilinéaires voisines partagent souvent des texels.
  Une variante réutilise les deux adresses communes et conserve la contraction FMA du témoin. Les
  sorties de convolution restent identiques au bit. Avec une copie de 16 Mio entre les rejeux pour
  sonder la pression du cache, le ratio ABBA médian ralentit de 3,5 % pour Lite et de 6,5 % pour 4.25.
  Le partage reste au banc.

  Un essai Winograd F(2 × 2, 3 × 3) sur un ResConv D2 de 64 canaux réduit d'environ 26 à 27 % l'erreur
  RMS face à la convolution directe à sommes FP32. En revanche, sur RTX 4070 Ti et à 240 × 136,
  sa médiane passe à 33,8–34,0 µs contre 25,5–25,8 µs pour le meilleur des deux réglages directs
  à sommes FP16. Le noyau Winograd reste hors du lecteur.

  Le préfixe de flot FP16 calculé par D2 couvre déjà tous les pixels pleine résolution. Un banc
  le stocke en HWC4 (16,7 Mo à 1920 × 1088) pour que D1 ajoute seulement le dernier flot. Les
  deux sorties de convolution et le flot compact sont identiques octet pour octet. Sur les entrées
  synthétiques à 1920 × 1088, le temps combiné des deux noyaux passe de 831 à 849 µs en 4.25 et
  de 726 à 748 µs en Lite. Une copie de 16 Mio intercalée pour sonder la pression du L2 creuse
  l'écart. Cet essai reste hors du lecteur.
- **fin dans la dernière couche** (`nets/rife/finish.cu`). La transposée du dernier bloc écrivait Y (52 canaux,
  56 rangés, à la moitié de la pleine résolution : 58 Mo en 1920 × 1088), dont fused_finish ne relisait que les
  20 premiers (le flot du bloc et le masque, en quatre parités). Quand la forme réglée de cette couche n'a pas de
  K découpé et qu'un noyau existe pour sa tranche et ses lignes par warp (sommes f16 ou f32), elle ne calcule plus
  que sa première tuile de 32 canaux et fait la fin dans son épilogue, depuis la mémoire partagée où elle a rangé
  sa sortie : mêmes sommes, même arrondi FP16 qu'à l'écriture de Y, puis les fonctions de fused_finish
  (`nets/rife/fused.cuh`). Sortie identique au bit à « transposée puis fused_finish » (émulateur sur processeur, sept
  cas : sommes, tranches, lignes, image et mouvement, fenêtre et Catmull-Rom, grille qui ne tombe pas juste) ; Y
  n'est pas écrit. L'essai par morceau écrit toujours Y. L'essai chronomètre la passe retenue avec la fin fondue
  et avec la fin à part, et garde la plus rapide (ligne « fin du dernier bloc » du journal) ; la passe comparée
  part de sorties à NaN, pour qu'un pixel oublié ne garde pas la valeur de TensorRT. Neuf noyaux, sans
  débordement de sm_75 à sm_120.

  Dans la variante FP16 qui partage les quatre phases sur Ada à 1920 × 1088, la fin ne calcule que trois
  fragments de huit canaux par phase, car elle ne lit que les 20 premiers canaux de Y. Elle consomme
  22 464 octets de mémoire partagée contre 26 560 et supprime un quart des instructions MMA de la tête.
  Le banc CUDA apparié sur RTX 4070 Ti donne 67–69 → 59–67 µs en sortie mouvement et 181–187 → 159–171 µs
  en sortie image. Flots, masque et image bilinéaire sont identiques octet pour octet à 1920 × 1088,
  de même que l'image Catmull-Rom avec recadrage à 208 × 144. Le chemin générique conserve sa tuile de
  32 canaux.
- **pas 2 sans conflit de banques** : la tuile d'entrée est rangée colonnes paires puis impaires, les 16 lignes
  d'un `ldmatrix` restent des pixels voisins (au pas 2 brut, deux lignes tombaient sur les mêmes banques) ;
- **fragments B préchargés** : les poids du pas k suivant se lisent pendant les mma du pas courant ;
- **K découpé sur les petites grilles** : une couche dont la grille fait moins de deux vagues (les blocs
  grossiers, 30 × 17 pixels au 1/32 de 1080p, ne donnaient que 36 blocs de calcul pour 60 SM) peut répartir ses
  prises × tranches entre plusieurs blocs, sommes partielles en f32, puis `reduce_kernel` ajoute le biais, le
  résiduel et l'activation ;
- **précision par couche** : le corps d'un morceau et sa tête (la dernière couche : flot et masque d'un bloc,
  encodage de l'encodeur) peuvent sommer différemment, la tête plus finement.

Rien n'est propre à 4.25 : les couches se lisent dans les morceaux ONNX de la découpe (`rife_native_layers`, une
chaîne Conv, activation, Mul, Add, ConvTranspose), donc 4.22 lite, 4.26 et 4.25 lite (poids déjà permutés) passent
par le même code. Une structure inconnue est refusée et TensorRT garde la chaîne.

### Flot de D1 reconstruit dans la tête

Une variante relit les quatre composantes du flot dans les sorties plus grossières.
Elle retire l'écriture et la relecture du tampon HWC4, soit 33,42 Mo logiques à
1920×1088. Elle conserve les Resize et additions FP16 dans leur ordre et laisse le
tampon empoisonné au banc. Les cinq plans de mouvement et les sorties RGB
bilinéaire et Catmull-Rom aux bords gardent tous leurs codes.

La reconstruction sur les deux lancements coûte 11 µs de plus pour Lite et 10 µs
pour 4.25 sans pression ajoutée. Avec 16 Mio lus entre les deux lancements, elle
gagne respectivement 41 et 20 µs. Transposer les quatre composantes dans la tuile
réduit encore la tête reconstruite de 6,9 et 4,1 µs au banc isolé.

En lecture avec SPAN Balanced FP16, les quatre passages de chaque modèle gardent
la même géométrie de colle et de tête par modèle. Les p50 du moteur Lite passent de
2,011 ms aux deux témoins à 2,025 et 2,591 ms. SPAN ralentit lui aussi lors du second
passage candidat. Pour 4.25, les p50 passent de 2,054–2,058 à 2,071–2,096 ms, et les
p95 de 2,852–2,876 à 2,858–2,895 ms. Wayland confirme 692 à 694 images nouvelles
dans chaque fenêtre centrale, à 165,00 i/s. La reconstruction reste au banc.

### Résiduel issu du halo en C32

Le ResConv FP16 Ada à K32 et une ligne par warp réutilise le centre du halo chargé pour
la convolution. Le noyau y écrit ses sorties après le biais arrondi en FP16, l'addition
FP32 du résiduel et l'activation. L'essai au chargement compare les codes au lancement
K32 précédent et conserve le plus rapide. Les autres formes gardent leur épilogue.
`KIRARI_AB_RIFE_RESIDENT=0` désactive le candidat au banc.

En lecture SDR à ×8, source 1080p à 23,976 i/s, quatre passages ABBA confirment 165,00 i/s
sur les deux modèles. Pour RIFE 4.25, le p95 du moteur passe de 2,769–2,870 à 2,636–2,637 ms,
avec des médianes de 2,112–2,142 et 2,109–2,124 ms. Pour 4.22 Lite, les médianes passent de
2,152–2,175 à 2,143–2,159 ms, avec un p95 variable. La variante C64 gagnait au microbanc,
mais les deux essais du lecteur avec C32 et C64 ensemble ralentissaient Lite de 0,032 et
0,037 ms en médiane. Le C64 garde donc sa forme précédente.

Un rangement partagé compact du C32 supprime les huit canaux de bourrage
et teste aussi huit lignes de sortie au lieu de quatre. Huit couches et
leurs sorties FP16 restent exactes, sur les activations réelles des deux
modèles et sur les bords. Sans charge mémoire ajoutée, le témoin donne
180,5–184,6 µs pour les huit couches, le compact 208,8–211,7 µs. Avec
16 Mio de lecture entre passages, les médianes restent en faveur du
témoin, 262,6–265,7 µs contre 282,0–287,8 µs. Le compact reste au banc.

Trois écritures directes du résiduel C32 retirent les deux barrières
d'épilogue. Elles conservent tous les codes mais la médiane reste vers
184–187 µs à chaque modèle. Sous charge mémoire, le meilleur choix change
selon le modèle et le passage. Une autre variante calcule deux lignes par
warp et partage un tiers des lectures de fragments A. À ordre MMA
et sortie identiques, elle ramène la résidence de cinq à trois blocs par SM
et coûte de 235 à 245 µs sans la charge ajoutée. Le lecteur conserve
la tuile 32×4.

Un autre ABBA combine RIFE 4.25 ×8 et SPAN Balanced 1080p vers 4K avec et sans
`--warp-l2`. Wayland confirme environ 1 188 images neuves à 165,00 i/s à chaque
passage. La médiane de la plage warp et mélange reste à 1,36 ms et son p95 passe de
2,27 à 2,30 ms quand le flot bénéficie de la réserve L2. Le réglage reste expérimental.

Un banc hors lecture regroupe les trois codes FP16 d'un pixel source dans un mot de 64 bits.
Les adresses des seize prises de Catmull-Rom, les FMA FP32 et la borne min/max sont identiques.
À quatre instants du ×8, la sortie 4K donne les mêmes 33 177 600 codes par instant vers le ring
et 24 883 200 vers un tenseur planaire. Un recadrage impair confirme les deux cibles. Vers le ring,
sept warps prennent 7,006 ms en médiane en plans et 4,719 ms avec les sources groupées. Ranger
les deux sources coûte 0,595 ms et laisse environ 0,211 ms par créneau du ×8. Le périmètre de ce
banc exclut la composition et l'attente de présentation.

Dans le lecteur CUDA, à ×8 avec SPAN Balanced 1080p vers 4K en plein écran, la médiane du
warp passe de 1,35–1,36 à 1,11 ms. Son p95 passe de 1,96–2,03 à 1,53–1,77 ms. En comptant
le rangement, le coût GPU moyen passe de 1,319–1,342 à 1,065–1,119 ms par warp. Wayland
confirme 165,00–165,08 i/s au témoin et 164,53–165,00 i/s avec les sources groupées. Le
lecteur compte une image manquée dans chaque passage groupé et aucune dans les témoins.

L'option « Warp RIFE 4K compact (essai) » est décochée par défaut dans Interpolation >
Avancé > Essais. `--debug --packed-warp` l'active pour une lecture de banc. Elle demande
un warp cubique 3840×2160 sur Ada et une cadence de ×3 ou
plus à l'ouverture. Le lecteur garde au plus deux sources rangées, soit 126,6 Mio. Une
écriture ou libération invalide la source correspondante. Le warp planaire prend le relais
sur une autre file, avec les calques fusionnés, le filtre matériel ou une allocation refusée.
Le binaire recompilé a confirmé 165,00 i/s à ×8 avec et sans l'option, puis repris le warp
compact après un saut en arrière. À ×2, il garde le chemin planaire.

Le relevage CRD 4×4 de D2 et la projection finale à phases appariées réduisent les lectures
et gardent les mêmes codes sur deux modèles et des recadrages. Leurs temps 1080p augmentent
toutefois de quelques microsecondes au banc. L'écriture CRD directe garde la parité et gagne
environ 5 µs sur la tête Lite 1080p. Dans le lecteur, le noyau passe de 88,8 à 82,8 µs en médiane.
Quatre passages sans trace tiennent 165,00 i/s confirmées, avec un p95 moteur environ 30 µs
plus haut sur les deux passages avec la tête directe. Un A/B sous trace montre un écart plus
prononcé. La tête directe reste au banc.

Sur les ResConv C32 de D1, le Winograd vertical F(3,3) calcule trois lignes en cinq points et
réduit les produits de convolution de 44 % avant les transformées. Avec les points ±0,625,
±1,5 et l'infini, l'erreur RMS face au direct à sommes FP32 passe de 0,000191 à 0,000145
sur l'activation réelle de 4.25, et de 0,000172 à 0,000122 sur celle de Lite. La permutation
des banques partagées garde les 4 177 920 codes sur chacun des deux modèles. Elle ramène
l'empreinte du F3 de 126 à 96 registres et de 19 744 à 17 024 octets partagés par bloc.
Même ainsi, le noyau prend 23,82 contre 22,97 µs sur 4.25 et 24,09 contre 23,23 µs sur Lite,
en médiane ABBA. Le F3 reste au banc.

## Comparaison avec le RIFE natif d'AnimeJaNai

Lu dans the-database/animejanai-inference (`src/native/gconv.cuh`, `gconv.cu`, `rife.cpp`), rien recopié. Même
famille de noyaux (mma.sync FP16 en sommes f16, tuile et halo en mémoire partagée, poids rangés en fragments B,
K par tranches de 16 à 64).

Là où nous faisons mieux :

- **la transposée de fin de bloc** : nous la calculons en quatre convolutions 2 × 2 (16 prises en tout) ; eux en
  quatre convolutions 3 × 3 dont une partie des poids est nulle (36 prises). Environ 2,2 fois moins de calcul
  sur cette couche ;
- **la réutilisation des poids** : un warp calcule 2 lignes × 32 colonnes (4 fragments A par fragment B lu),
  contre 1 ligne × 16 colonnes chez eux ; quatre fois moins de lectures de poids par mma ;
- **l'encodage gardé d'une paire à l'autre** (RIFE fusionné) : eux refont l'encodeur des deux images à chaque
  instant ;
- **Turing** : nos noyaux tournent dès sm_75 ; les leurs s'arrêtent (`__trap`) sous sm_80 ;
- **les sommes f16 bornées** au plus grand fini à l'arrondi, plutôt qu'un infini qui se propage.

Là où ils faisaient mieux, repris ici (mêmes idées, notre code) : le pas 2 rangé par parité de colonne, le K
découpé sur les petites grilles (leur `ksplit`), et la forme mesurée sur la carte au chargement (eux : 8, 4 ou 2
warps par convolution ; nous : tranche, tuile, une ou deux lignes par warp, K découpé ou non, jusqu'à 36 formes
par couche). Restent chez eux :

- **les sommes f16 partout**, sans porte : ils ne comparent pas leur sortie à une référence. La nôtre (45 dB
  contre TensorRT sur la chaîne) refusait le f16 de bout en bout (41,8 dB) et retombait sur le f32, à moitié du
  débit des tensor cores d'une GeForce : c'est surtout ce qui rendait notre natif plus lent que le leur. D'où la
  précision par morceau et par couche (plus bas) ;
- **l'occupation** : leur tuile prend moins de registres (16 accumulateurs contre 64 chez nous en CT = 64),
  donc plus de warps par SM pour cacher la latence. Les tuiles d'une ligne par warp (4 × 32, deux fois moins
  d'accumulateurs) s'en approchent ; le réglage choisit couche par couche ;
- **la colle** (hors de ces noyaux) : un seul rassemblement par bloc à sa propre échelle (`k_gather`), lot E
  du chantier AnimeJaNai.

## Essai au chargement

Par défaut sur NVIDIA depuis la séance PC du 19 novembre 2026 (4.25 ×2 en 2,51 ms par passe contre 3,40 pour
TensorRT, 4.22 lite en 2,95 contre 3,56 ; [`rife-bilan.md`](rife-bilan.md)) ; `--debug --no-rife-native` rend toute
la chaîne à TensorRT, `--rife-native` reste accepté. Les six moteurs TensorRT se construisent et se chargent comme
avant (en E/S HWC8).

**Verdict gardé** (`rife_native_verdict.h`) : l'essai complet coûte environ 4,5 s au chargement. Son verdict
(l'option de chaque morceau, la fin fondue ou à part, la chaîne contre TensorRT en dB, les formes exactes
des couches et la variante de colle du dernier bloc) se garde dans le dossier des
moteurs, un fichier `rife-natif-<empreinte>.verdict` par identité : carte (nom, architecture, UUID), version CUDA
du pilote, clé d'artefact de la chaîne (taille, variante, warp, plan, noms des moteurs TensorRT), empreinte des
sources du RIFE natif (`rife_*` et `kernels/warp/warp.*` du backend, prise à la configuration) et seuil. Au chargement
suivant, seuls les réseaux du mélange sont reconstruits avec les mêmes formes, sans chronométrage des variantes,
puis la chaîne passe une fois sur la paire de test et doit tenir,
contre TensorRT, au plus 1 dB sous la valeur du verdict ; sinon la chaîne revient à TensorRT et l'essai complet
se refait. Le format v3 est incompatible avec les anciens verdicts ; ils sont ignorés et le premier essai
v3 refait le réglage. Une forme absente ou devenue inapplicable entraîne également un nouvel essai.
Un verdict « TensorRT garde tout » se garde aussi. Effacer le fichier refait l'essai.

**Savoir lequel tourne** : l'affichage des statistiques dit « RIFE … fusionné » dans les deux cas (le « native »
de la même ligne est celui de SPAN). Le journal (`kirari.log`, `docs/support.md`) le dit au chargement : les lignes
« RIFE natif » donnent le temps et la justesse de chaque morceau, puis le verdict ; « RIFE natif refusé, TensorRT
garde la chaîne », ou un verdict dont toutes les options sont à 0, veut dire TensorRT. Aucune option ne force le
natif par-dessus l'essai.

### RIFE CUDA direct

Sur NVIDIA avec le backend TensorRT sélectionné, **Vidéo > Interpolation >
Avancé > Essais > RIFE CUDA direct** charge tous les blocs et l'encodeur RIFE
dans les noyaux CUDA. Le lecteur lit les poids des morceaux ONNX. Il ne
construit ni ne charge de plans TensorRT pour RIFE et ne lance ni réglage
chronométré ni comparaison avec TensorRT. Le chargement alloue les tampons,
envoie les poids et vérifie l'exécution de la chaîne CUDA. Si le modèle ou
la forme sont refusés, ce choix ne charge pas un moteur TensorRT à leur place.
Le réglage est décoché par défaut et s'applique au rechargement de la vidéo.
Les statistiques de lecture affichent « CUDA direct » quand ce chargement a réussi.
Le backend NVIDIA reste chargé pour la chaîne vidéo et les autres modèles.
Si l'échelle par paire ou le modèle léger des paires calmes est demandé, il
se charge aussi directement en CUDA. Si ce modèle secondaire est refusé, le
RIFE CUDA principal reste actif. Les refus mémorisés pour la séance restent
propres au mode de chargement.

Sur la RTX 4070 Ti en 1080p, avec des profils et caches vides, le chargement
du moteur direct a pris environ 0,15–0,17 s après la préparation du manifeste.
Pour cette taille sur Ada à 60 SM, le mode direct utilise des géométries
mesurées hors lecture et conserve les sommes FP32. La médiane GPU de
RIFE 4.25 passe de 3,67–3,87 à 3,07–3,11 ms et son p95 de 4,86–4,90 à
4,19–4,26 ms. Pour le Lite, la médiane passe de 3,34–3,44 à 2,99–3,03 ms
et le p95 de 4,61–4,63 à 4,04–4,08 ms. Les formes de référence restent
disponibles pour les autres tailles et cartes.

Sur trois paires réelles par modèle, l'écart maximal à la sortie image
FP16 est de 0,00171 sur [0, 1], avec un PSNR de 83,2 dB au pire.
En fenêtre Wayland avec SPAN Balanced FP16, le module final confirme 693
images nouvelles à 165,00 i/s sur le segment central pour chacun des
deux modèles. Les médianes GPU sont d'environ 3,17–3,18 ms pour RIFE
et 8,27–8,28 ms pour SPAN dans ces passages.

Retirer la fusion d'entrée du dernier bloc fait remonter la médiane du moteur
de 3,21–3,34 à 4,48–4,49 ms pour 4.25 et de 3,11–3,22 à 4,31–4,43 ms pour Lite
dans des passages alternés avec SPAN Balanced FP16. En gardant la fusion,
une variante qui sépare le calcul du flot et du warp dans la tuile produit
les mêmes 37 601 280 valeurs RGB sur six sorties. Le p95 du Lite baisse
de 4,45–4,49 à 4,21–4,30 ms sur le premier extrait, puis varie de 4,40 à
4,66 ms contre 4,53 ms sur le second. La variante reste au banc.

Sur la RTX 4070 Ti, les huit résidus du dernier bloc CUDA direct reprennent
maintenant le centre du halo déjà chargé en mémoire partagée. Ils conservent
les sommes FP32 et leur calendrier K32. Le banc des huit résidus passe
d'environ 302 à 280 µs sur les deux modèles sans pression de cache ajoutée.
Les sorties de six interpolations réelles sont identiques bit à bit.
Dans le lecteur avec SPAN Balanced FP16, le p95 GPU passe de 4,55–4,74 à
4,52–4,66 ms pour 4.25 et de 4,65–4,67 à 4,51–4,58 ms pour Lite.
Les huit passages confirment 165,00 nouvelles images/s en fenêtre Wayland.

Sur RIFE 4.22 Lite CUDA direct à 1920 × 1088, Ada à 60 SM, la colle D2 partage
les texels de ses quatre prises et la tête finale partage son entrée entre
les quatre phases. Elle ne calcule que les 24 canaux couvrant les 20 canaux
lus. Les sommes restent en FP32. Les six sorties image du banc sur les deux
modèles conservent les 37 601 280 valeurs FP16 vérifiées bit à bit.

Avec SPAN Balanced FP16 et la composition Wayland, le p95 GPU du Lite passe
de 4,54–4,59 à 4,08–4,30 ms sur le premier extrait, et de 4,36–4,60 à
4,17–4,19 ms sur le second. Wayland renvoie environ 165 et 158 nouvelles
images/s sur les deux extraits, dans les deux modes. Un passage candidat
du premier extrait a un abandon. Le gain reproductible porte sur le temps
du réseau. Sur 4.25, les temps de l'essai des deux noyaux se recouvrent
avec ceux du témoin. Retenir seulement la colle D2 donne une médiane GPU
de 3,13–3,14 ms contre 3,33–3,35 ms sur le premier extrait, et de 3,55–3,56
contre 3,69–3,75 ms sur le second. Avec SPAN Balanced les cadences confirmées
restent à 165,00 et 158,33 nouvelles images/s selon l'extrait, sans abandon
dans les huit passages. Les trois images de contrôle de 4.25 sont identiques
bit à bit au témoin. La tête à quatre phases FP32 reste propre au Lite.

L'essai complet :

1. **quatre réseaux natifs**, du plus rapide au plus juste : sommes f16 ; f16 et tête f32 ; mixtes et tête f32 ;
   f32. Chaque couche de chacun prend sa forme au banc (`kernels/conv/bench.cu`) : sur une entrée de valeurs
   variées, chaque forme qu'un noyau fait est lancée une fois sur une sortie remplie de NaN (une valeur non
   écrite ne passe pas), sa sortie comparée à celle de la forme la plus simple (tranche et tuile de 16, sans
   découpe de K) et écartée si elle s'en écarte de plus que l'ordre des sommes ne l'explique : 1/16 du pic en
   f16, 1/32 en mixte, 1/128 en f32 (un défaut de rangement ne passe pas : il se voit au journal, « formes
   écartées »), puis chronométrée en graphe (trois lancements, le meilleur de trois rejeux). Les poids partent
   sur la voie du banc, qui les attend. Une couche de mêmes sommes reprend la forme déjà réglée pour un réseau
   d'avant. Les ResConv (3 × 3 de pas 1, tranche de 32 ou 64, hors f32) ont en plus des formes « poids à
   l'avance » : les fragments de poids de toute la prise suivante se chargent dès le début de la prise courante,
   dans un second jeu de registres. Les poids d'une couche de 128 ou 192 canaux ne tiennent pas dans le L1 et
   viennent du L2, dont la latence dépassait les mma d'un seul pas ; le réglage choisit, couche par couche, entre
   cette distance et l'occupation que les registres en plus coûtent ;
2. une paire de test (ondes et carrés, B décalée de (5, 3) pixels, instant 0,5) passe par la chaîne avec
   TensorRT : la référence ;
3. **chaque morceau seul** (l'encodeur sur l'image A, chaque bloc sur le X_k que TensorRT a laissé dans la zone),
   par TensorRT et par chaque réseau (`rife_native_trial.cpp`) : son temps (un graphe de deux passes, cinq tours
   intercalés, la médiane ; ces passes lancées une à une si la capture est refusée, ce que le journal dit), puis
   sa sortie contre celle de TensorRT, en dB. Le dernier bloc, quand un réseau natif sait prendre son entrée à la
   volée, se mesure colle comprise pour chaque option (TensorRT : la colle puis le moteur ; chaque tel réseau
   avec sa colle à la volée et avec la colle à part, la plus rapide gardée, ce que le journal dit) ; sa justesse,
   puis la chaîne, se mesurent avec la colle gardée. La sortie de TensorRT de chaque morceau reprend sa place
   après ses réseaux : la colle en relit les Y. Sur la chaîne, X du dernier bloc part de NaN quand son réseau le
   refait à la volée. En variante mouvement, un pixel oublié sort NaN dans le flot ; en variante image, la fin
   le ramènerait au bord de la fenêtre, donc le flot est relu après la passe, et un pixel non fini rend toute
   la sortie NaN : l'option est écartée. La justesse d'un morceau se lit rôle par rôle (flot, masque, traits
   de Y, chacun à son pic ; `rife_mix::piece_db`) : un défaut du seul masque ne se dilue pas dans les 52 canaux.
   Le profil couche par couche du réseau f16 va au journal ; un profil qui échoue n'y laisse qu'une ligne,
   l'essai continue ;
4. **la référence du mélange** (`nets/rife/mix_choice.cpp`, testé sans carte). À travers des blocs FP16, tout
   changement d'un morceau, même d'un ulp, redistribue les arrondis de TensorRT : jugé contre sa chaîne, un
   encodeur plus juste que le sien se lisait à 43,6 dB sur le 4.22 lite, le bruit propre de TensorRT face au
   calcul exact (émulé contre onnxruntime en f32 : notre chaîne f32 en est à 60,3 dB sur le masque, 64,7 sur
   4.25). La référence est donc la chaîne native f32 quand une garde la reconnaît : chaque morceau f32 à 60 dB
   au moins du sien de TensorRT sur la même entrée, rôle par rôle (une comparaison sans le bruit des blocs
   suivants), et la chaîne de TensorRT à 42 dB au moins de la chaîne f32. La barre d'un groupe est alors 45 dB,
   ou ce que TensorRT y tient s'il n'y arrive pas : le mélange reste au moins aussi proche que lui du calcul
   exact. Sinon, l'ancienne règle : 45 dB contre TensorRT. Un natif faux ne devient jamais sa propre
   référence, un refus à tort ne fait que revenir à l'ancienne règle (le journal dit laquelle et pourquoi). Les
   effets se mesurent alors le reste en f32, TensorRT compris comme une option ;
5. **le mélange** (`nets/rife/native.cpp`, `nets/rife/mix_choice.cpp`). Un morceau peut prendre TensorRT ou un réseau
   plus rapide que lui. L'effet de chacune de ces options est mesuré sur la chaîne entière, ce morceau seul hors
   de la référence : l'erreur
   quadratique de la sortie contre la référence (images au pic 1 ; flot au pic de son plus grand écart, masque à
   part), celle que les morceaux suivants font de l'erreur du morceau. Les erreurs de morceaux différents
   s'ajoutent à peu près : l'erreur prévue d'un groupe va de la somme des effets (erreurs indépendantes) au
   carré de la somme de leurs racines (erreurs de même signe aux mêmes pixels), selon une corrélation qui part
   de 0. Parmi toutes les combinaisons (au plus 5⁶), le mélange retenu est le plus rapide (la somme des temps
   seuls) dont l'erreur prévue tient la barre (45 dB, ou moins sur la référence native, étape 4) ; un mélange
   d'un seul morceau hors de la référence n'a rien à prévoir, son effet est sa mesure. Il est vérifié sur la
   chaîne. Sous la barre, ce mélange est écarté, la corrélation de chaque groupe se recale sur l'erreur mesurée
   (sans jamais descendre) et les mélanges de plusieurs morceaux doivent tenir 0,5 dB de plus ; au quatrième
   essai, seul un mélange d'un seul morceau hors de la référence peut être pris, sinon
   tout revient à TensorRT. Essayé hors carte sur des erreurs synthétiques (400 tirages par cas, six
   morceaux, corrélation de 0 à 1) : jamais tout à TensorRT quand un mélange tient, 0,06 à 0,08 ms de l'optimum
   en moyenne. La première version de #942 (un écart unique ajouté à la barre de toutes les combinaisons) en
   restait à 0,10 à 0,23 ms et, sur des erreurs très corrélées, rendait 1 % des tirages à TensorRT. L'ancien
   mélange montait d'un cran le morceau le moins juste jugé seul, sans jamais redescendre : jugés contre
   TensorRT, les crans plus justes ne le sont pas toujours (le bloc 4 de 4.25 : 73,2 dB en f16, 69,3 en
   mixtes), et la justesse d'un morceau seul ne dit pas son poids sur la chaîne (l'encodeur décidait des
   45 dB). Le bloc 4, plus rapide en f16 que TensorRT, finissait ainsi à TensorRT ;
6. le mélange est chronométré contre TensorRT seul comme le SPAN FP8 (`span_timing.h`) : une passe de lecture ×2
   (B encodée seule, graphes rejoués), onze tours intercalés d'une passe de chauffe et deux passes mesurées, la
   médiane. Il n'est gardé que s'il bat TensorRT d'au moins 2 %.

Le moteur aiguille chaque morceau vers son réseau ou vers son moteur TensorRT (`set_route`, l'aiguillage est
dans la clé des graphes) ; les réseaux que le mélange n'emploie pas sont libérés. Le journal donne tout : le
temps du réglage, une ligne par morceau (« RIFE natif, bloc 2 seul : TensorRT 0.412 ms ; f16 0.301 ms (52.3 dB)
; … »), une ligne par couche du réseau f16 (temps, forme retenue), l'effet de chaque option sur la chaîne
(« RIFE natif, effet de chaque option sur la chaîne (le reste à TensorRT) ; encodeur f16 47.1 dB ; … »), puis le
verdict : « RIFE natif retenu (1920×1088, encodeur f16, bloc 0 f16, bloc 1 f16 et tête f32, … ; chaîne contre
TensorRT 46.1 dB (prévus 46.4), seuil 45 dB ;
contre le natif f32 : chaîne 47.0 dB, TensorRT 49.3 dB ; passe de lecture ×2 : TensorRT 4.98 ms, mélange 4.40 ms ;
essai 3.2 s) » (chiffres d'exemple). L'écart au natif f32, le calcul le plus juste, dit si un mélange refusé l'est
pour une vraie perte ou pour un arrondi différent de celui de TensorRT.

Mesure sur 4070 Ti avant ce travail (RIFE 4.25 seul, 1080p, chaîne entière en une seule précision) : f16
41,8 dB, f32 49,3 dB, retenu en f32 et 13 % plus lent que TensorRT (5,62 ms contre 4,98 ms par image créée). Le
f32 natif somme presque exactement : ses 49,3 dB contre TensorRT disent surtout l'écart entre deux calculs FP16
qui arrondissent à des endroits différents. Aucune variante native ne passera nettement au-dessus contre
TensorRT ; les 50 dB de la cible se jugent contre le natif f32 (la ligne du verdict les donne).

Remesure avec les sommes mixtes et la mesure du temps (#897, même PC, même extrait) : f16 41,8 dB, mixtes
43,8 dB, f32 49,3 dB contre TensorRT ; seul le f32 tenait les 45 dB, et il restait plus lent (passe de lecture
×2 : TensorRT 3,64 ms, f32 4,03 ms). Le natif était donc écarté, TensorRT gardait la chaîne à la même cadence
(138,6 i/s).
D'où ce travail : têtes en f32 et précision par morceau pour la justesse, réglage des formes pour la vitesse.

Mesure de #919 (même PC, main 7b14e78) : **retenu en mélange, 9 % plus rapide**. Encodeur f32 (0,215 ms contre
0,524 pour TensorRT), blocs 0 à 2 TensorRT, bloc 3 f16, bloc 4 TensorRT ; chaîne 49,1 dB contre TensorRT, 50,0 dB
contre le natif f32 (TensorRT : 49,3) ; passe de lecture ×2 : TensorRT 3,40 ms, mélange 3,10 ms ; essai 2,7 s
(réglage 1,1 s). ABAB sur Re:Zero, ×2 sans SPAN, `--one-lane`, 3 tours : 5,85 ms par passe en médiane contre
6,42 ms, stable. Le mélange est donc plus proche du calcul exact que TensorRT. Trois défauts que le journal
montrait, repris ensuite : le bloc 4, plus rapide en f16 (0,761 ms contre 0,870), laissé à TensorRT par
l'ancien mélange (corrigé, point 4) ; les couches de 60 × 34 pixels des blocs 0 à 2 à 17 µs contre environ 13
pour TensorRT (formes « poids à l'avance », point 1) ; la première convolution du bloc 4 relit X_4 en pleine
taille (1920 × 1088 × 32 canaux, 134 Mo, 0,363 ms, environ 75 % de la bande passante), que la colle vient
d'écrire : la calculer à la volée depuis les sources de la colle épargnerait les deux transferts, de l'ordre de
0,4 ms par passe (fait ensuite : « entrée du dernier bloc à la volée », plus haut).

Une valeur non finie d'un côté ou de l'autre (référence TensorRT comprise) écarte le natif. Un essai qui fait
perdre le contexte CUDA (accès fautif d'un noyau) fait échouer le chargement au lieu de rendre une chaîne
TensorRT morte ; tout autre refus laisse TensorRT, chargé et intact. La lecture des morceaux ONNX refuse ce que la
diffusion d'ONNX lirait autrement que les noyaux : un bêta ou une pente de forme C ou 1×1×1×C (le long de la
largeur), une transposée qui porte `output_shape`.

## État

L'entrée du dernier bloc à la volée est vérifiée hors carte, avant toute mesure sur le PC :

- nvcc sm_75, 86, 89 et 120 sans débordement ; g++ strict, clang-tidy, format, complexité et règles de la CI ;
- un émulateur processeur du code CUDA tel quel (une fibre par fil, mma, ldmatrix et cp.async émulés ; sources
  et mode d'emploi dans `/mnt/project-files/chantier-natif/rife-natif-emu/`) : sortie et flot écrit dans X
  identiques au bit à l'ancien chemin (colle puis convolution 16/16), sommes f16, mixtes et f32, 8 cas
  synthétiques et les vrais poids et tenseurs de 4.22 lite et 4.25 ; trois mutations du noyau sont détectées ;
- contre onnxruntime en f32 (paire de l'essai, 1024 × 576) : première convolution du dernier bloc à 76,9 à
  81,4 dB, X à 70 dB ou plus par groupe de canaux, la grille du graphe donnée en f32 exact. Avec la grille FP16
  de l'entrée v1, les warps du graphe tombent à 51-55 dB du calcul exact : l'écart de la grille FP32 de la colle
  (A03-20), pas une erreur.

Les plafonds théoriques d'une passe ×2 en 1080p sur la 4070 Ti
(`/mnt/project-files/chantier-natif/rife-plafonds.md`) : 2,28 ms couche par couche, 1,58 ms morceaux fondus, contre
3,00 ms mesurées pour le mélange de 4.25 (#942). La suite vise ces plafonds : la colle et la fin fondues (environ
1,2 ms mesurées contre 0,82 de plafond), puis la passe entière en un noyau. Sur 4.22 lite, natif f32 et TensorRT
ne sont qu'à 43,5 dB l'un de l'autre : l'encodeur seul en f32 sort à 79,6 dB de TensorRT mais la chaîne en fait
43,8 dB ; la référence f32 n'est donc pas fautive : c'est TensorRT qui est à 43,6 dB du calcul exact sur cette
chaîne (le masque de la variante mouvement est le plus sensible), d'où la référence native de l'étape 4.

Écrit et compilé (nvcc 13.5, sm_75, 86, 89, 120, `--warn-on-spills -Werror`, aucun débordement de registres),
relu, jamais lancé sur une carte : la justesse se juge à l'essai au chargement, la vitesse à la séance finale.
Les formes « poids à l'avance » ajoutent 20 noyaux (116 convolutions en tout) : elles lisent les mêmes fragments
dans le même ordre, plus tôt, et passent par le même contrôle au réglage. La plus grande (tranche et tuile de 64,
deux lignes par warp, f16) prend 252 registres sur sm_75 et 246 à 250 ailleurs, sans débordement : la marge est
mince, un changement qui la fait déborder casse la construction (`--warn-on-spills`). Le réglage par couche et le
mélange par morceau (novembre 2026) : les 96 noyaux instanciés (contre 66) passent l'émulateur ci-dessous dans
216 cas (sommes f16 et f32 ; tranches, tuiles, lignes par warp, K découpé ou non ; grilles à bords incomplets et
grilles de quelques blocs), à 1e-7 près ; le module grossit d'environ 3 Mo par
architecture (9 Mo au lieu de 6 pour sm_89). Quand le réglage aura tourné sur le PC, les formes jamais retenues
pourront quitter le module. L'essai dure plus longtemps (le journal donne la durée du réglage et de l'essai) :
les verdicts v3 gardent désormais les formes réglées d'un chargement à l'autre par carte et par taille.

RIFE 4.22 lite passe par le même chemin : ses cinq morceaux (encodeur, blocs de 192, 128, 64 et 32 canaux aux
réductions 8, 4, 2, 1) se lisent et passent la vérification des couches (contrôlé sur le modèle du catalogue,
même empreinte que `tools/release/fetch-models.sh`) ; `--rife-native --rife-model=rife_v4.22_lite.onnx` l'essaie.

Audit de novembre 2026 : un émulateur sur hôte des noyaux (ldmatrix et mma selon les tables PTX, chaque accès
borné et aligné, mémoire partagée jamais lue avant écriture) a rejoué l'encodeur et les blocs de 4.25, 4.26,
4.22 lite et 4.25 lite, de 2×2 à 1152×1920, de 1 à 170 SM, sommes f16 et f32 : sorties justes à 1e-7 près
contre une convolution en double, sans accès hors limites. Deux pistes de vitesse, à mesurer avant d'y toucher :
le split-K coupe les unités à parts égales, une part peut chevaucher deux tranches de canaux et charger deux
tuiles (couper par tranche quand il y en a assez) ; sur Turing (64 Ko par SM), les tuiles Kc 64 (jusqu'à
48 960 octets) ne laissent qu'un bloc par SM, Kc 32 en laisserait deux.

## Séance finale (sur le PC, binaire `linux-release` puis `windows-release`)

Extrait : Re:Zero S4E18, `--start=960`, 60 s ; 1080p, sans agrandissement (comme le profil de novembre), puis
avec SPAN. RIFE 4.25 ×2, variante mouvement (le défaut), puis ×3. ABAB, trois tours, rien d'autre d'ouvert.

```sh
# 0. Première ouverture : les moteurs HWC8 se construisent, la ligne « RIFE natif retenu… » donne les dB.
kirari --debug play --rife-native --rife=2 --no-upscale --start=960 extrait.mkv 2>&1 | grep -i "rife natif"

# 1. Temps par image créée, ABAB (A = natif, B = TensorRT) ; relever la médiane « moteur RIFE fusionné »
#    du profil GPU de fin et le fichier --stats.
for tour in 1 2 3; do
  kirari --debug play --rife-native --rife=2 --no-upscale --one-lane --start=960 --stats=A$tour.csv extrait.mkv
  kirari --debug play --rife=2 --no-upscale --one-lane --start=960 --stats=B$tour.csv extrait.mkv
done

# 2. Occupation du GPU (la cible des 23 %) : Nsight Systems sur 30 s, avec et sans --rife-native.
nsys profile -o rife-natif --capture-range=none --duration=30 \
  kirari --debug play --rife-native --rife=2 --no-upscale --start=960 extrait.mkv
nsys profile -o rife-trt --capture-range=none --duration=30 \
  kirari --debug play --rife=2 --no-upscale --start=960 extrait.mkv
nsys stats --report cuda_gpu_kern_sum rife-natif.nsys-rep rife-trt.nsys-rep

# 3. Puis ×3, et avec SPAN (sans --no-upscale), mêmes commandes.
```

PSNR natif contre TensorRT et contre le natif f32 : la ligne du verdict (étape 0) ; 50 dB ou plus attendu contre
le natif f32. Garder aussi les lignes par morceau et par couche : elles disent où le natif perd. Décision : natif
par défaut s'il tient 50 dB et passe sous 23 % d'occupation ; sinon le profil dit quel noyau perd (tuiles,
tranches, fusion de plusieurs ResConv d'un bloc grossier en un lancement) avant de redécider. Ensuite seulement :
ne plus construire les moteurs TensorRT quand le natif est retenu (47 s gagnées au premier lancement), et
DistilDRBA.
