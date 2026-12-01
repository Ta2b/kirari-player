# RIFE 4.25 mouvement en un tampon de commandes Vulkan

L'[inventaire](rife-425-replay-v1.json) couvre les 502 nœuds CUDA et les 496 arêtes des six captures RIFE du lecteur RC115, à 1920 × 1088 avec sortie flot et masque. Il lie chaque intervalle de lancements aux vrais morceaux ONNX et à leurs artefacts Vulkan B2. Le script contrôle le SHA de la trace et du module, les symboles, les arêtes, l'ordre topologique et l'identité des grilles entre variantes. La capture révèle les frontières des morceaux, sans les arguments CUDA qui permettraient d'associer chaque tactique TensorRT générée à ses opérateurs ONNX fusionnés.

| Captures | Route CUDA observée | Encodage | Nœuds |
|---|---|---|---:|
| 0 et 1 | Six morceaux TensorRT, entrée et colles séparées, fin séparée | Both | 107 chacune |
| 2 | Encodeur et B3/B4 natifs, B0/B1/B2 TensorRT | Both | 76 |
| 4 | Même route hybride | None | 68 |
| 5 et 6 | Même route hybride | Second | 72 chacune |

Les nœuds de la route hybride confirment la colle de B3 et de B4 dans la première convolution du bloc, puis la fin dans la transposée de B4. Le journal de lecture atteste aussi la route hybride retenue, avec encodeur natif f32, B3 mixte à tête f32, B4 f16. Les captures 0 et 1 attestent la forme TensorRT entière de la chaîne. Le relevé n'associe pas leurs instanciations à un motif précis de repli. Dans les six captures le premier bloc vaut 0. En mode chaud autorisé après une passe intacte, le code RC115 fixe le premier bloc à 2 et relit Y0/Y1 conservés.

Le désérialiseur RC115 a vérifié les six artefacts ajpvk du vrai candidat Vulkan. Les fichiers ONNX source ont le SHA du manifeste de production. Les initialisations de E/B0/B1/B2 reprennent exactement les valeurs FP16 promues en FP32, 5 179 344 valeurs au total. B3 et B4 reprennent les ONNX source byte pour byte. Les deux backends divergent par choix de précision, tactiques, rangement et frontières de fusion. Dans le Vulkan B2 les colles et la fin restent des dispatchs séparés. Le cast de l'entrée et la copie d'encodage sur Second sont spécifiques à ce rangement Vulkan. Les vrais programmes comptent E=4, B0=31, B1=23 et B2/B3/B4=19 dispatchs chacun.

| Mode | B0 à B4 | Reprise de Y0/Y1, B2 à B4 |
|---|---:|---:|
| Both | 126 dispatchs | 70 dispatchs |
| Second | 122 dispatchs et une copie de 33 423 360 octets | 66 dispatchs et la même copie |
| None | 117 dispatchs | 61 dispatchs |

## Frontières avec le lecteur

Avant le tampon, le lecteur remplit un tenseur FP16 de 11 plans à 1920 × 1088. Les images A/B occupent les plans 0 à 5. Le plan 6 porte l'instant, les quatre suivants portent la grille normalisée et les pas. Le lecteur annonce None pour le même couple et la même vue, Second si le numéro de B précédent devient celui de A. La chaîne CUDA bascule alors les emplacements. Le Vulkan B2 copie quatre plans FP32 puis encode B. En cas de coupe, dessin tenu, moteur différent ou paire sautée, l'identité de la paire pilote les annonces. Un échec de la passe invalide son encodage. La reprise de Y0/Y1 est un indice distinct, admis par le lecteur pour le milieu d'une paire calme après le milieu précédent sur le même moteur.

La fin produit un flot FP16 à quatre plans et un masque FP16 à un plan. Le warp aval reçoit la région utile 1920 × 1080 et réalise l'échantillonnage à l'échelle de la sortie, avec le chemin direct vers l'anneau si le lecteur lui fournit un slot. L'ingestion, SPAN, le grade, le warp et le signalement de l'anneau sont en dehors de ce tampon. Le dimensionnement et la présentation suivent les contrats existants du lecteur.

## Intégration privée

[private-replay.patch](private-replay.patch) et [build_replay.py](build_replay.py) ajoutent les vrais dispatchs de chaque NetEngine au même Recorder Vulkan. Le chemin partagé résout les liaisons et les pipelines comme les enregistrements segmentés. Ce tampon contient le prétraitement, les encodages sélectionnés, les entrées de blocs, les réseaux et la fin. Les barrières sur les plages liées restent à la charge du Recorder. Le cache sélectionne les vues entrée/flot/masque, le mode d'encodage et le premier bloc. Les vues portant des poignées détruites sont retirées avec le journal existant de Vulkan. Le cache conserve les commandes soumises jusqu'à leur fin.

L'intégration utilise toujours l'arène et les pipelines de chaque réseau. Sur Second, le Recorder voit en écriture le tampon portant A et B, puis sépare le transfert des dispatchs dépendants. Les entrées et sorties du lecteur, la découpe des poids et le warp consommateur restent ceux du candidat B2. Le moteur segmenté reste disponible en profil par dispatch ou si la composition échoue avant soumission. Le compteur de refus et les compteurs d'exécution signalent le chemin effectivement pris.

Le module privé compile et se relie en Release avec les drapeaux stricts RC115. Ses symboles exportés correspondent au module B2 témoin. Les sources du lecteur et du module de référence n'ont pas été modifiées. [Reçu du module](private-build-v1.json)

La sonde RIFE est reliée aux vrais artefacts et aux entrées stress1080/Nia1080 déjà gelées. Elle compare bit à bit flot et masque avec le témoin B2, empoisonne les sorties avant le deuxième rejeu du même tampon et contrôle Both/Second/None ainsi que la reprise de Y0/Y1 à instant identique. Le prévol a identifié le test exécutable. [Source de la sonde](replay_probe.cpp), [reçu de compilation](probe-build-v1.json)

Le lanceur réutilise la recette Wayland 220–226 s, le grade HDR, les paramètres ×4 fixes, Show FPS actif, les poids vérifiés et les comparaisons de présentation du banc de référence. Le mode replay oppose le B2 segmenté au composé à application identique. Le mode nvidia oppose NVIDIA à Vulkan composé. Chaque paire a des identités vérifiées avant et après lecture et le Vulkan a ses caches isolés. [Lanceur](reader_x4.py), [prévol CPU ×4](reader-x4-cpu-preflight.json)

Inventaire et préparation CPU vérifiés. La parité du nouveau tampon, les refus matériels, les cadences et le coût Vulkan restent à établir par les mesures GPU.
