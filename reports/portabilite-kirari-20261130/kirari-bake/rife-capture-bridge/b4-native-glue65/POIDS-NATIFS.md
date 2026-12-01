# Vérification CPU des poids B4 du nœud 65

Le paquet Slang est bit à bit identique à la préparation hôte du moteur CUDA archivé, pour les 2 304 mots U32 du filtre, les 16 biais FP32 et les 16 pentes FP32. La vérification a lié et exécuté les fonctions hôte compilées d’origine. Un contrôle indépendant contre la capture effective du nœud 66 reproduit également les 2 304 mots du filtre et ses 64 paramètres. Ce contrôle vérifie la provenance et le rangement des deux paquets indépendamment du script Python de dérivation.

La capture CUDA 2 identifie `glue_staged<4,true,true,1,Acc::kF16>` au nœud 65, avec grille 60×136×1 et 19 824 octets partagés. Le manifeste Motion de la capture est authentifié par son SHA-256. Son sixième sous-graphe ONNX correspond au bloc B4 et porte le SHA-256 `50b6112231c6142e985d45a6813efa3600c8018bad7ede0fb7186fa67ecc6810`. La sonde réutilise le parseur archivé, vérifie la chaîne de 11 couches et sélectionne sa première convolution 28→16, avec K complété à 32. Elle reproduit l’épilogue du moteur en prenant les biais de `dense_weights` et les pentes FP32 du parseur. Le nombre de sorties est déjà multiple de 16.

Dans le moteur, `glue_layer` appelle `upload_weights(layer.glue_w,dense,layer.cout)`. L’upload copie les octets de `packed_weights(dense,16)` vers le tampon d’appareil. Au lancement étagé, `Params::w` prend l’adresse de `layer.glue_w`. Les offsets de la structure passée au kernel sont 64 octets pour `w`, 72 pour `bias` et 80 pour `slope`. Les instructions du chargement lisent `p.w + ((tap*2 + sub)*kNP + n)*32 + lane`. Cette route est consignée dans les reçus.

Pour relier le témoin CPU à l’exécutable authentifié, la sonde extrait les objets `rife_native_weights.cu.o` et `rife_native.cpp.o` des bibliothèques signalées par le reçu de liaison de production. Elle confirme que leurs octets correspondent aux objets archivés du build. Les 2 746 octets significatifs de `dense_weights` et les 2 113 de `packed_weights` concordent aussi avec le code machine des deux modules CUDA de référence et de capture. La comparaison ignore exclusivement les quatre octets de déplacement de chaque relocation de liaison. Le binaire de vérification ne dépend pas du runtime CUDA. Trois stubs sans effet satisfont l’enregistrement d’images généré par nvcc.

Cela établit les octets produits pour le transfert par le moteur archivé. Le seul témoin manquant pour contrôler le transfert lui-même est la lecture des 9 216 octets pointés par `Params::w` et des 128 octets d’épilogue dans le lancement du nœud 65. La sonde de capture du nœud 65 sait déjà recueillir ces valeurs. Aucun lancement GPU effectué pour cette vérification.

```bash
p=reports/portabilite-kirari-20261130/kirari-bake/rife-capture-bridge/b4-native-glue65
packet=build/kirari-bake/rife-motion-runtime/rife-b4-ncnn-frontier-cpu-v1/model-packet
capture66=/tmp/kirari-b4-stride2-capture-20261201/nia-b4-native
bash "$p/verify_native_weights.sh" "$packet" "$capture66" /tmp/kirari-b4-glue65-native-weights
```

[Journal, SHA-256, identité machine et dépendances](/home/ta2b/Documents/Ultimate-Anime-VideoPlayer/build/kirari-bake/rife-motion-runtime/rife-b4-glue65-native-weights-cpu-v1/)
