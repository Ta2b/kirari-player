# TemporalFix Vulkan privé — delta de contre-revue

Base RC11 `fb6b1b58d4d3054904bbaff3ec60e23b322b2168`, prototype précédent
`../backend-private/rc11-tfix-vulkan-private.patch`, SHA
`ee15cc594ba20f467022bfc215f9440fb9e41b9bd41122c84193303e033c889c`.
Le checkout RC11, le prototype de l'autre agent et le code produit n'ont pas été modifiés.
L'overlay est séparé ; pas d'activation UI/CLI par défaut, pas de GPU, pas de promotion.

- `review-delta.patch` : à appliquer sur RC11 **après** ee15cc, 13 fichiers,
  SHA `2f8a0ed74e25732cee0fa7f6abfcd46d0c452c9d4b9b4df178a517333ed991f1`.
- `rc11-tfix-vulkan-reviewed.patch` : patch combiné sur RC11, 26 fichiers,
  SHA `608a38e88d9d47edb85a4794084a70cddda3cc4364dc8864e8fe20eca94f3d07`.
- `make_delta.py` vérifie le SHA du prototype précédent, applique chaque patch sans fuzz dans un
  staging temporaire, puis compare **tous les octets** à l'overlay ; deux PASS, reçus
  `patch-manifest.json` et `*.check.log`. Les deux versions s'excluent : ne pas appliquer delta et combiné.

## Les quatre correctifs

1. **Propriétaire et plage** : `TfixVkOwnedViews` est créé uniquement si l'opt-in privé est vrai.
   Les vrais `VulkanTensorBuffer` enregistrent leur handle, taille allouée (arrondie) et type ;
   désenregistrement avant destruction, vie du registre partagée sans dépendre du backend. À chaque
   encode/fenêtre, la forme et précision F16, l'alignement 256, `offset+taille` dans le tampon réel
   (sans débordement), le droit de propriété et l'absence de recouvrement sortie/entrée sont vérifiés
   avant tout enregistrement ou soumission. Le moteur doit appartenir à l'instance Vulkan qui le
   reçoit. Les vues indépendantes et décalages valides sont admis ; des entrées répétées aux bords
   restent légales. L'ABI `Tensor` ne porte toujours pas de génération : l'appelant doit conserver les
   propriétaires vivants jusqu'à enqueue, conformément au contrat existant ; pas de prétention à
   détecter un handle numériquement réutilisé après destruction. Off, aucun registre ni lock par tampon.

2. **Octets exacts et cache fermé** : manifeste lu en tampon borné 16 KiB ; pièces ONNX lues en
   tampon borné 64 Mio chacune, taille/digest exacts, EOF ou changement refusé. `ir::load_onnx` importe
   exactement les octets authentifiés, sans relire le chemin ; `net::build_imported` réutilise le vrai
   moteur Vulkan, pas une implémentation parallèle. Les pièces du cache sont lues seules (cap 192 Mio
   par pièce, 200 Mio par rôle), leur contenu est vérifié (identité modèle, FP16, profil et programme
   abaissement/shaders). La clé composite private2 contient les noms **et SHA des octets** de chaque
   artefact en ordre, en plus du manifeste, profil et huit SPIR-V. Load désérialise ces mêmes tampons
   une fois, compare la clé avant créer les moteurs, transmet les `ArtifactData` locaux à `load_net_data`.
   Aucun `checked_` mutable utilisé par ce chemin privé ; pas de reread en cas de concurrence. Les
   variantes génériques gardent leur procédure historique, y compris `Checked`. Un écart de programme
   au chargement privé refuse : le prochain build reconstruit au lieu de réutiliser un cache différent.
   Les artefacts restent des fichiers générés localement par le moteur, non un format signé contre
   un adversaire qui contrôle le cache ; aucun plan externe importé. Les poids source restent stock.

3. **Repli en lecture autonome** : `stage.tfix-vk-private` suit le vrai `RingStage::fail` via
   `fatal_stage_key`. Un refus d'exécution de cette voie Vulkan, appareil sain et erreur récupérable,
   retourne au lecteur avec une entrée **interne** mémorisée sous module/forme et recette stock. Le
   lecteur se rouvre au même PTS avec les réglages inchangés ; `load_temporal_fix` saute uniquement
   TFix privé sur ce module/forme. Aucun `Entry` de retrait SPAN/Motion, donc fonctionne aussi quand
   SPAN est déjà OFF, sans changement de cadence à la volée ou de pointeurs en vol. Cas DeviceLost,
   Cancelled, SourceResized, banc et refus non TFix ne sont jamais récupérés par ce chemin ; une clé
   déjà retenue ne rouvre pas en boucle. `StageMemory::forget` (« Réessayer ») l'efface. NVIDIA conserve
   exactement `kSpanRefusalKey` historique et ses replis. Aucun nouveau réglage utilisateur.

4. **Namespace fixe/autotuné** : chaque sous-moteur porte un `ModelSpec.id` distinct
   `-tfix-vk-private2-fixed` ou `-tfix-vk-private2-tuned`. La clé de cache du moteur Vulkan existant
   intègre `model_id`, et le scope des formes autotunées également. La clé composite inclut ces noms
   d'artefacts et leurs SHA ; impossible de reprendre le témoin fixe non jugé par la porte générique
   sous un build tuned. Les clés historiques private1 sont refusées, aucune migration silencieuse.

## Vérifications CPU

- `syntax.py` : 7/7 TU modifiées `-fsyntax-only -Werror`, vrais flags RC11 Release
  (optimisation retirée pour syntaxe). Aucun GPU.
- `test_contract.py`/`contract_test.cpp` : vrai parseur et SHA RC11 lié ; contrats stock, cap/size/SHA
  incorrects, une altération d'octet modifie la clé cache, séparation fixed/tuned, range/alignement,
  handle nul/inconnu/libéré/étranger et mauvais type refusés ; sous-vue valide acceptée. Exit 0.
- `test_retreat.py`/`retreat_test.cpp` : helper runtime réel recompilé et lié avec archives Release RC11,
  test des clés ring et mémoire StageMemory : aucun retrait SPAN/Motion, aucun repli fatal/annulation/
  resize/benchmark, pas de boucle, nouvelle taille ou module non contaminé, oubli sur Réessayer. Exit 0.
- `compile_objects.py` : **7/7 objets Release réels** (`-O3 -DNDEBUG -Werror`, deux jobs CPU),
  2 349 312 octets ; reçu `objects/receipt.json` SHA `2ee4668fca9978b5fb299b138f36a558785e0ae8a0f40f30ff9f6b40a214d494`.

Les tests de registre et de politique sont CPU, **pas une exécution Vulkan**. Le prochain relink devra
recompiler toutes les TU dépendantes de `vulkan_backend.h` (layout privé modifié) et celles qui incluent
`links.h`/`stage_fallback.h`, notamment `ring_stage.cpp` qui émet la nouvelle clé fatale. Ne pas mélanger
objets précédents et nouvelle classe. Les huit SPIR-V n'ont pas changé dans ce delta ; pas de PTX/CUDA.

## Relink Release privé effectué, puis harnais

`relink_private.py` est terminé exit0 sur le combiné exact (SHA ci-dessus). L'audit des 1292 sources
RC11 vs sources du CMake historique ne trouve que `gpu/cuda/backend/tensorrt_gmfss_fused.cpp`,
qui ne rentre pas dans ces liens. Les sources modifiées sont contrôlées octet pour octet par
`patch-manifest.json`. Ninja deps identifie **9 TU Vulkan et 74 TU app** impactées par le layout
privé et les deux en-têtes d'app (dont `ring_stage.cpp`, `wiring.cpp`, `chain_retreat.cpp`), toutes
couvertes. 86 objets : 79 recompilés réellement Release et 7 préparés réutilisés après vérification
de leurs SHA, sources, flags exacts et header SPIR-V inchangé. Les archives stock restent intactes.
Huit shaders recompilés `glslc -O -Werror --target-env=vulkan1.2`, `spirv-val`, table et check lié :
**8 TFix byte-identiques à ee15cc et 59 stock byte-identiques**. `dlopen` et deux exports seulement :
ABI66/layout `b7be1118b57903de`, stock = privé ; `--version` sans device. Reçu
`relink-receipt.json`, `relink-logs/`.

| Fichier RAM sous `/dev/shm/kirari-tfix-vk-reviewed.l56hh3vb` | SHA256 |
|---|---|
| `kirari_backend_vulkan.so` | `69de0ea1f1227abb627ec6d6da3dbc486c3e7bc4e0e7f4bdad9daab77ffbe89f` |
| `kirari` (combiné exact, opt-in inaccessible) | `2744edb713816f91e971a7782f3cb6a72fdbe089b81c8d3c4c33a0bb09c3e811` |
| `private_window` | `6cfb406c51ddab420ac58372766c4c13385480c2400cc5ad7255576d17155ca9` |
| `kirari-tfix-vk-diagnostic` | `17951d7702b24709991024e2ad73280a0a00714b1a4d16967446b50e65b6df1c` |

Score mémoire total scratch **196 665 633 octets** (inclut les archives et deux lecteurs distincts,
cap500 Mio respecté). Pas de fichier déployé ou d'installation. Les fichiers en RAM sont éphémères ;
rejouer les scripts si disparus. Prévol CPU des deux harnais réellement PASS : binaires/archives/SHA,
modèle source exact S1 SHA `90deed0d4b672c918e112a760107455a9a1689db22b5b45311b23953ab3dd35f`,
cinq pièces et deux manifestes, fixture/oracle, version/help. Aucune création Vulkan/GPU.

### Première porte matérielle privée (non lancée)

`private_window.cpp` étend le témoin fixe du prototype : 15 vrais buffers indépendants, deux
vraies sous-vues alignées à offset256 dans des allocations plus grandes, sentinelles, rejeu fenêtre
identique et deux rejeux à vues de bord répétées. Avant calcul, refus attendus de range dense
hors borne, offset non aligné, handle inconnu/libéré, alias sortie, et allocation F32 travestie F16.
Deux autres instances Vulkan isolées vérifient opt-in OFF build/load/enqueue, moteur d'autre
propriétaire, et refus d'un cache fixe sous namespace tuned **dans le même dossier cache**. Le
wrapper `qualify_private.py` conserve les mêmes oracles et floor52 dB, enregistre également RGB
par canal, max/p99 sans seuil nouveau, et exige froid vierge puis reprise **sans reconstruction**,
cinq `.ajpvk` `private2-fixed` SHA identiques et RGB bit-à-bit identique. Aucun chrono. Les
deux locks, refus compute concurrent/pmon, RTX/pilote exacts et limites sont imposés seulement
sur le chemin GPU. Le host ne possède pas de manifeste `VK_LAYER_KHRONOS_validation` aux chemins
standards inspectés ; ne pas prétendre validation Vulkan propre avant installation/qualification
spécifiquement autorisée.

### Vrai lecteur no-SPAN et injection (non lancés)

Le binaire combiné **ne contient aucun des marqueurs/env d'essai**. Un second binaire est relié à
une copie de l'archive app exacte avec seulement deux objets de `diagnostic-src/` remplacés
(compilation Release, `build_diagnostic_reader.py`) : `player_engines.cpp` ajoute le bit privé
uniquement si `KIRARI_AB_TFIX_VK_PRIVATE=1`, `upscale_temporal.cpp` injecte une seule
`VulkanCallFailed` après **la vraie** fenêtre déjà soumise, seulement si backend Vulkan et
`setup_.engine == nullptr` (SPAN non chargé), sur `KIRARI_AB_TFIX_VK_INJECT=1`. Rien n'est modifié
sur la file ou le pilote ; ce refus de banc emprunte exactement le chemin réel `RingStage::fail`
et StageMemory du patch, avec drain du lecteur avant réouverture. Le wrapper `qualify_reader.py`
est préparé et prévolé CPU : profil HOME/XDG et deux binaires copiés en RAM privée, uniquement
module Vulkan exact, grade/HDR/SPAN/interpolation off, Light demi-1080p, vrai anime local. Trois phases :

1. binaire combiné sans bit, TFix demandé mais absent, lecture fraîche et zéro `.ajpvk`;
2. binaire diagnostic opt-in, cache vierge **tuned**, cinq pièces locales, vraie fenêtre et lecture;
3. même binaire/cache en injection : entrée TFix, marqueur d'une vraie fenêtre soumise sans SPAN,
   journal de repli, réouverture sans TFix au même PTS et nouvelles présentations, pas de nouvel
   essai TFix, mêmes cinq plans/empreintes, pas de retrait SPAN. Aucune option `--bench-out` car
   le banc normal désactiverait justement les replis à qualifier ; `--stats` et journal suffisent.

Commandes de **prévol CPU** (déjà PASS) :

```sh
job="$PWD/reports/portabilite-kirari-20261130/slang-cubecl/tfix-glue/backend-private-reviewed"
python -B "$job/qualify_private.py"
python -B "$job/qualify_reader.py"
```

Seulement après l'autorisation GPU explicite et un créneau exclusif :

```sh
python -B "$job/qualify_private.py" --local-authorized --first 13 --out "$job/gpu-private-first013-v2"
# Si vert, autre vrai cas, aucun reroll du premier si rouge :
python -B "$job/qualify_private.py" --local-authorized --first 2 --out "$job/gpu-private-first002-v2"
# Vrai lecteur : froid tuned et reprise/injection no-SPAN, pas de bench-out :
python -B "$job/qualify_reader.py" --local-authorized --out "$job/gpu-reader-no-span-injection-v2"
```

L'ensemble ci-dessus est **préparé, non exécuté matériellement**. Ni les options d'essai, ni la
preuve CPU du helper ne valent validation de reprise réelle.

## Limites avant toute intégration

Qualification matérielle privée encore nécessaire : froid et reprise cache, vrais offsets valides et
hors plage, alias sortie, opt-in disabled build/load/enqueue, moteur d'autre propriétaire, bords à
vues répétées, refus partiel récupérable avec et sans SPAN, pertes device/seek/coupes, slots et
durées de vie ; écoute de validation Vulkan et parité sur plusieurs vraies séquences (RGB par canal,
max/p99, intermédiaires). Aucun horizon de performance/promulgation tiré de ces preuves CPU ; 
le prototype de colle reste limité à S1 stock demi-1080p, aucune preuve AMD/Intel/Apple/Windows.
