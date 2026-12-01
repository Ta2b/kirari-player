# Backend Vulkan privé S1 corrigé — v3

Base privée révisée `608a38e88d9d…3d07`, pas de changement du lecteur de production. L'assemblage
indépendant `../window-corrected-v1` a passé deux vraies fenêtres, 960×540/1080p : first013
85,724/84,480 dB, first002 exact sans résidu, barrière effective aux niveaux X1/X2. Les 92 cas
de colle isolée ont tous passé bit-exact.

## Delta privé et compilation

Le delta 10 fichiers `corrected-delta.patch` SHA
`8c57ac0e28eb99569f8d3e40e47136fa940294456727a36f4a9db624734812b7` applique les trois corrections
au backend à sept vues indépendantes : shape 14 mots (ratios exacts vérifiés par static_assert),
nouveau `tfix_vk_flow` binding zone7/shape8 et recording commun flow→glue avec `AfterPrevious`
et refuse si `barriers()==0`, helper RNE identique dans les étapes finales. Les recordings de
tous les blocs et de la fin sont construits avant première soumission comme auparavant. Pas de
copie ou tampon additionnel pour le flot, deux dispatchs supplémentaires, pas de timing promis.

Le cache privé v3 sépare fixed et tuned, inclut les **neuf** SHA shaders dans la clé du moteur
combiné et n'accepte pas l'identité private2. Le patch complet RC11 29 fichiers
`rc11-tfix-vulkan-corrected.patch`, SHA
`1683e0c0b5bc9474004f207f0b911992b391be843e353bb88d8c081c1215d68b` est appliqué puis comparé
byte-exact dans le dossier temporaire par `make_delta.py` (bases intactes).

`relink_private.py` réauthentifie les archives et preuves CPU privées précédentes, recompilé
strictement les 3 TU consommateurs du header privé (`tfix_fused_engine`, `vulkan_tfix_fused`,
`vulkan_backend`) et la table SPIR-V générée (4 TU), Release `-Werror`, max 2 jobs. Les deux
archives Vulkan sont copiées avec remplacement des membres existants seulement. Les sources
app et headers ABI publics sont byte-identiques ; l'archive app et les deux binaires lecteurs
immuables sont hardlinkés, pas reconstruits inutilement. Le module partagé est réellement relinké.
La compilation shader utilise exactement glslc `-O` du projet et `spirv-val` Vulkan1.2, vérifie
le shape et l'absence de pack→unpack direct dans les shaders RNE optimisés. `embedded_check`
confirme **9 TFix + 59 autres shaders stock byte-exacts** depuis les archives effectivement liées.
ABI66/layout b7be1118b57903de identiques au stock, dlopen et `--version` CPU sans création GPU.

Scratch privé `/dev/shm/kirari-tfix-vk-corrected.zt1jgc0b`, environ 125 Mio logiques dont ~85 Mio
de hardlinks non dupliqués ; cap 500 Mio. `relink-receipt.json` donne SHA des sources, objets,
archives, app, diagnostic, module et nouveau harnais `private_window` :

| Artefact | SHA256 |
|---|---|
| Module Vulkan | `4332acde34fa369cb3a88fb1333e991a8e5f63d8a32dc783876050691bf3d4c1` |
| private_window | `b7a6de7da3cb8e188a7436c40517726fbe9e3121fb37cd0645c6b9f2630c5b2e` |
| kirari (identique privé antérieur) | `2744edb713816f91e971a7782f3cb6a72fdbe089b81c8d3c4c33a0bb09c3e811` |
| diagnostic (identique privé antérieur) | `17951d7702b24709991024e2ad73280a0a00714b1a4d16967446b50e65b6df1c` |

`test_contract.py` négatifs CPU réels passent (stock, namespace, SHA, taille, cap, plage/ownership).
Les deux prévols `qualify_private.py` et `qualify_reader.py` passent sans GPU, fixtures et modèles
authentifiés. Aucun changement de production/UI/activation publique par défaut.

## Qualification matériel privé fixed

Première tentative `gpu-private-first013-v1` a refusé *avant tout GPU* le titre tronqué de deux
processus Chromium dans `nvidia-smi pmon`. Après confirmation propriétaire et parent, correction
ciblée du wrapper uniquement : archive pmon avant décision, n'accepte pas `C` seul ni enc/dec,
les noms inconnus G/C+G ne sont admis que sur exécutable Linux exact Brave/Code et jeton exact
`--type=gpu-process` (Chromium peut regrouper les arguments en un titre). Aucun traitement de
calcul concurrent permis. Nouvelle sortie v2, pas de répétition d'un calcul antérieur.

Les deux fenêtres `gpu-private-first013-v2` et `gpu-private-first002-v2` passent **4/4 cold/warm**,
gardes des vraies vues (offset/plages/owner/alias), opt-in refusé, bord répété exact. Les cinq
artefacts v3-fixed totalisent 2018350 octets, SHA froid/chaud identiques, aucune reconstruction.
first013 RGB 84,479929 dB (R84,191 G84,469 B84,801), first002 zéro résidu. SHA de sortie identiques
à l'assemblage indépendant. Seuil52 dB inchangé, pas de débit mesuré.

## Commandes de qualification restante

```sh
d="$PWD/reports/portabilite-kirari-20261130/slang-cubecl/tfix-glue/backend-private-corrected-v1"
python -B "$d/qualify_private.py" --first 13 # CPU seulement
python -B "$d/qualify_private.py" --first 2
python -B "$d/qualify_reader.py"
# GPU exclusivement après réservation ; nouvelles sorties à chaque épreuve, jamais reroll qualité :
# python -B "$d/qualify_reader.py" --local-authorized --out "$d/gpu-reader-no-span-v2"
```

## Lecteur réel no-SPAN

Le lecteur diagnostic a réellement exécuté OFF (121 images neuves), froid tuned (120 images
neuves, 130 passes, 136 ingestions encodées une fois), puis injection chaude (121 images
neuves). L'injection unique suivait l'enqueue réel de la fenêtre ; réouverture sans TFix à
00:03:40.000 et images présentées attestées après le saut, aucune perte de retour d'écran.
`gpu-reader-no-span-v2/offline-revalidation.json` conserve PTS, SHA des journaux et les cinq
plans après injection. Le premier wrapper a renvoyé exit 1 à cause de son filtre REOPEN
non littéral (`gpu : ` manquant) ; diagnostic corrigé en validation hors GPU sans répétition
du calcul. Le journal chaud ne montre aucune reconstruction, mtime et ctime des cinq plans
précèdent l'injection ; **SHA froid exact avant injection non conservé** par ce premier
wrapper (comparaison d'octets avant/après inconnue, ne pas la présenter comme vérifiée).
Le wrapper est corrigé pour persister les cinq SHA dès la sortie froide, puis vérifier
littéralement le refus et le PTS de réouverture.

## Lecteur combiné (prévol)

`combined-preflight.json` atteste source réelle, modèles et binaires exacts, deux plans
stock Vulkan (SHA archivés dans le témoin RIFE Lite) et cinq plans tuned privés (SHA après
no-SPAN). Le réseau demi-1080p n'accepte que le travail 1920×1080 : le test utilise
donc RIFE4.25 ×2 et SPAN Balanced FP16 ×2 vers 3840×2160, grade OFF et même source à 220s.
Deux passages de 6s avec le même lecteur/module/profil : témoin OFF puis opt-in TFix S1.
Cache chaud privé, sept plans strictement inchangés, ni injection ni `--bench-out`.
Garde préétablie : au moins 90% de feedback Wayland, premier PTS 219970000 µs,
intervalle ≥5,9s, dernier PTS ≤226100000 µs, zéro perte de feedback et vrais compteurs
SPAN/RIFE (+TFix en ON). Les performances ne sont pas un seuil de réussite fonctionnelle :
le témoin stock présentait 23,59 i/s et 131 pertes GPU pour une cible 48 i/s. Aucun résultat
ne sera extrapolé à la lecture fluide sans qualification distincte.

Premier passage (`gpu-reader-combined-v1`) arrêté au délai 90s avant même la fin de préparation
SPAN du témoin OFF. Aucun instant de lecture mesuré, ON non lancé, sept plans inchangés.
Malgré les sept artefacts chauds, le cache de pipelines n'était que de 44 octets (témoin
2 655 468), les shaders du rendu 18 064 (témoin 7 231 876), et le cache pilote a écrit
11,4 Mo lors de l'arrêt (témoin 35,8 Mo au même chemin). Préparation v2 distincte : copie
privée de ces trois caches de compilation stock, sans autotune, sans toucher aux sept plans,
même garde/délai. `combined-preflight-v2.json` vérifie SHA, FNV du pipeline, entête/UUID
identiques au v1, appareil/pilote et preuve de non-modification des plans v1.
La préparation matérielle v2 a atteint la limite de quota tmpfs pendant la copie du
GLCache (EDQUOT, 34 836 480/35 764 335 octets), avant même la création d'un journal OFF :
`gpu-reader-combined-v2/stage-failure.json`. Le prévol v3 déplace uniquement le scratch
privé vers le disque du dépôt, 96 047 958 octets à l'amorce ; garde 150 Mio toutes les 0,5 s
(arrêt du processus enfant exact, pas une réservation de quota système), même gardes de
lecture, délai 90s et caches identiques. `combined-preflight-v3.json` atteste la portée.

```sh
# Prévol CPU uniquement (nouveau fichier de sortie)
python -B "$d/qualify_combined_reader.py" --seed-compilation-caches --disk-scratch --out "$d/combined-preflight-new.json"
# GPU seulement après réservation : deux verrous, 90 s maximum par phase
# python -B "$d/qualify_combined_reader.py" --seed-compilation-caches --disk-scratch --local-authorized --out "$d/gpu-reader-combined-v3"
```

Pas de qualification AMD/Intel, Apple ou Windows, de S2/S3, de performance, ni de promotion
produit. Le test combiné ne doit pas être confondu avec une reconstruction froide complète.
