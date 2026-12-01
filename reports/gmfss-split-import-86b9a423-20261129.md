# GMFSS : validation des plans fractionnés et provenance du paquet — 29/11/2026

## Contrat

Base `86b9a42346ea12642b2aa8b786eedc87ca6fbdbb`, RTX 4070 Ti SM8.9, TensorRT 11.3 build99, Linux, Release. Le chemin natif GMFSS construit/charge quatre plans : paire, flot, fusion entière et IFNet. Avant cette correction, `build_gmfss_pieces` ne passait qu'un contrôle de désérialisation locale au constructeur, donc l'import signé était interdit ; le chemin de secours TensorRT entier acceptait déjà le plan entier. RED réel : plan de paire signé de test refusé par le chemin natif, importé seulement après le repli. Le secours RIFE est disponible dans le second essai RED ; la première tentative a montré un repli incomplet faute de plans RIFE dans le profil de test, corrigé sans toucher au lecteur.

Le contrôle de chaque pièce reprend les formes/noms exacts du consommateur, le nombre d'entrées/sorties, FP16 planaire, entrées réellement statiques, et les indices de liaisons utilisés au chargement (14 sorties paire, 9 flot ; 9 entrées fusion, 3 IFNet). Il vérifie également l'identité des noms, types, dimensions déclarées et profil contre le graphe source, via le même contrôle que le graphe entier. Les doublons de sorties du flot sont refusés. Nouvelle construction et import passent le même contrat avant publication ; les noyaux CUDA et la sélection des routes natives restent inchangés. Patch applicable `gmfss-split-import-86b9a423-20261129.patch`, SHA `b20a19ba3105bb1ad75641db214974e3725e1778e3413396d6713557b92cd56f`, build Werror réussi, module expérimental `92390bc44d78f0e3bcb15b10d26e32b26e2d2b758742f85315e16cf46b005883`.

## Red/Green et refus réels — paquets de test seulement

Le planner réel a calculé les quatre identités de recettes depuis les graphes et le GPU. Les anciens plans locaux ont été utilisés exclusivement comme fixture signée avec la clé de test (pas de prétention à une provenance de construction historique). GREEN : paire validée avant le manque de flot, octets conservés, repli RIFE réel. Les quatre plans de la fixture sont ensuite importés (cache des plans GMFSS vide), moteur paire et fusion chargés et réellement utilisés sur la lecture 1080p SPAN Balanced/TemporalFix Light/GMFSS ×2 SDR. 108 fraîches, 85 confirmées, première image 36,026 s (essais natifs inclus). Garde paire 64,8 dB, fusion 67,1 dB, seuil 45 ; GMFlow natif refusé à 39,3 dB, flot TensorRT retenu. Ce n'est pas un benchmark de cadence maximale.

Contrôle négatif : vrai plan du flot (9 sorties) signé sous l'identité de la paire entière (14 sorties), refusé par le contrat avant publication, aucun nouvel octet GMFSS importé, RIFE de secours effectif. Les autres plans locaux et reçus sont conservés.

## Producteur neuf, 1920×1152 (padding du 1080p)

Profil sans les quatre plans GMFSS, avec copie du cache de tactiques compatible attesté (78 Mio, SHA dans `timing-seed.json`) ; les autres moteurs sont les mêmes que dans la fixture. Les quatre constructions réellement exécutées avec le même constructeur, leurs commandes, rapports Engine Inspector et identités portables sont attestés par l'audit strict. La fusion préchauffée a deux passes, les autres une ; aucun plan froid énorme. Le producteur seul a généré 108 fraîches/85 confirmées sur 3 s, première image 124,997 s construction et essai natif inclus.

| Pièce | Taille neuve | Passes | Inspector vs référence locale |
|---|---:|---:|---|
| Paire | 23 826 196 o | 1 | identique |
| Flot | 21 029 284 o | 1 | identique, plan lui-même bit-identique |
| Fusion | 30 822 332 o | 2 | identique |
| IFNet | 25 251 188 o | 1 | différent (ordonnancement/auxiliaires Myelin) |

Comparaisons du plan neuf au plan historique qualifié : deux mires déterministes par pièce, chaque entrée/liaison hachée, sortie FP16 hachée et contrôlée non-finie. Paire, flot et fusion **48/48 sorties bit-identiques** (14+9+1 sorties ×2), IFNet 0/2 exactes mais aucun non-fini. Ce dernier a donc été évalué séparément face à ONNX Runtime CPU FP32, avec seuil de 45 dB, non-régression ≤0,2 dB et bornes max/p99 fixées avant mesure.

| Entrée IFNet | PSNR CPU ancien | PSNR CPU neuf | Nouveau vs ancien, max |
|---|---:|---:|---:|
| Mire lisse translatée 12 px | 72,26454 | 72,26451 | 0,00048828125 |
| Vraie paire non noire à 222 s, deux images à 5 d'écart | 69,23847 | 69,23848 | 0,00048828125 |

Les deux gates passent, p99 de la différence directe nul, erreurs max/p99 contre CPU identiques. **Limite conservée** : sur deux images de bruit pixel-indépendant, l'ancien et le nouveau IFNet donnent ~13,84 dB contre ORT FP32 ; nouveau/ancien 103,69 dB, max 1 ULP (0,000488), non-finis zéro. Cette faiblesse absolue commune au modèle/chemin historique n'est pas une régression introduite par l'import. Le premier contrôle vidéo était noir (sans valeur de preuve), remplacé par la première paire à contraste normal sélectionnée par inspection des entrées, sans changer le seuil de qualité. Ni cette mesure ni la fixture n'autorisent à prétendre à une parité absolue universelle du modèle.

## État de qualification

Import des quatre plans neufs attestés (clé de test uniquement) : cache GMFSS vierge, constructeur absent, 4 importés, mêmes SHA que fabricant, les autres plans inchangés ; 108 fraîches/84 confirmées, première image 35,944 s. Cache chaud : aucune importation ni construction supplémentaire, mêmes reçus/octets pour tout le cache, 107 fraîches/85 confirmées, 34,534 s. Les essais natifs sont rejoués à chaque lancement, d'où le délai important même à chaud ; il ne faut pas le confondre avec la désérialisation. Lors du premier passage neuf, paire native 64,8 dB, fusion native 62,9 dB et GMFlow natif toujours écarté ; la calibration sélectionne parfois une autre queue autorisée, donc pas de prétention à une sortie bit-identique de toute la chaîne entre les différentes séances. Suite générale avec pilote : **2 633 réussites, 7 sauts, aucun échec**, 128,07 s, exit0. Intégré après comparaison exacte des huit fichiers dans le successeur local `33560f4b990cef07b3b4b6dd882204d032fe47fd`, branche stable propre, binaires `build/chantier-nvidia/release-stable-33560f4b`, bundle vérifié SHA `54036298fbb07ec2ad91a7c663f8b3dfabbbed2541b1df048ef88b9b580dcca1`. Rapport brut `gmfss-split-import-86b9a423-20261129/`, scripts de reconstruction/contrôle, journaux, hashes et Inspectors, aucune clé privée. Aucune publication, autres GPU/OS/packaging CUDA13.4 non qualifiés.
