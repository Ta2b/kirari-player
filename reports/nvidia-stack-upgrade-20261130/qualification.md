# Migration NVIDIA candidate — 30/11/2026

Base initiale `2dd6daf016bf4c1408ec22c9b6fc24bdbe0d0d5a`, stable suivante `6a7fe551b8b9d149272efc0d48335818050f08fb` (correctif packaging Windows uniquement). Candidat séparé dans `build/chantier-nvidia/upgrade-11.5-20261130`, aucune promotion sur main, aucun changement système.

## Versions et distribution

- TensorRT 11.5.0.63, CUDA 13.5.0 (nvcc/ptxas/NVRTC/NVJitLink 13.5.37), cuBLAS 13.10.0.20 si nécessaire. Pilote local R620. Les sources NVIDIA versionnées et empreintes des archives sont dans le patch et l'audit de distribution.
- Raw `.deb` Linux 903 518 octets, SHA `6f29eaff8bfc658dd917c31701f09991e5fed6593781c32a9c5cbeb07a5289de`; membre `trtexec` 2 747 640 octets SHA `af9ed937b357eef04f7ce050f2a89cb8689ff407dc820ccb8653c5192b8ebb85`.
- ZIP Windows complet lu en flux 1 988 739 155 octets SHA `802faa3ca9ca15715b41b5057b8c85a906a26515f64eed410b596b376e2fa9da`; membre direct trtexec 1 005 680 octets SHA `1cedc1738d4af0f3b4a5b517d019476a89a5b37ded0a725f6304395f8df4433f`.
- Les 14 entrées par OS des locks sont vérifiées sur octets décompressés (SHA, CRC, taille). Les 11 DLL Windows divergent du RECORD de la roue de +10 352 octets et SHA ; cause supposée signature ajoutée après RECORD, non établie. Aucun lock n'est fondé sur un RECORD non vérifié. Le runtime Linux Ada privé utilise les huit octets exacts du lock ; cinq bibliothèques de l'archive SDK tar étaient de même taille mais de SHA distinct, et NVRTC local divergeait également. Ne pas confondre les essais SDK et release wheel.

## Compilation et tests

Les deux constructions Release SM89 sur le candidat ont abouti : `build.log` (793 entrées ptxas, zéro rapport de spill non nul) et `build-full-pins.log` (delta pins/allowlists/locks). Tests ciblés 19/19 verts ; suite ordinaire 2674 tests, 6 sauts nommés, zéro échec (`ctest-ordinary.xml`). Les tests scripts vendor/production/PowerShell de l'agent sont verts, mais Windows GPU et autres architectures non mesurés. Ce périmètre n'est pas une qualification de lecture GPU complète.

## GMFSS Fusion 1920×1152 t2, oracle ORT CPU FP32

| Recette | PSNR canaux (dB) | Plan | Verdict |
|---|---|---:|---|
| 11.3 raw froid, bibliothèques release | 70,301 / 70,916 / 72,074 | ~28 Mio | incrémental froid vert, strict rouge ; 1656 erreurs JIT |
| 11.5 raw froid, SDK tar | 70,443 / 71,047 / 72,142 | 30 502 956 o | strict rouge ; zéro erreur JIT |
| 11.5 raw, wheel exacte et seed qualifié | 73,327 / 73,946 / 75,471 | 30 714 628 o | strict vert ; zéro erreur JIT |

Dernière ligne : `gmfss-wheel-seeded-strict/`, huit membres de lock SHA vérifiés, modèle et neuf entrées authentifiés, copie de semence 595 513 o SHA `847dfd767c9dcb097cd8162a18c7c5bf7057c82bbce9f5ef93dc483495df30b4`, `--errorOnTimingCacheMiss` deux passages, semence originale intacte. Inspector 171 couches, contenu exact et zéro tactique différente contre le témoin 11.5 chaud, SHA `99b7119ab794e92c769484179207c00d3c5813a0df20dc448933b681de18f8a4`. Plan SHA `139c63b23b9d87bd1d93e5994fd0a8240fab180bb8024df62cf7d70721b5f36a`, max erreur 0,002851 et p99 0,000894. Deux constructions 12,62s et 12,20s. C'est une reproduction stricte **avec cache** ; une installation neuve sans semence n'est pas qualifiée à la porte absolue. Ne pas publier ce plan ou semence non signés.

## Reste avant promotion

Vérifier le vrai froid 11.5 avec la roue exacte ; DRBA 4K compact par runbook `drba4k/` et non l'ancien certificat 11.3 ; RIFE encodeur/corps et TFix/SPAN à cache neuf avec oracle indépendant, audit Inspector, chaîne grade OFF, puis HDR/export explicitement. ABBA comparé à qualité égale. Ne pas promouvoir simplement parce que la nouvelle version est plus récente. Le gain d'absence d'erreurs JIT est réel dans les deux essais 11.5, la vitesse de lecture globale n'est pas encore démontrée.

## DRBA 4K compact — premier vrai froid wheel exact

`drba4k-raw-compact-wheel-b`, 11.5 b63 raw, cache neuf 3/0. Premier passage 1035 Mio en RAM sans écrire le moteur, deuxième plan 12 015 780 octets SHA `1bcbd12b5efb0be2e2d095f8ee02a5107662f37986d08c0d961edaf7bf1765fe`; préwarm et serialize Inspector identiques 143 couches; inspection réelle contextualisée SHA `8e051b8d6d48526cf4b48e154a2a63df5e74830c0a8666e7e964f2eab6563af9`. Zéro erreur JIT. Oracle indépendant triplet réel et deux mires : min 83,558 vs 83,573 dB, 57,004 vs 57,144, 68,760 vs 68,731 ; toutes gardes relatives et absolues passent. Ce résultat réduit fortement le problème du plan générique 11.5 (~681 Mo). La répétition, ABBA et intégration dans le module restent nécessaires avant un nouveau certificat.

## Qualification des certificats locaux, 30/11 01:46

Le candidat exact `bf9eff907b8440cbc9fdc20e1b686a55f6cd0ec3add5735640282288adc41dd4` compile (session 40049), 2685 tests ordinaires, 6 sauts, zéro échec (53950). Le stage vérifie les huit bibliothèques wheel et 16 ONNX. Le module ne contient pas la clé privée de test ; seul le lecteur de fixture utilise une clé publique de test. Aucun bundle ou cache de production modifié.

- GMFSS : construction fraîche wheel et niveau 4 rouges au seuil strict ; le plan L4 change 54 tactiques, 200 couches contre 171. Le plan strict qualifié conserve son oracle indépendant et ne peut être importé que sous son identité contextualisée exacte. ABI positive et négative sur pièce réelle : 17217/82458 exit0. Les répertoires `gmfss-strict-import-cpu` et `negative-real` dans le scratch conservent la preuve. Un mauvais plan construit par le vrai builder et un reçu malformé sont refusés, sans construction.
- DRBA : plan compact strict B reproduit trois sorties identiques, C fraîche rouge ; ABBA B p50 +0,53/+0,31 %, p95 −0,15/−1,16 %, p99 −1,39/+0,11 % face au témoin. ABI 10735 exit0 : import, réutilisation sans constructeur, refus des mauvaises identités/provenances/tailles/plan réel C/reçu. Le lecteur DRBA/4K avec fixture signée privée sans constructeur fonctionne : à froid 83 fraîches/81 confirmées ; chaud 83/82, première présentation 5965,6/5795,9 ms. Quatre cas négatifs (absence, signature invalide, plan invalide, révocation) ne créent aucun cache importé et le lecteur replie sans erreur fatale. Commandes, journaux, TSV et JSON archivés sous `drba4k/reader-proof/` (aucune clé, aucun moteur).
- GMFSS lecteur solo 1080p : 33456 exit0. Import authentique du plan fusion certifié au premier passage, construction contrôlée des trois autres plans; 111 fraîches/112 présentées à froid et 118/119 à chaud sans constructeur ni bundle. Les inventaires SHA des quatre plans sont identiques à la fin du froid, avant et après le chaud. Aucun nouvel import. Côté cadence, 19/14 pertes, 21/16 manquantes, fusion native chaud 19,97 ms/p95 22,23 ms ; ce test court grade OFF est une preuve fonctionnelle, pas une qualification de débit. Preuves `gmfss-reader-proof/`.

Ces points prouvent la voie locale avec fixture authentique mais non distribuable. Ils ne prouvent ni le paquet Linux signé public ni Windows GPU. La voie à froid stock 11.5 reste non admissible pour GMFSS exact sans bundle ou autre mécanisme qualifié ; le stable 11.3 reste sur `main`.

## Suite matérielle exacte 11.5, 30/11 02:25

Session 37760 **exit 0**, 17 groupes historiques identiques (15 groupes exécutés et verts, deux `span_compat` historiques sautés, zéro échec, 1 766,91 s). Stage module bf9eff, huit membres wheel réauthentifiés, constructeur exact, catalogue des cas Catch2 TRT identique. Ring interop, construction/refus SPAN, RIFE, DistilDRBA, TemporalFix, SPAN dérivé et FP8, NVDEC ainsi que les groupes Vulkan passent. Le cas DistilDRBA s05 3840×2176 de `[.drba_fused]` a bien réutilisé le vrai plan certifié importé, reçu et SHA inchangés, et comparé le moteur fusionné réel au moteur entier dans le même oracle historique. Le graphe GMFSS fusion 1080 n'est pas dans ces 17 groupes : sa preuve séparée signée froide/chaude reste distincte.

Preuves brutes `build/chantier-nvidia/upgrade-11.5-20261130/hardware-certified-isolated/{hardware.xml,hardware.log,hardware-summary.json,drba-historical-reuse.log,certified-after.log,stage-rechecks.log}`. Tatoub souhaite limiter la réqualification aux changements réels : ne pas rejouer les anciens microbancs inchangés. Prochaines portes ciblées : lecture DRBA 4K fusionnée à froid sans bundle, lecture combinée 1080p→4K 165 Hz et export ; mécanisme de distribution ou reconstruction locale de la fusion GMFSS. Le résultat matériel n'autorise pas à extrapoler Windows ou autres architectures.

## Voie locale DistilDRBA fusionnée 4K, sans bundle

Preuves `build/chantier-nvidia/upgrade-11.5-20261130/drba4k-fused-local-reader/{cold,warm}.{result.json,command.json,log}`. Vrai lecteur 4K, grade OFF, pile wheel exacte bf9eff, aucun bundle, `drba_fused=true`, quatre pièces 3840×2176 construites à froid et réutilisées bit à bit à chaud en mode cache seul (ni construction ni import). Le passage froid 78935 avait terminé le lecteur normalement, puis l'ancien vérificateur rejetait le texte `0 refusées` du compteur des graphes ; le passage 28705 a validé les preuves froides existantes et lancé uniquement le chaud, exit 0. Images fraîches 83/82, dont 82/81 confirmées Wayland, manquantes 0/0, perdues 0/1. Moteur fusionné 2,199/1,880 ms p50 et 3,340/2,284 ms p95 (25 mesures chacun, test court fonctionnel non ABBA). C'est une voie locale sans plan entier certifié **pour la recette fusionnée** ; elle ne désactive pas la garde ni ne qualifie la recette entière lorsque l'utilisateur force l'autre chemin. La difficulté de construction à froid GMFSS reste distincte.

## Lecture combinée et export exacts 11.5, 30/11 02:43

`combined-11.5/`, 57025 exit0, RIFE 4.25 ×7, TemporalFix Light demi, SPAN Balanced FP16 natif, SNK HEVC 1080p à 220 s et sortie Wayland 4K/165 Hz. Cache neuf : 11 plans, 880 fraîches dont 877 confirmées/21 pertes sur 6 s. Cache seul 45 s : mêmes 11 SHA, 7068 fraîches dont 7063 confirmées, 121 échéances manquées/pertes. TFix fenêtre p50/p95 2,336/3,191 ms, RIFE 2,713/3,706 ms, SPAN 9,906/11,057 ms. La plage historique 11.3 à recette SDR comparable est 7053–7069 nouvelles (ABBA précédent, pas un nouveau duel de versions). Aucun gain revendiqué.

`hdr-warm`, 87872 exit0 sur même cache : HDR10 PQ BT.2020 et grade actif confirmés, 2625 fraîches dont 2621 confirmées/386 pertes sur 20 s (ne tient pas la cadence pleine), grade avant warp 1,549 ms, TFix fenêtre 2,972/3,742 ms. Les passages historiques hybrides 11.3 HDR 165 comparables donnaient 2524–2579 fraîches et 440–487 manques (`lot2-ablation-graphs-rife425-165-hdr-20261128`), pas un ABBA actuel. Lecture HDR fonctionnelle, optimisation débit séparée.

`export-combined-11.5/`, 76145 lecteur exit0 mais **garde numérique prospective rouge** : même PTS 47 images FFV1 4K 10 bits, coupe répétée exacte, EOF, format SDR BT.709 plage limitée et cache inchangé ; export 1,1 s. Comparaison à l'ancien hybride 11.3 PSNR min 64,86 dB vs borne 79,26 dB (ancienne comparaison hybride/TRT sur le même export). Aucun hash de frame identique ; différence visible dans les pixels des images source comme synthétiques. En quatre images examinées : première et coupe à 81,61 dB, max 1 code ; images 37/47 après coupe, max 2/3 codes, >1 code sous 0,078 % par plan, biais moyen quasi nul. Ne pas assouplir la porte ni attribuer au dither sans preuve. TFix et choix B3/B4 RIFE ne sont pas la même exécution, le témoin ancien n'est pas le module exact courant. Diagnostic CPU dédié et prochain A/B minimal attendus.

**02:58 — sonde physique de l'export, 55211 exit 0.** À RGB source F25 unique et inchangé, A et B libplacebo neufs, leurs répétitions et la sortie d'export réelle sont bit-identiques sur les trois plans, avant et après FFV1. Les 47 paquets vidéo et extradata entre deux processus 11.5 concordent au SHA. Le simple changement de renderer/processus ne suffit pas à expliquer l'écart historique ; la parité d'export reste rouge. [Preuves et prochain contrôle](DIAG-EXPORT-115.md#0258--essai-causal-exécuté-sur-la-rtx-4070-ti--inter-instance-réfuté).

**03:09 — validation de frontière 11.3 (71623 exit 0).** Même RGB 11.3/11.5 à F25, mais déjà 31,649 % de Y décalés d'un seul code à la conversion ; aucun >1 code, signature phase64. FFV1 restitue chaque YUV exact. Min 65,21 dB contre le témoin 11.3 authentifié, 64,86 dB contre l'historique, sans promotion. [Preuve et contrôle sans tramage](DIAG-EXPORT-115.md#0309--preuve-de-frontière--même-rgb-113115-yuv-déjà-différent-avant-ffv1).

**03:16 — contrôle causal 50212 exit 0.** Le tramage désactivé dans la sonde rend Y/U/V bit-identiques à F25. À F30/F36, RGB différent entre piles et résidus locaux Y −1/+7 inchangés sans tramage. Le chemin livré reste tramé ; ni la fidélité de l'interpolation ni la garde de production ne sont closes. [Résultats par instant](DIAG-EXPORT-115.md#0316--le-tramage-et-le-résidu-dinterpolation-sont-séparés).

**03:18 — ablation native 88386 exit 0.** Les deux piles avec les cinq blocs RIFE TensorRT donnent −1 code au point F36, contre +7 en hybride, avec ou sans tramage. Les deux RGB de synthèse diffèrent toujours : contribution de la route hybride localisée, pas de verdict pour chaque noyau ni de parité de l'export complet. Ne pas changer la route livrée d'après l'ablation.

## GMFSS FP16 à froid : ablation avgTiming=32

`gmfss-wheel-cold-avg32-b/`, graphe, forme, b63 wheel, route et tiling identiques au stock, `avgTiming` implicite 8 → 32 uniquement. Prewarm neuf ~291 s, replay strict ~14 s, sans cache importé ; 2 040 entrées aux deux passes, Engine Inspector préwarm/final identique octet à octet (172 couches, dix tenseurs d'E/S identiques au stock), plan de 31 377 300 o SHA `865019ff…`. Le fichier de cache a néanmoins été réécrit (`a08ef9a7…` → `796ad5f3…`) : contrôle de cache byte-à-byte rouge, script 8045 exit 1 avant inférence. Ne pas assimiler l'Inspector identique à une égalité de tous les octets du cache.

L'inférence diagnostique 51753 du plan déjà construit, sans le modifier ni relancer le builder, passe la garde indépendante existante : **73,313 / 73,919 / 75,469 dB**, max 0,00285107, p99 0,000896335, finie et dans la plage. Comparatif stock 8 : 70,352 / 70,944 / 72,102. Aucun changement ni option de produit promus.

Essai neuf `c` (68633) : construction 282,321 s, sérialisation 9,596 s, plan 30 488 796 o, **73,300 / 73,918 / 75,451 dB**, max 0,00290018, p99 0,000899374, garde numérique verte ; sortie globale 1 car le SHA du cache varie encore. Les deux instantanés de 595 513 o sont conservés ; l'[audit exact des octets](GMFSS-LOCAL-VALIDATION.md) montre une permutation de 2 040 blocs identiques, aucun bloc changé et Inspector strict identique. Ce n'est pas une garantie API et le cache antérieur B n'était pas archivé. Les deux **constructions indépendantes B et C** diffèrent entre elles (57 tactiques/types sur 149 noms Inspector communs), bien qu'elles passent toutes deux sur **cette seule paire**. Aucune conclusion de stabilité générale, de débit ou de déploiement.

Essai neuf `d` (16522) : **rouge** malgré 73,328 / 73,939 / 75,474 dB. Le pire écart indépendant 0,00319076 dépasse 0,00312975 requis, sur un seul échantillon rouge en (x=1670, y=920). Même permutation du cache lors du replay, sans rapport Inspector changé, mais cela ne rend pas le plan admissible. **2/3 froids ; réglage 32 seul non qualifié ; aucun nouveau tirage.** Un vrai contrôle de la qualité est requis avant d'accepter un plan construit à froid.
