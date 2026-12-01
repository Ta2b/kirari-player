# Bilan NVIDIA : latences constatées et gains réellement retenus

30/11/2026, RTX 4070 Ti Ada, Linux. Ce bilan de reprise ne remplace pas les résultats bruts. Les mesures **denses**, **par sous-graphe**, **de fenêtre** et **par instant** n'ont pas le même périmètre ; il est incorrect d'additionner leurs temps ou d'inventer 624 chronos individuels à partir du graphe ONNX. L'[inventaire des 624 nœuds de convolution sur 16 graphes](convolution-inventory/README.md) relie les familles et reçus. Les chronos récents ont eu lieu avec le bureau actif : diagnostics, pas plafond isolé.

## Comparaisons qui ont changé ou confirmé une décision

| Famille / même périmètre par paire | Témoin | Challenger et résultat | Décision |
|---|---:|---:|---|
| SPAN Balanced C64 entier dense 1080p→4K, Release, 11.3 | TensorRT 3/0 ~13,93 ms | CUDA natif ~10,09 ms (−27,6 %), 68,25 dB contre référence FP32 | CUDA natif retenu. Du profil dense plus récent à 8,171 ms au repère physique, ne pas extrapoler un gain de lecture. |
| SPAN Sharp1 C48 entier dense 1080p→4K | TRT 5/3 10,623–11,227 ms | CUDA vertical 3,743–4,344 ms | Natif retenu sur Ada. Les autres formes et GPU ont leurs propres décisions. |
| TemporalFix fenêtre S1 demi-1080p, plan local exact | N6 RC11 2,504/2,319 ms | N2 2,001/2,012 ms (−20/−13 %), parité exacte | **Non promu** : ABBA/BAAB lecteur p95/p50 contradictoires ; stock conservé. |
| DistilDRBA 4K, ancien moteur entier, même banc | 9,740 ms | compact 6,703 ms (−31,2 %) | Gain historique acquis à son périmètre. La nouvelle route fusionnée n'est pas le même moteur entier. |
| GMFSS paire complète avec/ sans réemploi FeatureNet, 11.3 | 21,749 ms | 18,899 ms (−13,1 %), 14 sorties bit-identiques | Réemploi gardé ; la paire réelle 11.5 a ses mesures et garde flow indépendante rouge. |
| GMFSS nouvelle fusion IFNet TensorRT + GridNet fixe FP32 | 54,106/52,919 ms | IFNet full-f32 + GridNet combo14 23,32–23,84 ms, gardes 3/3 | Le gain est **interne au nouveau candidat**, pas face à l'ancien natif ~20,65 ms. Le cold local est nouveau et stable à son périmètre ; le débit et la fidélité de la paire ne sont pas encore au niveau demandé. |

Sources : [suivi historique](../Qualification%20NVIDIA%20-%20suivi.md), [fermeture SPAN](../span-fermeture-convs-20261130/README.md), [stock TemporalFix vs N2 local](../tfix-window-n2-20261130/gpu-local-cold-desktop-20261130/summary.json), [GMFSS](../gmfss-fusion-tensorrt-20261129.md), [reçus 11.5](gmfss-split-product/).

## Les temps des recettes réellement exécutées dans le paquet public 11.5

Chaque ligne est une médiane GPU du rôle indiqué (hors temps d'attente CPU/présentation). Les RIFE/DRBA ci-dessous sont les voies fusionnées CUDA/TensorRT, pas des moteurs séparés. TFix Light demi-taille et SPAN Balanced sont activés dans les trois premières lignes.

| Lecture 1080p→4K | TFix encodeur | TFix fenêtre | SPAN entier natif | Interpolation fusionnée | Images fraîches, manques |
|---|---:|---:|---:|---:|---|
| RIFE 4.22 Lite ×2 chaud | 0,126 ms | 2,324 ms | 9,315 ms | 1,996 ms | 271/6s, 0 |
| RIFE 4.25 ×7 chaud | 0,128 ms | 2,324 ms | 9,514 ms | 2,982 ms | 881/6s, 20 |
| DistilDRBA v2 Lite ×2 chaud | 0,125 ms | 2,677 ms | 9,455 ms | 0,693 ms | 270/6s, 1 |
| RIFE 4.25 ×7, SPAN Performance C48 non-Sharp1 | 0,13 ms | 2,29 ms | 4,45 ms | 2,10 ms | 881/6s, 20 |
| RIFE 4.25 ×7 HDR grade ON (distinct) | 0,128 ms | 2,925 ms | 8,700 ms | 2,726 ms | 822/6s, 79 |
| DistilDRBA 4K ×2, autre recette | — | — | — | 1,858 ms | 83/2,5s, 0 |

[Reçus du paquet public](RC11-LINUX-PUBLICATION.md). Cadences cibles 60/120 : RIFE Lite ×2,5 0 manque, DistilDRBA ×5 2 manques sur 6s ; physique 165 Hz inchangé. Une image tenue volontairement n'est pas un manque. Ce tableau ne compare pas directement des modes de cadence différents ni des poids SPAN de qualité différente. Sur les trois modes, le passage de la même fixture 1080p de 24 trames avec coupe et EOF est vert (35/34 fraîches/confirmées, 0 manque, PTS 0→959ms, 24/24 fenêtres TemporalFix, une coupe reconnue).

**TemporalFix Normal/S2 et Strong/S3 (public RC11, 09:27)** : même RIFE4.25 ×2 + SPAN Balanced, 6s/1080p demi-taille. Normal froid/chaud fenêtre 2,292/2,294ms ; Strong 2,325/2,527ms, encodeur tous ~0,125ms. Les quatre passages sont verts, zéro manque à chaud, dix nouveaux plans officiels inspectés (11→16→16→21→21), aucun refus CUDA Graph. [Rapport](RC11-TFIX-LEVELS1080.md). Les différences de poids empêchent d'y lire un choix de fidélité artistique, et ce n'est pas un duel ABBA.

**Témoin portable stock Vulkan** sur la même RTX, mais TFix indisponible et grade OFF : RIFE 4.25 entier ~58,8 ms + SPAN Balanced ~28,9ms ; DistilDRBA fusionné 3,66ms + SPAN Balanced 28,88ms (×2 chaud, 269 confirmées, 0 manque), puis ×7 498 confirmées/6s et 397 manques. Avec SPAN Performance C48 (poids différent), ×7 885 confirmées/6s, 14 manques, SPAN 12,34ms et DRBA 3,57ms. L'écart de poids et l'absence de TFix empêchent de présenter ce dernier chiffre comme une équivalence de la recette NVIDIA. [Décision portable](../portabilite-kirari-20261130/DECISION-PROVISOIRE.md).

GMFSS expérimental (hors paquet public) : nouveau plan full-f32 construit à froid, puis combo14 chargé et testé, paire réutilisée 23,79 ms, fusion 24,21–25,22 ms dans le lecteur, splat 1,50 ms ; environ 102–110 nouvelles sur les courts parcours, pas 48 i/s garanties. Le plan GMFlow réellement consommé a 8/36 rôles indépendants verts, comme anciens témoins rouges ; certains rôles réels régressent. **La première ouverture est résolue localement, mais la qualité complète et le débit cible GMFSS restent à établir.**

Le contrôle de l'image finale du 30/11 08:41 renforce ce verdict. Deux triplets réels A,B,C : A,C alimentent les deux routes historiques 11.3 et actuelle 11.5, même fusion full-f32+combo14, B tenue à part. Même oracle indépendant paire ONNX FP32→splats CPU→fusion ONNX FP32. Face à B, les PSNR couleur changent très peu (cas 13 ~41,7/43,5/44,4 dB, cas 18 ~51,0/52,8/51,9→50,8/52,5/51,8). En revanche, face à l'oracle complet, l'actuelle 11.5 baisse de ~2,3–2,7 dB au cas 13 et ~3,9–4,0 dB au cas 18, max abs .0461→.0677 et .0359→.0696 respectivement. La fusion seule par payload reste ~83 dB ; cas 18 mêmes précisions natives paire. Cela situe le déficit en amont de la fusion, sans prétendre qu'une image intermédiaire réelle est une vérité physique du mouvement. [Mesures](../../build/chantier-nvidia/upgrade-11.5-20261130/gmfss-midpoint-v1/). Les seuils M3 n'ont pas changé. La dernière localisation markDebug a reproduit les sorties de la paire mais écrasé des captures où le même nom est notifié plusieurs fois : attribution interne non fiable et balayage arrêté. [Troisième triplet Nia en vrai mouvement](gmfss-split-product/midpoint-nia-v1.md), ~21 % des pixels en mouvement : écart inter-route 43,3–44,0 dB et max .2583, erreur moyenne face à B réel similaire ; oracle complet indisponible après deux refus d'écriture CPU. Aucune nouvelle variante ni troisième tentative n'est justifiée par ces résultats.

## Ce que le chiffre de 90 % signifie

Le repère 90 % initial n'est ni un score utilisateur ni un seuil de release. Dans le profil SPAN Balanced 8,171 ms, la borne calcul+trafic des opérations actuelles est 6,804 ms (83 % du repère sur matériel/mesures historiques), tandis que le scénario algorithmique futur donne 3,1054 ms (38 %). Ces hypothèses ne sont pas des opérations déjà réalisées. La [note des plafonds réels](../Plafonds%20réels%20des%20convolutions%20Kirari.md) distingue ces limites. Les choix de production restent guidés par qualité, stabilité du cache et présentation réelle, pas par un pourcentage de plafond calculé sur un autre périmètre.
