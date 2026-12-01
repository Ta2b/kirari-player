# Export source impaire — diagnostic de stabilité (29/11/2026)

Source réelle du banc synthétique FFV1 (`source-odd-cut.mkv`, yuv444p10le) : 1919×1079, 24 images, coupe à 501 ms. Configuration RIFE 4.22 Lite ×2 + SPAN Balanced ×2 + TemporalFix Light, NVIDIA hybride ou blocs TRT, grade OFF, cache seul. Module B2 TFix du checkout historique, non encore porté au candidat stable.

Premier passage avec le profil DRBA : refus `FieldMissing` normal (manque les plans RIFE), aucun constructeur local invoqué. Log persistant `build/chantier-nvidia/odd-rife422-cache-miss-20261129/`. Second passage copie privée du profil RIFE du banc ABBA, deux exports réussis et analysés, mais **porte finale rouge**.

- 47 PTS exacts (±0,5 ms), même format et PTS entre routes, répétition de coupe exacte.
- PSNR relatif min 83,72 dB, bords min 83,95 dB, comparaison de deux routes uniquement (pas oracle indépendant de fidélité absolue).
- **Résolution non conforme** : attendu 3838×2158 ; obtenu 3836×2156 pour les deux. Le log prouve une entrée de travail SPAN 1918×1078 (source 1919×1079), TemporalFix Light désactivé (« taille de travail impaire à demi-taille »). Recette non conforme, `valid_cadence:false` au sens du banc global. Ce n'est pas une preuve de stabilité.

Rapport, commandes, journaux, traces et `framemd5` : `build/chantier-nvidia/odd-rife422-cache-proof-20261129/` ; vidéos produites temporairement dans `/tmp/kirari-lot2-odd-rife422-cache-proof-20261129/` uniquement. Correctif à investiguer : distinguer taille logique source/sortie et taille de travail alignée (pad/crop explicites), ne pas modifier le champ de l'image ou la cadence et ne pas activer TemporalFix sur une forme non validée. Agent dédié sur candidat propre ; qualification GPU intégrée nécessaire.
