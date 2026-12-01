# Couverture lecture du candidat stable `64af5782` — 29/11/2026

RTX 4070 Ti, Linux/Wayland 165 Hz physique, TensorRT 11.3 build99, même binaire Release SHA `86417c94d5fce6b8e894c111b4f07545b073ebe1c70bdf1e4086b77b1fe65172`. Source SNK 1080p à 220 s, SPAN Balanced natif, TemporalFix Light, profils privés copiés sans modifier les caches utilisateur. Les trois exécutions du job `32804` sont terminées **exit0** ; aucun constructeur autorisé. Traces complètes dans `build/chantier-nvidia/64af-{rife422-long165-A,rife422-long165-B,gmfss-hdr}-20261129`.

| Recette | Durée | Images fraîches | Échéances manquées | p95 intervalle | Présentations Wayland revenues / demandées |
|---|---:|---:|---:|---:|---:|
| RIFE 4.22 ×7, SDR grade éteint A | 45 s | 7 069 | 121 | 6,112 ms | 7 072 / 7 076 |
| RIFE 4.22 ×7, SDR grade éteint B | 45 s | 7 068 | 124 | 6,099 ms | 7 071 / 7 075 |
| GMFSS ×2, HDR grade actif | 20 s | 695 | 218 | 71,733 ms | 702 / 703 |

RIFE : période physique 6,061 ms, PTS frais monotones et uniques dans les deux passages, 6 947 PTS communs (98,27 % du plus grand jeu), 0 feedback écarté ou perdu. Même verdict natif gardé (encodeur TensorRT, blocs 0/1 TRT, blocs 2/3 f16, fin fondue), le préfixe hybride optionnel absent du cache est explicitement écarté ; le chemin stable continue en cache seul. Le résultat atteste la tenue longue de la lecture et les retours mais **pas** une cadence 165 i/s sans pertes (environ 157 nouvelles images/s, 121/124 échéances manquées).

GMFSS : surface HDR10 et HDR SDL actifs, écran grade chaque image, 695 passes du grade interne attestées ; deux LUT de look externes non présentes sont signalées, aucune preuve de leur comportement. 323 paires/251 fusions, paire réutilisée p50 19,647 ms, fusion p50 19,744 ms, splatting p50 1,681 ms, p95 respectifs 21,740 / 22,203 / 2,207 ms. Le lecteur présente ~34,75 nouvelles images/s, loin de 47,952 attendues ; 218 échéances manquées, une présentation écartée et zéro perte de feedback. **Couverture HDR fonctionnelle, cible de débit non atteinte**. Ni NVOF, ni correctif de précision/cadence non qualifié n'a été activé. Pas de qualification visuelle de LUT externe ni comparaison causale grade ON/OFF à partir de ce passage.

Le candidat stable demeure intact ; la comparaison GridNet à qualité commune est documentée séparément. La prochaine couverture locale est le modèle Sharp1 Performance C48 à pleine résolution (job `42749`) puis l'import signé avec une clé de test sur le binaire exact (job `21504` en attente du verrou). Windows/Ampere/Blackwell et publication GitHub demeurent non qualifiés, conformément aux limites connues.
