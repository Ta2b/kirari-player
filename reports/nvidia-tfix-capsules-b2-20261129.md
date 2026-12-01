# TemporalFix — qualification des captures B2 (29/11/2026)

Patch `reports/nvidia-contextes-capsules-B2-tfix-20261129.patch` appliqué dans le checkout historique du chantier NVIDIA, non transféré au candidat stable nettoyé. Compilation Release module `a9e3cced68dcb6e7347accb080dd246ea1069db3867787dce4f780645f8ebe78` réussie. Mini-banc recompilé avec la définition concrète de TfixWindowEngine et le modèle Strong S3, binaire `46f0719a0323c7d654dab3ab8286ce9729a8d1c0861152b299853a6b38313b68`.

- 1 666 assertions, 2 cas TemporalFix, vert : formes 48×64, demi-taille et taille complète ; égalité octet par octet direct/rejeu des sorties et intermédiaires traits/Y2/tête, rotation et sentinelles des sorties, captures et rejouées sans refus. Essai avec le drapeau native, route valide à la sortie (une voie native peut être refusée par la qualification au chargement).
- 4 394 assertions, 4 cas de régression captures ordinaire, composée et registre/RIFE partitionné, verts sur le même module.
- Cache test privé, original restauré, lien trtexec retiré ; aucun changement des réglages du lecteur habituel. Logs/manifest et delta plans/Inspector : `build/chantier-nvidia/lot2-trt-capsules-20261129/B2-tfix-product-gpu.log`, `B2-tfix-mini-link-qualification.json`, `B2-tfix-private-cache-delta.tar.zst` (le delta complète l'archive privée B2 partition).

**Limites** : le test est matériel mais à petite forme, ne qualifie pas seul 540×960 / 1920×1080, croissance d'arène, longue lecture ni le candidat main (ABI différente). Ne pas activer de nouveau chemin d'optimisation ou de plan par défaut avant la qualification complète.
