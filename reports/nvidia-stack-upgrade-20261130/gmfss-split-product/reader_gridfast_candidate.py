#!/usr/bin/env python3
"""Cold fusion combo14 et warm cache-only ; même IFNet nonconv, deux gardes effectives."""
import reader_nonconv_candidate
import reader_candidate as base

base.RELINK = base.UP / "gmfss-gridfast-product-relink"
base.MODULE_SHA = "19171fde9e6f60a9a4ef667e4138cb7791605ebe3dc23225a68eb3242457e7d7"
base.PLAYER_SHA = "9e6a5ce8bf351c754af3923bce110493b2e46c18272ee2fbbbdf5e6ce7a5cfdd"
base.REQUIRE_COMBO14 = True

if __name__ == "__main__":
    base.main()
