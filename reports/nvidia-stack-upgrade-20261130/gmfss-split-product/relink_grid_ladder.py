#!/usr/bin/env python3
"""Relink séparé de la cascade déterministe, même cache IFNet nonconv."""
import relink_gridfast as fast
import relink_candidate as base

base.OVERLAY = base.HERE / "candidate-grid-ladder"
base.OUT = base.UP / "gmfss-grid-ladder-product-relink"
base.CERT = base.OVERLAY / "src/gpu/cuda/backend/gmfss_split_bounds.h"

if __name__=="__main__":
    fast.main()
