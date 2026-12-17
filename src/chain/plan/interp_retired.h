// The retired interpolation choices (docs/interpolation.md): RIFE 4.26 onto 4.25, 4.25 lite onto 4.22 lite.
// The player neither ships nor cuts them any more; an old play.toml that names them is read back. The TOML
// migrates its old blends in settings_toml.cpp; GMFSS union stays GMFSS, with or without its CUDA kernels.
#pragma once

#include <string>
#include <string_view>

#include "chain/plan/chain_settings.h"

namespace kirari::app::play {

// The menu's RIFE model closest to a retired model; the other names, and the empty name (the default), as
// they are.
std::string_view nearest_rife_model(std::string_view model);

// play.toml read back: retired model replaced.
void retire_interpolation(ChainSettings& settings);

}  // namespace kirari::app::play
