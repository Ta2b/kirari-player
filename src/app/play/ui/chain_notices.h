// What the screen says about an open chain: a refused fused engine, a precision reduced for speed. The facts
// come from the plan (chain_shape.h) and the backend; here only their sentence.
#pragma once

#include <string>
#include <string_view>

#include "app/play/i18n/i18n.h"
#include "chain/plan/chain_shape.h"
#include "gpu/backend.h"

namespace kirari::app::play {

// Two notices the next opening says in one message, first ahead: " · " between them, and once what both say
// (a preparation started again gives its reasons again).
i18n::Translated joined_notices(const i18n::Translated& first, const i18n::Translated& next);

// The opening's notice when a fused engine was refused; empty otherwise.
i18n::Translated fused_refusal_notice(const OpenedChain& opened);

// The notice of --vk-autotune asked for a chain that backend plays: under CUDA nothing is measured and no
// table is written. Empty: not asked, or Vulkan plays.
i18n::Translated idle_autotune_notice(bool vk_autotune, std::string_view backend);

// The notice of a precision loss accepted for speed (Vulkan): the number of layers, the loss against the
// float computation and the speed gain, each one stated as "not measured" when it is not, a gain from the
// preset table as recorded on its card; a float32 network computed in float16. Empty when there is nothing to
// say.
i18n::Translated reduced_precision_notice(const std::string& engine, const gpu::PrecisionNotice& reduced);

}  // namespace kirari::app::play
