#pragma once

#include "app/play/i18n/i18n.h"

namespace kirari::app::play {

// A test that checks the French texts switches the interface to French for its scope (English is the
// default), then gives it back to English.
struct FrenchUi {
  FrenchUi() { i18n::set_language(i18n::Language::French); }
  ~FrenchUi() { i18n::set_language(i18n::Language::English); }
  FrenchUi(const FrenchUi&) = delete;
  FrenchUi& operator=(const FrenchUi&) = delete;
};

}  // namespace kirari::app::play
