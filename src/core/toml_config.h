// toml++ configuration, read by each inclusion (TOML_CONFIG_HEADER, set by cmake/Dependencies.cmake on
// kirari::dep::toml) in the middle of its preprocessing: after its definition of TOML_ASSUME, before those of
// TOML_MAX_NESTED_VALUES and TOML_ASSERT_ASSUME.
#pragma once

// The copy fixed by cmake/TomlFixes.cmake: <toml++-kirari/toml.hpp>, never <toml++/toml.hpp>, whose parser
// has undefined behavior on a malformed file.
#ifndef KIRARI_TOML_FIXED
#error "inclure <toml++-kirari/toml.hpp>, la copie de toml++ corrigée par cmake/TomlFixes.cmake"
#endif

// A version of toml++ that would read this file before its own definition of TOML_ASSUME would overwrite it
// without a warning (system header): the error says so.
#ifndef TOML_ASSUME
#error "toml++ lit TOML_CONFIG_HEADER avant TOML_ASSUME : revoir src/core/toml_config.h"
#endif
// In Release, TOML_ASSERT_ASSUME becomes __assume (MSVC) or __builtin_assume (Clang): a parser precondition
// that toml++ takes for granted and that a malformed input violates (like the one TomlFixes.cmake fixes)
// would let the compiler remove the branch that reports the error. Nothing is assumed: the check stays in
// Debug (TOML_ASSERT), without effect elsewhere.
#undef TOML_ASSUME
#define TOML_ASSUME(expr) static_cast<void>(0)

// At most 128 nested values (arrays, inline tables) instead of 256: each level takes about 3 KB of stack
// under ASan, and toml++'s master branch lowered the limit for that reason.
#define TOML_MAX_NESTED_VALUES 128
