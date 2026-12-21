#!/usr/bin/env python3
"""The module graph: read back from the kirari_add_module calls of src/, without configuring CMake.

Refused:
- a cycle between modules (DEPS and PRIVATE_DEPS);
- a declared dependency none of whose headers any file of the module includes (render → subs, for example);
- an include of another module that is not declared, directly or through a public dependency.
A module's files: its SOURCES and the headers of the same name; a lone header attaches to the module of its folder
that has no sources (interface module), otherwise to the module that owns the folder.

gpu and onnx: kirari::gpu is the engines' interface (backend.h, kernel_ops.h), without sources; onnx reads it, and
the backends loaded at run time (vulkan/backend, cuda) link onnx. The gpu/ folder holds both sides, the module
graph has no cycle, and this script keeps it that way.

The backends loaded at run time are built by add_library(<name> MODULE), not kirari_add_module: each is read as a
module too, with the files of that call and of the kirari_backend_* static libraries of its folder it links, and
the kirari:: libraries of its target_link_libraries as dependencies. An include of the player (app/, chain/) from
the CUDA backend is refused like any undeclared include.
"""
import os
import re
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(ROOT, "src")


def strip_comments(text):
    return "\n".join(line.split("#", 1)[0] for line in text.splitlines())


def modules():
    found = {}
    for base, _, files in os.walk(SRC):
        if "CMakeLists.txt" not in files:
            continue
        text = strip_comments(open(os.path.join(base, "CMakeLists.txt"), encoding="utf-8").read())
        for match in re.finditer(r"kirari_add_module\(", text):
            depth, i = 1, match.end()
            while depth and i < len(text):
                depth += {"(": 1, ")": -1}.get(text[i], 0)
                i += 1
            words = re.findall(r'"[^"]*"|[^\s()]+', text[match.end():i - 1])
            name, section = words[0], None
            mod = {"dir": base, "sources": [], "deps": [], "public": []}
            for word in words[1:]:
                if word in ("SOURCES", "DEPS", "PRIVATE_DEPS"):
                    section = word
                elif section == "SOURCES" and not word.startswith(('"$', "$")):
                    mod["sources"].append(os.path.normpath(os.path.join(base, word.strip('"'))))
                elif section in ("DEPS", "PRIVATE_DEPS"):
                    dep = re.search(r"kirari::(\w+)", word)
                    if dep and not word.startswith("kirari::dep::"):
                        mod["deps"].append(dep.group(1))
                        if section == "DEPS":
                            mod["public"].append(dep.group(1))
            # A module whose sources all sit in one subfolder (chain/plan, chain/run) owns that subfolder: two
            # modules of one CMakeLists.txt are then told apart, and their includes checked like any other.
            if mod["sources"]:
                common = os.path.commonpath([os.path.dirname(s) for s in mod["sources"]])
                if common.startswith(base + os.sep):
                    mod["dir"] = common
            found[name] = mod
    return found


def call_words(text, start):
    """The words of the CMake call whose opening parenthesis ends at start."""
    depth, i = 1, start
    while depth and i < len(text):
        depth += {"(": 1, ")": -1}.get(text[i], 0)
        i += 1
    return re.findall(r'"[^"]*"|[^\s()]+', text[start:i - 1])


def backend_modules(mods):
    """The add_library(<name> MODULE) backends, as modules: their sources, those of the static kirari_backend_*
    libraries of the same CMakeLists.txt they link, and their kirari:: link dependencies (all private)."""
    listed = {s for mod in mods.values() for s in mod["sources"]}
    found = {}
    for base, _, files in os.walk(SRC):
        if "CMakeLists.txt" not in files:
            continue
        text = strip_comments(open(os.path.join(base, "CMakeLists.txt"), encoding="utf-8").read())
        libraries, links = {}, {}
        for match in re.finditer(r"\badd_library\(", text):
            words = call_words(text, match.end())
            kind = words[1] if len(words) > 1 else ""
            sources = words[2:] if kind in ("MODULE", "STATIC", "SHARED") else words[1:]
            libraries[words[0]] = (kind, [os.path.normpath(os.path.join(base, w.strip('"'))) for w in sources
                                          if not w.startswith(('"$', "$"))])
        for match in re.finditer(r"\btarget_link_libraries\(", text):
            words = call_words(text, match.end())
            links.setdefault(words[0], []).extend(words[1:])
        for name, (kind, sources) in libraries.items():
            if kind != "MODULE":
                continue
            todo, seen, deps = [name], set(), []
            while todo:
                lib = todo.pop()
                if lib in seen:
                    continue
                seen.add(lib)
                for word in links.get(lib, []):
                    dep = re.fullmatch(r"kirari::(\w+)", word)
                    if dep:
                        deps.append(dep.group(1))
                    elif word in libraries and word.startswith("kirari_backend_"):
                        todo.append(word)
            files = [f for lib in sorted(seen) if lib in libraries for f in libraries[lib][1] if f not in listed]
            dirs = {os.path.dirname(f) for f in files}
            found[name] = {"dir": os.path.commonpath(sorted(dirs)) if dirs else base, "sources": files,
                           "deps": sorted(set(deps)), "public": [], "backend": True}
    return found


def owner_of(path, mods):
    """The module of a file of src/: the one that lists it, otherwise that of its nearest folder."""
    stem = os.path.splitext(path)[0]
    for name, mod in mods.items():
        if any(os.path.splitext(s)[0] == stem for s in mod["sources"]):
            return name
    best = None
    for name, mod in mods.items():
        d = mod["dir"]
        if path.startswith(d + os.sep) and (best is None or len(d) > len(mods[best]["dir"]) or
                                            (d == mods[best]["dir"] and not mod["sources"])):
            best = name
    return best


def reachable(name, mods):
    """What the module sees: itself, its dependencies, and their public dependencies."""
    seen, todo = {name}, list(mods[name]["deps"])
    while todo:
        dep = todo.pop()
        if dep in seen or dep not in mods:
            continue
        seen.add(dep)
        todo.extend(mods[dep]["public"])
    return seen


def main():
    mods = modules()
    mods.update(backend_modules(mods))
    errors = []
    # Cycles.
    state = {}

    def visit(name, stack):
        state[name] = 1
        for dep in mods[name]["deps"]:
            if dep not in mods:
                continue
            if state.get(dep) == 1:
                errors.append("cycle: " + " → ".join(stack[stack.index(dep):] + [dep]))
            elif dep not in state:
                visit(dep, stack + [dep])
        state[name] = 2

    for name in sorted(mods):
        if name not in state:
            visit(name, [name])
    # Inclusions.
    for name, mod in sorted(mods.items()):
        files = set(mod["sources"])
        for s in mod["sources"]:
            header = os.path.splitext(s)[0] + ".h"
            if os.path.exists(header):
                files.add(header)
        if not mod["sources"]:
            files = {os.path.join(mod["dir"], f) for f in os.listdir(mod["dir"]) if f.endswith(".h")}
        # The module's internal headers without a source of their own (onnx/protobuf_fields.h): their includes
        # count too, followed from header to header.
        pending = list(files)
        while pending:
            path = pending.pop()
            if not os.path.exists(path):
                continue
            for inc in re.findall(r'^#include "([^"]+)"', open(path, encoding="utf-8").read(), re.M):
                target = os.path.normpath(os.path.join(SRC, inc))
                if target not in files and os.path.exists(target) and owner_of(target, mods) == name:
                    files.add(target)
                    pending.append(target)
        used = set()
        visible = reachable(name, mods)
        for path in sorted(files):
            if not os.path.exists(path):
                continue
            for inc in re.findall(r'^#include "([^"]+)"', open(path, encoding="utf-8").read(), re.M):
                target = os.path.join(SRC, inc)
                if not os.path.exists(target):
                    continue
                dep = owner_of(os.path.normpath(target), mods)
                if dep is None or dep == name:
                    continue
                used.add(dep)
                same_dir = mods[dep]["dir"] == mod["dir"]
                if dep not in visible and not same_dir:
                    errors.append(f"{os.path.relpath(path, ROOT)} includes {inc}: kirari::{dep} not declared")
        used_dirs = {mods[d]["dir"] for d in used}
        for dep in [] if mod.get("backend") else mod["deps"]:
            if dep in mods and dep not in used and mods[dep]["dir"] not in used_dirs:
                errors.append(f"kirari::{name} declares kirari::{dep} without including one of its headers")
    for line in errors:
        print(line)
    if errors:
        print("::error::module graph: fix the DEPS of kirari_add_module (tools/ci/check-module-graph.py)")
        return 1
    print(f"module graph: {len(mods)} modules, no cycle")
    return 0


if __name__ == "__main__":
    sys.exit(main())
