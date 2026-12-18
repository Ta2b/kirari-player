#!/usr/bin/env python3
"""Comments, docstrings and documents in English.

Reads every tracked text file outside third_party/ and the fuzz corpora: the whole-line and trailing comments of
C++, CUDA, GLSL, Slang and .hook files, the whole-line comments of scripts, CMake, TOML and YAML, the docstrings of
Python files and the prose of Markdown files (outside code blocks). A line is refused when, once its quoted parts
are removed ("…", « … », `…`, “…”), it still holds two French words that English does not use ("les", "une",
"dans"…): quoting a French log line or menu label stays possible.

Measured on a copy of the project whose comments were still in French: more than 18,000 lines caught; no line of
this repository is refused.
"""
import ast
import os
import re
import subprocess
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

FRENCH = {
    "les", "des", "une", "est", "sont", "avec", "dans", "sur", "qui", "que", "pas", "mais", "cette", "ces", "leur",
    "leurs", "comme", "puis", "donc", "être", "fait", "peut", "à", "où", "était", "déjà", "quand", "alors", "ils",
    "nous", "vous",
}
QUOTED = re.compile(r'"[^"]*"|«[^»]*»|`[^`]*`|“[^”]*”')
WORD = re.compile(r"[a-zàâçéèêëîïôûùüÿœ]+")
SLASH = re.compile(r"\.(c|cc|cpp|h|hpp|cu|cuh|glsl|comp|hook|slang|mjs|js)$")
HASH = re.compile(r"(\.(sh|py|cmake|toml|yml|yaml|ps1|env|supp)$|(^|/)CMakeLists\.txt$|(^|/)Dockerfile$|^\.git[a-z]+$)")
SKIPPED = ("third_party/", "tests/fuzz/corpus/")


def french(text):
    words = WORD.findall(QUOTED.sub(" ", text.lower()))
    return sum(1 for w in words if w in FRENCH) >= 2


def slash_comment(line):
    """The text after the first // outside a string literal, or None."""
    quote = None
    i = 0
    while i < len(line):
        c = line[i]
        if quote:
            if c == "\\":
                i += 1
            elif c == quote:
                quote = None
        elif c in "\"'":
            quote = c
        elif line.startswith("//", i):
            return line[i + 2 :]
        i += 1
    return None


def docstrings(text):
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            doc = ast.get_docstring(node, clean=False)
            if doc:
                first = node.body[0].lineno
                for k, line in enumerate(doc.splitlines()):
                    yield first + k, line


def lines_to_check(path, text):
    if SLASH.search(path):
        for n, line in enumerate(text.splitlines(), 1):
            body = slash_comment(line)
            if body is not None:
                yield n, body
    elif HASH.search(path):
        for n, line in enumerate(text.splitlines(), 1):
            s = line.lstrip()
            if s.startswith("#") and not s.startswith("#!"):
                yield n, s[1:]
        if path.endswith(".py"):
            yield from docstrings(text)
    elif path.endswith(".md"):
        fenced = False
        for n, line in enumerate(text.splitlines(), 1):
            if line.lstrip().startswith("```"):
                fenced = not fenced
            elif not fenced:
                yield n, line


def main():
    files = subprocess.run(["git", "-C", ROOT, "ls-files", "-z"], capture_output=True, text=True, check=True)
    found = []
    for path in files.stdout.split("\0"):
        if not path or path.startswith(SKIPPED):
            continue
        try:
            with open(os.path.join(ROOT, path), encoding="utf-8") as f:
                text = f.read()
        except (UnicodeDecodeError, FileNotFoundError, IsADirectoryError):
            continue
        found += [f"{path}:{n}: {body.strip()}" for n, body in lines_to_check(path, text) if french(body)]
    if found:
        print("comments or documents in French (write them in English; quote a French string):", file=sys.stderr)
        print("\n".join(found), file=sys.stderr)
        return 1
    print("comments and documents: in English")
    return 0


if __name__ == "__main__":
    sys.exit(main())
