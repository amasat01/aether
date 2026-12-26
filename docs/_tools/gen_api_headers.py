#!/usr/bin/env python3
# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
"""Write docs/content/api/api_headers.rst, the list of every public header of aether with its one-line purpose.

The list is read from the headers themselves: each public header under ``aether/`` and the first phrase of its
``@brief`` (up to the first full stop, dash, semicolon or colon). A header is public unless it sits in a ``detail`` folder, in ``raise/arm`` (copies for the recording build), or is vendored from another project. A public header
without a ``@brief`` stops the run, so a new header cannot join the tree without saying what it is for.

    python3 docs/_tools/gen_api_headers.py           write the page
    python3 docs/_tools/gen_api_headers.py --check   exit 1 when the committed page differs from the headers
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PAGE = REPO / "docs" / "content" / "api" / "api_headers.rst"

# Headers copied from other projects keep their own comments and are not described here.
VENDORED = {"aether/fft/pocketfft_hdronly.h", "aether/dtype/dlpack.h"}

HEAD_LINES = 120
MIN_CHARS = 25
MAX_CHARS = 160
BRIEF = re.compile(r"@brief\s+(.*)")
SPAN = re.compile(r"`([^`]+)`")


def public_headers() -> list[Path]:
    found = []
    for path in sorted((REPO / "aether").rglob("*.h")):
        relative = path.relative_to(REPO).as_posix()
        parts = path.relative_to(REPO / "aether").parts
        if "detail" in parts or parts[:2] == ("raise", "arm") or relative in VENDORED:
            continue
        found.append(path)
    return found


def brief_of(path: Path) -> str:
    """The first sentence of the first ``@brief`` in the head of the file, on one line."""
    lines = path.read_text(encoding="utf-8").splitlines()[:HEAD_LINES]
    for index, line in enumerate(lines):
        match = BRIEF.search(line)
        if not match:
            continue
        words = [match.group(1).strip()]
        for follow in lines[index + 1 :]:
            text = follow.strip().lstrip("*").strip()
            if not text or text.startswith("@") or text.startswith("/"):
                break
            words.append(text)
        return first_sentence(" ".join(words))
    raise SystemExit(f"gen_api_headers: {path.relative_to(REPO)} has no @brief in its first {HEAD_LINES} lines")


def first_sentence(text: str) -> str:
    text = re.sub(r"\s+", " ", text.replace("%", "")).strip()
    ended = re.search(r"\.(\s|$)|\s\u2014\s|;\s|:\s", text)
    if ended and ended.start() >= MIN_CHARS:
        text = text[: ended.start()]
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS].rsplit(" ", 1)[0] + " ..."
    return text


def as_rst(text: str) -> str:
    """Markdown code spans become literals; the rest is escaped so no character is read as markup."""
    parts = []
    last = 0
    for span in SPAN.finditer(text):
        parts.append(escape(text[last : span.start()]))
        parts.append("``" + span.group(1).replace("``", "'") + "``")
        last = span.end()
        if text[last : last + 1].isalnum():
            parts.append("\\ ")
    parts.append(escape(text[last:]))
    return "".join(parts)


def escape(text: str) -> str:
    return re.sub(r"([\\*|_`])", r"\\\1", text)


def render() -> str:
    folders: dict[str, list[tuple[str, str]]] = {}
    for path in public_headers():
        relative = path.relative_to(REPO / "aether")
        folder = relative.parts[0] + "/" if len(relative.parts) > 1 else "(top level)"
        folders.setdefault(folder, []).append((f"aether/{relative.as_posix()}", brief_of(path)))
    out = [
        "Headers",
        "=======",
        "",
        "Every public header of aether and what it is for, one line each. The list is written by",
        "``docs/_tools/gen_api_headers.py`` from the first ``@brief`` of each header, so it always matches the tree.",
        "Headers in a ``detail`` folder, the copies under ``raise/arm`` and the two vendored ones are left out. The classes and functions are on the",
        "module pages in :doc:`api_reference`.",
        "",
    ]
    for folder in sorted(folders, key=lambda name: (name != "(top level)", name)):
        title = folder
        out += [title, "-" * len(title), "", ".. list-table::", "   :header-rows: 1", "   :widths: 35 65", "",
                "   * - Header", "     - What it is for"]
        for header, brief in folders[folder]:
            out += [f"   * - ``{header}``", f"     - {as_rst(brief)}"]
        out.append("")
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="exit 1 when the committed page is stale")
    args = parser.parse_args()
    text = render()
    if args.check:
        if not PAGE.exists() or PAGE.read_text(encoding="utf-8") != text:
            print(f"gen_api_headers: {PAGE.relative_to(REPO)} is stale; run python3 docs/_tools/gen_api_headers.py", file=sys.stderr)
            return 1
        print(f"gen_api_headers: {PAGE.relative_to(REPO)} is current")
        return 0
    PAGE.write_text(text, encoding="utf-8")
    print(f"gen_api_headers: wrote {PAGE.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
