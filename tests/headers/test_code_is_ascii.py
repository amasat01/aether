"""Shipped headers hold only ASCII outside comments.

A device compiler may rewrite any other character of a string literal as an escape sequence, and a host
compiler may then refuse that escape where the literal is not evaluated (the message of a static_assert).
"""

import re
from pathlib import Path

import pytest

HEADERS = Path(__file__).resolve().parents[2] / "aether"

# A string or character literal is matched first so that comment marks inside one are not read as a comment.
_TOKEN = re.compile(
    r'"(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)*\'|//[^\n]*|/\*.*?\*/', re.DOTALL
)


def code_without_comments(text: str) -> str:
    """Return ``text`` with every comment replaced by blanks of the same line count."""

    def blank(match: re.Match) -> str:
        token = match.group(0)
        return "\n" * token.count("\n") if token.startswith(("//", "/*")) else token

    return _TOKEN.sub(blank, text)


def non_ascii_lines(text: str) -> list[int]:
    """Return the 1-based lines of ``text`` whose code holds a character outside ASCII."""
    lines = code_without_comments(text).split("\n")
    return [number for number, line in enumerate(lines, 1) if not line.isascii()]


def shipped_headers() -> list[Path]:
    """Return every header under the library's include folder."""
    return sorted(
        path for path in HEADERS.rglob("*") if path.suffix in {".h", ".hpp", ".cuh"}
    )


def test_the_check_reads_a_literal_and_skips_a_comment():
    """A dash in a message is found; the same dash in either kind of comment is not."""
    text = 'static_assert(ok, "a — b"); // c — d\n/* e —\n f */ int g;\n'
    assert non_ascii_lines(text) == [1]
    assert non_ascii_lines(text.replace('"a — b"', '"a -- b"')) == []


@pytest.mark.parametrize(
    "header", shipped_headers(), ids=lambda path: str(path.relative_to(HEADERS))
)
def test_a_shipped_header_holds_only_ascii_outside_comments(header):
    """Every string literal and every line of code of a shipped header is ASCII."""
    assert non_ascii_lines(header.read_text(encoding="utf-8")) == []
