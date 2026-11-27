"""Split Markdown by ATX headings, ignoring '#' lines inside fenced code blocks."""

from __future__ import annotations

import re

from coderag.chunking.text import slice_region
from coderag.models import Chunk

_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")


def chunk_markdown(path: str, text: str, max_lines: int = 120, overlap: int = 10) -> list[Chunk]:
    lines = text.splitlines()
    # (start_line, breadcrumb) for each section; line numbers are 1-based.
    sections: list[tuple[int, str]] = [(1, "")]
    stack: list[tuple[int, str]] = []
    fence: str | None = None

    for i, line in enumerate(lines, start=1):
        fm = _FENCE.match(line)
        if fm:
            marker = fm.group(1)[0] * 3
            if fence is None:
                fence = marker
            elif marker == fence:
                fence = None
            continue
        if fence is not None:
            continue
        hm = _HEADING.match(line)
        if not hm:
            continue
        level, title = len(hm.group(1)), hm.group(2).strip()
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        crumb = " > ".join(t for _, t in stack)
        if i == 1:
            sections[0] = (1, crumb)
        else:
            sections.append((i, crumb))

    chunks: list[Chunk] = []
    for n, (start, crumb) in enumerate(sections):
        end = sections[n + 1][0] - 1 if n + 1 < len(sections) else len(lines)
        if end < start:
            continue
        chunks.extend(
            slice_region(path, "markdown", lines, start, end, "section", crumb, max_lines, overlap)
        )
    return chunks
