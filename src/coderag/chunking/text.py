"""Line-window chunking, used directly for plain text and to split oversized nodes."""

from __future__ import annotations

from coderag.models import Chunk


def windows(start: int, end: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """Split the inclusive line range [start, end] into windows of at most ``size`` lines.

    Consecutive windows share ``overlap`` lines. The last window is pinned to ``end``.
    """
    if size <= 0:
        raise ValueError("window size must be positive")
    overlap = max(0, min(overlap, size - 1))
    if end - start + 1 <= size:
        return [(start, end)]
    step = size - overlap
    out = []
    s = start
    while True:
        e = min(s + size - 1, end)
        out.append((s, e))
        if e == end:
            break
        s += step
    return out


def chunk_lines(
    path: str,
    language: str,
    text: str,
    window: int = 60,
    overlap: int = 10,
    kind: str = "text",
    symbol: str = "",
) -> list[Chunk]:
    lines = text.splitlines()
    return slice_region(path, language, lines, 1, len(lines), kind, symbol, window, overlap)


def slice_region(
    path: str,
    language: str,
    lines: list[str],
    start: int,
    end: int,
    kind: str,
    symbol: str,
    max_lines: int,
    overlap: int,
) -> list[Chunk]:
    """Make chunks for lines[start..end] (1-based, inclusive), windowing if it is too long."""
    chunks = []
    for s, e in windows(start, end, max_lines, overlap):
        body = "\n".join(lines[s - 1 : e])
        if not body.strip():
            continue
        chunks.append(
            Chunk(
                path=path,
                language=language,
                kind=kind,
                symbol=symbol,
                start_line=s,
                end_line=e,
                text=body,
            )
        )
    return chunks
