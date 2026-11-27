"""Turn a source file into chunks.

Code in languages with a tree-sitter grammar is split at definition boundaries. Markdown is
split by heading. Everything else falls back to overlapping line windows.
"""

from __future__ import annotations

import logging

from coderag.chunking.ast import chunk_code
from coderag.chunking.markdown import chunk_markdown
from coderag.chunking.text import chunk_lines
from coderag.config import ChunkingConfig
from coderag.languages import AST_LANGUAGES
from coderag.models import Chunk

# Bump when chunk boundaries change so existing indexes get rebuilt.
CHUNKER_VERSION = 1

log = logging.getLogger(__name__)

__all__ = ["CHUNKER_VERSION", "chunk_code", "chunk_file", "chunk_lines", "chunk_markdown"]


def chunk_file(
    path: str, language: str, text: str, cfg: ChunkingConfig | None = None
) -> list[Chunk]:
    cfg = cfg or ChunkingConfig()
    if not text.strip():
        return []
    if language in AST_LANGUAGES:
        try:
            return chunk_code(
                path, language, text, max_lines=cfg.max_lines, overlap=cfg.overlap_lines
            )
        except Exception:  # a grammar bug should cost us structure, not the file
            log.warning("AST chunking failed for %s, using line windows", path, exc_info=True)
    if language == "markdown":
        return chunk_markdown(path, text, max_lines=cfg.max_lines, overlap=cfg.overlap_lines)
    return chunk_lines(path, language, text, window=cfg.window_lines, overlap=cfg.overlap_lines)
