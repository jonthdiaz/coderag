"""Map file names to the language labels used across the index."""

from __future__ import annotations

from pathlib import PurePath

# Languages with a tree-sitter chunker.
AST_LANGUAGES = frozenset({"python", "go", "typescript", "tsx", "javascript"})

_EXTENSIONS: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".go": "go",
    ".ts": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".tsx": "tsx",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".md": "markdown",
    ".markdown": "markdown",
    # Indexed with the line-window chunker.
    ".rs": "rust",
    ".java": "java",
    ".kt": "kotlin",
    ".rb": "ruby",
    ".php": "php",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".cs": "csharp",
    ".swift": "swift",
    ".scala": "scala",
    ".sh": "shell",
    ".bash": "shell",
    ".zsh": "shell",
    ".sql": "sql",
    ".proto": "protobuf",
    ".graphql": "graphql",
    ".tf": "terraform",
    ".toml": "toml",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".json": "json",
    ".ini": "ini",
    ".cfg": "ini",
    ".rst": "rst",
    ".txt": "text",
    ".html": "html",
    ".css": "css",
    ".scss": "css",
}

_FILENAMES: dict[str, str] = {
    "Dockerfile": "dockerfile",
    "Makefile": "make",
    "Justfile": "make",
    "Containerfile": "dockerfile",
}


def detect_language(path: str | PurePath) -> str | None:
    """Return the language label for ``path`` or None if we don't index that kind of file."""
    p = PurePath(path)
    if p.name in _FILENAMES:
        return _FILENAMES[p.name]
    return _EXTENSIONS.get(p.suffix.lower())


def display_language(language: str) -> str:
    """Collapse parser variants into the label users filter on (tsx -> typescript)."""
    return "typescript" if language == "tsx" else language
