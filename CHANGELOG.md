# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] - 2026-11-27

First release.

### Added

- Repository discovery that honours root and nested `.gitignore` files and skips vendor
  directories, lockfiles, generated sources, binaries and oversized files.
- tree-sitter chunking for Python, Go, TypeScript/TSX and JavaScript at function, method,
  class and type boundaries, with doc comments attached. Heading-based Markdown chunking and a
  line-window fallback for other text.
- Incremental indexing driven by a per-file SHA-256 manifest. Automatic full rebuild when the
  embedder or chunker version changes.
- Embedding through any OpenAI-compatible `/embeddings` endpoint, plus an offline hashing
  embedder.
- BM25 with a code-aware tokenizer, persisted as JSON.
- `vector`, `bm25` and `hybrid` (Reciprocal Rank Fusion) search modes with language, kind and
  path-glob filters. Optional FlashRank reranking (`coderag[rerank]`).
- Score demotion for test files and prose chunks, configurable through
  `search.test_weight`, `search.test_patterns` and `search.doc_weight`.
- Eval harness: YAML golden sets, hit@1, recall@k, MRR, nDCG@k, symbol- or file-level
  matching, JSON and Markdown reports, `--fail-under` gate.
- MCP server with `search_code`, `get_chunk`, `index_status` and `reindex` over stdio and
  streamable HTTP.
- CLI: `index`, `search`, `eval`, `serve`, `status`.
- A 28-query golden set over this repository's own source.

[Unreleased]: https://github.com/jonthdiaz/coderag/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/jonthdiaz/coderag/releases/tag/v0.1.0
