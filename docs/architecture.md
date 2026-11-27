# Architecture

coderag is a pipeline with two halves that share an on-disk index: indexing writes it,
search reads it. The CLI, the MCP server and the eval harness are thin layers over search.

```
src/coderag/
  config.py        defaults, coderag.toml, CODERAG_* env overrides
  discovery.py     which files get indexed
  languages.py     extension -> language label
  chunking/        ast.py (tree-sitter), markdown.py, text.py (line windows)
  tokenize.py      code-aware tokenizer shared by BM25 and the hash embedder
  embeddings.py    Embedder protocol, OpenAI-compatible client, HashEmbedder
  store.py         Chroma collection wrapper
  lexical.py       BM25 index with per-document term frequencies
  indexer.py       manifest + incremental indexing
  fusion.py        Reciprocal Rank Fusion
  search.py        modes, filters, test/prose priors, rerank
  rerank.py        optional FlashRank cross-encoder
  evals/           golden file parser, metrics, runner
  mcp_server.py    MCP tools
  cli.py           argparse entry point
```

## On-disk layout

Everything goes in `<repo>/.coderag/` unless `index.dir` says otherwise:

| path | contents |
|---|---|
| `manifest.json` | embedder name, chunker version, and for each file its SHA-256 and chunk ids |
| `bm25.json` | term frequencies and metadata per chunk |
| `chroma/` | Chroma persistent collection: vectors, chunk text, metadata |
| `models/` | reranker weights, downloaded on first use |
| `.gitignore` | a single `*`, so the index never ends up in a commit |

## Discovery

`discover()` walks the tree with `os.walk`, pruning directories as it goes. In order, it drops:

1. Directories that are almost never source: `.git`, `node_modules`, `vendor`, `dist`,
   `build`, virtualenvs, tool caches, and the index dir itself.
2. Paths matched by a `.gitignore` (the root one and any nested ones, each applied relative to
   its own directory) or by `index.exclude`.
3. Lockfiles (`uv.lock`, `package-lock.json`, `go.sum`, ...) and generated files, detected by
   name (`*_pb2.py`, `*.pb.go`, `*.min.js`) or by a marker such as `Code generated ... DO NOT
   EDIT` in the first five lines.
4. Files with no known language, files over `index.max_file_bytes`, and files with a NUL byte
   or invalid UTF-8 in the first 8 KB.

Lockfiles and generated code are excluded because they are large, they match almost every
identifier query, and nobody wants them as a search result.

## Chunking

Retrieval quality depends more on chunk boundaries than on anything else in the pipeline. A
chunk that cuts a function in half can't be found by its name and its body at the same time.

For Python, Go, TypeScript/TSX and JavaScript, `chunking/ast.py` parses the file with
tree-sitter and walks the top-level nodes:

- Functions, classes, interfaces, type aliases, enums and Go type declarations each become a
  chunk. `export` wrappers and Python decorators are included in the span.
- `const handler = () => {}` and `const f = function () {}` count as functions.
- A class that contains methods produces a header chunk (signature, docstring, fields) plus one
  chunk per method, named `Class.method`. Go methods are named after the receiver type, with
  pointers stripped, so `func (p *Processor) Submit` becomes `Processor.Submit`. A class with no
  methods stays one chunk.
- Comments directly above a definition, with no blank line in between, are attached to it.
  Doc comments are often the closest thing in the file to the words a person searches with.
- Everything else (imports, constants, script code) is grouped into `module` chunks, so every
  non-blank line of the file is in some chunk. There's a test for that.
- Nodes longer than `chunking.max_lines` are split into overlapping windows that keep the
  symbol name.

Markdown is split at ATX headings, skipping `#` lines inside fenced code blocks. Each section's
symbol is its heading path, like `Install > From source`. Everything else is cut into
`window_lines`-line windows with `overlap_lines` of overlap.

Each chunk's id is a hash of path, line range, symbol and text. Before embedding, the chunk text
is prefixed with a header line, `path :: kind symbol`, because the body of a function rarely
mentions the file it lives in.

## Incremental indexing

`Indexer.run()` compares the SHA-256 of every discovered file with the manifest:

- same hash: skip, nothing is chunked or embedded
- new file: chunk and embed
- changed file: delete its old chunk ids from Chroma and BM25, then chunk and embed
- missing file: delete its chunk ids

A full rebuild happens when asked for (`--full`), when the embedder name differs from the one
in the manifest (vectors from different models can't share a collection), or when
`CHUNKER_VERSION` changes. The manifest is written last, so a crash means the next run treats
in-flight files as changed and redoes them.

## Embeddings

`Embedder` is a small protocol: `name`, `embed_documents`, `embed_query`. Two implementations
ship:

- `OpenAICompatibleEmbedder` posts to `{base_url}/embeddings`, batches requests, retries 408,
  409, 429 and 5xx with exponential backoff, does not retry other 4xx, and re-sorts results by
  `index` instead of trusting response order. Optional query and document prefixes cover models
  like nomic-embed-text that expect `search_query:` / `search_document:`.
- `HashEmbedder` hashes code tokens and character trigrams into a signed 512-dim vector. It is
  deterministic, needs no model, and is what the tests use. It behaves like a fuzzy keyword
  matcher; it has no idea that "remove" and "delete" are related.

## BM25

`lexical.py` is Okapi BM25 (k1 = 1.2, b = 0.75, idf `log(1 + (N - df + 0.5) / (df + 0.5))`)
over the tokenizer in `tokenize.py`. The tokenizer splits on non-alphanumerics, `snake_case`,
`camelCase` and acronym boundaries (`HTTPServer` becomes `http`, `server`), lowercases, drops a
short list of English stopwords and single characters, and also emits the joined compound
(`getuserbyid`) so an exact identifier query beats a loose match on its parts.

The index stores term frequencies per chunk rather than only postings, so removing one file's
chunks doesn't require a rebuild. It is saved as JSON with an atomic rename. At the size of a
single repository (tens of thousands of chunks) this is fast enough and easy to inspect.

## Search

`Searcher.search()`:

1. Takes the top `search.candidates` (default 50) from each retriever the mode needs. Language
   and kind filters go to Chroma as a `where` clause and to BM25 as a metadata predicate. Path
   globs can't be expressed in Chroma, so vector search over-fetches and filters afterwards.
2. In hybrid mode, fuses the two id lists with RRF: `score(d) = sum(1 / (k + rank_i(d)))`, with
   `k = search.rrf_k` (default 60). Ties are broken by best single rank, then id.
3. Applies two priors. Chunks whose path matches `search.test_patterns` have their score
   multiplied by `search.test_weight` (default 0.5), and prose chunks (Markdown, reST, plain
   text) by `search.doc_weight` (default 0.5). Test files repeat the names of the functions
   they test in short chunks, docs describe them in the same words a person searches with,
   and both retrievers reward that. The test prior is skipped when the query contains "test"
   or "spec", the prose prior when it contains "doc", "docs", "readme" or "guide". On this
   repo's golden set the two together raise hybrid file-level MRR from 0.603 to 0.887; see
   [evaluation.md](evaluation.md).
4. Optionally reranks the top `max(3k, 20)` with a FlashRank cross-encoder. If FlashRank isn't
   installed or its model can't be loaded, search logs a warning and returns the fused order.

Each result carries the rank it had in each retriever (`ranks`), which makes it much easier to
see why fusion put something first.

## MCP server

`mcp_server.py` wraps a `CodeRagService` (plain methods, tested directly) in an MCP server built
with the official Python SDK. Search and reindex share a lock, so a reindex triggered by the
client can't interleave with a query. Expected failures (no index yet, bad mode, unknown chunk
id) are raised as tool errors so the model sees a readable message. See [mcp.md](mcp.md).
