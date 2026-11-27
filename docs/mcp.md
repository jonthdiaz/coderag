# MCP server

`coderag serve` starts an MCP server for one repository. By default it refreshes the index on
start (incremental, so this is quick after the first run) and then serves over stdio.

```bash
coderag serve --repo /path/to/repo                              # stdio
coderag serve --repo /path/to/repo --transport streamable-http  # http://127.0.0.1:8765/mcp
coderag serve --repo /path/to/repo --no-index                   # skip the refresh
```

Logs go to stderr. Over stdio, stdout carries only protocol messages.

## Client configuration

Claude Code:

```bash
claude mcp add coderag -- uv run --directory /path/to/coderag coderag serve --repo /path/to/repo
```

Claude Desktop, Cursor, and other clients that take a JSON server list:

```json
{
  "mcpServers": {
    "coderag": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/coderag", "coderag", "serve",
               "--repo", "/path/to/repo"],
      "env": {
        "CODERAG_EMBEDDING_PROVIDER": "openai",
        "CODERAG_EMBEDDING_BASE_URL": "http://localhost:11434/v1",
        "CODERAG_EMBEDDING_MODEL": "nomic-embed-text"
      }
    }
  }
}
```

Leave out `env` to use the offline hash embedder. If coderag is installed as a tool
(`uv tool install .`), the command is just `coderag` with `["serve", "--repo", ...]`.

For HTTP clients, start the server with `--transport streamable-http` and configure the URL
`http://127.0.0.1:8765/mcp`. It binds to localhost by default. There is no authentication, so
don't bind it to a public interface.

## Tools

### `search_code`

| argument | type | default | notes |
|---|---|---|---|
| `query` | string | required | natural language or identifiers |
| `k` | int | 10 | clamped to 1..50 |
| `mode` | string | `hybrid` | `hybrid`, `vector` or `bm25` |
| `language` | string | none | `python`, `go`, `typescript`, `javascript`, `markdown`, ... |
| `path_glob` | string | none | `src/**`, `*.go`, `web/**/*.ts` |
| `kind` | string | none | `function`, `method`, `class`, `type`, `module`, `section`, `text` |
| `include_code` | bool | true | set false to get locations only |

Returns (real output against `tests/fixtures/sample_repo`, using the hash embedder):

```json
{
  "query": "submit charge",
  "mode": "hybrid",
  "count": 1,
  "results": [
    {
      "chunk_id": "1244c5ce06d40455c17f",
      "path": "payments/charge.go",
      "language": "go",
      "kind": "method",
      "symbol": "Processor.Submit",
      "start_line": 19,
      "end_line": 25,
      "score": 0.032787,
      "ranks": {"vector": 1, "bm25": 1},
      "text": "// Submit sends the charge and returns the gateway reference.\nfunc (p *Processor) Submit(c Charge) (string, error) {\n\tif c.AmountCents <= 0 {\n\t\treturn \"\", ErrDeclined\n\t}\n\treturn p.gateway + \"-ref\", nil\n}"
    }
  ]
}
```

`score` is the RRF score in hybrid mode, cosine similarity in vector mode and the BM25 score in
bm25 mode. Compare scores within one response, not across modes.

### `get_chunk`

`{"chunk_id": "..."}` returns the same fields as a search result, minus `score` and `ranks`.
It's useful when the agent ran a search with `include_code: false` and wants to read one hit.

### `index_status`

No arguments. Returns the repo path, index directory, whether anything is indexed, when, which
embedder was used, file and chunk counts, and files per language.

### `reindex`

`{"full": false}` runs an incremental reindex and returns the same stats as
`coderag index --json`: files added, changed, unchanged and deleted, plus chunks embedded and
removed. `full: true` drops the index and rebuilds it.

## Errors

Missing index, an unknown mode or an unknown chunk id come back as tool errors (`isError: true`)
with a message the model can act on, for example "no index at ...; run `coderag index ...`
first". Anything else is reported by the SDK as a generic tool failure, with the traceback in
the server log.
