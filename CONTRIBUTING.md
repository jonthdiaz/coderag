# Contributing

Bug reports and pull requests are welcome. For anything bigger than a fix, open an issue first
so we can agree on the approach.

## Setup

```bash
uv sync --all-extras
make lint test
```

Tests don't touch the network. They use `HashEmbedder` and a small multi-language repo under
`tests/fixtures/sample_repo`, copied into a temp dir per test.

## Ground rules

- Write the test first when fixing a bug, and make sure it fails without the fix.
- If you change chunk boundaries, bump `CHUNKER_VERSION` in `src/coderag/chunking/__init__.py`
  so existing indexes get rebuilt.
- If you change ranking, tokenization or chunking, run `make eval` before and after and put both
  tables in the PR description. A change that helps one query and quietly hurts five others is
  what the eval is for.
- Don't edit golden queries to make a miss go away. Fixing a wrong expected path is fine; say so
  in the PR.
- Keep optional dependencies optional. Code that needs `flashrank` must import it lazily and
  fail with a clear message.

## Adding a language

1. Add the extension to `languages.py` and the grammar package to `pyproject.toml`.
2. Load the grammar in `chunking/ast.py` (`_language`) and write a `_classify_<lang>` function
   that maps node types to `function`, `method`, `class` or `type`.
3. Add a test in `tests/test_chunking.py` that checks symbol names and exact line ranges.

## Commits

Conventional commit prefixes (`feat:`, `fix:`, `docs:`, `test:`, `ci:`, `chore:`), with a body
that explains why when it isn't obvious.
