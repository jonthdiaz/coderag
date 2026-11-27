# Evaluation

coderag ships an eval harness (`coderag eval`) and a golden set over its own source,
`examples/golden/self.yaml`. This page has the current numbers, what I think they mean, and
how to reproduce them. Every number here comes from a real run; the JSON reports are produced
by the commands at the bottom.

## Setup

| | |
|---|---|
| corpus | this repository at v0.1.0, indexed with the repo's `coderag.toml`: 45 files, 391 chunks |
| excluded | `tests/fixtures/`, `examples/golden/`, and this file (it quotes every query) |
| embedder | `hash-v1-512`, the offline hashing embedder. No neural embedding model was installed where I ran this, so there are no numbers for one yet. |
| reranker | FlashRank 0.2.10 with `ms-marco-MiniLM-L-12-v2`, CPU |
| vector store | ChromaDB 1.5.9, cosine |
| settings | k = 10, 50 candidates per retriever, `rrf_k` = 60, `test_weight` = 0.5, `doc_weight` = 0.5 |
| queries | 28 |

Latency is measured per query inside one process: query embedding, both retrievers, fusion
and fetching the chunk metadata. It doesn't include process start-up.

## The golden set

I wrote the 28 queries before the first eval run and haven't changed the queries or their
expected answers since. About half describe behaviour in the words someone would use without
knowing the code ("skip files that did not change since the last run"). The rest use
identifiers or exact terms ("okapi bm25 scoring with k1 and b length normalization").

Each query lists one or more expected `(path, symbol)` pairs. Two granularities are reported:

- **symbol**: a hit must be the expected function or method (`Indexer.run`, not the module
  docstring of `indexer.py`). This is what an agent wants when it asks where something is
  implemented.
- **file**: a hit only has to be in the expected file. It answers "did search find the right
  place to start reading".

Each expected item is credited once, so ten chunks from the right file don't inflate recall.

## Results

Symbol level:

| mode | hit@1 | recall@10 | MRR | nDCG@10 | p50 latency |
|---|---:|---:|---:|---:|---:|
| vector | 0.286 | 0.661 | 0.424 | 0.477 | 3.2 ms |
| bm25 | 0.214 | 0.625 | 0.355 | 0.417 | 0.9 ms |
| hybrid | 0.214 | 0.714 | 0.385 | 0.465 | 3.6 ms |
| hybrid+rerank | 0.143 | 0.679 | 0.305 | 0.390 | 1526 ms |

File level:

| mode | hit@1 | recall@10 | MRR | nDCG@10 | p50 latency |
|---|---:|---:|---:|---:|---:|
| vector | 0.786 | 1.000 | 0.872 | 0.895 | 3.0 ms |
| bm25 | 0.714 | 1.000 | 0.836 | 0.878 | 0.9 ms |
| hybrid | 0.786 | 1.000 | 0.887 | 0.914 | 3.7 ms |
| hybrid+rerank | 0.571 | 0.982 | 0.721 | 0.784 | 1517 ms |

## What I take from this

At file level, hybrid is the best mode, but only just (MRR 0.887 against 0.872 for vector and
0.836 for BM25). Vector, BM25 and hybrid all put the right file somewhere in the top 10 for
every query.

At symbol level, the hash vector mode beats hybrid on MRR and nDCG, and hybrid has the best
recall. I think this comes down to the embedder. `HashEmbedder` hashes the same tokens BM25
uses, plus character trigrams, so it's a fuzzy keyword model. When the two retrievers are that
similar, fusion has little to gain, and RRF's main weakness shows: a chunk that only one list
contains gets one term, `1/(60 + rank)`, so a rank-1 hit from a single list can lose to a
chunk that sits around rank 5 in both. `camel-split` is the clearest case. Vector has it at
rank 1, BM25 misses it, and hybrid ends up with it at rank 4. With a neural embedder the two
lists should disagree more, which is the situation RRF is good at. I haven't measured that
yet.

The cross-encoder makes things worse on this set (symbol MRR 0.305 against 0.385, file MRR
0.721 against 0.887) and adds about 1.5 s per query. `ms-marco-MiniLM-L-12-v2` was trained on
web search passages, not code. My guess is that it prefers chunks that read like English, such
as module docstrings, over terse function bodies, but I haven't checked that query by query.
Reranking stays off by default.

Hybrid misses 7 queries at symbol level:

- `bm25-score`
- `hash-embed` (vector finds it)
- `pick-embedder`
- `vector-query`
- `ndcg`
- `env-overrides`
- `mcp-tools`

6 of those are missed by vector and BM25 as well. Hybrid still finds the right
file for every one of them, 6 of them at rank 1 and one at rank 3. Usually the file's module chunk wins,
because the module docstring explains the feature in plain words while the function itself is
terse. `discounted cumulative gain` is a good example: the docstring of `evals/metrics.py`
defines nDCG, and `dcg()` is a one-line sum. The other cause is vocabulary. The
`pick-embedder` query says "choose" and "backend" where the code says `provider` and
`make_embedder`, and without stemming "embedder" and "embedding" are different terms. The hash
embedder can't bridge that either.

## Ablations

All rows use the same index and golden set; only the setting in the first columns changes.

### Test and prose demotion

| test_weight | doc_weight | hybrid MRR (symbol) | hybrid MRR (file) | vector MRR (file) | bm25 MRR (file) |
|---:|---:|---:|---:|---:|---:|
| 1.0 | 1.0 | 0.268 | 0.603 | 0.610 | 0.641 |
| 1.0 | 0.5 | 0.299 | 0.665 | 0.669 | 0.703 |
| 0.5 | 1.0 | 0.315 | 0.719 | 0.748 | 0.735 |
| 0.5 | 0.5 | 0.385 | 0.887 | 0.872 | 0.836 |

Without either prior, hybrid ranks the right file first in only 11 of 28 queries.
Test files are short and repeat the names of the functions they exercise, and the README and
`docs/` describe those functions in the same words as the queries. Both retrievers reward
that. Each prior helps on its own, and together they're worth more than the sum, because
removing only one kind of distractor leaves the other one in the top slots.

These priors were added after looking at the first runs, on the same 28 queries they are
measured with. That's tuning on the test set. I think they're defensible beyond this repo
(every code search tool I've used has had to do something about tests and docs), but a held
out golden set on a different repository would be the real check.

### RRF constant

| rrf_k | hybrid MRR (symbol) | hybrid nDCG@10 (symbol) | hybrid MRR (file) |
|---:|---:|---:|---:|
| 5 | 0.358 | 0.427 | 0.833 |
| 20 | 0.381 | 0.462 | 0.887 |
| 60 | 0.385 | 0.465 | 0.887 |
| 120 | 0.385 | 0.465 | 0.887 |

`rrf_k` barely matters between 20 and 120. At 5, the top of each list dominates and scores
drop. 60 is the value from the original RRF paper and stays the default.

### Things found along the way

The first run indexed `examples/golden/self.yaml` itself, so every query had a chunk that
contained it word for word. That's why the golden set and this page are excluded in
`coderag.toml`. If you point coderag at your own repo and keep a golden set in it, exclude it
too.

## Run to run variation

Repeated runs on an unchanged index give identical numbers. The first eval right after an
incremental reindex has differed by up to 0.003 MRR from later runs, which I attribute to
Chroma's approximate HNSW search. The reports above were taken after a warm-up run.

The README and `docs/` are part of the corpus, so editing them changes the results a little.
While writing these pages, the default-settings rows didn't move by more than 0.001, and the
ablation and rerank rows moved by up to 0.03.

## Reproducing

```bash
uv sync --all-extras
uv run coderag index .
uv run coderag eval examples/golden/self.yaml --modes vector,bm25,hybrid,hybrid+rerank \
    --json symbol.json --show-misses
uv run coderag eval examples/golden/self.yaml --granularity file --json file.json

# ablations
CODERAG_SEARCH_TEST_WEIGHT=1.0 CODERAG_SEARCH_DOC_WEIGHT=1.0 uv run coderag eval examples/golden/self.yaml
CODERAG_SEARCH_RRF_K=5 uv run coderag eval examples/golden/self.yaml --modes hybrid
```

`hybrid+rerank` downloads the FlashRank model (about 22 MB) into `.coderag/models` the first
time.

## CI gate

`.github/workflows/ci.yml` indexes the repo with the hash embedder and fails the build if
file-level hybrid MRR drops below 0.85 (currently 0.887). I gate on file level because a
drop there is more likely to mean something broke than that two similar chunks swapped
places. On a set this small, one query moving from rank 1 to rank 2 changes MRR by 0.018.

## Per-query ranks

Rank of the first relevant result in the top 10, symbol level unless noted. A dash means no
relevant result.

| id | query | vector | bm25 | hybrid | hybrid file-level |
|---|---|---:|---:|---:|---:|
| rrf | reciprocal rank fusion | 3 | 1 | 2 | 1 |
| merge-rankings | merge two ranked result lists into one without normalizing scores | 2 | 2 | 2 | 1 |
| skip-unchanged | skip files that did not change since the last run | 2 | 6 | 2 | 1 |
| file-hash | compute sha256 of a file in blocks | 1 | 1 | 1 | 1 |
| manifest-load | read the manifest of indexed files from disk | 2 | 1 | 1 | 1 |
| gitignore | honor nested .gitignore files when walking the repository | 9 | - | 9 | 1 |
| binary-sniff | detect binary files by looking for NUL bytes | 1 | 2 | 1 | 1 |
| generated-marker | is this file generated code with a DO NOT EDIT header | 1 | 7 | 3 | 2 |
| camel-split | split camelCase identifiers into words | 1 | - | 4 | 1 |
| bm25-score | okapi bm25 scoring with k1 and b length normalization | - | - | - | 3 |
| idf | inverse document frequency of a term | 5 | 4 | 3 | 1 |
| bm25-persist | save the keyword index to a json file atomically | 2 | 1 | 2 | 2 |
| hash-embed | offline embedding using feature hashing of tokens and character trigrams | 7 | - | - | 1 |
| embed-retry | retry the embeddings http request with exponential backoff on 429 and 5xx | 1 | 3 | 1 | 1 |
| pick-embedder | choose which embedding backend to construct from settings | - | - | - | 1 |
| chroma-where | build a chroma where clause for language and kind | 1 | 1 | 1 | 1 |
| vector-query | nearest neighbour lookup returning cosine similarity | - | - | - | 1 |
| go-receiver | find the receiver type name of a Go method | 1 | 1 | 1 | 1 |
| arrow-functions | treat const arrow functions in javascript as named functions | 5 | - | 4 | 1 |
| doc-comments | attach the comment right above a function to its chunk | - | 3 | 9 | 1 |
| markdown-headings | split markdown into sections by heading but ignore fenced code blocks | 3 | 3 | 3 | 1 |
| line-windows | overlapping line windows for long text | 1 | 4 | 3 | 2 |
| path-glob | filter results by a path glob with double star | 10 | 7 | 7 | 2 |
| rerank-fallback | what happens when the cross-encoder reranker is not installed | 3 | 2 | 3 | 1 |
| ndcg | discounted cumulative gain | - | - | - | 1 |
| ci-gate | fail the build when retrieval quality drops below a threshold | 8 | 2 | 4 | 2 |
| env-overrides | override settings from CODERAG_ environment variables | - | - | - | 1 |
| mcp-tools | register the tools exposed to MCP clients | - | - | - | 1 |
