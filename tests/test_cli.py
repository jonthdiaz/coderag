import json
import textwrap

import pytest

from coderag.cli import main


@pytest.fixture
def repo(sample_repo, monkeypatch):
    # Small vectors keep the CLI tests quick; also exercises env overrides end to end.
    monkeypatch.setenv("CODERAG_EMBEDDING_DIM", "128")
    return sample_repo


def test_index_then_search(repo, capsys):
    assert main(["index", str(repo), "-q"]) == 0
    assert "6 files (6 new" in capsys.readouterr().out

    assert main(["search", "submit charge", "--repo", str(repo), "-k", "3"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert "payments/charge.go" in out[0] and "Processor.Submit" in out[0]
    assert "bm25 #" in out[0] and "vector #" in out[0]


def test_search_json_and_filters(repo, capsys):
    main(["index", str(repo), "-q"])
    capsys.readouterr()
    assert main(["search", "user", "--repo", str(repo), "--lang", "typescript", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data and {d["language"] for d in data} == {"typescript"}


def test_search_without_index_fails_cleanly(repo, capsys):
    assert main(["search", "x", "--repo", str(repo)]) == 1
    assert "coderag index" in capsys.readouterr().err


def test_eval_writes_reports_and_gates(repo, tmp_path, capsys):
    golden = tmp_path / "g.yaml"
    golden.write_text(
        textwrap.dedent(
            """\
            queries:
              - query: normalize an email address
                expected: [{path: users/store.py, symbol: normalize_email}]
              - query: add an item to the cart
                expected: [{path: web/cart.js, symbol: addItem}]
            """
        )
    )
    out_json, out_md = tmp_path / "r.json", tmp_path / "r.md"
    args = [
        "eval",
        str(golden),
        "--repo",
        str(repo),
        "-q",
        "--json",
        str(out_json),
        "--markdown",
        str(out_md),
    ]
    assert main([*args, "--fail-under", "0.5"]) == 0
    assert "gate hybrid mrr" in capsys.readouterr().out
    report = json.loads(out_json.read_text())
    assert set(report["modes"]) == {"vector", "bm25", "hybrid"}
    assert out_md.read_text().startswith("| mode |")

    # An impossible threshold must fail the run so CI can catch regressions.
    assert main([*args, "--fail-under", "1.5"]) == 2


def test_status(repo, capsys):
    main(["index", str(repo), "-q"])
    capsys.readouterr()
    assert main(["status", "--repo", str(repo)]) == 0
    assert json.loads(capsys.readouterr().out)["files"] == 6
