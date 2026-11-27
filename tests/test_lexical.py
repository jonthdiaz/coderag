import math

from coderag.lexical import BM25Index


def _index():
    idx = BM25Index()
    idx.add("a", "def get_user_by_id(user_id): return users[user_id]", {"language": "python"})
    idx.add("b", "func ChargeCard(amount int) error { return nil }", {"language": "go"})
    idx.add("c", "the user interface renders a list of users", {"language": "markdown"})
    return idx


def test_identifier_query_finds_snake_case_definition():
    hits = _index().search("getUserById", k=3)
    assert hits[0][0] == "a"


def test_rare_terms_outweigh_common_ones():
    idx = _index()
    # "user" appears in two docs, "charge" in one.
    assert idx.idf("charge") > idx.idf("user")


def test_bm25_matches_hand_computed_score():
    idx = BM25Index(k1=1.2, b=0.75)
    idx.add("x", "alpha beta")
    idx.add("y", "beta gamma gamma")
    # Query "alpha" only matches x: N=2, df=1, tf=1, |x|=2, avgdl=2.5
    idf = math.log(1 + (2 - 1 + 0.5) / (1 + 0.5))
    norm = 1.2 * (1 - 0.75 + 0.75 * 2 / 2.5)
    expected = idf * 1 * 2.2 / (1 + norm)
    ((doc, score),) = idx.search("alpha")
    assert doc == "x"
    assert math.isclose(score, expected, rel_tol=1e-12)


def test_remove_and_filter():
    idx = _index()
    assert idx.remove(["a", "missing"]) == 1
    assert "a" not in idx
    assert all(d != "a" for d, _ in idx.search("user id"))
    only_md = idx.search("user", accept=lambda m: m.get("language") == "markdown")
    assert [d for d, _ in only_md] == ["c"]


def test_readding_a_doc_replaces_it():
    idx = BM25Index()
    idx.add("a", "old words here")
    idx.add("a", "fresh content")
    assert len(idx) == 1
    assert idx.search("old") == []
    assert idx.search("fresh")[0][0] == "a"


def test_save_load_roundtrip(tmp_path):
    idx = _index()
    path = tmp_path / "bm25.json"
    idx.save(path)
    loaded = BM25Index.load(path)
    assert len(loaded) == len(idx)
    assert loaded.search("charge card") == idx.search("charge card")
    assert loaded.meta("b") == {"language": "go"}
