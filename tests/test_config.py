import pytest

from coderag.config import ConfigError, load_config


def test_defaults():
    cfg = load_config(env={})
    assert cfg.search.mode == "hybrid"
    assert cfg.search.rrf_k == 60
    assert cfg.embedding.provider == "hash"
    assert cfg.index.dir == ".coderag"
    assert cfg.search.test_weight == 0.5 and "tests/" in cfg.search.test_patterns
    assert cfg.search.doc_weight == 0.5


def test_toml_then_env_override(tmp_path):
    (tmp_path / "coderag.toml").write_text(
        '[search]\nrrf_k = 20\nmode = "bm25"\n\n[index]\nexclude = ["docs/"]\n'
    )
    cfg = load_config(tmp_path, env={"CODERAG_SEARCH_RRF_K": "30", "CODERAG_SEARCH_RERANK": "yes"})
    assert cfg.search.rrf_k == 30  # env wins over the file
    assert cfg.search.mode == "bm25"  # file wins over defaults
    assert cfg.search.rerank is True
    assert cfg.index.exclude == ["docs/"]


def test_env_list_and_index_path(tmp_path):
    cfg = load_config(tmp_path, env={"CODERAG_INDEX_EXCLUDE": "a/, b/*.py"})
    assert cfg.index.exclude == ["a/", "b/*.py"]
    assert cfg.index_path(tmp_path) == tmp_path / ".coderag"


@pytest.mark.parametrize(
    ("toml", "env"),
    [
        ("[search]\nnope = 1\n", {}),
        ("[bogus]\nx = 1\n", {}),
        ("", {"CODERAG_SEARCH_MODE": "dense"}),
        ("", {"CODERAG_SEARCH_RERANK": "maybe"}),
    ],
)
def test_invalid_config_is_rejected(tmp_path, toml, env):
    (tmp_path / "coderag.toml").write_text(toml)
    with pytest.raises(ConfigError):
        load_config(tmp_path, env=env)
