from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from coderag.config import Config

FIXTURE_REPO = Path(__file__).parent / "fixtures" / "sample_repo"


@pytest.fixture
def sample_repo(tmp_path: Path) -> Path:
    """A writable copy of the fixture repo, plus files that git itself would refuse to keep."""
    repo = tmp_path / "repo"
    shutil.copytree(FIXTURE_REPO, repo)
    # These are matched by the fixture's .gitignore, so they can't live in the source tree.
    (repo / "secrets").mkdir()
    (repo / "secrets" / "token.txt").write_text("not for the index\n")
    (repo / "debug.log").write_text("ignored\n")
    return repo


@pytest.fixture
def config() -> Config:
    cfg = Config()
    cfg.embedding.provider = "hash"
    cfg.embedding.dim = 256
    return cfg
