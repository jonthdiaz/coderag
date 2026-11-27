from coderag.tokenize import split_identifier, tokenize


def test_split_camel_case():
    assert split_identifier("getUserById") == ["get", "user", "by", "id"]


def test_split_acronyms_and_digits():
    assert split_identifier("HTTPServer") == ["http", "server"]
    assert split_identifier("parseV2Response") == ["parse", "v", "2", "response"]


def test_snake_case_keeps_parts_and_compound():
    toks = tokenize("get_user_by_id")
    assert toks[:4] == ["get", "user", "by", "id"]
    assert "get_user_by_id" in toks


def test_camel_and_snake_share_terms():
    camel = set(tokenize("getUserById"))
    snake = set(tokenize("get_user_by_id"))
    assert {"get", "user", "by", "id"} <= camel & snake


def test_paths_split_on_separators():
    toks = tokenize("src/coderag/chunking/ast.py")
    assert {"src", "coderag", "chunking", "ast", "py"} <= set(toks)


def test_drops_stopwords_and_single_letters():
    toks = tokenize("where is the x of a Config")
    assert toks == ["config"]
